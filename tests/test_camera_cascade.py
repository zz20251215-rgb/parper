import unittest

import torch

from scripts.cascade.benchmark_camera_cascade import calibrate_dual_head_oof, fit_platt_scaling
from scripts.stage1.train_cross_camera_ranker import ranking_and_evidence_loss
from src.cascade.camera_cascade import segment_cameras, select_cameras
from src.stage1.camera_ranker import CrossCameraEvidenceRanker
from src.core.experiment import ModelEMA
from src.core.tile_geometry import ORDER


class CameraCascadeTests(unittest.TestCase):
    def test_routes_original_images_and_can_skip_the_segmenter(self):
        images = torch.arange(12, dtype=torch.float32).div(11)[:, None, None, None]
        images = images.expand(12, 3, 512, 512)
        calls = []

        def ranker(frame):
            self.assertEqual(frame.shape, (1, 12, 3, 512, 512))
            return frame[:, :, 0, 0, 0]

        def segmenter(batch):
            calls.append(batch)
            return batch[:, :1] - 0.9

        self.assertEqual(segment_cameras(images, ranker, segmenter, threshold=1.1), {})
        self.assertEqual(calls, [])
        masks = segment_cameras(images, ranker, segmenter, threshold=0.8, batch_size=2)
        self.assertEqual(tuple(masks), ORDER[9:])
        self.assertEqual([len(batch) for batch in calls], [2, 1])
        torch.testing.assert_close(torch.cat(calls), images[9:])
        self.assertFalse(bool(masks[ORDER[9]].any()))
        self.assertTrue(bool(masks[ORDER[10]].all()))
        self.assertEqual(len(segment_cameras(images, ranker, segmenter, topk=6)), 6)
        self.assertEqual(len(segment_cameras(images, None, segmenter)), 12)
        self.assertEqual(tuple(segment_cameras(images, ranker, segmenter, threshold=0, max_cameras=5)),
                         ORDER[7:])

    def test_select_cameras_min_cameras_floor_and_cross_camera_ranker(self):
        scores = torch.tensor([0.1, 0.9, 0.2, 0.05, 0.8, 0.0, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(select_cameras(scores, threshold=0.85, min_cameras=3, max_cameras=5), [1, 4, 7])
        # Relative margin: max is 0.9; margin 0.55 selects >= 0.35 -> [1, 4, 7].
        self.assertEqual(select_cameras(scores, relative_margin=0.55), [1, 4, 7])
        # Tight margin with min_cameras floor and max_cameras cap.
        self.assertEqual(select_cameras(scores, relative_margin=0.05, min_cameras=2, max_cameras=4), [1, 4])
        # Combined relative_margin and threshold floor.
        self.assertEqual(select_cameras(scores, relative_margin=0.6, threshold=0.5, max_cameras=4), [1, 4])
        # Hybrid median_margin + frame_threshold + floor/cap: lower median of scores is 0.05.
        self.assertEqual(select_cameras(scores, median_margin=0.25, frame_threshold=0.5,
                                        min_cameras=2, max_cameras=4), [1, 4, 6, 7])
        # Frame gate skips all cameras when frame_max < frame_threshold.
        self.assertEqual(select_cameras(scores, median_margin=0.25, frame_threshold=1.0,
                                        min_cameras=2, max_cameras=4), [])
        ranker = CrossCameraEvidenceRanker(pretrained=False).eval()
        frame = torch.rand(1, 12, 3, 64, 64)
        with torch.no_grad():
            out = ranker(frame)
            perm = torch.randperm(12)
            out_perm = ranker(frame[:, perm])
        self.assertEqual(out.shape, (1, 12))
        self.assertTrue(bool(torch.isfinite(out).all()))
        torch.testing.assert_close(out[:, perm], out_perm, rtol=1e-4, atol=1e-4)
        ctx_ranker = CrossCameraEvidenceRanker(
            pretrained=False, context_block=True, backbone='large', freeze_shallow=True,
            strip_context=True, distractor_head=True,
        ).eval()
        with torch.no_grad():
            ctx_out = ctx_ranker(frame)
            ctx_perm = ctx_ranker(frame[:, perm])
        self.assertEqual(ctx_out.shape, (1, 12))
        self.assertTrue(bool(torch.isfinite(ctx_out).all()))
        torch.testing.assert_close(ctx_out[:, perm], ctx_perm, rtol=1e-4, atol=1e-4)
        ctx_ranker.train()
        dense, scores, dist = ctx_ranker.evidence_and_scores(frame)
        self.assertEqual(dist.shape, (12, 2, 16, 16))

    def test_dual_head_independence_calibration_and_gap_gating(self):
        torch.manual_seed(0)
        ranker = CrossCameraEvidenceRanker(
            pretrained=False, context_block=True, strip_context=True,
            distractor_head=True, dual_head=True,
        ).eval()
        frame = torch.rand(1, 12, 3, 64, 64)
        perm = torch.randperm(12)
        with torch.no_grad():
            dense, rank_scores, prob_logits = ranker.evidence_scores_and_probs(frame)
            _, rank_perm, prob_perm = ranker.evidence_scores_and_probs(frame[:, perm])
            modified = frame.clone()
            modified[:, 0] = torch.rand(1, 3, 64, 64)
            _, _, prob_mod = ranker.evidence_scores_and_probs(modified)
        self.assertEqual(dense.shape, (12, 2, 16, 16))
        self.assertEqual(rank_scores.shape, (1, 12))
        self.assertEqual(prob_logits.shape, (1, 12))
        torch.testing.assert_close(rank_scores[:, perm], rank_perm, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(prob_logits[:, perm], prob_perm, rtol=1e-4, atol=1e-4)
        # Changing camera 0 must not alter cameras 1..11 independent probability logits.
        torch.testing.assert_close(prob_logits[:, 1:], prob_mod[:, 1:], rtol=1e-5, atol=1e-5)

        ranker.set_prob_calibration(0.5, -1.0)
        with torch.no_grad():
            r_out, p_out = ranker.rank_and_prob(frame)
        torch.testing.assert_close(p_out, torch.sigmoid(prob_logits * 0.5 - 1.0))
        torch.testing.assert_close(r_out, rank_scores)

        # Gap truncation: sorted scores [8.0, 5.5, 5.2, -1.0, ...] -> diffs [2.5, 0.3, 6.2, ...].
        scores = torch.tensor([-1.0, 8.0, -2.0, 5.2, -3.0, 5.5, -4.0, -5.0, -5.1, -5.2, -5.3, -5.4])
        probs = torch.tensor([0.05, 0.9, 0.05, 0.6, 0.02, 0.7, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
        # 'first' stops at diff[0]=2.5 >= 2.0 -> only index 1; 'largest' finds diff[2]=6.2 -> [1, 3, 5].
        self.assertEqual(select_cameras(scores, probs=probs, prob_threshold=0.3,
                                        gap_threshold=2.0, gap_mode='first', max_cameras=6), [1])
        self.assertEqual(select_cameras(scores, probs=probs, prob_threshold=0.3,
                                        gap_threshold=2.0, gap_mode='largest', max_cameras=6), [1, 3, 5])
        # Negative frame below prob_threshold returns empty list.
        low_probs = torch.full((12,), 0.12)
        self.assertEqual(select_cameras(scores, probs=low_probs, prob_threshold=0.3,
                                        gap_threshold=2.0, gap_mode='largest', max_cameras=6), [])

        # segment_cameras routes automatically via rank_and_prob when dual_head=True.
        images = torch.rand(12, 3, 512, 512)
        calls = []
        masks = segment_cameras(images, ranker, lambda b: (calls.append(len(b)), b[:, :1] - 2.0)[1],
                                prob_threshold=0.0, gap_threshold=0.0, max_cameras=2)
        self.assertLessEqual(len(masks), 2)

    def test_ema_and_platt_scaling_calibration(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.BatchNorm2d(4))
        ema = ModelEMA(model, decay=0.5)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(2.0)
        ema.update(model)
        self.assertEqual(ema.updates, 1)
        # First step adaptive decay = 2/11, so EMA moves toward updated weights without matching exactly.
        for p_ema, p_raw in zip(ema.ema.parameters(), model.parameters(), strict=True):
            self.assertFalse(torch.allclose(p_ema, p_raw))

        logits = torch.tensor([[-4.0, 4.0, -2.0, 2.0] * 3] * 4)
        targets = (logits > 0).float()
        platt = fit_platt_scaling(logits, targets)
        self.assertGreater(platt['scale'], 0.0)
        self.assertLessEqual(platt['after']['nll'], platt['before']['nll'] + 1e-6)

        records = [
            {'group': f'g{i}', 'crack_pixels': 100 if i == 0 else 0,
             'tiles': {c: {'crack_pixels': 100 if (i == 0 and c == ORDER[0]) else 0} for c in ORDER}}
            for i in range(2)
        ]
        r_scores = [torch.tensor([5.0] + [-3.0] * 11), torch.tensor([1.0] + [-3.0] * 11)]
        p_scores = [torch.tensor([0.9] + [0.05] * 11), torch.tensor([0.1] + [0.05] * 11)]
        cal = calibrate_dual_head_oof(records, r_scores, p_scores)
        self.assertEqual(cal['best']['missed_positive_frames'], 0)
        self.assertEqual(cal['best']['negative_triggered_frames'], 0)

    def test_multiframe_batch_forward_and_per_frame_loss(self):
        ranker = CrossCameraEvidenceRanker(
            pretrained=False, context_block=True, strip_context=True,
            distractor_head=True, dual_head=True,
        ).train()
        batch_frames = torch.rand(2, 12, 3, 64, 64)
        dense, rank_scores, prob_logits, distractor = ranker.evidence_scores_and_probs(batch_frames)
        self.assertEqual(dense.shape, (24, 2, 16, 16))
        self.assertEqual(rank_scores.shape, (2, 12))
        self.assertEqual(prob_logits.shape, (2, 12))
        self.assertEqual(distractor.shape, (24, 2, 16, 16))

        counts = torch.zeros(2, 12, 16, 16)
        counts[0, 0, 2:4, 2:4] = 4.0  # Frame 0 positive, Frame 1 pure negative
        distractor_counts = torch.zeros(2, 12, 2, 16, 16)
        loss = ranking_and_evidence_loss(
            dense, rank_scores, counts,
            ohem_weight=0.5, reverse_size_weight=True,
            distractor_logits=distractor, distractor_counts=distractor_counts,
            distractor_weight=0.5, distractor_neg_boost=1.0,
            prob_logits=prob_logits, prob_loss_weight=2.0, rank_bce_weight=0.25,
        )
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
