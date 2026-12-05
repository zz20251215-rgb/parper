import unittest

import torch

from src.camera_cascade import segment_cameras, select_cameras
from src.camera_ranker import CrossCameraEvidenceRanker
from src.tile_geometry import ORDER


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
