import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
INDUCTOR_CACHE = Path(os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(ROOT / 'tmp/torchinductor_cache')))
INDUCTOR_CACHE.mkdir(parents=True, exist_ok=True)

import numpy as np
from PIL import Image
import torch

from scripts.analysis.p0_paper_evaluation import paired_bootstrap
from scripts.cascade.benchmark_camera_cascade import _record_mask_metrics
from scripts.cascade.benchmark_camera_cascade import (
    EXTERNAL_MANIFEST, EXTERNAL_SOURCE, MANIFEST, SOURCE, V4_CHECKPOINT, V10_CHECKPOINT,
    load_frame, load_manifest, load_ranker, load_segmenter_checkpoint,
)
from src.core.metrics import compute_cldice, compute_connected_component_stats, compute_tolerance_f1

CASCADE_REPORT = Path(r'D:\Desktop\Tunnel\writeparper\outputs\reports\cascade\camera_cascade_v10_p030_stage2_v4_oof_20261208.json')


class P0MetricTests(unittest.TestCase):
    def test_tolerance_f1_uses_2px_window_and_counts(self):
        pred = torch.zeros(21, 21, dtype=torch.bool)
        gt = torch.zeros_like(pred)
        pred[10, 5:15] = True
        gt[10, 7:17] = True
        result = compute_tolerance_f1(pred, gt, tolerance_px=2)
        self.assertEqual(result['tp_pred'], 10)
        self.assertEqual(result['tp_gt'], 10)
        self.assertEqual(result['pred_pixels'], 10)
        self.assertEqual(result['gt_pixels'], 10)
        self.assertAlmostEqual(result['f1'], 1.0)

    def test_cldice_preserves_single_pixel_lines_and_handles_empty(self):
        gt = torch.zeros(128, 128, dtype=torch.bool)
        gt[20:100, 50] = True
        lines = compute_cldice(gt, gt, soft_iters=10)
        self.assertGreater(lines['cldice'], 0.99)
        short = torch.zeros_like(gt)
        short[40:60, 50] = True
        self.assertLess(compute_cldice(short, gt, soft_iters=10)['cldice'], lines['cldice'])
        empty = compute_cldice(torch.zeros(8, 8, dtype=torch.bool), torch.zeros(8, 8, dtype=torch.bool))
        self.assertEqual(empty['cldice'], 1.0)
        blank_prediction = compute_cldice(torch.zeros_like(gt), gt, soft_iters=10)
        self.assertEqual(blank_prediction['cldice'], 0.0)
        blank_truth = compute_cldice(gt, torch.zeros_like(gt), soft_iters=10)
        self.assertEqual(blank_truth['cldice'], 0.0)
    def test_connected_component_stats_use_8_connectivity(self):
        mask = torch.zeros(32, 32, dtype=torch.bool)
        mask[2:6, 2:6] = True
        mask[10:15, 10] = True
        mask[12, 11] = True
        result = compute_connected_component_stats(mask, min_area_px=5)
        self.assertEqual(result['max_area'], 16)
        self.assertEqual(result['components'], 2)
        self.assertEqual(result['components_ge_threshold'], 2)
        self.assertEqual(result['areas'], [16, 6])
        sparse = torch.zeros(128, 128, dtype=torch.bool)
        sparse[::2, ::2] = True
        large = compute_connected_component_stats(sparse, min_area_px=1)
        self.assertEqual(large['components'], 4096)
        self.assertEqual(large['total_pixels'], 4096)

    def test_neg_fpr_ge1_counts_single_pixel_components(self):
        prediction = torch.zeros(32, 32, dtype=torch.bool)
        prediction[10, 10] = True
        truth = torch.zeros_like(prediction)
        detail = _record_mask_metrics(prediction, truth, False)
        self.assertTrue(detail['negative_component_ge1'])
        self.assertFalse(detail['negative_component_ge50'])

    def test_paired_bootstrap_uses_pooled_counts_for_micro_dice(self):
        rows_a = [
            {'tp': 1, 'fp': 0, 'fn': 9, 'crack_pixels': 10},
            {'tp': 100, 'fp': 0, 'fn': 0, 'crack_pixels': 100},
        ]
        rows_b = [
            {'tp': 10, 'fp': 0, 'fn': 0, 'crack_pixels': 10},
            {'tp': 0, 'fp': 0, 'fn': 100, 'crack_pixels': 100},
        ]
        result = paired_bootstrap(rows_a, rows_b, metric='micro_dice', draws=200, seed=7)
        expected_micro = 202 / 211 - 20 / 120
        self.assertAlmostEqual(result['mean'], expected_micro, places=12)
        self.assertEqual(result['ci95'], result['ci'])
        self.assertIn('macro_dice', result)
        self.assertIn('ci95', result['macro_dice'])
        self.assertGreater(result['macro_dice']['mean'], 0.0)
    def test_c2_identity_holds_for_known_counts(self):
        t_full, f_full, n_full = 120, 30, 20
        delta_f, delta_t = 12, 2
        gate = (t_full - delta_t, f_full - delta_f, n_full + delta_t)
        full_dice = 2 * t_full / (2 * t_full + f_full + n_full)
        gate_dice = 2 * gate[0] / (2 * gate[0] + gate[1] + gate[2])
        threshold = (f_full + n_full) / t_full
        self.assertEqual(delta_t - (gate[2] - n_full), 0)
        self.assertEqual(delta_f / delta_t > threshold, gate_dice > full_dice)


    def test_real_b_samples_and_regression_report(self):
        self.assertTrue(CASCADE_REPORT.is_file())
        report = json.loads(CASCADE_REPORT.read_text(encoding='utf-8'))
        self.assertEqual(report['operating_point']['prob_threshold'], 0.3)
        records = load_manifest(MANIFEST)
        for split, expected in (('val', 25), ('test', 13)):
            selected = [row for row in records if row['split'] == split]
            self.assertEqual(len(selected), expected)
            record = selected[0]
            for camera in ('A', 'F', 'N'):
                key = record['tiles'][camera]['key']
                image_path = SOURCE / '3_img' / f'{key}.png'
                mask_path = SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png"
                with Image.open(image_path) as image, Image.open(mask_path) as mask:
                    self.assertEqual(image.size, (512, 512))
                    self.assertEqual(mask.size, (512, 512))
                    self.assertLessEqual(set(np.unique(np.asarray(mask)).tolist()), {0, 40, 160, 200})

    def test_external_samples_exist_and_masks_are_valid(self):
        records = load_manifest(EXTERNAL_MANIFEST)
        self.assertEqual(len(records), 100)
        self.assertEqual(sum(record['split'] == 'tunnel_a' for record in records), 37)
        self.assertEqual(sum(record['split'] == 'tunnel_c' for record in records), 63)
        for record in (records[0], records[37], records[-1]):
            for camera in ('A', 'F', 'N'):
                key = record['tiles'][camera]['key']
                image_path = EXTERNAL_SOURCE / '3_img' / f'{key}.png'
                mask_path = EXTERNAL_SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png"
                with Image.open(image_path) as image, Image.open(mask_path) as mask:
                    self.assertEqual(image.size, (512, 512))
                    self.assertEqual(mask.size, (512, 512))
                    self.assertLessEqual(set(np.unique(np.asarray(mask)).tolist()), {0, 40, 160, 200})

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for checkpoint inference')
    def test_real_weights_infer_on_b_and_external_samples(self):
        device = torch.device('cuda')
        ranker, ranker_state = load_ranker(V10_CHECKPOINT, device)
        segmenter, segmenter_arch, segmenter_state = load_segmenter_checkpoint(V4_CHECKPOINT, device)
        self.assertEqual(ranker_state['architecture']['dual_head'], True)
        self.assertEqual(segmenter_arch, 'crack_hybrid')
        self.assertAlmostEqual(float(segmenter_state['oof_operating_point']['pixel_threshold']), 0.4)
        self.assertAlmostEqual(float(segmenter_state['oof_operating_point']['tile_threshold']), 0.1)
        samples = []
        for manifest, source, split in (
            (MANIFEST, SOURCE, 'val'),
            (EXTERNAL_MANIFEST, EXTERNAL_SOURCE, 'tunnel_a'),
            (EXTERNAL_MANIFEST, EXTERNAL_SOURCE, 'tunnel_c'),
        ):
            record = next(record for record in load_manifest(manifest) if record['split'] == split)
            images = load_frame(record, device, source)
            rank, probability = ranker.rank_and_prob(images.unsqueeze(0))
            pixel_probability, tile_probability = segmenter.predict_probs(images[:1])
            self.assertEqual(tuple(rank.shape), (1, 12))
            self.assertEqual(tuple(probability.shape), (1, 12))
            self.assertEqual(tuple(pixel_probability.shape), (1, 512, 512))
            self.assertEqual(tuple(tile_probability.shape), (1,))
            self.assertTrue(torch.isfinite(rank).all())
            self.assertTrue(torch.isfinite(probability).all())
            self.assertTrue(torch.isfinite(pixel_probability).all())
            self.assertTrue(torch.isfinite(tile_probability).all())
            samples.append(record['group'])
        self.assertEqual(len(samples), 3)


if __name__ == '__main__':
    unittest.main()
