import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from scripts.stage2.train_stage2 import build_split_record, calibrate_oof_thresholds, make_frame_folds, select_fewshot_frames
from src.cascade.camera_cascade import segment_cameras
from src.stage2.baselines import DeepCrackNet, require_segmentation_models_pytorch
from src.stage2.crack_segmenter import CrackHybridUNet, IlluminationDetailStem
from src.core.dataset import CrackDataset
from src.core.experiment import resolve_amp_config
from src.core.losses import ohem_distractor_bce_loss, soft_cldice_loss, stage2_composite_loss
from src.core.tile_geometry import ORDER


class Stage2SegmenterTests(unittest.TestCase):
    def test_crack_hybrid_unet_forward_aux_and_gate(self):
        model = CrackHybridUNet(pretrained=False).train()
        x = torch.rand(2, 3, 128, 128)
        out = model.forward_with_aux(x)
        self.assertEqual(out['logits'].shape, (2, 1, 128, 128))
        self.assertEqual(out['aux_crack'].shape, (2, 1, 32, 32))
        self.assertEqual(out['distractor'].shape, (2, 2, 32, 32))
        self.assertEqual(out['tile_logit'].shape, (2,))
        target = torch.zeros(2, 1, 128, 128)
        target[0, 0, 20:100, 64] = 1.0
        dist = torch.zeros(2, 2, 128, 128)
        dist[1, 0, 40:80, 20:90] = 1.0
        loss, parts = stage2_composite_loss(out, target, distractor=dist)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIn('cldice', parts)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(bool(torch.isfinite(g).all()) for g in grads))

        model.eval()
        with torch.no_grad():
            eval_logits = model(x)
        self.assertEqual(eval_logits.shape, (2, 1, 128, 128))
        self.assertTrue(bool(torch.isfinite(eval_logits).all()))

    def test_illumination_priors_suppress_uniform_brightness_shift(self):
        base = torch.full((1, 3, 64, 64), 0.8)
        base[:, :, 30:32, 10:54] = 0.45
        dark = base - 0.30
        p_base = IlluminationDetailStem._extract_priors(base)
        p_dark = IlluminationDetailStem._extract_priors(dark)
        # Local contrast (ch1) and black-hat (ch2) remain invariant to global brightness offset.
        torch.testing.assert_close(p_base[:, 1:], p_dark[:, 1:], rtol=1e-4, atol=1e-4)
        self.assertGreater(float(p_base[0, 2, 30, 30].item()), 0.5)

    def test_ohem_and_cldice_focus_hard_negatives_and_continuity(self):
        target = torch.zeros(2, 1, 64, 64)
        target[0, 0, 10:50, 32] = 1.0
        dist = torch.zeros(2, 2, 64, 64)
        dist[1, 0, 10:20, 10:20] = 1.0
        # Negative sample 1 has false positive pixels on water region (160).
        logits = torch.full((2, 1, 64, 64), -5.0)
        logits[1, 0, 10:20, 10:20] = 3.0
        loss_water = ohem_distractor_bce_loss(logits, target, distractor=dist, distractor_boost=2.0)
        loss_plain = ohem_distractor_bce_loss(logits, target, distractor=None, distractor_boost=2.0)
        self.assertGreater(float(loss_water.item()), float(loss_plain.item()))
        self.assertGreater(float(soft_cldice_loss(logits, target).item()), 0.0)

    def test_frame_folds_and_oof_calibration_and_cascade_gate(self):
        groups = [f'g{i}' for i in range(10) for _ in range(12)]
        pos = [i < 8 and t == 0 for i in range(10) for t in range(12)]
        folds = make_frame_folds(groups, pos, num_folds=5)
        self.assertEqual(sum(len(f) for f in folds), 120)
        for f in folds:
            self.assertEqual(len(f) % 12, 0)

        pix = torch.zeros(4, 16, 16)
        gt = torch.zeros(4, 16, 16)
        pix[0, 4:12, 8] = 0.85
        gt[0, 4:12, 8] = 1.0
        pix[1, 4:12, 8] = 0.70
        gt[1, 4:12, 8] = 1.0
        pix[2, 2:5, 2:5] = 0.65  # false positive on negative tile
        tile_logits = torch.tensor([4.0, 3.0, -3.0, -4.0])
        cal = calibrate_oof_thresholds(pix, gt, tile_logits)
        self.assertEqual(cal['best']['negative_fp_tiles'], 0)
        self.assertAlmostEqual(cal['best']['dice'], 1.0)

        model = CrackHybridUNet(pretrained=False).eval()
        model.set_calibration(tile_platt_scale=1.0, tile_platt_bias=0.0, pixel_threshold=0.5, tile_threshold=0.9999)
        images = torch.rand(12, 3, 512, 512)
        masks = segment_cameras(images, lambda f: torch.arange(12, device=f.device)[None].float(), model, topk=2)
        self.assertEqual(set(masks), {ORDER[10], ORDER[11]})
        for m in masks.values():
            self.assertEqual(m.shape, (512, 512))
            self.assertFalse(bool(m.any()))

    def test_real_crack_dataset_returns_aux_masks(self):
        root = Path(__file__).resolve().parents[1] / 'data/TACK_Tunnel_Data'
        split_root = Path(__file__).resolve().parents[1] / 'data/processed/TACK_Tunnel_B'
        ds = CrackDataset(root, split_root, 'train', augment=False, return_aux_masks=True)
        x, y, dist, key = ds[0]
        self.assertEqual(x.shape, (3, 512, 512))
        self.assertEqual(y.shape, (1, 512, 512))
        self.assertEqual(dist.shape, (2, 512, 512))
        self.assertIsInstance(key, str)

    def test_resolve_amp_config_selects_cloud_gpu_precision(self):
        self.assertEqual(resolve_amp_config('auto', True), (True, torch.bfloat16, False))
        self.assertEqual(resolve_amp_config('auto', False), (True, torch.float16, True))
        self.assertEqual(resolve_amp_config('bf16', True), (True, torch.bfloat16, False))
        self.assertEqual(resolve_amp_config('fp16', False), (True, torch.float16, True))
        self.assertEqual(resolve_amp_config('off', True), (False, None, False))
        with self.assertRaises(RuntimeError):
            resolve_amp_config('bf16', False)
        with self.assertRaises(ValueError):
            resolve_amp_config('invalid', True)

    def test_crack_hybrid_ablation_switches_forward_and_backward(self):
        cases = (
            {'detail_stem': False},
            {'global_attention': False},
            {'strip_decoder': False},
        )
        for options in cases:
            with self.subTest(**options):
                model = CrackHybridUNet(pretrained=False, **options).train()
                x = torch.rand(1, 3, 64, 64)
                target = torch.zeros(1, 1, 64, 64)
                target[0, 0, 16:48, 32] = 1.0
                distractor = torch.zeros(1, 2, 64, 64)
                loss, _ = stage2_composite_loss(model.forward_with_aux(x), target, distractor=distractor)
                self.assertEqual(model(x).shape, (1, 1, 64, 64))
                loss.backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
                for key, value in options.items():
                    self.assertEqual(model.model_config[key], value)
        expected = {'detail_stem': True, 'global_attention': True, 'strip_decoder': True}
        for key, value in expected.items():
            self.assertEqual(CrackHybridUNet(pretrained=False).model_config[key], value)

    def test_deepcrack_forward_backward_and_parameter_groups(self):
        model = DeepCrackNet().train()
        x = torch.rand(2, 3, 512, 512)
        sides, fused = model.forward_features(x)
        self.assertEqual(fused.shape, (2, 1, 512, 512))
        self.assertEqual(len(sides), 5)
        self.assertTrue(all(side.shape == (2, 1, 512, 512) for side in sides))
        fused.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        groups = model.parameter_groups()
        self.assertGreater(len(groups['encoder']), 0)
        self.assertGreater(len(groups['decoder']), 0)
        self.assertEqual(model.predict_masks(x[:1]).shape, (1, 512, 512))
        params = sum(p.numel() for p in model.parameters())
        self.assertGreater(params, 500_000)
        self.assertLess(params, 1_500_000)

    def test_smp_dependency_error_is_actionable(self):
        with mock.patch('src.stage2.baselines.importlib.import_module', side_effect=ModuleNotFoundError('missing smp')):
            with self.assertRaisesRegex(ModuleNotFoundError, 'pip install -r requirements-cloud.txt'):
                require_segmentation_models_pytorch()

    def test_fewshot_nested_split_and_fixed_tunnel_c_holdout(self):
        path = Path(r'D:\Desktop\Tunnel\writeparper\data\external\TACK_Tunnel_AC\manifest.json')
        records = json.loads(path.read_text(encoding='utf-8'))['records']
        sets = {}
        heldouts = {}
        for k in (5, 10, 20):
            selection = select_fewshot_frames(records, k, seed=42, heldout_count=23)
            self.assertEqual(len(selection['train']), k)
            self.assertEqual(len(selection['heldout']), 23)
            self.assertFalse(set(selection['train']) & set(selection['heldout']))
            sets[k] = set(selection['train'])
            heldouts[k] = selection['heldout']
        self.assertTrue(sets[5] < sets[10] < sets[20])
        self.assertEqual(heldouts[5], heldouts[20])
        tunnel_c = [record['group'] for record in records if record['split'] == 'tunnel_c']
        self.assertEqual(heldouts[20], tunnel_c[-23:])

    def test_split_record_contains_train_and_heldout_lists(self):
        path = Path(r'D:\Desktop\Tunnel\writeparper\data\external\TACK_Tunnel_AC\manifest.json')
        records = json.loads(path.read_text(encoding='utf-8'))['records']
        record = build_split_record(records, seed=42, fewshot_k=5, extra_splits=['tunnel_c'])
        self.assertEqual(len(record['train_frames']), 5)
        self.assertEqual(len(record['heldout_test_frames']), 23)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'split_record.json'
            output.write_text(json.dumps(record), encoding='utf-8')
            self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['fewshot_k'], 5)


if __name__ == '__main__':
    unittest.main()
