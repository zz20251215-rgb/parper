import argparse
import ast
import importlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import numpy as np
from PIL import Image

for candidate in (ROOT, Path(sys.prefix).parent):
    if (candidate/'data/external/TACK_Tunnel_AC/manifest.json').is_file():
        os.environ.setdefault('TACK_DATA_ROOT', str(candidate))
        break

from scripts.analysis import eval_cloud_q2_suite as suite
from scripts.cascade import benchmark_camera_cascade as cascade
from scripts.stage2.train_stage2 import build_split_record, build_stage2_model
from scripts.stage2 import train_stage2 as training
from scripts.analysis import p0_paper_evaluation as p0
from src.core.losses import focal_tversky_loss
from src.stage1.camera_ranker import CrossCameraEvidenceRanker

EXTERNAL_SOURCE = ROOT/'data/external/TACK_Tunnel_AC'
if not (EXTERNAL_SOURCE/'manifest.json').exists():
    EXTERNAL_SOURCE = cascade.EXTERNAL_SOURCE
EXTERNAL_MANIFEST = EXTERNAL_SOURCE/'manifest.json'
V10_CHECKPOINT = ROOT/'outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt'
if not V10_CHECKPOINT.exists():
    V10_CHECKPOINT = cascade.V10_CHECKPOINT
V4_CHECKPOINT = ROOT/'outputs/runs/stage2/stage2_crack_hybrid_v4_oof/last_ema.pt'
if not V4_CHECKPOINT.exists():
    V4_CHECKPOINT = cascade.V4_CHECKPOINT


def parser_for(script):
    module = importlib.import_module(script.removesuffix('.py').replace('/', '.'))
    tree = ast.parse((ROOT/script).read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser()
    namespace = dict(vars(module), parser=parser)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument']
    for call in calls:
        exec(compile(ast.Expression(call), script, 'eval'), namespace)
    return parser


class CloudQ2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def test_independent_ranker_forward_backward_and_camera_isolation(self):
        model = CrossCameraEvidenceRanker(use_cross_camera=False, dual_head=True)
        images = torch.rand(1, 3, 3, 128, 128)
        scores = model(images)
        scores.square().mean().backward()
        self.assertEqual(scores.shape, (1, 3))
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())
        self.assertIsNone(model.rel_proj[0].weight.grad)
        self.assertIsNone(model.blocks[0].attn.in_proj_weight.grad)
        model.eval()
        with torch.no_grad():
            before = model(images)
            changed = images.clone()
            changed[:, 1:] = torch.rand_like(changed[:, 1:])
            after = model(changed)
        torch.testing.assert_close(before[:, 0], after[:, 0], rtol=0, atol=0)

    def test_frozen_checkpoints_strict_loading(self):
        ranker, stage, state = suite.load_model(V10_CHECKPOINT, self.device)
        self.assertEqual(stage, 1)
        self.assertTrue(ranker.use_cross_camera)
        original = CrossCameraEvidenceRanker(pretrained=False, **state['architecture'])
        original.load_state_dict(state['model'], strict=True)
        segmenter, stage, _ = suite.load_model(V4_CHECKPOINT, self.device)
        self.assertEqual(stage, 2)
        record = cascade.load_manifest(cascade.MANIFEST)[0]
        with torch.no_grad():
            images = cascade.load_frame(record, self.device, cascade.SOURCE)
            scores, probabilities = ranker.rank_and_prob(images[None])
            pixels, _ = segmenter.predict_probs(images[:1])
        self.assertEqual(scores.shape, (1, 12))
        self.assertTrue(torch.isfinite(probabilities).all())
        self.assertEqual(pixels.shape, (1, 512, 512))

    def test_notebook_commands_match_actual_argparse(self):
        notebook = suite.read_json(ROOT/'notebooks/colab_train.ipynb')
        self.assertEqual(notebook['metadata']['colab']['gpuType'], 'L4')
        self.assertEqual(notebook['metadata']['colab']['machine_shape'], 'hm')
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
        for name, source in cells.items():
            compile(source, name, 'exec')
        queue = cells['cloud-suite-runner-cell']
        namespace = {}
        exec(queue.split('def sync_tree')[0], namespace)
        parsers = {stage: parser_for(f'scripts/stage{stage}/train_' +
                   ('cross_camera_ranker.py' if stage == 1 else 'stage2.py')) for stage in (1, 2)}
        command = next(n.value for n in ast.walk(ast.parse(queue)) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'cmd' for t in n.targets))
        selector = next(n.value for n in ast.walk(ast.parse(queue)) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'script' for t in n.targets))
        for name, arguments in namespace['JOBS']:
            context = dict(namespace, name=name, extra_args=arguments, local_dir=Path('test-output'))
            context['script'] = eval(compile(ast.Expression(selector), '<selector>', 'eval'), context)
            cmd = eval(compile(ast.Expression(command), '<command>', 'eval'), context)
            stage = 1 if name.startswith('s1_') else 2
            for smoke in (False, True):
                parsers[stage].parse_args(cmd[2:] + (['--smoke'] if smoke else []))
        names = [name for name, _ in namespace['JOBS']]
        self.assertEqual(sum(name.startswith('s1_') for name in names), 3)
        self.assertIn('DONE.json', queue)
        import scripts.analysis.p0_paper_evaluation as p0
        context = dict(namespace, p0=p0, run_tag='full', DRIVE_OUTPUT_ROOT=Path('drive'),
                       local_summary=Path('summary'), local_p0=Path('p0'),
                       external_root=Path('external'), WORKDIR=ROOT,
                       workdir=ROOT, drive_output_root=Path('drive'), report_root=Path('reports'))
        for source in cells.values():
            tree = ast.parse(source)
            expressions = [node for node in ast.walk(tree) if isinstance(node, ast.List)
                           and any(isinstance(x, ast.Constant) and isinstance(x.value, str)
                                   and x.value.startswith('scripts/') and x.value.endswith('.py') for x in node.elts)]
            for expression in expressions:
                cmd = eval(compile(ast.Expression(expression), '<notebook-cli>', 'eval'), context)
                parser_for(cmd[1]).parse_args(cmd[2:])
        self.assertLess(cells['p0-cloud-eval-cell'].index('scripts/analysis/p0_paper_evaluation.py'),
                        cells['p0-cloud-eval-cell'].index('scripts/analysis/eval_cloud_q2_suite.py'))

    def test_real_external_datasets_all_samples(self):
        records = cascade.load_manifest(EXTERNAL_MANIFEST)
        selections = [('tunnel_a', None), ('tunnel_c', None)]
        for k in (5, 10, 20):
            split = build_split_record(records, seed=42, fewshot_k=k, extra_splits=['tunnel_c'])
            self.assertEqual(len(split['train_frames']), k)
            self.assertFalse(set(split['train_frames']) & set(split['heldout_test_frames']))
            selections.extend([('tunnel_c', split['train_frames']), ('tunnel_c', split['heldout_test_frames'])])
        for split, groups in selections:
            for augment in (False, True):
                dataset = training.ManifestTileDataset(
                    EXTERNAL_SOURCE, EXTERNAL_MANIFEST, [split], groups=groups,
                    augment=augment, rotation_augment=False, preload=augment,
                )
                self.assertGreater(len(dataset), 0)
                for index in range(len(dataset)):
                    x, y, distractor, key = dataset[index]
                    self.assertEqual(tuple(x.shape), (3, 512, 512))
                    self.assertEqual(tuple(y.shape), (1, 512, 512))
                    self.assertEqual(tuple(distractor.shape), (2, 512, 512))
                    self.assertTrue(torch.isfinite(x).all())
                    self.assertTrue(bool(((y == 0) | (y == 1)).all()))
                    self.assertEqual(bool(y.any()), dataset.positive[index])
                    if not augment:
                        group, camera = key.rsplit('_', 1)
                        with Image.open(EXTERNAL_SOURCE/'3_mask'/f'{group}_fuse_{camera}_1band.png') as mask:
                            raw = np.asarray(mask)
                        torch.testing.assert_close(y[0], torch.from_numpy((raw == 40).astype(np.float32)))
                        for channel, value in enumerate((160, 200)):
                            torch.testing.assert_close(distractor[channel], torch.from_numpy((raw == value).astype(np.float32)))
                print(f'外部数据遍历: {split}, groups={len(set(dataset.groups))}, tiles={len(dataset)}, augment={augment}')

    def test_notebook_queue_and_evaluation_repeat_in_same_kernel(self):
        notebook = suite.read_json(ROOT/'notebooks/colab_train.ipynb')
        cells = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
        namespace = dict(shutil=importlib.import_module('shutil'), Path=Path,
                         subprocess=subprocess, sys=sys)
        for cell, name in (('cloud-suite-runner-cell', 'prepare_job_directory'),
                           ('p0-cloud-eval-cell', 'evaluate_cloud')):
            tree = ast.parse(cells[cell])
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
            exec(compile(ast.Module(body=[function], type_ignores=[]), '<notebook>', 'exec'), namespace)
        self.assertNotIn('relative_to(', cells['p0-cloud-eval-cell'])
        self.assertNotIn('setattr(p0', cells['p0-cloud-eval-cell'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drive = root/'drive'
            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                local = Path('outputs/runs/cloud_q2/smoke/v4_nooof_ref')
                for _ in range(2):
                    local.mkdir(parents=True)
                    (local/'partial.pt').write_bytes(b'interrupted')
                    self.assertTrue(namespace['prepare_job_directory'](local, drive, False))
                    self.assertFalse(local.exists())
                drive.mkdir()
                (drive/'DONE.json').write_text('{}')
                local.mkdir()
                self.assertFalse(namespace['prepare_job_directory'](local, drive, False))
                self.assertTrue(local.exists())
                self.assertTrue(namespace['prepare_job_directory'](local, drive, True))
                self.assertFalse((drive/'DONE.json').exists())
                with self.assertRaises(ValueError):
                    namespace['prepare_job_directory'](root/'outside', drive, True)
            finally:
                os.chdir(old_cwd)
            for _ in range(2):
                output = namespace['evaluate_cloud'](ROOT, drive, 'smoke', True, False, root/'reports')
                summary = suite.read_json(output/'cloud_q2_eval_summary.json')
                self.assertFalse(summary['complete'])
                self.assertTrue((drive/'smoke/evaluation/cloud_q2_eval_summary.json').is_file())

    def test_palette_mask_preserves_class_indices(self):
        dataset = training.ManifestTileDataset(EXTERNAL_SOURCE, EXTERNAL_MANIFEST, ['tunnel_a'])
        index = next(i for i, positive in enumerate(dataset.positive) if positive)
        _, tile = dataset._samples[index]
        group, camera = tile['key'].rsplit('_', 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'3_img').mkdir()
            (root/'3_mask').mkdir()
            with Image.open(EXTERNAL_SOURCE/'3_img'/f"{tile['key']}.png") as image:
                image.save(root/'3_img'/f"{tile['key']}.png")
            with Image.open(EXTERNAL_SOURCE/'3_mask'/f'{group}_fuse_{camera}_1band.png') as image:
                raw = np.array(image)
            palette = Image.fromarray(raw).convert('P')
            palette.putpalette([component for i in range(256) for component in (255-i, i, i//2)])
            palette.save(root/'3_mask'/f'{group}_fuse_{camera}_1band.png')
            dataset.root = root
            _, y, _, _ = dataset[index]
            torch.testing.assert_close(y[0], torch.from_numpy((raw == 40).astype(np.float32)))

    def test_real_mobilenet_a_c2_counterexample(self):
        full = dict(tp=91106, fp=53181, fn=72408)
        gate = dict(tp=81820, fp=33137, fn=81694)
        history = cascade.DATA_ROOT/'outputs/reports/paper_p0/p0_4_switching_condition.json'
        if history.exists():
            row = next(row for row in suite.read_json(history)['points']
                       if row['model'] == 'mobilenet_unet' and row['domain'] == 'A')
            self.assertEqual((row['T_full'], row['F_full'], row['N_full']), tuple(full.values()))
            self.assertEqual((row['T_gate'], row['F_gate'], row['N_gate']), tuple(gate.values()))
        point = suite.switching_point('mobilenet_unet', 'A', full, gate)
        self.assertGreater((full['fp']-gate['fp'])*full['tp'],
                           (full['tp']-gate['tp'])*(full['fp']+full['fn']))
        self.assertEqual(point['predicted_sign'], -1)
        self.assertLess(point['Dice_gate'], point['Dice_full'])
        self.assertFalse(p0.c2_improves(full, gate))
        self.assertEqual(p0.c2_improves(full, gate), point['predicted_sign'] > 0)

    def test_standard_loss_real_samples(self):
        dataset = training.ManifestTileDataset(EXTERNAL_SOURCE, EXTERNAL_MANIFEST, ['tunnel_a'])
        positive = next(i for i, value in enumerate(dataset.positive) if value)
        negative = next(i for i, value in enumerate(dataset.positive) if not value)
        batch = [dataset[i] for i in (positive, negative)]
        x, y, distractor = (torch.stack([sample[i] for sample in batch]).to(self.device) for i in range(3))
        models_to_check = ('crack_hybrid', 'deepcrack', 'deeplabv3plus', 'segformer_b0') if importlib.util.find_spec('segmentation_models_pytorch') else ('crack_hybrid', 'deepcrack')
        for name in models_to_check:
            args = training.parse_args(['--output', 'unused', '--model', name, '--loss-preset', 'standard'])
            for key in ('cldice_weight', 'aux_weight', 'tile_loss_weight', 'distractor_aux_weight', 'ohem_weight'):
                self.assertEqual(getattr(args, key), 0.)
            self.assertEqual(args.distractor_boost, 1.)
            self.assertEqual(args.distractor_tile_boost, 1.)
            self.assertEqual(args.tversky_gamma, 1.)
            model = build_stage2_model(name, pretrained=False).to(self.device).eval()
            with torch.no_grad():
                total, parts = training.compute_loss(model, x, y, distractor, args)
                logits = model(x)
                bce_exp = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y.float())
                pos_mask = y.flatten(1).any(1)
                prob = logits[pos_mask].float().sigmoid()
                gt = y[pos_mask].float()
                tp = (prob * gt).sum((1, 2, 3))
                fp = (prob * (1.0 - gt)).sum((1, 2, 3))
                fn = ((1.0 - prob) * gt).sum((1, 2, 3))
                tv_exp = (1.0 - (tp + 1.0) / (tp + args.tversky_alpha * fp + args.tversky_beta * fn + 1.0)).mean()
                expected = bce_exp + tv_exp
            self.assertLess(abs(float(total-expected)), 1e-6)
            self.assertLess(abs(float(total)-(parts['bce']+parts['tversky'])), 1e-6)
            del model

    def test_partial_empty_and_stage1_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root/'runs'
            runs.mkdir()
            cmd = [sys.executable, str(ROOT/'scripts/analysis/eval_cloud_q2_suite.py'),
                   '--runs-root', str(runs), '--output-dir', str(root/'reports'),
                   '--ranker-checkpoint', str(V10_CHECKPOINT),
                   '--segmenter-checkpoint', str(root/'missing.pt')]
            for populated in (False, True):
                if populated:
                    model = CrossCameraEvidenceRanker(pretrained=False, dual_head=True, use_cross_camera=False)
                    torch.save(dict(model=model.state_dict(), architecture=dict(dual_head=True, use_cross_camera=False)), runs/'last_ema.pt')
                    restored, _ = cascade.load_ranker(runs/'last_ema.pt', self.device)
                    self.assertFalse(restored.use_cross_camera)
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                summary = suite.read_json(root/'reports/cloud_q2_eval_summary.json')
                self.assertFalse(summary['complete'])
                self.assertTrue(summary['missing'])
                result = subprocess.run([*cmd, '--require-complete'], cwd=ROOT, capture_output=True, text=True, timeout=120)
                self.assertNotEqual(result.returncode, 0)

    def test_completeness_requires_all_baseline_domains(self):
        points = [suite.switching_point(str(i), 'A', dict(tp=10, fp=2, fn=1), dict(tp=10, fp=2, fn=1)) for i in range(52)]
        with tempfile.TemporaryDirectory() as directory:
            args = suite.parse_args(['--runs-root', directory, '--output-dir', directory, '--require-complete'])
            summary = dict(missing=[], stage2={})
            with self.assertRaises(ValueError):
                suite.finish_reports(args, summary, points)
            self.assertEqual(len(summary['missing']), 12)
            for name in ('deepcrack', 'deeplabv3plus', 'segformer_b0'):
                summary['stage2'][name] = dict(metadata=dict(model_config=dict(model_name=name)),
                                             domains={domain: {} for domain in ('B-val', 'B-test', 'A', 'C')})
            suite.finish_reports(args, summary, points)
            self.assertTrue(summary['complete'])
            del summary['stage2']['segformer_b0']['domains']['C']
            with self.assertRaises(ValueError):
                suite.finish_reports(args, summary, points)
            self.assertIn('baseline:segformer_b0/C', summary['missing'])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), '需要 CUDA BF16')
    def test_stage2_notebook_v4_bf16_smoke_roundtrip(self):
        notebook = suite.read_json(ROOT/'notebooks/colab_train.ipynb')
        queue = next(''.join(c['source']) for c in notebook['cells'] if c.get('id') == 'cloud-suite-runner-cell')
        namespace = {}
        exec(queue.split('def sync_tree')[0], namespace)
        options = dict(namespace['JOBS'])['v4_nooof_ref']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root/'runs/v4_nooof_ref'
            cmd = [sys.executable, str(ROOT/'scripts/stage2/train_stage2.py'), '--output', str(output),
                   *options, '--amp', 'bf16', '--smoke']
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
            print(result.stdout, result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            artifacts = os.environ.get('CLOUD_Q2_ARTIFACT_DIR')
            if artifacts:
                shutil.copytree(output, Path(artifacts)/'v4_nooof_ref', dirs_exist_ok=True)
            model, stage, state = suite.load_model(output/'last_ema.pt', self.device)
            self.assertEqual(stage, 2)
            self.assertEqual(state['args']['amp'], 'bf16')
            self.assertEqual(state['args']['batch_size'], namespace['BATCH_SIZE'])
            self.assertEqual(state['model_config'], training.build_model_config(training.parse_args(cmd[2:])))
            with torch.no_grad():
                record = cascade.load_manifest(EXTERNAL_MANIFEST)[0]
                self.assertTrue(torch.isfinite(model(cascade.load_frame(record, self.device, EXTERNAL_SOURCE)[:1])).all())
            del model
            cmd = [sys.executable, str(ROOT/'scripts/analysis/eval_cloud_q2_suite.py'),
                   '--runs-root', str(root/'runs'), '--output-dir', str(root/'reports'), '--smoke',
                   '--ranker-checkpoint', str(V10_CHECKPOINT), '--segmenter-checkpoint', str(V4_CHECKPOINT)]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            summary = suite.read_json(root/'reports/cloud_q2_eval_summary.json')
            self.assertEqual(set(summary['stage2']['v4_nooof_ref']['domains']), {'B-val', 'B-test', 'A', 'C'})
            self.assertFalse(summary['complete'])
            if artifacts:
                shutil.copytree(root/'reports', Path(artifacts)/'reports', dirs_exist_ok=True)
            print('Stage 2 BF16 smoke: checkpoint 已重载，四域评测通过')

    def test_c2_exact_identity_degenerate_and_negative_gain(self):
        full = dict(tp=120, fp=30, fn=20)
        point = suite.switching_point('sample', 'C', full, dict(tp=118, fp=27, fn=22))
        self.assertEqual(point['predicted_sign'], 1)
        point = suite.switching_point('sample', 'C', full, dict(tp=118, fp=28, fn=22))
        self.assertEqual(point['predicted_sign'], -1)
        for gate in (full, dict(tp=120, fp=29, fn=20), dict(tp=0, fp=0, fn=140)):
            self.assertTrue(suite.switching_point('sample', 'C', full, gate)['identity_ok'])
        with self.assertRaises(ValueError):
            suite.switching_point('sample', 'C', full, dict(tp=118, fp=0, fn=20))

    def test_real_fewshot_split_rejects_leakage(self):
        records = cascade.load_manifest(EXTERNAL_MANIFEST)
        selection = build_split_record(records, seed=42, fewshot_k=5, extra_splits=['tunnel_c'])
        self.assertEqual(len(suite.heldout_records(selection, records)), 23)
        selection['train_frames'].append(selection['heldout_test_frames'][0])
        with self.assertRaises(ValueError):
            suite.heldout_records(selection, records)

    def test_stage2_ablation_checkpoint_configuration(self):
        config = dict(model_name='crack_hybrid', detail_stem=False, global_attention=False, strip_decoder=False)
        model = build_stage2_model('crack_hybrid', pretrained=False, model_config=config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'last_ema.pt'
            torch.save(dict(model=model.state_dict(), architecture='crack_hybrid', model_config=config), path)
            restored, stage, state = suite.load_model(path, self.device)
            self.assertEqual(stage, 2)
            self.assertEqual(state['model_config'], config)
            with torch.no_grad():
                output = restored(torch.rand(1, 3, 128, 128, device=self.device))
            self.assertEqual(output.shape, (1, 1, 128, 128))
            self.assertTrue(torch.isfinite(output).all())

    def test_r1_real_positive_and_negative_frames(self):
        ranker, _, _ = suite.load_model(V10_CHECKPOINT, self.device)
        segmenter, _, _ = suite.load_model(V4_CHECKPOINT, self.device)
        records = cascade.load_manifest(EXTERNAL_MANIFEST)
        domains = {}
        for domain, split in (('A', 'tunnel_a'), ('C', 'tunnel_c')):
            selected = [next(row for row in records if row['split'] == split and bool(row['positive']) == positive)
                        for positive in (True, False)]
            domains[domain] = selected, EXTERNAL_SOURCE
        result = suite.recalibrate(ranker, segmenter, domains, self.device)
        for domain in ('A', 'C'):
            self.assertEqual([row['prob_threshold'] for row in result['scans'][domain]], list(suite.THRESHOLDS))
            self.assertTrue(all(row['negative_frames'] == 1 for row in result['scans'][domain]))
            self.assertTrue(all(row['neg_fpr_ge1'] is not None for row in result['scans'][domain]))
        for label, calibration, test in (('A_to_C', 'A', 'C'), ('C_to_A', 'C', 'A')):
            cross = result['cross_calibration'][label]
            self.assertIn(cross['calibration'], result['scans'][calibration])
            self.assertIn(cross['test'], result['scans'][test])
            self.assertEqual(cross['calibration']['prob_threshold'], cross['test']['prob_threshold'])

    @unittest.skipUnless(torch.cuda.is_available(), 'Stage 1 训练入口需要 CUDA')
    def test_stage1_nooof_training_cli(self):
        for options in (['--dual-head'], ['--dual-head', '--no-cross-camera'], []):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/'run'
                command = [sys.executable, str(ROOT/'scripts/stage1/train_cross_camera_ranker.py'),
                           '--output', str(output), '--full-train', '--oof-folds', '0',
                           '--batch-frames', '1', '--smoke', *options]
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                model, stage, state = suite.load_model(output/'last_ema.pt', self.device)
                self.assertEqual(stage, 1)
                self.assertEqual(model.use_cross_camera, '--no-cross-camera' not in options)
                self.assertEqual(model.dual_head, '--dual-head' in options)
                self.assertEqual(state['calibration_source'], 'B-val' if model.dual_head else 'ranking')
                self.assertFalse(set(state['fit_groups']) & set(state['calibration_groups']))
                self.assertTrue((output/'comparison.json').is_file())
                self.assertFalse((output/'oof_calibration.json').exists())

    def test_real_sample_suite_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root/'runs'
            for name, architecture in (
                ('s1_no_cross', dict(use_cross_camera=False, dual_head=True)),
                ('s1_single', dict(use_cross_camera=True, dual_head=False)),
            ):
                destination = runs/name
                destination.mkdir(parents=True)
                model = CrossCameraEvidenceRanker(pretrained=False, **architecture)
                torch.save(dict(model=model.state_dict(), architecture=architecture), destination/'last_ema.pt')
            records = cascade.load_manifest(EXTERNAL_MANIFEST)
            for name, k in (('deepcrack', None), ('tc_fewshot_k5', 5)):
                destination = runs/name
                destination.mkdir(parents=True)
                config = dict(model_name='deepcrack', fewshot_k=k)
                model = build_stage2_model('deepcrack', pretrained=False, model_config=config)
                with torch.no_grad():
                    for index in range(1, 6):
                        getattr(model, f'side_conv{index}').weight.fill_(-1000.)
                    model.fuse_conv.weight.fill_(1.)
                torch.save(dict(model=model.state_dict(), architecture='deepcrack', model_config=config), destination/'last_ema.pt')
                if k is not None:
                    suite.write_json(destination/'split_record.json', build_split_record(
                        records, seed=42, fewshot_k=k, extra_splits=['tunnel_c']))
            cmd = [sys.executable, str(ROOT/'scripts/analysis/eval_cloud_q2_suite.py'),
                   '--runs-root', str(runs), '--output-dir', str(root/'reports'), '--smoke',
                   '--ranker-checkpoint', str(V10_CHECKPOINT),
                   '--segmenter-checkpoint', str(V4_CHECKPOINT),
                   '--external-source', str(EXTERNAL_SOURCE),
                   '--external-manifest', str(EXTERNAL_MANIFEST)]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = suite.read_json(root/'reports/cloud_q2_eval_summary.json')
            self.assertEqual(len(summary['stage1']), 2)
            self.assertEqual(set(summary['stage2']['deepcrack']['domains']), {'B-val', 'B-test', 'A', 'C'})
            self.assertGreater(summary['stage2']['deepcrack']['cost']['tile_flops'], 0)
            self.assertEqual(len(summary['fewshot']['tc_fewshot_k5']['heldout_test_frames']), 23)
            switching = suite.read_json(root/'reports/c2_52pt_switching.json')
            self.assertEqual(switching['count'], 4)
            self.assertTrue(switching['all_identity_ok'] and switching['all_sign_ok'])
            r1 = suite.read_json(root/'reports/r1_recalibration.json')
            self.assertEqual(len(r1['scans']['A']), 5)
            self.assertEqual(set(r1['cross_calibration']), {'A_to_C', 'C_to_A'})
            self.assertFalse(r1['training'])


if __name__ == '__main__':
    unittest.main()
