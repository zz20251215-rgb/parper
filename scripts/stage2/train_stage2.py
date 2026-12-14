"""Train and 5-fold frame-grouped OOF calibrate Stage-2 tunnel crack segmenters."""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import random
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cascade.benchmark_camera_cascade import fit_platt_scaling
from src.stage2.crack_segmenter import CrackHybridUNet
from src.core.dataset import CrackDataset
from src.core.experiment import ModelEMA, configure_training, resolve_amp_config, save_checkpoint, write_json
from src.core.losses import (
    focal_tversky_loss,
    ohem_distractor_bce_loss,
    soft_cldice_loss,
    stage2_composite_loss,
)
from src.stage2.baselines import build_external_baseline
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet
from PIL import Image, ImageOps

LOGGER = logging.getLogger('train_stage2')


def build_stage2_model(model_name, pretrained=True, model_config=None):
    config = dict(model_config or {})
    if model_name == 'crack_hybrid':
        options = {
            key: config[key] for key in ('detail_stem', 'global_attention', 'strip_decoder')
            if key in config
        }
        return CrackHybridUNet(pretrained=pretrained, **options)
    if model_name == 'refine_unet':
        return MobileNetV3LargeRefineUNet(pretrained=pretrained)
    if model_name == 'deepcrack':
        return build_external_baseline('deepcrack', pretrained=pretrained)
    if model_name == 'deeplabv3plus':
        return build_external_baseline('deeplabv3plus', pretrained=pretrained)
    if model_name == 'segformer_b0':
        return build_external_baseline('segformer_b0', pretrained=pretrained)
    raise ValueError(f'Unsupported Stage-2 model: {model_name}')


def make_frame_folds(groups, positive_flags, num_folds=5):
    """Split tile indices into num_folds stratified by whole-frame group (zero same-frame leakage)."""
    frame_pos = {}
    frame_tiles = {}
    for idx, (grp, is_pos) in enumerate(zip(groups, positive_flags, strict=True)):
        frame_tiles.setdefault(grp, []).append(idx)
        frame_pos[grp] = frame_pos.get(grp, False) or bool(is_pos)
    pos_frames = sorted([g for g, p in frame_pos.items() if p])
    neg_frames = sorted([g for g, p in frame_pos.items() if not p])
    ordered = pos_frames + neg_frames
    folds = [[] for _ in range(num_folds)]
    for i, grp in enumerate(ordered):
        folds[i % num_folds].extend(frame_tiles[grp])
    return folds


def build_sampler(dataset, indices, *, neg_to_pos=1.5, distractor_tile_boost=2.5, seed=42):
    """Weighted sampler balancing positive tiles, pure-0 seams/pipes, and 160/200 water/leaching tiles."""
    distractors = dataset.scan_distractors()
    pos_idx = [i for i in indices if dataset.positive[i]]
    neg_idx = [i for i in indices if not dataset.positive[i]]
    if not pos_idx or not neg_idx:
        return None
    pos_total = 1.0
    neg_total = float(neg_to_pos)
    neg_raw = []
    for i in neg_idx:
        w160, l200 = distractors[i]
        w = float(distractor_tile_boost) if w160 > 0 else (1.0 + 0.5 * (float(distractor_tile_boost) - 1.0) if l200 > 0 else 1.0)
        neg_raw.append(w)
    neg_sum = sum(neg_raw)
    neg_map = {idx: neg_total * (w / neg_sum) for idx, w in zip(neg_idx, neg_raw, strict=True)}
    pos_w = pos_total / len(pos_idx)
    weights = [pos_w if dataset.positive[i] else neg_map[i] for i in indices]
    return WeightedRandomSampler(
        weights,
        num_samples=len(indices),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def compute_loss(model, x, y, distractor, args):
    if args.loss_preset == 'standard':
        logits = model(x)
        bce = F.binary_cross_entropy_with_logits(logits.float(), y.float())
        tv = focal_tversky_loss(
            logits, y, alpha=args.tversky_alpha, beta=args.tversky_beta,
            gamma=1.0,
        )
        return bce + tv, {'bce': float(bce.item()), 'tversky': float(tv.item())}
    if hasattr(model, 'forward_with_aux') and hasattr(model, '_forward_trunk'):
        use_hybrid_loss = args.loss_preset == 'crack_hybrid'
        outputs = model.forward_with_aux(x)
        return stage2_composite_loss(
            outputs, y, distractor=distractor,
            distractor_boost=args.distractor_boost if use_hybrid_loss else 0.0,
            ohem_k=args.ohem_k,
            ohem_weight=args.ohem_weight if use_hybrid_loss else 0.0,
            pos_bce_weight=args.pos_bce_weight,
            tversky_alpha=args.tversky_alpha,
            tversky_beta=args.tversky_beta,
            tversky_gamma=args.tversky_gamma,
            cldice_weight=args.cldice_weight,
            aux_weight=args.aux_weight,
            distractor_aux_weight=args.distractor_aux_weight if use_hybrid_loss else 0.0,
            tile_loss_weight=args.tile_loss_weight,
        )
    logits = model(x)
    bce = ohem_distractor_bce_loss(
        logits, y, distractor=distractor,
        distractor_boost=args.distractor_boost,
        ohem_k=args.ohem_k,
        ohem_weight=args.ohem_weight,
        pos_bce_weight=args.pos_bce_weight,
    )
    tv = focal_tversky_loss(logits, y, alpha=args.tversky_alpha, beta=args.tversky_beta, gamma=args.tversky_gamma)
    cl = soft_cldice_loss(logits, y) if args.cldice_weight > 0 else logits.sum() * 0.0
    total = bce + tv + float(args.cldice_weight) * cl
    return total, {'bce': float(bce.item()), 'tversky': float(tv.item()), 'cldice': float(cl.item())}


@torch.inference_mode()
def evaluate_split(model, loader, device, *, pixel_threshold=0.5, tile_threshold=0.0, limit=0):
    model.eval()
    tp = fp = fn = 0
    neg_tiles = neg_fp_tiles = neg_pure0_tot = neg_pure0_fp = neg_dist_tot = neg_dist_fp = 0
    neg_fp_px = neg_tot_px = 0
    for step, (x, y, dist, _) in enumerate(loader):
        if limit and step >= limit:
            break
        x = x.to(device, non_blocking=True)
        if hasattr(model, 'predict_probs'):
            pix_p, tile_p = model.predict_probs(x)
            pred = pix_p.cpu() >= float(pixel_threshold)
            if tile_threshold > 0.0:
                pred = pred & (tile_p.cpu() >= float(tile_threshold))[:, None, None]
        else:
            pred = model(x)[:, 0].float().sigmoid().cpu() >= float(pixel_threshold)
        gt = y[:, 0] > 0.5
        has_dist = (dist.flatten(1).sum(1) > 0)
        tp += int((pred & gt).sum().item())
        fp += int((pred & ~gt).sum().item())
        fn += int((~pred & gt).sum().item())
        neg_mask = ~gt.flatten(1).any(1)
        if neg_mask.any():
            n_idx = torch.where(neg_mask)[0]
            neg_tiles += int(neg_mask.sum().item())
            neg_tot_px += int(neg_mask.sum().item()) * gt.shape[-2] * gt.shape[-1]
            for i in n_idx.tolist():
                tile_fp = int(pred[i].sum().item())
                neg_fp_px += tile_fp
                if tile_fp > 0:
                    neg_fp_tiles += 1
                if bool(has_dist[i]):
                    neg_dist_tot += 1
                    if tile_fp > 0:
                        neg_dist_fp += 1
                else:
                    neg_pure0_tot += 1
                    if tile_fp > 0:
                        neg_pure0_fp += 1
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    return {
        'dice': dice,
        'iou': tp / max(tp + fp + fn, 1),
        'precision': tp / max(tp + fp, 1),
        'recall': tp / max(tp + fn, 1),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'negative_tiles': neg_tiles,
        'negative_fp_tiles': neg_fp_tiles,
        'negative_image_fp_rate': neg_fp_tiles / max(neg_tiles, 1),
        'negative_pixel_fp_rate': neg_fp_px / max(neg_tot_px, 1),
        'neg_pure0_fp_tiles': neg_pure0_fp,
        'neg_pure0_tot': neg_pure0_tot,
        'neg_dist_fp_tiles': neg_dist_fp,
        'neg_dist_tot': neg_dist_tot,
    }


def calibrate_oof_thresholds(pix_probs, targets, tile_logits, *,
                             pixel_grid=(0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
                             tile_grid=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)):
    """Fit tile-head Platt scaling and jointly select (pixel_threshold, tile_threshold) on OOF."""
    gt_tiles = targets.flatten(1).any(1).float()
    has_tile_gate = tile_logits is not None and bool(torch.isfinite(tile_logits).all())
    if has_tile_gate:
        platt = fit_platt_scaling(tile_logits, gt_tiles)
        tile_probs = torch.sigmoid(tile_logits.double() * platt['scale'] + platt['bias']).float()
    else:
        platt = None
        tile_probs = torch.ones_like(gt_tiles)
        tile_grid = (0.0,)

    pos_gt = targets.bool()
    neg_mask = ~gt_tiles.bool()
    n_neg = int(neg_mask.sum().item())
    trials = []
    for p_th in pixel_grid:
        pix_pred = pix_probs >= float(p_th)
        for t_th in tile_grid:
            if t_th > 0.0 and has_tile_gate:
                pred = pix_pred & (tile_probs >= float(t_th))[:, None, None]
            else:
                pred = pix_pred
            tp = int((pred & pos_gt).sum().item())
            fp = int((pred & ~pos_gt).sum().item())
            fn = int((~pred & pos_gt).sum().item())
            neg_fp_tiles = int(pred[neg_mask].flatten(1).any(1).sum().item()) if n_neg else 0
            dice = 2 * tp / max(2 * tp + fp + fn, 1)
            recall = tp / max(tp + fn, 1)
            precision = tp / max(tp + fp, 1)
            trials.append({
                'pixel_threshold': float(p_th),
                'tile_threshold': float(t_th),
                'dice': dice,
                'precision': precision,
                'recall': recall,
                'negative_fp_tiles': neg_fp_tiles,
                'negative_image_fp_rate': neg_fp_tiles / max(n_neg, 1),
            })

    baseline_05 = next((t for t in trials if abs(t['pixel_threshold'] - 0.5) < 1e-6 and t['tile_threshold'] == 0.0), trials[0])
    # Select operating point maximizing OOF Dice without letting recall drop >3% below plain 0.5.
    min_rec = max(0.0, baseline_05['recall'] - 0.03)
    feasible = [t for t in trials if t['recall'] >= min_rec] or trials
    best = max(feasible, key=lambda t: (round(t['dice'], 6), -t['negative_image_fp_rate'], t['recall']))
    return {'platt': platt, 'baseline_05': baseline_05, 'best': best, 'trials': trials}


def train_single_run(train_ds, train_indices, val_loader, device, args, *,
                     collect_oof_loader=None, log_prefix='full'):
    configure_training(args.seed)
    amp_enabled, amp_dtype, use_scaler = resolve_amp_config(args.amp, torch.cuda.is_bf16_supported())
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    model_config = build_model_config(args)
    model = build_stage2_model(args.model, pretrained=True, model_config=model_config).to(device)
    if args.init_checkpoint is not None:
        load_init_checkpoint(args.init_checkpoint, model)
    optimizer = torch.optim.AdamW(build_parameter_groups(model, args))
    total_epochs = 2 if args.smoke else args.epochs
    warmup_epochs = min(args.warmup_epochs, total_epochs)

    def lr_lambda(epoch_idx):
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / max(1, warmup_epochs)
        progress = float(epoch_idx - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=args.ema_decay)

    sampler = build_sampler(
        train_ds, train_indices,
        neg_to_pos=args.neg_to_pos,
        distractor_tile_boost=args.distractor_tile_boost,
        seed=args.seed,
    )
    train_subset = Subset(train_ds, train_indices)
    loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        pin_memory=True,
        **loader_worker_options(args.num_workers),
    )

    history = []
    best_val_dice = -1.0
    best_val_state = None
    for epoch in range(1, total_epochs + 1):
        if hasattr(model, 'set_encoder_trainable'):
            model.set_encoder_trainable(epoch > min(args.encoder_freeze_epochs, total_epochs - 1))
        model.train()
        loss_sum = 0.0
        steps = 0
        for step, (x, y, dist, _) in enumerate(loader):
            if args.smoke and step >= 3:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            dist = dist.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype or torch.float16, enabled=amp_enabled):
                loss, _ = compute_loss(model, x, y, dist, args)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at epoch {epoch}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()

        if val_loader is not None and (epoch in (1, 3) or epoch % 5 == 0 or epoch == total_epochs):
            val_metrics = evaluate_split(ema.ema, val_loader, device, limit=2 if args.smoke else 0)
            row = {'epoch': epoch, 'train_loss': loss_sum / max(steps, 1), 'val': val_metrics}
            history.append(row)
            LOGGER.info(
                '[%s] epoch=%d/%d loss=%.4f val_dice=%.4f val_prec=%.4f val_rec=%.4f neg_fp=%d/%d',
                log_prefix, epoch, total_epochs, row['train_loss'],
                val_metrics['dice'], val_metrics['precision'], val_metrics['recall'],
                val_metrics['negative_fp_tiles'], val_metrics['negative_tiles'],
            )
            if val_metrics['dice'] > best_val_dice:
                best_val_dice = val_metrics['dice']
                best_val_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        elif epoch % 10 == 0 or epoch == total_epochs:
            LOGGER.info('[%s] epoch=%d/%d loss=%.4f', log_prefix, epoch, total_epochs, loss_sum / max(steps, 1))

    oof_preds = None
    if collect_oof_loader is not None:
        ema.ema.eval()
        pix_list, gt_list, tile_list = [], [], []
        with torch.inference_mode():
            for step, (x, y, _, _) in enumerate(collect_oof_loader):
                if args.smoke and step >= 2:
                    break
                x = x.to(device, non_blocking=True)
                if hasattr(ema.ema, 'predict_probs') and hasattr(ema.ema, '_forward_trunk'):
                    pix_p, tile_l = None, None
                    logits, d4, ctx_32 = ema.ema._forward_trunk(x)
                    aux_c = ema.ema.aux_crack_head(d4)
                    tile_l = ema.ema._compute_tile_logit(ctx_32, d4, aux_c)
                    pix_p = logits[:, 0].float().sigmoid()
                    pix_list.append(pix_p.half().cpu())
                    tile_list.append(tile_l.float().cpu())
                else:
                    pix_p = ema.ema(x)[:, 0].float().sigmoid()
                    pix_list.append(pix_p.half().cpu())
                gt_list.append(y[:, 0] > 0.5)
        oof_preds = (
            torch.cat(pix_list, dim=0),
            torch.cat(gt_list, dim=0),
            torch.cat(tile_list, dim=0) if tile_list else None,
        )
    return ema.ema, best_val_state, history, oof_preds



class ManifestTileDataset(torch.utils.data.Dataset):
    """Load camera tiles selected by manifest frame groups."""

    def __init__(self, root, manifest, splits, *, groups=None, augment=False,
                 return_aux_masks=True, rotation_augment=True,
                 photometric_augment=False, preload=False, tile_size=512):
        super().__init__()
        self.root = Path(root)
        self.manifest = Path(manifest)
        self.tile_size = int(tile_size)
        self.augment = augment
        self.return_aux_masks = return_aux_masks
        self.rotation_augment = rotation_augment
        self.photometric_augment = photometric_augment
        data = json.loads(self.manifest.read_text(encoding='utf-8'))
        allowed = set(splits)
        selected = [record for record in data['records'] if record['split'] in allowed]
        if groups is not None:
            selected_groups = set(groups)
            selected = [record for record in selected if record['group'] in selected_groups]
        self.records = sorted(selected, key=lambda record: record['group'])
        self._samples = []
        self.groups = []
        self.ids = []
        self.positive = []
        for record in self.records:
            for tile in record['tile_order']:
                tile_record = record['tiles'][tile]
                self._samples.append((record, tile_record))
                self.groups.append(record['group'])
                self.ids.append(tile_record['key'])
                self.positive.append(bool(tile_record['has_crack']))
        self._cache = [self._read_raw(index) for index in range(len(self._samples))] if preload else None

    def __len__(self):
        return len(self._samples)

    def _read_raw(self, index):
        _, tile_record = self._samples[index]
        key = tile_record['key']
        group, camera = key.rsplit('_', 1)
        with Image.open(self.root / '3_img' / f'{key}.png') as source:
            image = source.convert('RGB')
        with Image.open(self.root / '3_mask' / f'{group}_fuse_{camera}_1band.png') as source:
            mask = source.copy()
        if image.size != (self.tile_size, self.tile_size) or mask.size != image.size:
            raise ValueError(f'Unexpected tile size for {key}: {image.size}, {mask.size}')
        raw = np.asarray(mask)
        if raw.ndim != 2 or not np.isin(raw, (0, 40, 160, 200)).all():
            raise ValueError(f'Unexpected mask labels for {key}: mode={mask.mode}')
        return np.array(image, copy=True), np.array(mask, copy=True)

    def _read_sample(self, index):
        img_arr, mask_arr = self._cache[index] if self._cache is not None else self._read_raw(index)
        image, mask = Image.fromarray(img_arr), Image.fromarray(mask_arr)
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)
        if self.augment and self.rotation_augment:
            rotation = random.choice([None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270])
            if rotation is not None:
                image = image.transpose(rotation)
                mask = mask.transpose(rotation)
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
        mask_arr = np.array(mask, copy=True)
        y = torch.from_numpy((mask_arr == 40).astype(np.float32))[None]
        if self.return_aux_masks:
            water = (mask_arr == 160).astype(np.float32)
            leach = (mask_arr == 200).astype(np.float32)
            distractor = torch.from_numpy(np.stack([water, leach], axis=0))
            return x, y, distractor, self.ids[index]
        return x, y, self.ids[index]

    def __getitem__(self, index):
        return self._read_sample(index)

    def scan_distractors(self):
        rows = []
        for index in range(len(self.ids)):
            _, mask = self._cache[index] if self._cache is not None else self._read_raw(index)
            rows.append((int((mask == 160).sum()), int((mask == 200).sum())))
        return rows


class ConcatTileDataset(torch.utils.data.Dataset):
    """Concatenate tile datasets while preserving frame groups and source indices."""

    def __init__(self, datasets):
        self.datasets = list(datasets)
        self._starts = []
        total = 0
        for dataset in self.datasets:
            self._starts.append(total)
            total += len(dataset)
        self._length = total
        self.groups = [group for dataset in self.datasets for group in dataset.groups]
        self.positive = [positive for dataset in self.datasets for positive in dataset.positive]
        self.ids = [key for dataset in self.datasets for key in dataset.ids]

    def __len__(self):
        return self._length

    def _locate(self, index):
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        for start, dataset in zip(reversed(self._starts), reversed(self.datasets), strict=True):
            if index >= start:
                return dataset, index - start
        raise RuntimeError('Dataset index mapping is invalid')

    def __getitem__(self, index):
        dataset, local_index = self._locate(index)
        return dataset[local_index]

    def scan_distractors(self):
        return [row for dataset in self.datasets for row in dataset.scan_distractors()]


def select_fewshot_frames(records, fewshot_k, *, seed=42, heldout_count=23):
    tunnel_c = [record for record in records if record['split'] == 'tunnel_c']
    if len(tunnel_c) <= heldout_count:
        raise ValueError('Tunnel-C manifest has too few frames')
    heldout = [record['group'] for record in tunnel_c[-heldout_count:]]
    candidates = [record['group'] for record in tunnel_c[:-heldout_count]]
    order = list(candidates)
    random.Random(seed).shuffle(order)
    if not 0 <= fewshot_k <= len(order):
        raise ValueError(f'--fewshot-k must be in [0, {len(order)}]')
    return {'train': order[:fewshot_k], 'heldout': heldout, 'order': order}


def build_split_record(records, *, seed, fewshot_k=None, heldout_count=23, extra_splits=()):
    result = {'seed': seed, 'extra_splits': list(extra_splits), 'fewshot_k': fewshot_k}
    if fewshot_k is not None:
        selection = select_fewshot_frames(records, fewshot_k, seed=seed, heldout_count=heldout_count)
        result.update({
            'train_frames': selection['train'],
            'heldout_test_frames': selection['heldout'],
            'candidate_frames': selection['order'],
        })
    return result


def build_model_config(args):
    return {
        'model_name': args.model,
        'detail_stem': not args.no_detail_stem,
        'global_attention': not args.no_global_attention,
        'strip_decoder': not args.no_strip_decoder,
        'loss_preset': args.loss_preset,
        'fewshot_k': args.fewshot_k,
        'extra_source': str(args.extra_source) if args.extra_source else None,
        'extra_manifest': str(args.extra_manifest) if args.extra_manifest else None,
        'extra_splits': list(args.extra_splits),
        'init_checkpoint': str(args.init_checkpoint) if args.init_checkpoint else None,
    }


def build_parameter_groups(model, args):
    if hasattr(model, 'parameter_groups'):
        groups = model.parameter_groups()
    else:
        enc_params = list(model.encoder.parameters())
        enc_ids = {id(parameter) for parameter in enc_params}
        groups = {
            'encoder': enc_params,
            'decoder': [parameter for parameter in model.parameters() if id(parameter) not in enc_ids],
        }
    return [
        {'params': groups['decoder'], 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': groups['encoder'], 'lr': args.encoder_lr, 'weight_decay': args.weight_decay},
    ]


def load_init_checkpoint(path, model):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model', checkpoint)
    model.load_state_dict(state, strict=True)
    return checkpoint

def loader_worker_options(num_workers):
    options = {'num_workers': num_workers}
    if num_workers > 0:
        options.update(persistent_workers=True, prefetch_factor=2)
    return options


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['crack_hybrid', 'refine_unet', 'deepcrack', 'deeplabv3plus', 'segformer_b0'], default='crack_hybrid')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--warmup-epochs', type=int, default=3)
    parser.add_argument('--encoder-freeze-epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--cache-images', action='store_true')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--encoder-lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-3)
    parser.add_argument('--ema-decay', type=float, default=0.98)
    parser.add_argument('--neg-to-pos', type=float, default=1.5)
    parser.add_argument('--distractor-tile-boost', type=float, default=2.5)
    parser.add_argument('--distractor-boost', type=float, default=1.5)
    parser.add_argument('--ohem-k', type=int, default=2048)
    parser.add_argument('--ohem-weight', type=float, default=0.5)
    parser.add_argument('--pos-bce-weight', type=float, default=0.20)
    parser.add_argument('--tversky-alpha', type=float, default=0.45)
    parser.add_argument('--tversky-beta', type=float, default=0.55)
    parser.add_argument('--tversky-gamma', type=float, default=0.75)
    parser.add_argument('--cldice-weight', type=float, default=0.25)
    parser.add_argument('--aux-weight', type=float, default=0.30)
    parser.add_argument('--distractor-aux-weight', type=float, default=0.40)
    parser.add_argument('--tile-loss-weight', type=float, default=0.50)
    parser.add_argument('--rotation-augment', action='store_true', default=False)
    parser.add_argument('--no-photometric-augment', action='store_true', default=False)
    parser.add_argument('--oof-folds', type=int, default=5)
    parser.add_argument('--amp', choices=['auto', 'bf16', 'fp16', 'off'], default='auto')
    parser.add_argument('--no-bf16', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-detail-stem', action='store_true')
    parser.add_argument('--no-global-attention', action='store_true')
    parser.add_argument('--no-strip-decoder', action='store_true')
    parser.add_argument('--loss-preset', choices=['crack_hybrid', 'standard'], default='crack_hybrid')
    parser.add_argument('--extra-source', type=Path)
    parser.add_argument('--extra-manifest', type=Path)
    parser.add_argument('--extra-splits', nargs='+', default=[])
    parser.add_argument('--fewshot-k', type=int, default=None)
    parser.add_argument('--init-checkpoint', type=Path)
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error('--num-workers must be non-negative')
    if args.loss_preset == 'standard':
        for name in ('cldice_weight', 'aux_weight', 'tile_loss_weight',
                     'distractor_aux_weight', 'ohem_weight'):
            setattr(args, name, 0.0)
        args.distractor_boost = 1.0
        args.distractor_tile_boost = 1.0
        args.tversky_gamma = 1.0
    return args


def main():
    args = parse_args()
    if args.no_bf16:
        args.amp = 'off'
    model_config = build_model_config(args)
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    amp_enabled, amp_dtype, _ = resolve_amp_config(args.amp, torch.cuda.is_bf16_supported())
    args.output.mkdir(parents=True, exist_ok=False)
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(logging.StreamHandler(sys.stdout))
    LOGGER.addHandler(logging.FileHandler(args.output / 'train.log', encoding='utf-8'))
    LOGGER.info(
        'Device=%s amp=%s (enabled=%s, dtype=%s)',
        torch.cuda.get_device_name(0), args.amp, amp_enabled, amp_dtype,
    )

    data_root = Path(os.environ.get('TACK_DATA_ROOT', ROOT))
    root = data_root / 'data/TACK_Tunnel_Data'
    split_root = data_root / 'data/processed/TACK_Tunnel_B'
    device = torch.device('cuda')

    train_aug_ds = CrackDataset(
        root, split_root, 'train', augment=True,
        return_aux_masks=True,
        rotation_augment=args.rotation_augment,
        photometric_augment=not args.no_photometric_augment,
        preload=args.cache_images,
    )
    train_eval_ds = CrackDataset(
        root, split_root, 'train', augment=False,
        return_aux_masks=True, preload=False,
    )
    train_eval_ds._cache = train_aug_ds._cache
    val_ds = CrackDataset(
        root, split_root, 'val', augment=False,
        return_aux_masks=True, preload=args.cache_images,
    )
    test_ds = CrackDataset(
        root, split_root, 'test', augment=False,
        return_aux_masks=True, preload=args.cache_images,
    )
    fewshot_test_ds = None
    if args.extra_source is not None:
        if not args.extra_manifest or not args.extra_splits:
            raise ValueError('--extra-source requires --extra-manifest and --extra-splits')
        manifest_records = json.loads(args.extra_manifest.read_text(encoding='utf-8'))['records']
        if args.fewshot_k is not None:
            if args.extra_splits != ['tunnel_c']:
                raise ValueError('--fewshot-k requires --extra-splits tunnel_c')
            selection = select_fewshot_frames(manifest_records, args.fewshot_k, seed=args.seed)
            train_groups = set(selection['train'])
            heldout_groups = set(selection['heldout'])
            split_record = build_split_record(
                manifest_records, seed=args.seed, fewshot_k=args.fewshot_k,
                extra_splits=args.extra_splits,
            )
            write_json(args.output / 'split_record.json', split_record)
            extra_train = ManifestTileDataset(
                args.extra_source, args.extra_manifest, args.extra_splits,
                groups=train_groups, augment=True, return_aux_masks=True,
                rotation_augment=args.rotation_augment,
                photometric_augment=not args.no_photometric_augment, preload=args.cache_images,
            )
            extra_eval = ManifestTileDataset(
                args.extra_source, args.extra_manifest, args.extra_splits,
                groups=train_groups, augment=False, return_aux_masks=True, preload=False,
            )
            fewshot_test_ds = ManifestTileDataset(
                args.extra_source, args.extra_manifest, args.extra_splits,
                groups=heldout_groups, augment=False, return_aux_masks=True, preload=args.cache_images,
            )
        else:
            extra_train = ManifestTileDataset(
                args.extra_source, args.extra_manifest, args.extra_splits,
                augment=True, return_aux_masks=True,
                rotation_augment=args.rotation_augment,
                photometric_augment=not args.no_photometric_augment, preload=args.cache_images,
            )
            extra_eval = ManifestTileDataset(
                args.extra_source, args.extra_manifest, args.extra_splits,
                augment=False, return_aux_masks=True, preload=False,
            )
        extra_eval._cache = extra_train._cache
        train_aug_ds = ConcatTileDataset([train_aug_ds, extra_train])
        train_eval_ds = ConcatTileDataset([train_eval_ds, extra_eval])
    if args.fewshot_k is not None and fewshot_test_ds is None:
        raise ValueError('--fewshot-k requires --extra-source and --extra-manifest')
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True, **loader_worker_options(args.num_workers))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True, **loader_worker_options(args.num_workers))
    fewshot_test_loader = (DataLoader(fewshot_test_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True, **loader_worker_options(args.num_workers))
                           if fewshot_test_ds is not None else None)

    calibration = None
    if args.oof_folds > 1:
        folds = make_frame_folds(train_aug_ds.groups, train_aug_ds.positive, num_folds=args.oof_folds)
        oof_pix, oof_gt, oof_tile = [], [], []
        for f_idx, val_fold in enumerate(folds):
            if args.smoke and f_idx >= 2:
                break
            train_fold = [i for k, f in enumerate(folds) if k != f_idx for i in f]
            oof_loader = DataLoader(Subset(train_eval_ds, val_fold), batch_size=args.batch_size, shuffle=False, **loader_worker_options(args.num_workers))
            _, _, _, preds = train_single_run(
                train_aug_ds, train_fold, None, device, args,
                collect_oof_loader=oof_loader, log_prefix=f'oof-{f_idx + 1}/{args.oof_folds}',
            )
            oof_pix.append(preds[0])
            oof_gt.append(preds[1])
            if preds[2] is not None:
                oof_tile.append(preds[2])
        all_pix = torch.cat(oof_pix, dim=0)
        all_gt = torch.cat(oof_gt, dim=0)
        all_tile = torch.cat(oof_tile, dim=0) if oof_tile else None
        calibration = calibrate_oof_thresholds(all_pix, all_gt, all_tile)
        write_json(args.output / 'oof_calibration.json', calibration)
        LOGGER.info('OOF calibration best=%s baseline_05=%s', calibration['best'], calibration['baseline_05'])

    all_indices = list(range(len(train_aug_ds)))
    ema_model, best_val_state, history, _ = train_single_run(
        train_aug_ds, all_indices, val_loader, device, args, log_prefix='full',
    )

    best_op = calibration['best'] if calibration is not None else {'pixel_threshold': 0.5, 'tile_threshold': 0.0}
    platt = calibration['platt'] if calibration is not None else None
    if hasattr(ema_model, 'set_calibration'):
        ema_model.set_calibration(
            tile_platt_scale=platt['scale'] if platt else 1.0,
            tile_platt_bias=platt['bias'] if platt else 0.0,
            pixel_threshold=best_op['pixel_threshold'],
            tile_threshold=best_op['tile_threshold'],
        )

    save_checkpoint(args.output / 'last_ema.pt', {
        'model': ema_model.state_dict(),
        'model_name': args.model,
        'architecture': args.model,
        'model_config': model_config,
        'oof_operating_point': best_op,
        'platt': platt,
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    })
    if best_val_state is not None:
        save_checkpoint(args.output / 'best_val_ema.pt', {
            'model': best_val_state,
            'model_name': args.model,
            'architecture': args.model,
            'model_config': model_config,
            'oof_operating_point': best_op,
            'platt': platt,
        })

    val_plain = evaluate_split(ema_model, val_loader, device, pixel_threshold=0.5, tile_threshold=0.0)
    val_oof = evaluate_split(
        ema_model, val_loader, device,
        pixel_threshold=best_op['pixel_threshold'], tile_threshold=best_op['tile_threshold'],
    )
    test_plain = evaluate_split(ema_model, test_loader, device, pixel_threshold=0.5, tile_threshold=0.0)
    test_oof = evaluate_split(
        ema_model, test_loader, device,
        pixel_threshold=best_op['pixel_threshold'], tile_threshold=best_op['tile_threshold'],
    )
    report = {
        'model': args.model,
        'model_config': model_config,
        'params': sum(p.numel() for p in ema_model.parameters()),
        'oof_operating_point': best_op,
        'platt': platt,
        'val_plain_05': val_plain,
        'val_oof_calibrated': val_oof,
        'test_plain_05': test_plain,
        'test_oof_calibrated': test_oof,
        'fewshot_test_plain_05': (
            evaluate_split(ema_model, fewshot_test_loader, device, pixel_threshold=0.5, tile_threshold=0.0)
            if fewshot_test_loader is not None else None
        ),
        'history': history,
    }
    write_json(args.output / 'metrics.json', report)
    LOGGER.info('FINAL val_plain=%s', val_plain)
    LOGGER.info('FINAL val_oof=%s', val_oof)
    LOGGER.info('FINAL test_plain=%s', test_plain)
    LOGGER.info('FINAL test_oof=%s', test_oof)


if __name__ == '__main__':
    main()
