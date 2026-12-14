"""Pixel, topology, tolerance, and connected-component metrics for crack masks."""

import torch
from torch.nn import functional as F

from src.core.losses import soft_skel

def _binary_mask(tensor):
    if tensor.dim() == 2:
        tensor = tensor[None, None]
    elif tensor.dim() == 3:
        tensor = tensor[None]
    if tensor.dim() != 4 or tensor.shape[1] != 1:
        raise ValueError(f'Expected a binary mask shaped HxW, CxHxW, or Nx1xHxW; got {tuple(tensor.shape)}')
    return tensor.bool()

def compute_tolerance_f1(pred_mask, gt_mask, tolerance_px=2):
    if tolerance_px < 0:
        raise ValueError('tolerance_px must be non-negative')
    pred = _binary_mask(pred_mask)
    truth = _binary_mask(gt_mask)
    if pred.shape != truth.shape:
        raise ValueError(f'Mask shapes differ: {tuple(pred.shape)} and {tuple(truth.shape)}')
    window = 2 * int(tolerance_px) + 1
    padding = int(tolerance_px)
    pred_near = F.max_pool2d(pred.float(), window, stride=1, padding=padding).bool()
    truth_near = F.max_pool2d(truth.float(), window, stride=1, padding=padding).bool()
    tp_pred = int((pred & truth_near).sum().item())
    tp_gt = int((truth & pred_near).sum().item())
    pred_pixels = int(pred.sum().item())
    truth_pixels = int(truth.sum().item())
    precision = tp_pred / pred_pixels if pred_pixels else (1.0 if truth_pixels == 0 else 0.0)
    recall = tp_gt / truth_pixels if truth_pixels else (1.0 if pred_pixels == 0 else 0.0)
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'tp_pred': tp_pred,
        'tp_gt': tp_gt,
        'pred_pixels': pred_pixels,
        'gt_pixels': truth_pixels,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }

def compute_cldice(pred_mask, gt_mask, soft_iters=10):
    if soft_iters < 1:
        raise ValueError('soft_iters must be positive')
    pred = _binary_mask(pred_mask).float()
    truth = _binary_mask(gt_mask).float()
    if pred.shape != truth.shape:
        raise ValueError(f'Mask shapes differ: {tuple(pred.shape)} and {tuple(truth.shape)}')
    pred_pixels = pred.flatten(1).sum(1)
    truth_pixels = truth.flatten(1).sum(1)
    empty = (pred_pixels + truth_pixels) == 0
    if bool(empty.all().item()):
        return {'cldice': 1.0, 'tprec': 1.0, 'tsens': 1.0, 'empty': True}
    pred_skel = soft_skel(pred, iters=soft_iters) * pred
    truth_skel = soft_skel(truth, iters=soft_iters) * truth
    tprec = (pred_skel * truth).sum((1, 2, 3)) / pred_skel.sum((1, 2, 3)).clamp_min(1e-6)
    tsens = (truth_skel * pred).sum((1, 2, 3)) / truth_skel.sum((1, 2, 3)).clamp_min(1e-6)
    values = 2.0 * tprec * tsens / (tprec + tsens).clamp_min(1e-12)
    missing_pred_skeleton = (pred_skel.sum((1, 2, 3)) == 0) & (pred_pixels > 0)
    missing_truth_skeleton = (truth_skel.sum((1, 2, 3)) == 0) & (truth_pixels > 0)
    values = torch.where(missing_pred_skeleton | missing_truth_skeleton, torch.zeros_like(values), values)
    values = torch.where(empty, torch.ones_like(values), values)
    return {'cldice': float(values.mean().item()), 'tprec': float(tprec.mean().item()),
            'tsens': float(tsens.mean().item()), 'empty': bool(empty.all().item())}

def compute_connected_component_stats(pred_mask, min_area_px=50):
    if min_area_px < 1:
        raise ValueError('min_area_px must be positive')
    pred = _binary_mask(pred_mask)
    stats = []
    for mask in pred:
        mask = mask[0]
        areas = _component_areas(mask)
        stats.append(_component_summary(mask, areas, min_area_px))
    return stats[0] if len(stats) == 1 else stats


def _component_areas(mask):
    foreground = torch.nonzero(mask, as_tuple=False)
    if not foreground.numel():
        return []
    if foreground.shape[0] <= 4096:
        remaining = mask.clone()
        areas = []
        while bool(remaining.any()):
            first = torch.nonzero(remaining, as_tuple=False)[0]
            component = torch.zeros_like(mask)
            component[int(first[0]), int(first[1])] = True
            while True:
                expanded = F.max_pool2d(component.float()[None, None], 3, stride=1, padding=1)[0, 0].bool() & remaining
                if bool(torch.equal(expanded, component)):
                    break
                component = expanded
            areas.append(int(component.sum().item()))
            remaining = remaining & ~component
        return areas
    labels = torch.zeros_like(mask, dtype=torch.int32)
    labels[foreground[:, 0], foreground[:, 1]] = torch.arange(1, foreground.shape[0] + 1, device=mask.device, dtype=torch.int32)
    while True:
        padded = F.pad(labels[None, None], (1, 1, 1, 1), value=0)
        neighbor_max = torch.maximum(
            torch.maximum(padded[0, 0, :-2, 1:-1], padded[0, 0, 2:, 1:-1]),
            torch.maximum(padded[0, 0, 1:-1, :-2], padded[0, 0, 1:-1, 2:]),
        )
        neighbor_max = torch.maximum(neighbor_max, torch.maximum(
            torch.maximum(padded[0, 0, :-2, :-2], padded[0, 0, :-2, 2:]),
            torch.maximum(padded[0, 0, 2:, :-2], padded[0, 0, 2:, 2:]),
        ))
        updated = torch.where(mask, torch.maximum(labels, neighbor_max), labels)
        if bool(torch.equal(updated, labels)):
            break
        labels = updated
    counts = torch.bincount(labels[mask].to(torch.int64))[1:]
    return [int(value) for value in counts.tolist() if value > 0]


def _component_summary(mask, areas, min_area_px):
    return {'total_pixels': int(mask.sum().item()), 'max_area': max(areas, default=0),
            'components': len(areas),
            'components_ge_threshold': sum(area >= int(min_area_px) for area in areas),
            'areas': sorted(areas, reverse=True)}