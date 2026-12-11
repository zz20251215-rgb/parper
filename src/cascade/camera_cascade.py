"""Route a synchronized set of camera images to the segmentation model."""

import math

import torch

from src.core.tile_geometry import ORDER


def bounded_camera_mask(scores, cutoff, max_cameras):
    """Return a camera-order mask for capped, thresholded scores."""
    if not 0 <= max_cameras <= len(ORDER):
        raise ValueError('Camera budget must be between 0 and 12')
    highest = scores.argsort(dim=-1, descending=True, stable=True)[..., :max_cameras]
    eligible = scores.gather(-1, highest).double() >= cutoff
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, highest, eligible)


def _gap_cutoff_count(sorted_scores, gap_threshold, gap_mode, min_cameras, max_cameras):
    """Return number of top-ranked cameras to keep before a score cliff."""
    limit = len(sorted_scores) if max_cameras is None else max_cameras
    if limit <= 1:
        return limit
    start_i = max(0, min_cameras - 1)
    if start_i >= limit - 1:
        return limit
    diffs = sorted_scores[:-1] - sorted_scores[1:]
    window = diffs[start_i:limit - 1]
    if gap_mode == 'first':
        hits = torch.where(window >= float(gap_threshold))[0]
        if hits.numel():
            return start_i + int(hits[0].item()) + 1
        return limit
    if gap_mode == 'largest':
        best_offset = int(window.argmax().item())
        if float(window[best_offset].item()) >= float(gap_threshold):
            return start_i + best_offset + 1
        return limit
    raise ValueError(f'Unsupported gap_mode: {gap_mode}')


def select_cameras(scores, *, topk=None, threshold=None, relative_margin=None,
                   median_margin=None, frame_threshold=None, max_cameras=None, min_cameras=0,
                   probs=None, prob_threshold=None, frame_prob_threshold=None,
                   gap_threshold=None, gap_mode='first'):
    """Select camera indices from one score per camera, with optional independent probability and gap gating."""
    if scores.shape != (len(ORDER),) or not bool(torch.isfinite(scores).all()):
        raise ValueError('Expected 12 finite camera scores')
    if probs is not None:
        if probs.shape != (len(ORDER),) or not bool(torch.isfinite(probs).all()):
            raise ValueError('Expected 12 finite camera probabilities')
        if bool((probs < 0).any() or (probs > 1).any()):
            raise ValueError('Camera probabilities must be in [0, 1]')
    if (prob_threshold is not None or frame_prob_threshold is not None) and probs is None:
        raise ValueError('Probability gating requires camera probabilities')
    if gap_mode not in ('first', 'largest'):
        raise ValueError(f'Unsupported gap_mode: {gap_mode}')

    has_rule = (threshold is not None or relative_margin is not None
                or median_margin is not None or prob_threshold is not None
                or gap_threshold is not None)
    if topk is not None and (has_rule or frame_threshold is not None or frame_prob_threshold is not None):
        raise ValueError('Specify either a fixed budget or threshold/relative/gap selection')
    if topk is None and not has_rule:
        raise ValueError('Specify either a fixed budget or a selection rule')
    if not 0 <= min_cameras <= len(ORDER):
        raise ValueError('Minimum camera budget must be between 0 and 12')
    if max_cameras is not None and not 0 <= max_cameras <= len(ORDER):
        raise ValueError('Camera budget must be between 0 and 12')
    if topk is not None:
        if max_cameras is not None or min_cameras:
            raise ValueError('A camera cap or floor requires threshold selection')
        if not 0 <= topk <= len(ORDER):
            raise ValueError('Camera budget must be between 0 and 12')
        return scores.topk(topk).indices.tolist()

    for name, val in (('threshold', threshold), ('relative_margin', relative_margin),
                      ('median_margin', median_margin), ('frame_threshold', frame_threshold),
                      ('prob_threshold', prob_threshold), ('frame_prob_threshold', frame_prob_threshold),
                      ('gap_threshold', gap_threshold)):
        if val is not None and math.isnan(val):
            raise ValueError(f'{name} must not be NaN')
    if relative_margin is not None and relative_margin < 0:
        raise ValueError('relative_margin must be non-negative')
    if median_margin is not None and median_margin < 0:
        raise ValueError('median_margin must be non-negative')
    if gap_threshold is not None and gap_threshold < 0:
        raise ValueError('gap_threshold must be non-negative')
    for name, val in (('prob_threshold', prob_threshold), ('frame_prob_threshold', frame_prob_threshold)):
        if val is not None and not 0.0 <= float(val) <= 1.0:
            raise ValueError(f'{name} must be in [0, 1]')
    if max_cameras is not None and min_cameras > max_cameras:
        raise ValueError('Minimum camera budget cannot exceed maximum camera budget')
    if frame_threshold is not None and float(scores.max().item()) < float(frame_threshold):
        return []
    if frame_prob_threshold is not None and float(probs.max().item()) < float(frame_prob_threshold):
        return []

    order = scores.argsort(dim=-1, descending=True, stable=True)
    eligible = torch.ones_like(scores, dtype=torch.bool)

    cutoffs = []
    if threshold is not None:
        cutoffs.append(float(threshold))
    if relative_margin is not None:
        cutoffs.append(float(scores.max().item()) - float(relative_margin))
    if median_margin is not None:
        cutoffs.append(float(scores.median().item()) + float(median_margin))
    if cutoffs:
        eligible = eligible & (scores >= max(cutoffs))

    if prob_threshold is not None:
        eligible = eligible & (probs >= float(prob_threshold))

    if gap_threshold is not None:
        cutoff_k = _gap_cutoff_count(scores[order], gap_threshold, gap_mode, min_cameras, max_cameras)
        gap_mask = torch.zeros_like(eligible)
        gap_mask[order[:cutoff_k]] = True
        eligible = eligible & gap_mask

    if max_cameras is not None:
        kept = order[eligible[order]][:max_cameras]
        selected = torch.zeros_like(eligible)
        selected[kept] = True
    else:
        selected = eligible

    if min_cameras and int(selected.sum()) < min_cameras:
        selected = selected | torch.zeros_like(selected).scatter_(-1, order[:min_cameras], True)
    return torch.where(selected)[0].tolist()


@torch.inference_mode()
def segment_cameras(images, ranker, segmenter, *, topk=None, threshold=None,
                    relative_margin=None, median_margin=None, frame_threshold=None,
                    max_cameras=None, min_cameras=0, prob_threshold=None,
                    frame_prob_threshold=None, gap_threshold=None, gap_mode='first',
                    batch_size=6):
    """Accept RGB tensors in [0, 1] on the models' device, ordered by ORDER."""
    if images.shape != (len(ORDER), 3, 512, 512):
        raise ValueError('Expected 12 separate RGB images in camera order, each 512x512')
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    if ranker is None:
        if (topk is not None or threshold is not None or relative_margin is not None
                or median_margin is not None or frame_threshold is not None
                or max_cameras is not None or min_cameras
                or prob_threshold is not None or frame_prob_threshold is not None
                or gap_threshold is not None):
            raise ValueError('Selection requires a camera ranker')
        selected = list(range(len(ORDER)))
    else:
        if getattr(ranker, 'dual_head', False):
            rank_scores, probs = ranker.rank_and_prob(images.unsqueeze(0))
            scores, cam_probs = rank_scores[0], probs[0]
        else:
            scores = ranker(images.unsqueeze(0))[0]
            cam_probs = None
        selected = select_cameras(scores, topk=topk, threshold=threshold,
                                  relative_margin=relative_margin, median_margin=median_margin,
                                  frame_threshold=frame_threshold, max_cameras=max_cameras,
                                  min_cameras=min_cameras, probs=cam_probs,
                                  prob_threshold=prob_threshold,
                                  frame_prob_threshold=frame_prob_threshold,
                                  gap_threshold=gap_threshold, gap_mode=gap_mode)
    masks = {}
    for start in range(0, len(selected), batch_size):
        indices = selected[start:start + batch_size]
        batch = images[indices]
        if hasattr(segmenter, 'predict_masks'):
            predictions = segmenter.predict_masks(batch).cpu()
        else:
            predictions = (segmenter(batch)[:, 0].sigmoid() >= 0.5).cpu()
        masks.update((ORDER[index], mask) for index, mask in zip(indices, predictions, strict=True))
    return masks
