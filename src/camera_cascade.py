"""Route a synchronized set of camera images to the segmentation model."""

import math

import torch

from src.tile_geometry import ORDER


def bounded_camera_mask(scores, cutoff, max_cameras):
    """Return a camera-order mask for capped, thresholded scores."""
    if not 0 <= max_cameras <= len(ORDER):
        raise ValueError('Camera budget must be between 0 and 12')
    highest = scores.argsort(dim=-1, descending=True, stable=True)[..., :max_cameras]
    eligible = scores.gather(-1, highest).double() >= cutoff
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, highest, eligible)


def select_cameras(scores, *, topk=None, threshold=None, relative_margin=None,
                   median_margin=None, frame_threshold=None, max_cameras=None, min_cameras=0):
    """Select camera indices from one score per camera."""
    if scores.shape != (len(ORDER),) or not bool(torch.isfinite(scores).all()):
        raise ValueError('Expected 12 finite camera scores')
    has_rule = (threshold is not None or relative_margin is not None
                or median_margin is not None)
    if topk is not None and (has_rule or frame_threshold is not None):
        raise ValueError('Specify either a fixed budget or threshold/relative selection')
    if topk is None and not has_rule:
        raise ValueError('Specify either a fixed budget or a score threshold')
    if not 0 <= min_cameras <= len(ORDER):
        raise ValueError('Minimum camera budget must be between 0 and 12')
    if topk is not None:
        if max_cameras is not None or min_cameras:
            raise ValueError('A camera cap or floor requires threshold selection')
        if not 0 <= topk <= len(ORDER):
            raise ValueError('Camera budget must be between 0 and 12')
        return scores.topk(topk).indices.tolist()
    for name, val in (('threshold', threshold), ('relative_margin', relative_margin),
                      ('median_margin', median_margin), ('frame_threshold', frame_threshold)):
        if val is not None and math.isnan(val):
            raise ValueError(f'{name} must not be NaN')
    if relative_margin is not None and relative_margin < 0:
        raise ValueError('relative_margin must be non-negative')
    if median_margin is not None and median_margin < 0:
        raise ValueError('median_margin must be non-negative')
    if max_cameras is not None and min_cameras > max_cameras:
        raise ValueError('Minimum camera budget cannot exceed maximum camera budget')
    if frame_threshold is not None and float(scores.max().item()) < float(frame_threshold):
        return []
    cutoffs = []
    if threshold is not None:
        cutoffs.append(float(threshold))
    if relative_margin is not None:
        cutoffs.append(float(scores.max().item()) - float(relative_margin))
    if median_margin is not None:
        cutoffs.append(float(scores.median().item()) + float(median_margin))
    cutoff = max(cutoffs)
    selected = (scores >= cutoff if max_cameras is None
                else bounded_camera_mask(scores, cutoff, max_cameras))
    if min_cameras and int(selected.sum()) < min_cameras:
        floor = scores.argsort(dim=-1, descending=True, stable=True)[:min_cameras]
        selected = selected | torch.zeros_like(selected).scatter_(-1, floor, True)
    return torch.where(selected)[0].tolist()


@torch.inference_mode()
def segment_cameras(images, ranker, segmenter, *, topk=None, threshold=None,
                    relative_margin=None, median_margin=None, frame_threshold=None,
                    max_cameras=None, min_cameras=0, batch_size=6):
    """Accept RGB tensors in [0, 1] on the models' device, ordered by ORDER."""
    if images.shape != (len(ORDER), 3, 512, 512):
        raise ValueError('Expected 12 separate RGB images in camera order, each 512x512')
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    if ranker is None:
        if (topk is not None or threshold is not None or relative_margin is not None
                or median_margin is not None or frame_threshold is not None
                or max_cameras is not None or min_cameras):
            raise ValueError('Selection requires a camera ranker')
        selected = list(range(len(ORDER)))
    else:
        selected = select_cameras(ranker(images.unsqueeze(0))[0], topk=topk, threshold=threshold,
                                  relative_margin=relative_margin, median_margin=median_margin,
                                  frame_threshold=frame_threshold, max_cameras=max_cameras,
                                  min_cameras=min_cameras)
    masks = {}
    for start in range(0, len(selected), batch_size):
        indices = selected[start:start + batch_size]
        predictions = (segmenter(images[indices])[:, 0].sigmoid() >= 0.5).cpu()
        masks.update((ORDER[index], mask) for index, mask in zip(indices, predictions, strict=True))
    return masks
