import torch
from torch.nn import functional as F


def loss_components(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none').mean((1, 2, 3))
    probability = logits.sigmoid()
    dice = 1 - (2 * (probability * target).sum((1, 2, 3)) + 1) / (
        probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    positive = target.flatten(1).any(1)
    return bce, dice, positive


def combine_loss(bce, dice, positive):
    return bce.mean() + (dice * positive).sum() / positive.sum().clamp_min(1)


def loss_fn(logits, target):
    return combine_loss(*loss_components(logits, target))


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), stride=(1, 1), padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, 3, stride=1, padding=1)


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skel(img, iters=4):
    """Differentiable morphological skeletonization for thin 1-3px crack continuity."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(logits, target, iters=4, smooth=1.0):
    """Centerline Dice loss computed over positive samples in a batch."""
    positive = target.flatten(1).any(1)
    if not positive.any():
        return logits.sum() * 0.0
    prob = logits[positive].float().sigmoid()
    gt = target[positive].float()
    skel_pred = soft_skel(prob, iters=iters)
    skel_true = soft_skel(gt, iters=iters)
    tprec = ((skel_pred * gt).sum((1, 2, 3)) + smooth) / (skel_pred.sum((1, 2, 3)) + smooth)
    tsens = ((skel_true * prob).sum((1, 2, 3)) + smooth) / (skel_true.sum((1, 2, 3)) + smooth)
    cl_dice = (2.0 * tprec * tsens) / (tprec + tsens).clamp_min(1e-6)
    return (1.0 - cl_dice).mean()


def focal_tversky_loss(logits, target, alpha=0.4, beta=0.6, gamma=0.75, smooth=1.0):
    """Focal-Tversky loss on positive tiles balancing precision and thin-crack recall."""
    positive = target.flatten(1).any(1)
    if not positive.any():
        return logits.sum() * 0.0
    prob = logits[positive].float().sigmoid()
    gt = target[positive].float()
    tp = (prob * gt).sum((1, 2, 3))
    fp = (prob * (1.0 - gt)).sum((1, 2, 3))
    fn = ((1.0 - prob) * gt).sum((1, 2, 3))
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return ((1.0 - tversky).clamp_min(1e-6) ** gamma).mean()


def ohem_distractor_bce_loss(logits, target, distractor=None, distractor_boost=1.5,
                             ohem_k=2048, ohem_weight=0.5, pos_bce_weight=0.20):
    """Pixel BCE balancing normalized foreground recall against top-K hard-negative and 160/200 penalties."""
    logits_f = logits.float()
    target_f = target.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction='none')[:, 0]
    fg = target_f[:, 0] > 0.5
    bg = ~fg
    weight = torch.ones_like(bce)
    if distractor is not None:
        dist_f = distractor.float()
        water = (dist_f[:, 0] > 0.5) & bg
        leach = (dist_f[:, 1] > 0.5) & bg
        weight = weight + water.float() * float(distractor_boost) + leach.float() * float(0.5 * distractor_boost)
    neg_weighted = bce * weight * bg.float()
    neg_mean = neg_weighted.sum() / (weight * bg.float()).sum().clamp_min(1.0)
    per_img_fg = fg.flatten(1).sum(1)
    has_fg = per_img_fg > 0
    if has_fg.any():
        per_img_pos = (bce * fg.float()).flatten(1).sum(1)[has_fg] / per_img_fg[has_fg]
        pos_mean = per_img_pos.mean()
    else:
        pos_mean = logits_f.sum() * 0.0
    loss = neg_mean + float(pos_bce_weight) * pos_mean
    if ohem_weight <= 0.0 or ohem_k <= 0:
        return loss
    neg_only = neg_weighted.flatten(1)
    k = min(int(ohem_k), neg_only.shape[1])
    hard_neg = neg_only.topk(k, dim=1).values.mean()
    return loss + float(ohem_weight) * hard_neg


def stage2_composite_loss(outputs, target, distractor=None, *,
                          distractor_boost=1.5, ohem_k=2048, ohem_weight=0.5, pos_bce_weight=0.20,
                          tversky_alpha=0.45, tversky_beta=0.55, tversky_gamma=0.75,
                          cldice_weight=0.25, aux_weight=0.30,
                          distractor_aux_weight=0.40, tile_loss_weight=0.50):
    """Composite Stage-2 loss aligned with Tunnel B thin cracks, 160/200 water/leaching, and pure-0 seams."""
    logits = outputs['logits']
    bce_loss = ohem_distractor_bce_loss(
        logits, target, distractor=distractor,
        distractor_boost=distractor_boost, ohem_k=ohem_k, ohem_weight=ohem_weight,
        pos_bce_weight=pos_bce_weight,
    )
    tversky_loss = focal_tversky_loss(
        logits, target, alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma,
    )
    cl_loss = soft_cldice_loss(logits, target) if cldice_weight > 0 else logits.sum() * 0.0

    # Downsample 1/4 auxiliary targets with max_pool2d so 1-2px hairline cracks are never dropped.
    aux_logits = outputs['aux_crack']
    scale = max(1, target.shape[-1] // aux_logits.shape[-1])
    target_1_4 = F.max_pool2d(target.float(), scale)
    aux_bce = F.binary_cross_entropy_with_logits(aux_logits.float(), target_1_4)
    aux_tversky = focal_tversky_loss(aux_logits, target_1_4, alpha=0.5, beta=0.5, gamma=1.0)
    aux_loss = aux_bce + aux_tversky

    if distractor is not None and 'distractor' in outputs:
        dist_1_4 = F.max_pool2d(distractor.float(), scale)
        dist_loss = F.binary_cross_entropy_with_logits(outputs['distractor'].float(), dist_1_4)
    else:
        dist_loss = logits.sum() * 0.0

    tile_target = target.flatten(1).any(1).float()
    tile_loss = F.binary_cross_entropy_with_logits(outputs['tile_logit'].float(), tile_target)

    total = (
        bce_loss
        + tversky_loss
        + float(cldice_weight) * cl_loss
        + float(aux_weight) * aux_loss
        + float(distractor_aux_weight) * dist_loss
        + float(tile_loss_weight) * tile_loss
    )
    metrics = {
        'bce': float(bce_loss.detach().item()),
        'tversky': float(tversky_loss.detach().item()),
        'cldice': float(cl_loss.detach().item()),
        'aux': float(aux_loss.detach().item()),
        'distractor': float(dist_loss.detach().item()),
        'tile': float(tile_loss.detach().item()),
    }
    return total, metrics
