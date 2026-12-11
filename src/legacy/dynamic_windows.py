"""Dense crack evidence and selection of original-resolution windows."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.core.tile_geometry import TILES

STRIDE = 4
WINDOW = 512
FIXED = tuple((x * WINDOW, y * WINDOW) for x, y in TILES.values())
SHIFTED = tuple((x, y) for y in range(0, 1025, 64) for x in range(0, 1537, 64))


class CrackEvidence(nn.Module):
    def __init__(self, pretrained=False, context=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features[:7]
        self.lateral = nn.ModuleList(nn.Conv2d(c, 16, 1) for c in (16, 24, 40))
        self.head = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.BatchNorm2d(24),
                                  nn.ReLU(inplace=True), nn.Conv2d(24, 2, 1))
        self.context = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), nn.BatchNorm2d(24),
                                     nn.ReLU(inplace=True), nn.Conv2d(24, 2, 1)) if context else None
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, image):
        x = (image.float().div(255) - self.mean) / self.std
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in (1, 3, 6):
                features.append(self.lateral[len(features)](x))
        size = features[0].shape[-2:]
        fused = torch.cat([F.interpolate(f, size, mode='bilinear', align_corners=False)
                           for f in features], dim=1)
        logits = self.head(fused)
        if self.context is not None:
            context = self.context(F.avg_pool2d(fused, 8))
            logits = logits + F.interpolate(context, size, mode='bilinear', align_corners=False)
        return logits.float()


def evidence_mass(logits):
    presence, count = logits.unbind(1)
    return presence.sigmoid() * (1 + count.clamp(0, 2.84).expm1())


def window_scores(mass, coordinates):
    """Sum spatial evidence inside windows using an integral image."""
    xy = coordinates // STRIDE
    x, y = xy.unbind(-1)
    w = WINDOW // STRIDE
    integral = F.pad(mass.cumsum(-2).cumsum(-1), (1, 0, 1, 0))
    return integral[..., y+w, x+w] - integral[..., y+w, x] - integral[..., y, x+w] + integral[..., y, x]


def select_windows(mass, coordinates, count):
    """Rank by newly covered evidence and suppress already selected windows."""
    remaining = mass.clone()
    used = torch.zeros(len(coordinates), dtype=torch.bool, device=mass.device)
    selected = []
    for _ in range(count):
        scores = window_scores(remaining, coordinates).masked_fill(used, -torch.inf)
        index = int(scores.argmax())
        used[index] = True
        x, y = (coordinates[index] // STRIDE).tolist()
        w = WINDOW // STRIDE
        remaining[y:y+w, x:x+w] = 0
        selected.append(index)
    return selected


def residual_mass(mass, windows):
    remaining = mass.clone()
    w = WINDOW // STRIDE
    for x, y in windows:
        x, y = x // STRIDE, y // STRIDE
        remaining[y:y+w, x:x+w] = 0
    return remaining


def prefix_features(mass, windows, next_mass=None):
    remaining = residual_mass(mass, windows)
    total, rest, peak = torch.stack((mass.sum(), remaining.sum(), remaining.max())).tolist()
    features = [math.log1p(total), math.log1p(rest), rest / max(total, 1e-8),
                math.log1p(peak), len(windows)]
    if next_mass is not None:
        features.extend((math.log1p(max(0., next_mass)), next_mass / max(rest, 1e-8)))
    return features


def select_policy(mass, policy):
    mode = policy['mode']
    windows = FIXED if mode == 'fixed' else SHIFTED
    coordinates = torch.tensor(windows, device=mass.device)
    if mode in ('fixed', 'shifted'):
        return [windows[i] for i in select_windows(mass, coordinates, policy['count'])], False
    if mode not in ('threshold', 'dynamic'):
        raise ValueError(f'Unknown selection mode {mode}')
    limit = policy['max_windows']
    chosen = []
    used = torch.zeros(len(windows), dtype=torch.bool, device=mass.device)
    threshold = policy['threshold']
    use_next = policy.get('next_window_features', False)
    for _ in range(limit):
        remaining = residual_mass(mass, chosen)
        scores = window_scores(remaining, coordinates).masked_fill(used, -torch.inf)
        if chosen:
            if mode == 'threshold' and float(scores.max()) < threshold:
                return chosen, False
            if mode == 'dynamic':
                features = prefix_features(mass, chosen, float(scores.max()) if use_next else None)
                logit = sum(v * w for v, w in zip(features + [1], policy['weights'], strict=True))
                if logit <= threshold:
                    return chosen, False
        index = int(scores.argmax())
        used[index] = True
        chosen.append(windows[index])
    if mode == 'dynamic':
        next_mass = None
        if use_next:
            scores = window_scores(residual_mass(mass, chosen), coordinates).masked_fill(used, -torch.inf)
            next_mass = float(scores.max())
        features = prefix_features(mass, chosen, next_mass)
        logit = sum(v * w for v, w in zip(features + [1], policy['weights'], strict=True))
        if logit > threshold:
            if policy.get('fallback_to_grid', False):
                return list(FIXED), True
            w = WINDOW // STRIDE
            uncovered = residual_mass(torch.ones_like(mass), chosen)
            for x, y in FIXED:
                if bool(uncovered[y//STRIDE:y//STRIDE+w, x//STRIDE:x//STRIDE+w].any()):
                    chosen.append((x, y))
            return chosen, True
    return chosen, False
