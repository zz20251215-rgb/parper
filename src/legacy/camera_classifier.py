"""Independent binary classifiers for the twelve-camera gate."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (MobileNet_V3_Small_Weights, ShuffleNet_V2_X0_5_Weights,
                                mobilenet_v3_small, shufflenet_v2_x0_5)

from src.legacy.tile_gate import MobileNetV3SmallTileGate


class LocalEvidenceClassifier(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features[:7]
        self.local_heads = nn.ModuleList(nn.Conv2d(c, 1, 1) for c in (16, 24, 40))
        self.classifier = nn.Linear(9, 1)

    def forward(self, x):
        return self.logits_and_maps(x)[0]

    def logits_and_maps(self, x):
        summary = []
        maps = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in (1, 3, 6):
                local = self.local_heads[len(maps)](x)
                maps.append(local)
                evidence = local.flatten(1)
                strongest = evidence.topk(8, dim=1).values
                summary.extend([evidence.mean(1), strongest[:, 0], strongest.mean(1)])
        return self.classifier(torch.stack(summary, dim=1)).squeeze(1), maps


class ShuffleClassifier(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        weights = ShuffleNet_V2_X0_5_Weights.DEFAULT if pretrained else None
        model = shufflenet_v2_x0_5(weights=weights)
        self.features = nn.Sequential(model.conv1, model.maxpool, model.stage2,
                                      model.stage3, model.stage4, model.conv5)
        self.head = nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 1))

    def forward(self, x):
        x = self.features(x).flatten(2)
        return self.head(torch.cat([x.mean(2), x.amax(2)], dim=1)).squeeze(1)


class CameraClassifier(nn.Module):
    def __init__(self, architecture, size=512, pretrained=False):
        super().__init__()
        self.size = size
        models = {'mobile': MobileNetV3SmallTileGate,
                  'mobile_shallow': partial(MobileNetV3SmallTileGate, shallow=True),
                  'shuffle': ShuffleClassifier,
                  'local': LocalEvidenceClassifier}
        self.model = models[architecture](pretrained)
        self.normalize = architecture in ('shuffle', 'local')
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, images):
        return self.model(self.prepare(images)).reshape(images.shape[:-3]).float()

    def prepare(self, images):
        x = images.reshape(-1, *images.shape[-3:]).contiguous(memory_format=torch.channels_last)
        if x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode='bilinear',
                              align_corners=False, antialias=True)
        if self.normalize:
            x = (x - self.mean) / self.std
        return x
