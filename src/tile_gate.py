"""Fixed-grid first-stage gate: classify each 512x512 tile independently."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetV3SmallTileGate(nn.Module):
    def __init__(self, pretrained=True, *, shallow=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.shallow = shallow
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        channels = 1152 + (2 * self.features[3].out_channels if shallow else 0)
        self.head = nn.Sequential(nn.Linear(channels, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.1), nn.Linear(128, 1))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        pooled = []
        if self.shallow:
            for index, layer in enumerate(self.features):
                x = layer(x)
                if index == 3:
                    pooled.extend([self.avg_pool(x), self.max_pool(x)])
        else:
            x = self.features(x)
        pooled.extend([self.avg_pool(x), self.max_pool(x)])
        return self.head(torch.cat(pooled, dim=1).flatten(1)).squeeze(1)
