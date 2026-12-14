"""External Stage-2 segmentation baselines for crack, seam and pipe regions."""

import importlib

import torch
from torch import nn


def require_segmentation_models_pytorch():
    try:
        module = importlib.import_module('segmentation_models_pytorch')
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            'segmentation-models-pytorch is required for external baselines; '
            'install cloud dependencies with: pip install -r requirements-cloud.txt'
        ) from error
    required = ('DeepLabV3Plus', 'Segformer')
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ImportError(
            'Installed segmentation-models-pytorch lacks required classes: '
            + ', '.join(missing)
            + '; install segmentation-models-pytorch>=0.4.0'
        )
    return module


class DeepCrackNet(nn.Module):
    """Five-stage DeepCrack network adapted from yhlleo/DeepSegmentor (BSD-2-Clause)."""

    def __init__(self, in_channels=3, num_classes=1, base_channels=16, pretrained=True):
        super().__init__()
        if in_channels != 3:
            raise ValueError('DeepCrackNet requires three-channel RGB input')
        if num_classes != 1:
            raise ValueError('DeepCrackNet requires one binary segmentation channel')
        self.model_config = {
            'model_name': 'deepcrack',
            'in_channels': in_channels,
            'num_classes': num_classes,
            'base_channels': base_channels,
        }
        channels = (base_channels, base_channels * 2, base_channels * 4,
                    base_channels * 8, base_channels * 8)
        self.maxpool = nn.MaxPool2d(2, stride=2)
        self.conv1 = self._block(in_channels, channels[0], 2)
        self.side_conv1 = self._side(channels[0], num_classes)
        self.conv2 = self._block(channels[0], channels[1], 2)
        self.side_conv2 = self._side(channels[1], num_classes)
        self.conv3 = self._block(channels[1], channels[2], 3)
        self.side_conv3 = self._side(channels[2], num_classes)
        self.conv4 = self._block(channels[2], channels[3], 3)
        self.side_conv4 = self._side(channels[3], num_classes)
        self.conv5 = self._block(channels[3], channels[4], 3)
        self.side_conv5 = self._side(channels[4], num_classes)
        self.fuse_conv = nn.Conv2d(num_classes * 5, num_classes,
                                   kernel_size=1, stride=1, bias=False)

    @staticmethod
    def _side(in_channels, num_classes):
        return nn.Conv2d(in_channels, num_classes, kernel_size=1, stride=1, bias=False)

    @staticmethod
    def _block(in_channels, out_channels, num_blocks):
        layers = []
        for index in range(num_blocks):
            layers.extend([
                nn.Conv2d(in_channels if index == 0 else out_channels, out_channels,
                          kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
        return nn.Sequential(*layers)

    def forward_features(self, images):
        height, width = images.shape[-2:]
        conv1 = self.conv1(images)
        conv2 = self.conv2(self.maxpool(conv1))
        conv3 = self.conv3(self.maxpool(conv2))
        conv4 = self.conv4(self.maxpool(conv3))
        conv5 = self.conv5(self.maxpool(conv4))
        side_outputs = [
            self.side_conv1(conv1),
            self.side_conv2(conv2),
            self.side_conv3(conv3),
            self.side_conv4(conv4),
            self.side_conv5(conv5),
        ]
        side_outputs = [
            nn.functional.interpolate(side, size=(height, width), mode='bilinear',
                                      align_corners=True)
            for side in side_outputs
        ]
        fused = self.fuse_conv(torch.cat(side_outputs, dim=1))
        return tuple(side_outputs), fused

    def forward(self, images):
        _, fused = self.forward_features(images)
        return fused

    def forward_with_aux(self, images):
        return {'logits': self(images)}

    def encoder_parameters(self):
        modules = (self.conv1, self.conv2, self.conv3, self.conv4, self.conv5)
        return [parameter for module in modules for parameter in module.parameters()]

    def parameter_groups(self):
        encoder_ids = {id(parameter) for parameter in self.encoder_parameters()}
        decoder = [parameter for parameter in self.parameters() if id(parameter) not in encoder_ids]
        return {'encoder': list(self.encoder_parameters()), 'decoder': decoder}

    @torch.inference_mode()
    def predict_masks(self, images, pixel_threshold=0.5):
        probabilities = self(images).float().sigmoid()[:, 0]
        return probabilities >= float(pixel_threshold)


class _SMPBaseline(nn.Module):
    def __init__(self, network, model_config):
        super().__init__()
        self.backbone = network
        self.model_config = model_config

    def forward(self, images):
        return self.backbone(images)

    def encoder_parameters(self):
        return list(self.backbone.encoder.parameters())

    def set_encoder_trainable(self, trainable):
        self.backbone.encoder.requires_grad_(trainable)
        self.backbone.encoder.train(self.training and trainable)

    def parameter_groups(self):
        encoder_ids = {id(parameter) for parameter in self.encoder_parameters()}
        decoder = [parameter for parameter in self.backbone.parameters()
                   if id(parameter) not in encoder_ids]
        return {'encoder': list(self.backbone.encoder.parameters()), 'decoder': decoder}

    @torch.inference_mode()
    def predict_masks(self, images, pixel_threshold=0.5):
        probabilities = self(images).float().sigmoid()[:, 0]
        return probabilities >= float(pixel_threshold)


class DeepLabV3PlusBaseline(_SMPBaseline):
    def __init__(self, encoder_name='resnet50', pretrained=True):
        smp = require_segmentation_models_pytorch()
        network = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights='imagenet' if pretrained else None,
            classes=1,
        )
        super().__init__(network, {
            'model_name': 'deeplabv3plus',
            'encoder_name': encoder_name,
            'pretrained': bool(pretrained),
        })


class SegFormerB0Baseline(_SMPBaseline):
    def __init__(self, pretrained=True):
        smp = require_segmentation_models_pytorch()
        network = smp.Segformer(
            encoder_name='mit_b0',
            encoder_weights='imagenet' if pretrained else None,
            classes=1,
        )
        super().__init__(network, {
            'model_name': 'segformer_b0',
            'encoder_name': 'mit_b0',
            'pretrained': bool(pretrained),
        })


def build_external_baseline(name, pretrained=True):
    if name == 'deepcrack':
        return DeepCrackNet(pretrained=pretrained)
    if name == 'deeplabv3plus':
        return DeepLabV3PlusBaseline(pretrained=pretrained)
    if name == 'segformer_b0':
        return SegFormerB0Baseline(pretrained=pretrained)
    raise ValueError(f'Unsupported external baseline: {name}')
