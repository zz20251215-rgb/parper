"""Data-driven lightweight hybrid crack segmenter for 512x512 tunnel camera images."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from src.stage1.camera_ranker import LiteDilatedContext


class SCSEBlock(nn.Module):
    """Concurrent spatial and channel squeeze-and-excitation gate."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.channel_gate(x) + x * self.spatial_gate(x)


class StandardDecoderBlock(nn.Module):
    """Symmetric 3x3 decoder block for the strip-context ablation."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class StripSCSEBlock(nn.Module):
    """Crack-aware decoder block combining 3x3 fusion, anisotropic 1x5/5x1 strips, and scSE."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.h_strip = nn.Conv2d(
            out_channels, out_channels, (1, 5), padding=(0, 2), groups=out_channels, bias=False
        )
        self.v_strip = nn.Conv2d(
            out_channels, out_channels, (5, 1), padding=(2, 0), groups=out_channels, bias=False
        )
        self.mix = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.scse = SCSEBlock(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        base = self.proj(x)
        branch = self.conv3x3(base) + self.h_strip(base) + self.v_strip(base)
        out = self.scse(self.mix(branch))
        return self.act(base + out)


class IlluminationDetailStem(nn.Module):
    """Parameter-free grayscale local-contrast + black-hat priors followed by 1/1 and 1/2 stems."""

    def __init__(self, out_1x=16, out_2x=24):
        super().__init__()
        self.stem_1x = nn.Sequential(
            nn.Conv2d(3, out_1x, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_1x),
            nn.GELU(),
        )
        self.stem_2x = nn.Sequential(
            nn.Conv2d(out_1x, out_2x, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_2x),
            nn.GELU(),
        )

    @staticmethod
    def _extract_priors(images):
        gray = images.mean(dim=1, keepdim=True)
        local_mean = F.avg_pool2d(F.pad(gray, (7, 7, 7, 7), mode='replicate'), kernel_size=15, stride=1)
        local_contrast = (gray - local_mean) * 4.0
        # Morphological closing minus grayscale highlights dark 1-3px hairline crack valleys.
        dilated = F.max_pool2d(F.pad(gray, (4, 4, 4, 4), mode='replicate'), 9, 1)
        eroded_of_dilated = -F.max_pool2d(F.pad(-dilated, (4, 4, 4, 4), mode='replicate'), 9, 1)
        black_hat = (eroded_of_dilated - gray).clamp_min(0.0) * 4.0
        return torch.cat([(gray - 0.5) * 2.0, local_contrast, black_hat], dim=1)

    def forward(self, images):
        priors = self._extract_priors(images)
        feat_1x = self.stem_1x(priors)
        feat_2x = self.stem_2x(feat_1x)
        return feat_1x, feat_2x


class RGBDetailStem(nn.Module):
    """RGB-only replacement for the illumination prior stem in the detail-stem ablation."""

    def __init__(self, out_1x=16, out_2x=24):
        super().__init__()
        self.stem_1x = nn.Sequential(
            nn.Conv2d(3, out_1x, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_1x),
            nn.GELU(),
        )
        self.stem_2x = nn.Sequential(
            nn.Conv2d(out_1x, out_2x, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_2x),
            nn.GELU(),
        )

    def forward(self, images):
        feat_1x = self.stem_1x(images)
        return feat_1x, self.stem_2x(feat_1x)


class FastRefineBlock(nn.Module):
    """Hardware-friendly 1x1 projection + 3x3 fusion for high-resolution 1/2 and 1/1 stages."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class GlobalSelfAttention2D(nn.Module):
    """Lightweight 2D multi-head self-attention at 1/32 scale for pipe/seam disambiguation."""

    def __init__(self, dim=128, num_heads=4, ffn_ratio=2):
        super().__init__()
        if dim % num_heads != 0 or dim % 4 != 0:
            raise ValueError('dim must be divisible by num_heads and 4')
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_ratio),
            nn.GELU(),
            nn.Linear(dim * ffn_ratio, dim),
        )

    @staticmethod
    def _sincos_2d(height, width, dim, device, dtype):
        quarter = dim // 4
        omega = torch.exp(
            torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / quarter)
        )
        y = torch.arange(height, device=device, dtype=torch.float32)[:, None] * omega[None, :]
        x = torch.arange(width, device=device, dtype=torch.float32)[:, None] * omega[None, :]
        pe_y = torch.cat([y.sin(), y.cos()], dim=-1)[:, None, :].expand(height, width, quarter * 2)
        pe_x = torch.cat([x.sin(), x.cos()], dim=-1)[None, :, :].expand(height, width, quarter * 2)
        return torch.cat([pe_y, pe_x], dim=-1).reshape(1, height * width, dim).to(dtype)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        pos = self._sincos_2d(h, w, c, x.device, tokens.dtype)
        normed = self.norm1(tokens + pos)
        qkv = self.qkv(normed).reshape(b, h * w, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        mixed = torch.matmul(attn, v).transpose(1, 2).reshape(b, h * w, c)
        tokens = tokens + self.proj(mixed)
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class CrackHybridUNet(nn.Module):
    """Hybrid 512x512 crack segmenter with 1/1 detail stem, 1/32 global attention, and strip context."""

    def __init__(self, pretrained=True, encoder_weights=None, *, detail_stem=True,
                 global_attention=True, strip_decoder=True):
        super().__init__()
        self.detail_stem_enabled = bool(detail_stem)
        self.global_attention_enabled = bool(global_attention)
        self.strip_decoder_enabled = bool(strip_decoder)
        self.model_config = {
            'model_name': 'crack_hybrid',
            'detail_stem': self.detail_stem_enabled,
            'global_attention': self.global_attention_enabled,
            'strip_decoder': self.strip_decoder_enabled,
        }
        weights = (
            encoder_weights
            if encoder_weights is not None
            else (MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        )
        backbone = mobilenet_v3_large(weights=weights)
        self.encoder = nn.ModuleList([
            backbone.features[:1],    # 1/2: 16ch
            backbone.features[1:3],   # 1/4: 24ch
            backbone.features[3:5],   # 1/8: 40ch
            backbone.features[5:8],   # 1/16: 80ch
            backbone.features[8:14],  # 1/32: 160ch
        ])
        self.detail_stem = (IlluminationDetailStem(out_1x=16, out_2x=24) if detail_stem
                            else RGBDetailStem(out_1x=16, out_2x=24))

        self.proj_32 = nn.Sequential(
            nn.Conv2d(160, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.global_attn = (
            nn.Sequential(
                GlobalSelfAttention2D(dim=128, num_heads=4, ffn_ratio=2),
                GlobalSelfAttention2D(dim=128, num_heads=4, ffn_ratio=2),
                LiteDilatedContext(128, strip_context=True),
            )
            if global_attention else nn.Identity()
        )

        self.proj_16 = nn.Sequential(
            nn.Conv2d(80, 96, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            LiteDilatedContext(96, strip_context=True),
        )

        decoder_block = StripSCSEBlock if strip_decoder else StandardDecoderBlock
        self.dec_16 = decoder_block(128 + 96, 96)
        self.dec_8 = decoder_block(96 + 40, 64)
        self.dec_4 = decoder_block(64 + 24, 48)
        self.dec_2 = FastRefineBlock(48 + 16 + 24, 24)
        self.dec_1 = FastRefineBlock(24 + 16, 16)
        self.head = nn.Conv2d(16, 1, 1)

        # Training-only auxiliary heads (zero inference overhead in forward()).
        self.aux_crack_head = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.distractor_head = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 2, 1),
        )
        # Lightweight tile-level presence gate head (~23K params).
        self.tile_head = nn.Sequential(
            nn.Linear(128 * 2 + 48 * 2 + 2, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer('tile_platt_scale', torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer('tile_platt_bias', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('calibrated_pixel_threshold', torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer('calibrated_tile_threshold', torch.tensor(0.0, dtype=torch.float32))
        self.encoder_trainable = True

    def set_encoder_trainable(self, trainable):
        self.encoder_trainable = trainable
        self.encoder.requires_grad_(trainable)
        self.encoder.train(self.training and trainable)

    def train(self, mode=True):
        super().train(mode)
        if not self.encoder_trainable:
            self.encoder.eval()
        return self

    def set_calibration(self, *, tile_platt_scale=1.0, tile_platt_bias=0.0,
                        pixel_threshold=0.5, tile_threshold=0.0):
        self.tile_platt_scale.fill_(float(tile_platt_scale))
        self.tile_platt_bias.fill_(float(tile_platt_bias))
        self.calibrated_pixel_threshold.fill_(float(pixel_threshold))
        self.calibrated_tile_threshold.fill_(float(tile_threshold))

    def _forward_trunk(self, images):
        size = images.shape[-2:]
        stem_1x, stem_2x = self.detail_stem(images)

        x = (images - self.mean) / self.std
        features = []
        for layer in self.encoder:
            x = layer(x)
            features.append(x)
        f2, f4, f8, f16, f32 = features

        ctx_32 = self.proj_32(f32)
        if self.global_attention_enabled:
            ctx_32 = self.global_attn(ctx_32)
        ctx_16 = self.proj_16(f16)

        d16 = self.dec_16(torch.cat([
            F.interpolate(ctx_32, size=ctx_16.shape[-2:], mode='bilinear', align_corners=False),
            ctx_16,
        ], dim=1))
        d8 = self.dec_8(torch.cat([
            F.interpolate(d16, size=f8.shape[-2:], mode='bilinear', align_corners=False),
            f8,
        ], dim=1))
        d4 = self.dec_4(torch.cat([
            F.interpolate(d8, size=f4.shape[-2:], mode='bilinear', align_corners=False),
            f4,
        ], dim=1))
        d2 = self.dec_2(torch.cat([
            F.interpolate(d4, size=f2.shape[-2:], mode='bilinear', align_corners=False),
            f2,
            stem_2x,
        ], dim=1))
        d1 = self.dec_1(torch.cat([
            F.interpolate(d2, size=size, mode='bilinear', align_corners=False),
            stem_1x,
        ], dim=1))
        logits = self.head(d1)
        return logits, d4, ctx_32

    def _compute_tile_logit(self, ctx_32, d4, aux_crack):
        p32 = ctx_32.float().flatten(2)
        p4 = d4.float().flatten(2)
        aux_p = aux_crack.float().sigmoid().flatten(2)
        stats = torch.cat([
            p32.mean(-1), p32.amax(-1),
            p4.mean(-1), p4.amax(-1),
            aux_p.mean(-1), aux_p.amax(-1),
        ], dim=-1)
        return self.tile_head(stats).squeeze(-1)

    def forward(self, images):
        """Return [N, 1, H, W] crack segmentation logits (compatible with TorchScript and cascade)."""
        logits, _, _ = self._forward_trunk(images)
        return logits

    def forward_with_aux(self, images):
        """Return dict of seg logits, 1/4 aux crack logits, 1/4 distractor logits, and tile logits."""
        logits, d4, ctx_32 = self._forward_trunk(images)
        aux_crack = self.aux_crack_head(d4)
        distractor = self.distractor_head(d4)
        tile_logit = self._compute_tile_logit(ctx_32, d4, aux_crack)
        return {
            'logits': logits,
            'aux_crack': aux_crack,
            'distractor': distractor,
            'tile_logit': tile_logit,
        }

    def predict_probs(self, images):
        """Return calibrated pixel probabilities [N, H, W] and tile presence probabilities [N]."""
        logits, d4, ctx_32 = self._forward_trunk(images)
        aux_crack = self.aux_crack_head(d4)
        tile_logit = self._compute_tile_logit(ctx_32, d4, aux_crack)
        pixel_probs = logits[:, 0].float().sigmoid()
        tile_probs = (tile_logit.float() * self.tile_platt_scale + self.tile_platt_bias).sigmoid()
        return pixel_probs, tile_probs

    def predict_masks(self, images):
        """Return boolean [N, H, W] masks using OOF-calibrated pixel and tile-presence gates."""
        pixel_probs, tile_probs = self.predict_probs(images)
        masks = pixel_probs >= self.calibrated_pixel_threshold
        if float(self.calibrated_tile_threshold.item()) > 0.0:
            gate = tile_probs >= self.calibrated_tile_threshold
            masks = masks & gate[:, None, None]
        return masks
