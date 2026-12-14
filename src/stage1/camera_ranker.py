"""Cross-camera stage-1 ranker with local crack evidence, deep semantics, and frame-level attention."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)


class LiteDilatedContext(nn.Module):
    """Expand receptive field on 1/16-scale features, with optional H/V strip pooling."""

    def __init__(self, channels, strip_context=False):
        super().__init__()
        branch = channels // 3
        self.d1 = nn.Conv2d(channels, branch, 3, padding=1, bias=False)
        self.d3 = nn.Conv2d(channels, branch, 3, padding=3, dilation=3, bias=False)
        self.dw7 = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False),
            nn.Conv2d(channels, channels - 2 * branch, 1, bias=False),
        )
        self.strip = None
        if strip_context:
            # Horizontal and vertical 1D strip profiles detect full-image straight seams/pipes.
            self.h_conv = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0), groups=channels, bias=False)
            self.v_conv = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1), groups=channels, bias=False)
            self.strip = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
        self.proj = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

    def forward(self, x):
        out = torch.cat([self.d1(x), self.d3(x), self.dw7(x)], dim=1)
        out = x + self.proj(out)
        if self.strip is not None:
            h_prof = self.h_conv(out.mean(dim=-1, keepdim=True)).expand_as(out)
            v_prof = self.v_conv(out.mean(dim=-2, keepdim=True)).expand_as(out)
            out = out + self.strip(torch.cat([h_prof, v_prof], dim=1))
        return out


class LocalCrackEncoder(nn.Module):
    """Multi-scale MobileNetV3 encoder producing 1/4-scale crack evidence and optional deep semantics."""

    def __init__(self, pretrained=False, fpn_channels=24, deep=False, context_block=False,
                 backbone='small', freeze_shallow=False, strip_context=False,
                 distractor_head=False):
        super().__init__()
        if backbone == 'large':
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            features = mobilenet_v3_large(weights=weights).features
            self.features = features if deep else features[:13]
            self.tap_indices = (3, 6, 12)
            tap_channels = (24, 40, 112)
            self.deep_channels = 1920 if deep else 0
            shallow_end = 4
        elif backbone == 'small':
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            features = mobilenet_v3_small(weights=weights).features
            self.features = features if deep else features[:7]
            self.tap_indices = (1, 3, 6)
            tap_channels = (16, 24, 40)
            self.deep_channels = 1152 if deep else 0
            shallow_end = 2
        else:
            raise ValueError(f'Unsupported backbone: {backbone}')
        if freeze_shallow:
            for layer in self.features[:shallow_end]:
                for param in layer.parameters():
                    param.requires_grad_(False)
        self.deep = deep
        self.lateral = nn.ModuleList(nn.Conv2d(c, fpn_channels, 1) for c in tap_channels)
        fused_channels = fpn_channels * 3
        self.fused_channels = fused_channels
        # Apply context at 1/16 (32x32) before upsampling to keep memory bandwidth low.
        self.context_block = (
            LiteDilatedContext(fpn_channels, strip_context=strip_context)
            if (context_block or strip_context)
            else None
        )
        self.head = nn.Sequential(
            nn.Conv2d(fused_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )
        self.context = nn.Sequential(
            nn.Conv2d(fused_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )
        self.distractor_head = (
            nn.Sequential(
                nn.Conv2d(fused_channels, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 2, 1),
            )
            if distractor_head
            else None
        )
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, images):
        """Accept float images in [0, 1] of shape [N, 3, H, W]; return fused, dense, and deep pooled."""
        x = (images.float() - self.mean) / self.std
        pyramid = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.tap_indices:
                pyramid.append(self.lateral[len(pyramid)](x))
        if self.context_block is not None:
            pyramid[-1] = self.context_block(pyramid[-1])
        if self.deep:
            deep_flat = x.float().flatten(2)
            deep_pooled = torch.cat([deep_flat.mean(-1), deep_flat.amax(-1)], dim=-1)
        else:
            deep_pooled = None

        size = pyramid[0].shape[-2:]
        fused = torch.cat(
            [F.interpolate(feat, size=size, mode='bilinear', align_corners=False) for feat in pyramid],
            dim=1,
        )
        dense = self.head(fused)
        coarse = self.context(F.avg_pool2d(fused, 8))
        dense = dense + F.interpolate(coarse, size=size, mode='bilinear', align_corners=False)
        if self.distractor_head is not None and self.training:
            # Auxiliary 160/200 supervision shapes fused features without inference cost.
            return fused, dense.float(), deep_pooled, self.distractor_head(fused).float()
        return fused, dense.float(), deep_pooled


class CrossCameraBlock(nn.Module):
    """Permutation-equivariant self-attention + FFN across cameras in the same frame."""

    def __init__(self, embed_dim, num_heads=4, mlp_ratio=2.0, dropout=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        return x + self.mlp(self.norm2(x))


class CrossCameraEvidenceRanker(nn.Module):
    """Score 12 synchronized cameras jointly using local evidence, deep semantics, and frame attention."""

    def __init__(self, pretrained=False, embed_dim=96, num_layers=2, num_heads=4,
                 deep=False, context_block=False, backbone='small', freeze_shallow=False,
                 strip_context=False, distractor_head=False, dual_head=False, use_cross_camera: bool = True):
        super().__init__()
        self.use_cross_camera = use_cross_camera
        self.dual_head = dual_head
        self.encoder = LocalCrackEncoder(
            pretrained=pretrained,
            deep=deep,
            context_block=context_block,
            backbone=backbone,
            freeze_shallow=freeze_shallow,
            strip_context=strip_context,
            distractor_head=distractor_head,
        )
        # 3 * fused_channels (avg, max, evidence-weighted avg) + 14 evidence stats + 1152 deep pooled.
        in_dim = self.encoder.fused_channels * 3 + 14 + self.encoder.deep_channels
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.2),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.rel_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.blocks = nn.ModuleList(
            CrossCameraBlock(embed_dim, num_heads=num_heads, dropout=0.2) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 1)
        self.evidence_skip = nn.Linear(14, 1)
        if dual_head:
            # Independent camera-level crack probability head (no cross-camera mixing or frame mean subtraction).
            self.prob_head = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, max(16, embed_dim // 2)),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(max(16, embed_dim // 2), 1),
            )
            self.prob_evidence_skip = nn.Linear(14, 1)
            self.register_buffer('prob_scale', torch.tensor(1.0))
            self.register_buffer('prob_bias', torch.tensor(0.0))

    @staticmethod
    def _summarize_evidence(dense):
        presence, density = dense.unbind(1)
        p_flat = presence.flatten(1)
        d_flat = density.flatten(1)
        mass = (presence.sigmoid() * (1.0 + density.clamp(0.0, 2.84).expm1())).flatten(1)

        p_top = p_flat.topk(128, dim=-1).values
        d_top = d_flat.topk(128, dim=-1).values
        m_top = mass.topk(64, dim=-1).values
        stats = torch.stack(
            [
                p_flat.mean(-1),
                p_top[:, 0],
                p_top[:, :8].mean(-1),
                p_top[:, :32].mean(-1),
                p_top.mean(-1),
                d_flat.mean(-1),
                d_top[:, 0],
                d_top[:, :8].mean(-1),
                d_top[:, :32].mean(-1),
                d_top.mean(-1),
                mass.mean(-1),
                m_top[:, 0],
                m_top[:, :16].mean(-1),
                m_top.mean(-1),
            ],
            dim=-1,
        )
        attn = F.softmax(p_flat, dim=-1)
        return stats, attn

    def _encode_camera_tokens(self, frames):
        """Extract per-camera dense maps, independent camera embeddings, evidence stats, and optional distractors."""
        batch, cameras = frames.shape[:2]
        enc_out = self.encoder(frames.flatten(0, 1))
        if len(enc_out) == 4:
            fused, dense, deep_pooled, distractor = enc_out
        else:
            fused, dense, deep_pooled = enc_out
            distractor = None
        stats, attn = self._summarize_evidence(dense)

        fused_flat = fused.float().flatten(2)  # [N, F, HW]
        feat_avg = fused_flat.mean(-1)
        feat_max = fused_flat.amax(-1)
        feat_attn = torch.bmm(fused_flat, attn.unsqueeze(-1)).squeeze(-1)

        parts = [feat_avg, feat_max, feat_attn, stats]
        if deep_pooled is not None:
            parts.append(deep_pooled)
        cam_in = torch.cat(parts, dim=-1)
        tokens_abs = self.proj(cam_in).reshape(batch, cameras, -1)
        return dense, tokens_abs, stats, distractor

    def _rank_from_tokens(self, tokens_abs, stats):
        batch, cameras = tokens_abs.shape[:2]
        tokens = tokens_abs
        if self.use_cross_camera:
            frame_mean = tokens_abs.mean(dim=1, keepdim=True)
            tokens = self.rel_proj(torch.cat([tokens_abs, tokens_abs - frame_mean], dim=-1))
            for block in self.blocks:
                tokens = block(tokens)
        logits = self.head(self.norm(tokens)).squeeze(-1)
        skip = self.evidence_skip(stats).reshape(batch, cameras)
        return (logits + 0.25 * skip).float()

    def _prob_from_tokens(self, tokens_abs, stats):
        if not self.dual_head:
            raise RuntimeError('Independent probability head requires dual_head=True')
        batch, cameras = tokens_abs.shape[:2]
        logits = self.prob_head(tokens_abs).squeeze(-1)
        skip = self.prob_evidence_skip(stats).reshape(batch, cameras)
        return (logits + 0.25 * skip).float()

    def set_prob_calibration(self, scale, bias):
        """Store Platt-scaling parameters (sigmoid(scale * logit + bias)) inside model buffers."""
        if not self.dual_head:
            raise RuntimeError('Probability calibration requires dual_head=True')
        if scale <= 0:
            raise ValueError('Probability scale must be positive')
        self.prob_scale.fill_(float(scale))
        self.prob_bias.fill_(float(bias))

    def evidence_and_scores(self, frames):
        """Accept [B, C, 3, H, W] in [0, 1]; return dense [B*C, 2, H/4, W/4] and scores [B, C]."""
        dense, tokens_abs, stats, distractor = self._encode_camera_tokens(frames)
        scores = self._rank_from_tokens(tokens_abs, stats)
        if distractor is not None:
            return dense, scores, distractor
        return dense, scores

    def evidence_scores_and_probs(self, frames):
        """Return dense maps, intra-frame ranking scores, independent probability logits, and optional distractors."""
        dense, tokens_abs, stats, distractor = self._encode_camera_tokens(frames)
        rank_scores = self._rank_from_tokens(tokens_abs, stats)
        prob_logits = self._prob_from_tokens(tokens_abs, stats)
        if distractor is not None:
            return dense, rank_scores, prob_logits, distractor
        return dense, rank_scores, prob_logits

    def rank_and_prob(self, frames):
        """Return (rank_scores, calibrated_probabilities) of shape [B, C]."""
        out = self.evidence_scores_and_probs(frames)
        rank_scores, prob_logits = out[1], out[2]
        probs = torch.sigmoid(prob_logits * self.prob_scale + self.prob_bias)
        return rank_scores, probs

    def forward(self, frames):
        return self.evidence_and_scores(frames)[1]
