"""Score each camera independently using spatially supervised crack evidence."""

import torch
from torch import nn

from src.legacy.dynamic_windows import CrackEvidence


class CameraEvidenceRanker(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.evidence = CrackEvidence(pretrained=pretrained, context=True)
        self.camera_head = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))

    def evidence_and_scores(self, frames):
        batch, cameras = frames.shape[:2]
        dense = self.evidence(frames.flatten(0, 1) * 255)
        values = dense.flatten(2)
        strongest = values.topk(128, dim=-1).values
        features = torch.cat([values.mean(-1), strongest[..., 0],
                              strongest[..., :16].mean(-1), strongest.mean(-1)], dim=1)
        return dense, self.camera_head(features).reshape(batch, cameras).float()

    def forward(self, frames):
        return self.evidence_and_scores(frames)[1]
