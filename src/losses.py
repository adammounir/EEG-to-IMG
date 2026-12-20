import math

import torch
import torch.nn.functional as F
from torch import nn


class CosineMSE(nn.Module):
    """Squared distance between unit vectors, i.e. 2 - 2 cos(z, y)."""

    def forward(self, z, y, stim=None):
        return (F.normalize(z, dim=-1) - F.normalize(y, dim=-1)).pow(2).sum(-1).mean()


class ClipLoss(nn.Module):
    """Each EEG trial must pick its own image among the B images of the batch."""

    def __init__(self, temperature=0.07, symmetric=False):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(1 / temperature).log())  # log(1/tau)
        self.symmetric = symmetric

    @property
    def temperature(self):
        return 1 / self.log_scale.exp().item()

    def forward(self, z, y, stim=None):
        logits = F.normalize(z, dim=-1) @ F.normalize(y, dim=-1).T
        logits = logits * self.log_scale.clamp(max=math.log(100)).exp()
        if stim is not None:
            # The same image can come twice in a batch (repeats, other subjects).
            # It is not a negative, so drop it from the softmax.
            same = stim[:, None] == stim[None, :]
            same.fill_diagonal_(False)
            logits = logits.masked_fill(same, float("-inf"))
        target = torch.arange(len(z), device=z.device)
        loss = F.cross_entropy(logits, target)
        if self.symmetric:
            loss = (loss + F.cross_entropy(logits.T, target)) / 2
        return loss


class MixedLoss(nn.Module):
    """clip_weight * ClipLoss + (1 - clip_weight) * CosineMSE: tell the images apart and match the target vector (ATM)."""

    def __init__(self, clip_weight=0.5):
        super().__init__()
        self.clip, self.cosine, self.clip_weight = ClipLoss(), CosineMSE(), clip_weight

    @property
    def temperature(self):
        return self.clip.temperature

    def forward(self, z, y, stim=None):
        return self.clip_weight * self.clip(z, y, stim) + (1 - self.clip_weight) * self.cosine(z, y)


LOSSES = {"mse": CosineMSE, "clip": ClipLoss, "mix": MixedLoss}


def build_loss(name, **kw):
    return LOSSES[name](**kw)
