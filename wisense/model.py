"""WiSenseNet: the neural network (PyTorch). 108,303 parameters, trained from scratch, under 1 ms per run.

Inputs   x    [B, L, 30, 43]  features of every link (L links) in 30 time bins (3 s)
         geom [B, L, 6]       where each link is in the room: sender x, y, receiver x, y, length, known
         mask [B, L]          1 = the link has data in this window, 0 = ignore it
Outputs  presence_logit [B], count_logits [B, 4], activity_logits [B, 8], xy [B, 2] (metres)

Layers
  1. conv1, conv2, conv3   the same small CNN reads every link over time (kernel 1 x k: links never mix)
  2. mean + max over time  one summary vector per link
  3. geom                  adds where the link is in the room
  4. mix                   joins signal and position into one vector per link
  5. pool                  masked mean + max over links: any number of links, a box that is off is just masked
  6. link2 + ctx2          every link sees the pooled summary of all links, then pool again
  7. trunk + 4 heads       presence, people count, activity, x-y position
No normalisation layers and no dynamic reshapes, so the ONNX export is simple.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODEL_CFG


class WiSenseNet(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        c = dict(MODEL_CFG, **(cfg or {}))
        self.conv1 = nn.Conv2d(c["n_feat"], c["c1"], (1, 5), padding=(0, 2))
        self.conv2 = nn.Conv2d(c["c1"], c["c2"], (1, 5), stride=(1, 2), padding=(0, 2))
        self.conv3 = nn.Conv2d(c["c2"], c["c2"], (1, 3), stride=(1, 2), padding=(0, 1))
        self.geom = nn.Conv1d(c["n_geom"], c["g"], 1)
        self.mix = nn.Conv1d(2 * c["c2"] + c["g"], c["d"], 1)
        self.link2 = nn.Conv1d(c["d"], c["d"], 1)
        self.ctx2 = nn.Linear(2 * c["d"], c["d"])
        self.trunk = nn.Linear(2 * c["d"], c["trunk"])
        self.drop = nn.Dropout(c["dropout"])
        self.head_presence = nn.Linear(c["trunk"], 1)
        self.head_count = nn.Linear(c["trunk"], c["n_count"])
        self.head_act = nn.Linear(c["trunk"], c["n_act"])
        self.head_xy = nn.Linear(c["trunk"], 2)
        self.xy_scale = float(c["xy_scale_m"])

    @staticmethod
    def _pool(e, m):
        """Masked mean and max over links. e [B, D, L] (>= 0), m [B, 1, L]."""
        em = e * m
        mean = em.sum(dim=2) / m.sum(dim=2).clamp(min=1.0)
        return torch.cat([mean, em.amax(dim=2)], dim=1)

    def forward(self, x, geom, mask):
        h = x.permute(0, 3, 1, 2)                         # [B, F, L, T]
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))
        h = torch.cat([h.mean(dim=3), h.amax(dim=3)], dim=1)          # [B, 2*c2, L]
        g = F.relu(self.geom(geom.permute(0, 2, 1)))                  # [B, g, L]
        e = F.relu(self.mix(torch.cat([h, g], dim=1)))                # [B, d, L]
        m = mask.unsqueeze(1)                                         # [B, 1, L]
        ctx = self._pool(e, m)
        e2 = F.relu(self.link2(e) + self.ctx2(ctx).unsqueeze(2))
        z = self.drop(F.relu(self.trunk(self._pool(e2, m))))
        return (self.head_presence(z).squeeze(1), self.head_count(z), self.head_act(z),
                self.head_xy(z) * self.xy_scale)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
