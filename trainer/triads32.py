"""Train transposition-equivariant triad evidence from synthetic pitch class mixtures."""

import json
from pathlib import Path

import torch

from bard.audio32 import TRIADS


def train():
    torch.manual_seed(32)
    torch.set_num_threads(1)
    model = torch.nn.Sequential(torch.nn.Linear(12, 24), torch.nn.Tanh(), torch.nn.Linear(24, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.018)
    triads = torch.tensor(TRIADS, dtype=torch.float32)
    for _ in range(450):
        # Positive and competing roots with unequal voicing, overtones and extra notes.
        idx = torch.randint(24, (512,))
        idx[:128] = 0
        idx[128:256] = 12
        x = triads[idx] * (0.35 + torch.rand(512, 12))
        x += x.roll(7, 1) * torch.rand(512, 1) * 0.33
        x += torch.rand_like(x) ** 6 * 0.55
        y = torch.where(idx % 12 == 0, idx // 12 + 1, 0)
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x / x.sum(1, keepdim=True)), y)
        loss.backward()
        opt.step()
    return [
        p.detach().numpy().T.round(6).astype(float).round(6).tolist() for p in model.parameters()
    ]


if __name__ == "__main__":
    Path("bard/triads32.json").write_text(json.dumps(train()), encoding="utf8")
