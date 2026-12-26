"""Denoising autoencoder for normalized arrangement features. Train on local CC0 pack."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .core import read_midi
from .style_encoder import MODEL, describe, timeline


def samples():
    train, test = [], []
    for path in sorted(Path("data/arrangement/pack").rglob("*.midi")):
        if not path.stem.isdigit():
            continue
        song = read_midi(path)
        rows = timeline(song, pack=True)
        group = test if int(path.stem) in (9, 10) else train
        for width in (8, 16, 32, 64):
            for start in range(0, len(rows) - width * 16 + 1, 32):
                x, mask = describe(rows[start : start + width * 16])
                if mask.sum() >= 14:
                    group.append(x)
    return [torch.tensor(np.array(v), dtype=torch.float32) for v in (train, test)]


def main():
    torch.manual_seed(173)
    torch.set_num_threads(2)
    train, test = samples()
    net = nn.Sequential(
        nn.Linear(20, 32),
        nn.Tanh(),
        nn.Linear(32, 12),
        nn.Tanh(),
        nn.Linear(12, 32),
        nn.Tanh(),
        nn.Linear(32, 20),
        nn.Tanh(),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for step in range(1800):
        x = train[torch.randint(len(train), (96,))]
        # Smooth variations in contrast, instrumentation and phrase shape.
        x = (x * torch.rand(96, 1).add(0.5) + 0.13 * torch.randn_like(x)).clamp(-1, 1)
        y = net(x + 0.045 * torch.randn_like(x))
        loss = (y - x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        err = (net(test) - test).square()
        metrics = dict(
            train_windows=len(train),
            test_windows=len(test),
            held_out=[9, 10],
            parameters=sum(p.numel() for p in net.parameters()),
            test_mse=err.mean().item(),
            mean_baseline=(train.mean(0) - test).square().mean().item(),
            groups=[err[:, a:b].mean().item() for a, b in [(0, 10), (10, 12), (12, 20)]],
        )
        print(metrics)
        Path("runs/style-encoder-metrics.json").write_text(json.dumps(metrics, indent=2))
        MODEL.write_text(
            json.dumps(
                [[m.weight.tolist(), m.bias.tolist()] for m in net if isinstance(m, nn.Linear)],
                separators=(",", ":"),
            )
        )


if __name__ == "__main__":
    main()
