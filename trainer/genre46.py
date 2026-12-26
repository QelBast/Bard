"""Fit the shared phrase encoder, genre adapters and joint onset/interval heads."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.genre46 import KEYS, SCHEMA, context, summary

from .trap42 import dataset


def windows(rows, key):
    history = []
    sequence = []
    # Infer relative intensity from four-bar phrases in MIDI without markers.
    density = [
        float(sum(row[1].sum() for row in rows[i : i + 4]) / len(rows[i : i + 4]))
        for i in range(0, len(rows), 4)
    ]
    strong = np.array(density) > np.mean(density)
    prev = False
    for i, (x, y, z) in enumerate(rows):
        if not x[9:].any():
            history = []
            prev = False
        phase = int(x[4:8].argmax())
        last = phase == 3
        active = strong[i // 4]
        after = strong[(i + 1) // 4] if i + 1 < len(rows) else False
        seq = context(history, phase, active, prev, last, after if last else active)
        sequence.append((seq, KEYS.index(key), y, z))
        history.append(summary(y, z))
        prev = active
    return sequence


class Composer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(112, 40)
        self.mix = nn.Linear(168, 96)
        self.down = nn.Parameter(torch.randn(4, 12, 96) * 0.06)
        self.up = nn.Parameter(torch.randn(4, 96, 12) * 0.06)
        self.head = nn.Linear(96, 480)

    def forward(self, x, g):
        state = self.encode(x[:, :448].reshape(-1, 4, 112)).relu().flatten(1)
        hidden = self.mix(torch.cat((state, x[:, 448:]), 1)).tanh()
        residual = (self.up[g] @ (self.down[g] @ hidden.unsqueeze(-1)).tanh()).squeeze(-1)
        return self.head(hidden + residual)

    def export(self):
        return [
            np.round(p.detach().cpu().numpy().astype(float), 6).tolist()
            for p in (
                self.encode.weight,
                self.encode.bias,
                self.mix.weight,
                self.mix.bias,
                self.down,
                self.up,
                self.head.weight,
                self.head.bias,
            )
        ]


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.set_num_threads(2)
    torch.manual_seed(46)
    a, b, counts = dataset(root, windows)

    def tensors(rows):
        return [torch.as_tensor(np.stack(col), device=device) for col in zip(*rows)]

    x, g, y, z = tensors(a)
    vx, vg, vy, vz = tensors(b)
    net = Composer().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    def loss(p, y, z):
        return nn.functional.binary_cross_entropy_with_logits(
            p[:, :288], y
        ) + 0.1 * nn.functional.cross_entropy(p[:, 288:].reshape(-1, 12), z.flatten().long())

    best = float("inf")
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x), device=device).split(256):
            opt.zero_grad()
            loss(net(x[idx], g[idx]), y[idx], z[idx]).backward()
            opt.step()
        with torch.no_grad():
            p = net(vx, vg)
            score = loss(p, vy, vz).item()
            if score < best:
                best = score
                rates = {}
                for i, k in enumerate(KEYS):
                    mask = vg == i
                    hits = p[mask, :288] > 0
                    target = vy[mask]
                    rates[k] = round(
                        float(2 * (hits * target).sum() / (hits.sum() + target.sum())), 5
                    )
                stats = dict(
                    epoch=epoch,
                    loss=best,
                    songs=counts,
                    train_bars=len(a),
                    validation_bars=len(b),
                    onset_f1=rates,
                )
                weights = net.export()
            if epoch == 1 or epoch % 5 == 0:
                print(f"Epoch {epoch}/{epochs} val_loss={score:.7f}", flush=True)
    out.write_text(
        json.dumps(
            dict(schema=SCHEMA, genres=KEYS, params=weights, metrics=stats), separators=(",", ":")
        ),
        encoding="utf8",
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    train(args.dataset, args.out, args.device, args.epochs)
