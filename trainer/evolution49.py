"""Contrastive phrase training. Hold out whole MIDI projects before augmentation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.evolution49 import SCHEMA, WIDTH, features

from .trap42 import dataset


def pairs(rows, key):
    result = []
    chunk = []
    for x, y, _ in rows:
        if not x[9:].any():
            chunk = []
        chunk.append(y.reshape(6, 48)[[0, 1, 2, 4, 5]])
        if len(chunk) < 4:
            continue
        a = np.stack(chunk)
        chunk = []
        positive = features(a, key)
        for kind in range(4):
            b = a.copy()
            if kind == 0:
                b[1:] = b[0]
            elif kind == 1:
                b[:, 3] = np.roll(a[:, 3], 5, axis=1)
            elif kind == 2:
                b[1:3, 4] = 0
            else:
                b[2:] = b[:2]
            negative = features(b, key)
            if not np.array_equal(positive, negative):
                result.append((positive, negative, kind))
    return result


def train(root, out, device, epochs):
    torch.manual_seed(49)
    torch.set_num_threads(2)
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    train_rows, valid, counts = dataset(root, pairs)

    def tensors(rows):
        if not rows:
            raise ValueError(
                "Нужны четыре последовательных такта баса, бочки и лида в обеих выборках"
            )
        return [torch.as_tensor(np.stack(col), device=device) for col in zip(*rows)]

    x, y, _ = tensors(train_rows)
    vx, vy, k = tensors(valid)
    net = nn.Sequential(nn.Linear(WIDTH, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x), device=device).split(256):
            opt.zero_grad()
            nn.functional.softplus(net(y[idx]) - net(x[idx])).mean().backward()
            opt.step()
        with torch.no_grad():
            margins = (net(vx) - net(vy)).flatten()
            loss = nn.functional.softplus(-margins).mean().item()
            if loss < best:
                best = loss
                metrics = dict(
                    epoch=epoch,
                    loss=best,
                    train=len(x),
                    validation=len(vx),
                    songs=counts,
                    accuracy=float((margins > 0).float().mean()),
                    by_kind={
                        label: float((margins[k == i] > 0).float().mean())
                        for i, label in enumerate(("loop", "bass", "gap", "copy"))
                        if (k == i).any()
                    },
                )
                weights = [t.cpu().tolist() for t in net.parameters()]
        if epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs} val_loss={loss:.7f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(schema=SCHEMA, weights=weights, metrics=metrics), separators=(",", ":")),
        encoding="utf8",
    )
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    train(args.dataset, args.out, args.device, args.epochs)
