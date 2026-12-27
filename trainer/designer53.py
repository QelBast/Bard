"""Fit a family/genre/role conditioned synth patch regressor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.designer53 import FAMILIES, KEYS, PARAMS, ROLES, SCHEMA, features, preset

BASE = [
    [0.04, 0.41, 0.24, 0.12, 0.57, 0.71, 0.09, 0.18],
    [0.015, 0.61, 0.12, 0.39, 0.65, 0.54, 0.61, 0.32],
    [0.025, 0.28, 0.72, 0.025, 0.81, 0.25, 0.04, 0.27],
    [0.76, 0.06, 0.09, 0.21, 0.36, 0.7, 0.16, 0.68],
]


def bank(root):
    rng = np.random.default_rng(53)
    train = []
    valid = []
    for g, key in enumerate(KEYS):
        for r, role in enumerate(ROLES):
            for f, family in enumerate(FAMILIES):
                for i in range(48):
                    a, b, c = rng.uniform(-1, 1, 3)
                    y = np.array(BASE[f])
                    y[[4, 6]] += [(-0.04, -0.19, 0.11, 0.15)[g], (0.01, -0.015, 0.13, 0.24)[g]]
                    if r in (1, 2):
                        y[1] += 0.2
                    if r == 3:
                        y[0] += 0.17
                    if r == 4:
                        y[5] -= 0.12
                    y += np.array(
                        [
                            0.04 * b,
                            0.14 * b,
                            0.18 * c,
                            0.09 * a,
                            0.21 * a,
                            0.16 * b,
                            0.09 * c,
                            0.18 * c,
                        ]
                    )
                    (valid if i % 6 == 0 else train).append(
                        (features(key, role, family, [a, b, c]), y.clip(0.005, 0.99))
                    )
    custom = []
    if root:
        paths = sorted(root.glob("*.bardvoice"))
        if not 1 <= len(paths) <= 512:
            raise ValueError("Выберите папку с 1–512 файлами .bardvoice")
        for p in paths:
            d = preset(p)
            custom.append(
                (
                    features(d["genre"], d["role"], d["family"], d["variation"]),
                    [d["parameters"][k] for k in PARAMS],
                )
            )
        train.extend(custom * max(2, 500 // len(custom)))
    return train, valid, len(custom)


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(53)
    torch.set_num_threads(2)
    rows, val, count = bank(root)

    fit(rows, val, count, out, device, epochs, SCHEMA, 48)


def fit(rows, val, count, out, device, epochs, schema, hidden):
    def tensors(items):
        return [torch.tensor(np.stack(a), dtype=torch.float32, device=device) for a in zip(*items)]

    x, y = tensors(rows)
    vx, vy = tensors(val)
    net = nn.Sequential(
        nn.Linear(x.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, y.shape[1]), nn.Sigmoid()
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    best = float("inf")
    for epoch in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(128):
            opt.zero_grad()
            (net(x[idx]) - y[idx]).square().mean().backward()
            opt.step()
        with torch.no_grad():
            error = (net(vx) - vy).abs().mean().item()
            if error < best:
                best = error
                metrics = dict(
                    epoch=epoch + 1, mae=error, custom=count, validation=len(vx), train=len(x)
                )
                weights = [p.cpu().tolist() for p in net.parameters()]
        if epoch % 10 == 0:
            print(epoch + 1, best, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(schema=schema, metrics=metrics, weights=weights)), encoding="utf8"
    )
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs)
