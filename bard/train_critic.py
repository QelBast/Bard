"""Reproducible synthetic preference pairs using the local Bard generator on CPU."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .core import Project
from .neural_critic import AXES, MODEL, features, frames

ROOT = Path("runs/critic-corpus-v1")
GENRES = ["deep-house", "techno", "trance", "dnb", "tech-house"]


def generate():
    from .modern import main

    original = sys.argv
    try:
        for i in range(50):
            out = ROOT / str(i)
            if (out / "arrangement.json").exists():
                continue
            sys.argv = [
                "modern",
                str(out),
                "--genre",
                GENRES[i % 5],
                "--bars",
                "64",
                "--seed",
                str(6100 + i),
                "--feel",
                str((i % 7 + 3) / 10),
                "--swing",
                str(50 + i % 10),
                "--tonic",
                str(i % 12),
                "--arranger",
                "runs/arrangement-v2-final.pt",
                "--motif",
                "runs/motif-v1.pt",
            ]
            main()
    finally:
        sys.argv = original


def corrupt(x, axis, rng, mode):
    y = x.copy()
    f = y.reshape(-1, 10)
    ids = np.flatnonzero(f[:, 0])
    if axis == 0:
        if mode == 0:
            f[ids, 1:4] = [90, 180, 0]
        elif mode == 1:
            f[ids, 1] = rng.integers(38, 127, len(ids))
            f[ids, 3] = rng.integers(-49, 50, len(ids))
        else:
            f[ids, 0] += rng.choice([-12, 0, 12], len(ids))
    elif axis == 1:
        if mode == 0:
            y = y[rng.permutation(len(x))]
        elif mode == 1:
            y[:] = np.tile(y[:4], (len(x) // 4, 1, 1))
        else:
            left = rng.integers(0, len(x) - 4)
            y[left : left + 4] = y[left : left + 4][::-1]
            y[1::2] = y[1::2][::-1]
    else:
        if mode != 1:
            for k in (4, 6, 7):
                f[:, k] = np.roll(f[:, k], int(rng.choice([1, -1, 2, 3, -3])))
        if mode != 0:
            for k in (4, 6, 7):
                f[f[:, k] > 0, k] += int(rng.choice([1, -1, 6]))
    return y


def train():
    torch.set_num_threads(2)
    torch.manual_seed(129)
    rng = np.random.default_rng(129)
    corpus = [frames(Project.load(ROOT / str(i) / "track.bard"), 64) for i in range(50)]
    model = {}
    metrics = {}
    for j, name in enumerate(AXES):
        groups = [[], []]
        for i, song in enumerate(corpus):
            for size in (16, 32, 64):
                for start in range(0, 65 - size, 8):
                    x = song[start : start + size]
                    if (x[:, :, 0] > 0).sum() < 8:
                        continue
                    clean = features(x, j)
                    for mode in range(3):
                        bad = features(corrupt(x, j, rng, mode), j)
                        if not np.allclose(clean, bad):
                            groups[int(i >= 40)].append([clean, bad])
        train, test = (torch.tensor(np.array(g), dtype=torch.float32) for g in groups)
        center = train.mean((0, 1))
        scale = train.std((0, 1)).clamp_min(0.001)
        train, test = [((v - center) / scale).clamp(-4, 4) for v in (train, test)]
        net = nn.Sequential(nn.Linear(9, 12), nn.Tanh(), nn.Linear(12, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.02)
        for _ in range(450):
            batch = train[torch.randint(len(train), (96,))]
            good, bad = net(batch + 0.045 * torch.randn_like(batch)).squeeze(-1).unbind(1)
            loss = (
                nn.functional.softplus(bad - good).mean()
                + 0.055 * (good.square() + bad.square()).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            good, bad = net(test).squeeze(-1).unbind(1)
            metrics[name] = dict(
                train=len(train), test=len(test), pair_accuracy=float((good > bad).float().mean())
            )
            hidden = net[:2](train[:, 0])[:, :6]
            model[name] = dict(
                listener_center=hidden.mean(0).tolist(),
                listener_scale=(2 * hidden.std(0)).clamp_min(0.15).tolist(),
                center=center.tolist(),
                scale=scale.tolist(),
                w=net[0].weight.tolist(),
                b=net[0].bias.tolist(),
                out=net[2].weight[0].tolist(),
                bias=float(net[2].bias[0]),
            )
    MODEL.write_text(json.dumps(model, separators=(",", ":")), encoding="utf8")
    print(metrics)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    if parser.parse_args().generate:
        generate()
    else:
        train()
