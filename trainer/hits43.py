"""Train a compact three-band percussion onset detector from isolated CC0 hits."""

import argparse
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.drums37 import hit
from bard.transcribe43 import RATE, spectra


def bank(root):
    sounds = [[], [], []]
    for p in sorted(root.rglob("*.wav")):
        name = p.parent.name
        lane = (
            0
            if "kick" in name
            else 1
            if "snare" in name or "clap" in name
            else 2
            if "hihat" in name
            else None
        )
        if lane is None:
            continue
        with wave.open(str(p), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
                raise ValueError(p)
            x = np.frombuffer(f.readframes(RATE), "<i2").astype(float)
        if np.max(abs(x)) == 0:
            continue
        x = x / np.max(abs(x))
        sounds[lane].append(x[np.argmax(abs(x) > 0.08) :])
    if not all(sounds):
        raise ValueError("Нужны kick, snare, hihat")
    print([len(v) for v in sounds], flush=True)
    for i in range(3):
        for k in ("trap", "brostep", "dark-trap", "trap-metal"):
            sounds[i].extend([hit(k, i, j, "auto")[::2] for j in range(5)])
    return sounds


def examples(sounds, rng):
    x = np.zeros(RATE * 8)
    target = np.zeros((len(x) // 220 + 1, 3), dtype="f")
    step = round(RATE * 15 / rng.uniform(90, 180))
    kit = [row[rng.integers(len(row))] for row in sounds]
    for start in range(0, len(x) - step, step):
        for i in range(5):
            if rng.random() > [0.28, 0.16, 0.52, 0.22, 0.38][i]:
                continue
            a = max(0, start + int(rng.normal(0, 58)))
            if i < 3:
                signal = kit[i]
                signal = np.interp(
                    np.arange(0, len(signal), rng.uniform(0.78, 1.27)),
                    np.arange(len(signal)),
                    signal,
                )
                j = round(a / 220)
                target[max(0, j - 1) : j + 2, i] = 1
            else:
                t = np.arange(step * rng.integers(1, 6)) / RATE
                hz = rng.uniform(36, 110) if i == 3 else rng.uniform(180, 980)
                phase = 2 * np.pi * (t * hz + rng.uniform(0, 2) * (1 - np.exp(-60 * t)))
                signal = (
                    np.tanh(rng.uniform(0.7, 3) * np.sin(phase) + 0.34 * np.sin(3 * phase))
                    * np.exp(-3 * t)
                    * np.clip((t[-1] - t) * 45, 0, 1)
                )
            b = min(a + len(signal), len(x))
            x[a:b] += signal[: b - a] * rng.uniform(0.28, 1) * [1, 0.72, 0.39, 0.68, 0.43][i]
    x = np.tanh(x * rng.uniform(0.65, 1.8))
    return spectra(x), target


def train(root, out, epochs, device):
    rng = np.random.default_rng(43)
    torch.manual_seed(43)
    torch.set_num_threads(2)
    sounds = bank(root)
    x, y = (
        torch.tensor(np.concatenate(v), device=device)
        for v in zip(*(examples(sounds, rng) for _ in range(240)))
    )
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.full((3,), 3.0, device=device))
    best = float("inf")
    n = len(x) * 9 // 10
    for e in range(epochs):
        for j in torch.randperm(n, device=device).split(512):
            opt.zero_grad()
            loss(model(x[j]), y[j]).backward()
            opt.step()
        with torch.no_grad():
            value = loss(model(x[n:]), y[n:]).item()
            if value < best:
                best = value
                np.savez(
                    out,
                    **{
                        f"{'wb'[i % 2]}{i // 2}": p.detach().cpu().numpy()
                        for i, p in enumerate(model.parameters())
                    },
                )
            print(f"Epoch {e + 1} val_loss={value:.6f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    train(a.dataset, a.out, a.epochs, a.device)
