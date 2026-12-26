"""Conditional variational synthesis of single-cycle harmonic amplitudes."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.timbre52 import ROLES, SCHEMA


def cycle(path):
    with wave.open(str(path)) as f:
        if f.getsampwidth() != 2 or f.getnchannels() != 1 or not 64 <= f.getnframes() <= 8192:
            raise ValueError(f"{path.name}: нужен один период WAV mono PCM16, 64–8192 отсчётов")
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    h = abs(np.fft.rfft(x))[1:18]
    if h[0] < 1 or h[0] < 0.05 * h.max():
        raise ValueError(f"{path.name}: нет основной частоты")
    return np.clip(h[1:] / h[0], 0, 1)


def bank(root):
    rng = np.random.default_rng(52)
    train = []
    valid = []
    custom = 0
    for j, role in enumerate(ROLES):
        h = np.arange(2, 18)
        slope, even, formant = [
            (0.94, 0.75, 4),
            (1.25, 0.43, 3),
            (0.62, 0.9, 6),
            (1.48, 0.74, 3),
            (0.83, 0.25, 5),
        ][j]
        for i in range(800):
            p = rng.uniform(0.12, 0.49)
            y = (
                (0.22 + 0.78 * abs(np.sin(h * np.pi * p)))
                * np.where(h % 2, 1, even)
                / h ** (slope + rng.uniform(-0.48, 0.48))
            )
            y *= 1 + rng.uniform(0.2, 3) * np.exp(
                -(((h - formant - rng.normal()) / rng.uniform(0.55, 2)) ** 2)
            )
            (valid if i % 5 == 0 else train).append((j, y.clip(0, 1)))
        if root:
            paths = sorted((root / role).glob("*.wav"))
            if len(paths) > 128:
                raise ValueError("До 128 WAV на партию")
            for path in paths:
                train.extend([(j, cycle(path))] * max(4, 640 // len(paths)))
                custom += 1
    if root and not custom:
        raise ValueError("Добавьте WAV в lead, arp, chords, pad или counter")
    return train, valid, custom


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(52)
    torch.set_num_threads(2)
    train_rows, valid, count = bank(root)

    def tensors(rows):
        j, x = zip(*rows)
        return torch.tensor(np.sqrt(np.stack(x)), device=device, dtype=torch.float32), torch.eye(
            5, device=device
        )[list(j)]

    x, c = tensors(train_rows)
    vx, vc = tensors(valid)
    enc = nn.Sequential(nn.Linear(21, 48), nn.SiLU(), nn.Linear(48, 12)).to(device)
    dec = nn.Sequential(nn.Linear(11, 48), nn.Tanh(), nn.Linear(48, 16), nn.Sigmoid()).to(device)
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters()], lr=0.006)
    best = float("inf")
    for epoch in range(epochs):
        for ix in torch.randperm(len(x), device=device).split(128):
            m, s = enc(torch.cat([x[ix], c[ix]], 1)).chunk(2, 1)
            s = s.clamp(-8, 4)
            z = m + torch.randn_like(m) * torch.exp(0.5 * s)
            recon = dec(torch.cat([z, c[ix]], 1))
            loss = (recon - x[ix]).square().sum(1).mean() + 0.002 * (
                m.square() + s.exp() - 1 - s
            ).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu = enc(torch.cat([vx, vc], 1))[:, :6]
            pred = dec(torch.cat([mu, vc], 1)).square()
            err = (pred - vx.square()).abs().mean().item()
            if err < best:
                best = err
                metrics = dict(
                    epoch=epoch + 1, mae=err, custom=count, validation=len(vx), train=len(x)
                )
                weights = [p.cpu().tolist() for p in dec.parameters()]
        if epoch % 10 == 0:
            print(epoch + 1, best, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(schema=SCHEMA, metrics=metrics, weights=weights)), encoding="utf8"
    )
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs)
