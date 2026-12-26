"""Learn bass gates from independent MIDI projects. Split by content before batching."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from bard.core import read_midi
from bard.punch50 import KEYS, SCHEMA, context


def dataset(root):
    seen = set()
    train, valid = [], []
    counts = {}
    for genre in KEYS:
        songs = []
        for path in sorted((root / genre).rglob("*")):
            if path.suffix.lower() not in (".mid", ".midi"):
                continue
            song = read_midi(path)
            kick = {
                n.start
                for t in song.tracks
                for n in t.notes
                if n.channel == 9 and n.pitch in (35, 36)
            }
            bass = sorted(
                n
                for t in song.tracks
                if any(k in t.name.lower() for k in ("808", "bass", "бас", "sub"))
                for n in t.notes
                if n.channel != 9
            )
            if not kick or any(
                e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
                for t in song.tracks
                for e in t.events
            ):
                continue
            rows = [
                (x, min(1, (n.end - n.start) / gap))
                for n, x, gap in context(bass, kick, genre, song.ppq)
            ]
            digest = hashlib.sha256(json.dumps([(x[4:], y) for x, y in rows]).encode()).digest()
            if len(rows) < 4 or digest in seen:
                continue
            seen.add(digest)
            songs.append((digest, rows))
        if len(songs) < 2:
            raise ValueError(f"{genre}: нужны два разных MIDI 4/4 с басом и бочкой")
        cut = max(1, len(songs) // 5)
        for i, (_, rows) in enumerate(sorted(songs)):
            (valid if i < cut else train).extend(rows)
        counts[genre] = [len(songs) - cut, cut]
    return train, valid, counts


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(50)
    torch.set_num_threads(2)
    train_rows, valid, counts = dataset(root)

    def tensors(rows):
        x, y = zip(*rows)
        return torch.tensor(x, device=device), torch.tensor(y, device=device, dtype=torch.float32)[
            :, None
        ]

    x, y = tensors(train_rows)
    vx, vy = tensors(valid)
    model = nn.Sequential(nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 1), nn.Sigmoid()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    best = float("inf")
    for epoch in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(512):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x[idx]), y[idx]).backward()
            optimizer.step()
        with torch.no_grad():
            error = (model(vx) - vy).abs().mean().item()
            if error < best:
                best = error
                metrics = dict(
                    epoch=epoch + 1,
                    mae=best,
                    baseline=(vy - y.median()).abs().mean().item(),
                    train=len(x),
                    validation=len(vx),
                    songs=counts,
                )
                weights = [p.cpu().tolist() for p in model.parameters()]
        if epoch % 5 == 0:
            print(epoch + 1, best, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(schema=SCHEMA, weights=weights, metrics=metrics)), encoding="utf8"
    )
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs)
