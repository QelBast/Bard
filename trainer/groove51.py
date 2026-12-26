"""Learn drum onset probabilities and timing from independent MIDI projects. Split by content before batching."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.core import read_midi
from bard.groove51 import KEYS, SCHEMA, WIDTH, features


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
            if any(
                e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
                for t in song.tracks
                for e in t.events
            ):
                continue
            bars = {}
            for t in song.tracks:
                low = any(k in t.name.lower() for k in ("808", "bass", "бас", "sub"))
                for n in t.notes:
                    if n.channel == 9:
                        part = (
                            0
                            if n.pitch in (42, 44, 46)
                            else 1
                            if n.pitch in (37, 38, 39, 40)
                            else 2
                            if n.pitch in (35, 36)
                            else None
                        )
                    else:
                        part = 3 if low else None
                    if part is None:
                        continue
                    pos = n.start * 12 / song.ppq
                    bar, step = divmod(round(pos), 48)
                    bars.setdefault(bar, [{}, {}, {}, {}])[part][step] = 2 * (pos - round(pos))
            rows = []
            for bar, (hat, snare, kick, bass) in sorted(bars.items()):
                if not (hat and snare and kick):
                    continue
                y = np.zeros((48, 4), dtype="f")
                for i, hits in enumerate((hat, snare)):
                    for step, offset in hits.items():
                        y[step, i] = 1
                        y[step, i + 2] = offset
                rows.append((features(genre, bar, kick, bass), y))
            digest = hashlib.sha256(
                b"".join(x[:, 4:].tobytes() + y.tobytes() for x, y in rows)
            ).digest()
            if len(rows) < 4 or digest in seen:
                continue
            seen.add(digest)
            songs.append((digest, rows))
        if len(songs) < 2:
            raise ValueError(
                f"{genre}: нужны два разных MIDI 4/4 с хэтом, малым и бочкой (4 совместных такта)"
            )
        cut = max(1, len(songs) // 5)
        for i, (_, rows) in enumerate(sorted(songs)):
            (valid if i < cut else train).extend(rows)
        counts[genre] = [len(songs) - cut, cut]
    return train, valid, counts


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(51)
    torch.set_num_threads(2)
    train_rows, valid, counts = dataset(root)

    def tensors(rows):
        x, y = zip(*rows)
        return tuple(torch.tensor(np.concatenate(a), device=device) for a in (x, y))

    x, y = tensors(train_rows)
    vx, vy = tensors(valid)
    model = nn.Sequential(nn.Linear(WIDTH, 32), nn.Tanh(), nn.Linear(32, 4)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    best = float("inf")
    for epoch in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(4096):
            optimizer.zero_grad()
            pred = model(x[idx])
            hits = y[idx, :2]
            loss = (
                nn.functional.binary_cross_entropy_with_logits(pred[:, :2], hits)
                + ((pred[:, 2:] - y[idx, 2:]).square() * hits).mean()
            )
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred = model(vx)
            error = (pred[:, :2].sigmoid() - vy[:, :2]).square().mean().item()
            if error < best:
                best = error
                metrics = dict(
                    epoch=epoch + 1,
                    brier=best,
                    baseline=(vy[:, :2] - y[:, :2].mean(0)).square().mean().item(),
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
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs)
