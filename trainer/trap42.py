"""Train every parameter of the Trap next-bar network from labelled MIDI."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bard.core import read_midi
from bard.trap42 import KEYS, SCHEMA, SIZES, features


def examples(path, key):
    song = read_midi(path)
    bars = {}
    for t in song.tracks:
        if any(
            e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
            for e in t.events
        ):
            raise ValueError("Нужен размер 4/4")
        bass = any(s in t.name.lower() for s in ("bass", "808", "sub", "бас"))
        lead = any(s in t.name.lower() for s in ("lead", "melody", "лид", "мелод", "riff", "рифф"))
        for n in t.notes:
            if n.channel == 9:
                i = (
                    0
                    if n.pitch in (35, 36)
                    else 1
                    if n.pitch in (37, 38, 39, 40)
                    else 2
                    if n.pitch in (42, 44, 46)
                    else 3
                )
            elif bass or lead:
                i = 4 if bass else 5
            else:
                continue
            bar, j = divmod(
                round(n.start * 12 / song.ppq / (3 if i == 5 else 1)) * (3 if i == 5 else 1), 48
            )
            bars.setdefault(bar, {}).setdefault(i, {})[j] = n.pitch
    rows = []
    prev = np.zeros((6, 48))
    last = -1
    for b, tracks in sorted(bars.items()):
        if not all(i in tracks for i in (0, 4, 5)):
            continue
        if b != last + 1:
            prev.fill(0)
        last = b
        y = np.zeros_like(prev)
        for i, hits in tracks.items():
            y[i, list(hits)] = 1
        tones = np.full(16, -100)
        root = tracks[4][min(tracks[4])]
        for j, pitch in tracks[5].items():
            tones[j // 3] = (pitch - root) % 12
        rows.append((features(key, b, b % 16 >= 8, prev), y.flatten().astype("f"), tones))
        prev = y
    if not rows:
        raise ValueError("Нет совместных тактов ударных, баса и лида")
    return rows


def dataset(root, transform=None):
    train, valid, seen, counts = [], [], set(), {}
    for key in KEYS:
        songs = []
        for p in sorted((root / key).rglob("*")):
            if p.suffix.lower() not in (".mid", ".midi"):
                continue
            try:
                rows = examples(p, key)
            except (ValueError, EOFError, OSError, KeyError) as exc:
                print("Пропуск", p.name, exc)
                continue
            digest = hashlib.sha256(
                b"".join(y.tobytes() + z.tobytes() for _, y, z in rows)
            ).digest()
            if digest in seen:
                continue
            seen.add(digest)
            songs.append((digest, transform(rows, key) if transform else rows))
        if len(songs) < 2:
            raise ValueError(f"{key}: нужны минимум два разных MIDI с каналом 10, Bass и Lead")
        split = max(1, len(songs) // 5)
        for j, (_, rows) in enumerate(sorted(songs)):
            (valid if j < split else train).extend(rows)
        counts[key] = dict(train=len(songs) - split, validation=split)
    return train, valid, counts


def train(root, out, device, epochs):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if not 1 <= epochs <= 2000:
        raise ValueError("1..2000 эпох")
    a, b, counts = dataset(root)
    print(counts, len(a), len(b), flush=True)

    def tensors(rows):
        return tuple(torch.as_tensor(np.stack(v), device=device) for v in zip(*rows))

    x, y, z = tensors(a)
    vx, vy, vz = tensors(b)
    net = nn.Sequential(
        nn.Linear(SIZES[0], 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 480)
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    def loss(pred, y, z):
        return nn.functional.binary_cross_entropy_with_logits(
            pred[:, :288], y
        ) + 0.09 * nn.functional.cross_entropy(pred[:, 288:].reshape(-1, 12), z.flatten().long())

    best = float("inf")
    stats = dict(songs=counts, train_bars=len(a), validation_bars=len(b), device=device)
    for epoch in range(epochs + 1):
        if epoch:
            for idx in torch.randperm(len(a), device=device).split(256):
                opt.zero_grad()
                value = loss(net(x[idx]), y[idx], z[idx])
                value.backward()
                opt.step()
        with torch.no_grad():
            pred = net(vx)
            score = loss(pred, vy, vz).item()
            if not epoch:
                stats["initial_loss"] = score
            if score < best:
                best = score
                hits = pred[:, :288] > 0
                stats.update(
                    epoch=epoch,
                    loss=score,
                    onset_f1=float(2 * (hits * vy).sum() / (hits.sum() + vy.sum())),
                )
                layers = [
                    [t.detach().cpu().numpy().copy() for t in layer.parameters()]
                    for layer in net
                    if isinstance(layer, nn.Linear)
                ]
        if epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs} val_loss={score:.7f}", flush=True)
    data = dict(
        schema=SCHEMA,
        genres=KEYS,
        layers=[[[*np.round(t.astype(float), 6).tolist()] for t in pair] for pair in layers],
        metrics=stats,
    )
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    train(args.dataset, args.out, args.device, args.epochs)
