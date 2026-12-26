"""Train a compact two-head one-shot classifier on procedural and local hits."""

import argparse
import json
from pathlib import Path
from wave import Error as WaveError

import numpy as np
import torch
from torch import nn

from bard.sample48 import KEYS, ROLES, features, original, read_wave


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(48)
    torch.set_num_threads(2)
    rows = []
    valid = []
    skipped = []
    seen = set()
    for g in range(4):
        for i in range(4):
            for seed in range(40):
                x = features(original(g, i, seed))
                (valid if seed >= 32 else rows).append((x, g, i))
    if root:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.is_symlink() or p.suffix.lower() != ".wav":
                continue
            rel = p.relative_to(root)
            try:
                g = KEYS.index(rel.parts[0])
                i = ROLES.index(rel.parts[1])
                x = features(read_wave(p))
                fingerprint = x.round(5).tobytes()
                if fingerprint in seen:
                    raise ValueError("Дубль")
                seen.add(fingerprint)
                rows.extend([(x, g, i)] * 4)
            except (ValueError, IndexError, OSError, EOFError, WaveError) as exc:
                skipped.append([str(rel), str(exc)])
        if not seen:
            raise ValueError("Нет пригодных WAV в папках жанр/роль")

    def tensors(data):
        return [torch.as_tensor(np.stack(v), device=device) for v in zip(*data)]

    x, g, i = tensors(rows)
    a, b, c = tensors(valid)
    net = nn.Sequential(nn.Linear(27, 48), nn.Tanh(), nn.Linear(48, 8)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    best = float("inf")

    def loss(p, g, i):
        return nn.functional.cross_entropy(p[:, :4], i) + nn.functional.cross_entropy(p[:, 4:], g)

    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x), device=device).split(64):
            opt.zero_grad()
            loss(net(x[idx]), g[idx], i[idx]).backward()
            opt.step()
        with torch.no_grad():
            p = net(a)
            val = loss(p, b, c).item()
            if val < best:
                best = val
                stats = dict(
                    epoch=epoch,
                    valid=len(a),
                    custom=len(seen),
                    role=float((p[:, :4].argmax(1) == c).float().mean()),
                    genre=float((p[:, 4:].argmax(1) == b).float().mean()),
                )
                weights = [t.cpu().tolist() for t in net.parameters()]
        if epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs} val_loss={val:.7f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "samples-report.json").write_text(
        json.dumps(dict(metrics=stats, skipped=skipped), ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    out.write_text(
        json.dumps(
            dict(format="bard.samples/1", weights=weights, metrics=stats), separators=(",", ":")
        ),
        encoding="utf8",
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=70)
    args = parser.parse_args()
    train(args.dataset, args.out, args.device, args.epochs)
