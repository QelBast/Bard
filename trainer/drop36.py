"""Train bar-level probabilities on marked drops in original Bard projects."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from bard.drop36 import features, load


def examples(doc):
    bar = doc["ppq"] * 4
    tracks = doc["tracks"]
    marks = sorted((e["time"], e["text"]) for e in tracks[0]["events"] if e["type"] == "marker")
    marks.append((tracks[0]["end"], "End"))

    def positions(role):
        return {
            round(n["start"] * 16 / bar)
            for t in tracks
            if t.get("role") == role
            for n in t["notes"]
            if role != "drums" or n["pitch"] in (35, 36)
        }

    kicks, bass = positions("drums"), positions("bass")
    repeated = False
    for (tick, name), (end, _) in zip(marks, marks[1:]):
        if name.strip().lower() not in ("drop", "дроп"):
            continue
        count = (end - tick) // bar
        for i in range(min(count, 256)):
            pos = round(tick * 16 / bar) + i * 16
            hits = {j for j in range(16) if pos + j in kicks}
            y = [float(pos + j in bass) for j in range(16)]
            if any(y):
                yield features(hits, i, count, repeated), y
        repeated = True


def train(folder, out, epochs, device):
    torch.manual_seed(36)
    torch.set_num_threads(1)
    seen = set()
    data = []
    for path in sorted(folder.rglob("*.bard")):
        if path.is_symlink() or not path.is_file():
            continue
        raw = path.read_bytes()
        key = hashlib.sha256(raw).digest()
        if key in seen:
            continue
        rows = list(examples(json.loads(raw)))
        if rows:
            seen.add(key)
            data.extend(rows)
    if not data:
        raise ValueError("В проектах .bard нужны маркеры Drop и басовые ноты")
    x, y = [torch.tensor(k, dtype=torch.float32, device=device) for k in zip(*data)]
    model = torch.nn.Sequential(
        torch.nn.Linear(22, 24), torch.nn.Tanh(), torch.nn.Linear(24, 16)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.028)
    print(f"projects={len(seen)} bars={len(data)}")
    for epoch in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(x + 0.04 * torch.randn_like(x)), 0.93 * y + 0.035
        )
        loss.backward()
        opt.step()
        print(f"epoch={epoch + 1} train_nll={loss.item():.6f}")
    obj = dict(schema="bard.drop/1", bars=len(data), files=len(seen))
    for k, p in zip("wbvc", model.parameters(), strict=True):
        obj[k] = p.detach().cpu().numpy().T.astype(float).round(6).tolist()
    out.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    load(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=64)
    a = p.parse_args()
    train(a.dataset, a.out, a.epochs, a.device)
