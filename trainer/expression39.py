"""Fit velocity, glide likelihood and release expression from monophonic leads."""

import argparse
import hashlib
import json
from bisect import bisect_right
from pathlib import Path

import torch

from bard.core import read
from bard.expression39 import features, load


def examples(path, bootstrap):
    project = read(path)
    raw = json.loads(path.read_text(encoding="utf8")) if path.suffix.lower() == ".bard" else {}
    for j, t in enumerate(project.tracks):
        if raw and t.role != "lead":
            continue
        notes = sorted(t.notes)
        if (
            not notes
            or any(n.channel != notes[0].channel or n.channel == 9 for n in notes)
            or any(a.end > b.start for a, b in zip(notes, notes[1:]))
        ):
            continue
        curves = raw.get("tracks", [])[j].get("curves", {}) if raw else {}
        bends = {e["time"]: abs(e["pitch"]) / 8192 for e in t.events if e["type"] == "pitchwheel"}
        cc = {e["time"]: e["value"] / 127 for e in t.events if e.get("control") == 11}
        bends.update({p["tick"]: abs(p["value"] - 0.5) * 2 for p in curves.get("bend39", [])})
        cc.update({p["tick"]: p["value"] for p in curves.get("expression39", [])})
        bend_ticks, cc_ticks = sorted(bends), sorted(cc)

        def latest(values, ticks, tick, default):
            index = bisect_right(ticks, tick) - 1
            return values[ticks[index]] if index >= 0 else default

        for i, n in enumerate(notes):
            x = features(notes, i, project.ppq)
            dur, down, beat, gap, after, step, up, same = x
            slide = (
                0.04 if gap > 0.14 or same else min(1, 0.53 + 0.32 * dur + 0.14 * up - 0.18 * step)
            )
            fall = min(0.95, 0.22 + 0.5 * after + 0.22 * (1 - dur))
            velocity = n.velocity / 127
            if bootstrap:
                velocity = min(
                    0.99, 0.55 + 0.17 * beat + 0.12 * down + 0.12 * gap + 0.05 * up + 0.05 * dur
                )
            if bends:
                slide = min(1, latest(bends, bend_ticks, n.start, 0) * 1.8)
            if cc:
                fall = min(1, (1 - latest(cc, cc_ticks, max(n.start, n.end - 2), 1)) / 0.78)
            yield x, [velocity, slide, fall]


def train(folder, out, epochs, device, bootstrap=False):
    torch.manual_seed(39)
    torch.set_num_threads(2)
    seen = set()
    data = []
    for p in sorted(folder.rglob("*")):
        if p.is_symlink() or p.suffix.lower() not in (".bard", ".mid", ".midi") or not p.is_file():
            continue
        key = hashlib.sha256(p.read_bytes()).digest()
        if key in seen:
            continue
        rows = list(examples(p, bootstrap))
        if rows:
            seen.add(key)
            data.extend(rows)
    if not data:
        raise ValueError("Нужен одноголосный лид .bard или MIDI без ударных")
    x, y = [torch.tensor(k, dtype=torch.float32, device=device) for k in zip(*data)]
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3), torch.nn.Sigmoid()
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)
    for epoch in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(256):
            loss = (model(x[idx]) - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch={epoch + 1} train_mse={loss.item():.6f}")
    print(f"files={len(seen)} notes={len(data)}")
    obj = dict(schema="bard.expression/1", notes=len(data), files=len(seen))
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
    p.add_argument("--bootstrap", action="store_true")
    a = p.parse_args()
    train(a.dataset, a.out, a.epochs, a.device, a.bootstrap)
