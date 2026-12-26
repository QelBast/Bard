"""Train on synthetic timbre rules, then optionally tune from saved user projects."""

import json
from pathlib import Path

import numpy as np
import torch

from bard.bass import VOICES, default_net, features, validate
from bard.core import Project


def fit(rows, epochs, device, initial=None):
    torch.manual_seed(29)
    torch.set_num_threads(1)
    model = torch.nn.Sequential(torch.nn.Linear(9, 16), torch.nn.Tanh(), torch.nn.Linear(16, 7)).to(
        device
    )
    if initial:
        with torch.no_grad():
            for param, value in zip(model.parameters(), validate(initial), strict=True):
                param.copy_(torch.as_tensor(value.T, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=0.01 if initial else 0.045)
    x, y = [torch.tensor(np.array(a), device=device, dtype=torch.float32) for a in zip(*rows)]
    for _ in range(epochs):
        pred = model(x)
        loss = (
            torch.nn.functional.cross_entropy(pred[:, :5], y[:, 0].long())
            + 4 * (pred[:, 5:].sigmoid() - y[:, 1:]).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    weights = [p.detach().cpu().numpy().T.round(6).tolist() for p in model.parameters()]
    validate(weights)
    return weights


def synthetic():
    rng = np.random.default_rng(29)
    rows = []
    for i in range(5):
        for _ in range(500):
            density, gate, energy = rng.random(3)
            drop = int(rng.integers(2))
            x = [int(i == j) for j in range(5)] + [density, gate, energy, drop]
            motion = 0.06 + 0.21 * density + 0.17 * drop + [0.32, 0.4, 0.12, 0.24, 0.06][i]
            drive = 0.06 + 0.17 * energy + 0.13 * drop + [0.06, 0.42, 0.3, 0.28, 0][i]
            rows.append((x, [i, motion, drive]))
    return fit(rows, 160, "cpu")


def examples(path, key):
    data = json.loads(path.read_text(encoding="utf8"))
    song = Project.load(path)
    if (data.get("hook_composer") or {}).get("genre") not in (key, None):
        return []
    if song.ppq != 480:
        return []
    markers = sorted((e["time"], e["text"]) for e in song.tracks[0].events if e["type"] == "marker")
    rows = []
    for i, track in enumerate(song.tracks):
        preset = data.get("studio_mix", {}).get(str(i), {}).get("instrument")
        if track.role != "bass" or preset not in VOICES:
            continue
        curves = data["tracks"][i].get("curves", {})
        bins = {}
        for n in track.notes:
            bins.setdefault(n.start // 1920, []).append(n)
        for bar, notes in sorted(bins.items())[:256]:
            tick = bar * 1920
            drop = next((s == "Drop" for t, s in reversed(markers) if t <= tick), False)
            y = [VOICES.index(preset)]
            for name in ("motion", "drive"):
                points = sorted((p["tick"], p["value"]) for p in curves.get(name, []))
                value = np.interp(tick, *zip(*points)) if points else 0.5
                if not 0 <= value <= 1:
                    raise ValueError("Invalid automation")
                y.append(value)
            rows.append((features(key, notes, drop), y))
    return rows


def personalize(rows, epochs, device):
    return fit(rows, min(epochs, 100), device, default_net())


if __name__ == "__main__":
    Path("bard/bass29.json").write_text(json.dumps(synthetic()), encoding="utf8")
