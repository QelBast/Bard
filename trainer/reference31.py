"""Calibrate the Producer and learn section probabilities from matched Bard renders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bard.reference31 import DEFAULT, LABELS, N, context, predict, read_sources

from .producer import fit


def labels(path, duration):
    sidecar = path.with_suffix(".bard")
    if not sidecar.exists():
        return None
    d = json.loads(sidecar.read_text(encoding="utf8"))
    conductor = d["tracks"][0]
    tempos = [e["tempo"] for e in conductor["events"] if e["type"] == "set_tempo"]
    if len(tempos) != 1 or abs(conductor["end"] * tempos[0] / d["ppq"] / 1e6 - duration) > 0.25:
        raise ValueError(f"{path.name} · проверьте длительность полного рендера и темп")
    markers = sorted((e["time"], e["text"]) for e in conductor["events"] if e["type"] == "marker")
    if not markers:
        return None
    if markers[0][0] != 0 or any(v not in LABELS for _, v in markers):
        raise ValueError(f"{path.name} · неизвестная разметка")
    return np.array(
        [
            LABELS.index(
                next(v for t, v in reversed(markers) if t <= (i + 0.5) * conductor["end"] / N)
            )
            for i in range(N)
        ]
    )


def learn(pairs, epochs, device, initial=None):
    torch.manual_seed(31)
    torch.set_num_threads(1)
    net = torch.nn.Sequential(torch.nn.Linear(24, 24), torch.nn.Tanh(), torch.nn.Linear(24, 7)).to(
        device
    )
    if initial:
        with torch.no_grad():
            for p, k in zip(net.parameters(), ("w", "b", "v", "c"), strict=True):
                p.copy_(torch.tensor(np.array(initial[k]).T, device=device))
    x = torch.tensor(
        np.concatenate([context(a) for a, _ in pairs]), dtype=torch.float32, device=device
    )
    y = torch.tensor(np.concatenate([b for _, b in pairs]), dtype=torch.long, device=device)
    opt = torch.optim.Adam(net.parameters(), lr=0.004 if initial else 0.025)
    for epoch in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(x + 0.025 * torch.randn_like(x)), y)
        loss.backward()
        opt.step()
        if epoch == epochs - 1:
            print(f"sections={len(y)} loss={loss.item():.5f}")
    return {
        k: v.detach().cpu().numpy().T.tolist()
        for k, v in zip(("w", "b", "v", "c"), net.parameters(), strict=True)
    }


def train(folder, out, epochs, device, bootstrap=False):
    torch.set_num_threads(1)
    torch.manual_seed(30)
    from bard.audio32 import ROLES, routed

    inputs = {}
    synth_files = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav" or path.is_symlink():
            continue
        parts = path.relative_to(folder).parts
        role = parts[0].lower() if len(parts) > 1 and parts[0].lower() in ROLES else "all"
        if len(parts) > 1 and parts[0].lower() in ("lead", "pad", "stab", "chords"):
            role = "pad"
            name = parts[0].lower()
            synth_files.setdefault("chords" if name == "stab" else name, []).append(path)
        inputs.setdefault(role, []).append((path, 1))
    if not inputs:
        raise ValueError("Нет WAV")
    groups = {role: read_sources(files) for role, files in inputs.items()}
    rows = [row for values in groups.values() for row in values]
    pairs = []
    for _, (x, _, _, duration), path in rows:
        y = labels(path, duration)
        if y is not None:
            pairs.append((x, y))
    if bootstrap:
        if not pairs:
            raise ValueError("No labels")
        for i, (x, y) in enumerate(pairs):
            model = learn(pairs[:i] + pairs[i + 1 :], epochs, device)
            print(f"held_out={i} correct={(predict(x, model).argmax(1) == y).sum()}/{N}")
        net = learn(pairs, epochs, device)
        out.write_text(json.dumps(net), encoding="utf8")
        return
    base = fit([item[2] for _, item, _ in rows], epochs, device)
    net = json.loads(DEFAULT.read_text())
    if pairs:
        net = learn(pairs, epochs, device, net)
    audit = []
    payload = routed(groups, net, base, audit)
    from .synth38 import attach as attach_synth
    from .timbre35 import attach

    attach_synth(payload, synth_files)
    attach(payload, [r[2] for r in groups.get("bass", [])])
    out.with_suffix(".analysis.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print("roles", {k: len(v) for k, v in groups.items()})
    details = payload["audio32"]
    print("BPM", details.get("bpm"), "Key", details.get("key"), "Chords", details.get("chords"))
    payload["paired"] = len(pairs)
    out.write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
    print(f"WAV={len(rows)}, paired={len(pairs)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--bootstrap", action="store_true")
    a = p.parse_args()
    train(a.dataset, a.out, a.epochs, a.device, a.bootstrap)
