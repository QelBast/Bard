"""Learn beat-level harmony, rhythm and phrase termination from four-voice scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .core import Project

TRIADS = [
    (r, (r + third) % 12, (r + fifth) % 12)
    for third, fifth in [(4, 7), (3, 7), (3, 6)]
    for r in range(12)
]
# Each voice uses a base-3 pattern of four sixteenths: silence, attack, hold.
SIZES = (36, 81, 81, 81, 81, 3)
NAMES = ("chord", "upper", "middle1", "middle2", "bass", "boundary")


def unpack(code):
    return [(code // 3**i) % 3 for i in range(4)]


def extract(project, ends):
    voices = [t.notes for t in project.tracks if t.notes]
    if len(voices) != 4:
        raise ValueError("Expected four voices")
    tonic = voices[-1][-1].pitch % 12
    length = max(round(n.end * 4 / project.ppq) for notes in voices for n in notes)
    beats = (length + 3) // 4
    frames = [[0] * 4 for _ in range(beats)]
    hist = [Counter() for _ in range(beats)]
    for v, notes in enumerate(voices):
        cells = [0] * (beats * 4)
        for n in notes:
            start = round(n.start * 4 / project.ppq)
            end = max(round(n.end * 4 / project.ppq), start + 1)
            for i in range(start, min(end, len(cells))):
                cells[i] = 1 if i == start else 2
                hist[i // 4][(n.pitch - tonic) % 12] += 1
        for i, x in enumerate(cells):
            frames[i // 4][v] += x * 3 ** (i % 4)
    boundaries = {max(0, (end - 1) // 4) for end in ends}
    result = []
    for i, h in enumerate(hist):
        chord = (
            max(range(36), key=lambda j: sum(h[p] for p in TRIADS[j]) + 0.05 * h[TRIADS[j][0]])
            if h
            else result[-1][0]
            if result
            else 0
        )
        result.append([chord, *frames[i], 2 if i == beats - 1 else int(i in boundaries)])
    return result


def inputs(events):
    previous = list(SIZES)
    age = 0
    for i, event in enumerate(events):
        yield [*previous, min(age, 47), min(i // 4, 63), i % 4]
        age = 0 if event[-1] else age + 1
        previous = event


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.tables = nn.ModuleList(
            nn.Embedding(n, 16) for n in [*(s + 1 for s in SIZES), 48, 64, 4]
        )
        self.rnn = nn.GRU(9 * 16, 128, num_layers=2, dropout=0.15, batch_first=True)
        self.output = nn.Linear(128, sum(SIZES))

    def forward(self, x, state=None):
        z = torch.cat([emb(x[:, :, i]) for i, emb in enumerate(self.tables)], -1)
        h, state = self.rnn(z, state)
        return self.output(h).split(SIZES, -1), state


def batch(sequences, device):
    pad = nn.utils.rnn.pad_sequence
    x = pad([torch.tensor(list(inputs(s))) for s in sequences], batch_first=True)
    y = pad([torch.tensor(s) for s in sequences], batch_first=True, padding_value=-100)
    return x.to(device), y.to(device)


def losses(pred, y):
    return torch.stack([F.cross_entropy(z.transpose(1, 2), y[:, :, i]) for i, z in enumerate(pred)])


def train(root, out, epochs, device):
    if epochs < 1 or out.exists():
        raise ValueError("Choose a new output path and positive epochs")
    records = json.loads((root / "dataset/report.json").read_text(encoding="utf8"))["files"]
    sets = {"train": [], "validation": []}
    for r in records:
        if r["status"] == "accepted" and r["split"] in sets and "phrase_ends" in r:
            sets[r["split"]].append(extract(Project.load(root / r["path"]), r["phrase_ends"]))
    torch.manual_seed(19)
    torch.set_num_threads(3)
    model = Planner().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x, y = batch(sets["train"], device)
    vx, vy = batch(sets["validation"], device)
    prior = []
    for i, n in enumerate(SIZES):
        values = y[:, :, i]
        counts = values[values >= 0].bincount(minlength=n).float() + 1
        prior.append(
            F.nll_loss(
                (counts / counts.sum()).log().expand(vy.numel() // 6, -1), vy[:, :, i].flatten()
            ).item()
        )
    report = dict(
        samples={k: len(v) for k, v in sets.items()}, baseline=dict(zip(NAMES, prior)), epochs=[]
    )
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(x), device=device).split(24):
            optimizer.zero_grad(set_to_none=True)
            loss = losses(model(x[ids])[0], y[ids]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            metrics = losses(model(vx)[0], vy)
            report["epochs"].append(dict(zip(NAMES, metrics.tolist())))
            if metrics.mean().item() < best:
                best = metrics.mean().item()
                report["best_epoch"] = epoch
                weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        report["samples"],
        report["baseline"],
        report["best_epoch"],
        report["epochs"][report["best_epoch"] - 1],
    )
    with out.open("xb") as f:
        torch.save(dict(weights=weights, profile="research", report=report), f)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(**vars(p.parse_args()))
