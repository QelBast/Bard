"""Learn recurrence and density over sequences of four-bar blocks."""

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import Project


# Recurrence classes: new, adjacent, near (2-4), distant (5+ blocks).
def lag_class(distance):
    return 0 if not distance else 1 if distance == 1 else 2 if distance <= 4 else 3


def signature(notes, left, right):
    """Transposition-independent melodic motion and onset grid on the first two bars."""
    events = [n for n in notes if left <= n.start < right]
    if len(events) < 4:
        return set()
    return {
        (
            round(32 * (b.start - left) / (right - left)),
            int(np.sign(b.pitch - a.pitch)),
            min(5, abs(b.pitch - a.pitch)),
        )
        for a, b in zip(events, events[1:])
    }


def describe(project):
    bars = project.bars()
    tracks = [sorted(t.notes) for t in project.tracks if t.notes]
    history = []
    data = []
    for i in range(0, len(bars) - 4, 4):
        sig = signature(tracks[0], bars[i], bars[i + 2])
        match = 0
        if len(sig) >= 3:
            similarity, lag = max(
                (
                    (2 * len(sig & prev) / (len(sig) + len(prev)), len(history) - j)
                    for j, prev in enumerate(history)
                ),
                default=(0, 0),
            )
            if similarity >= 0.55:
                match = lag
        history.append(sig)
        count = sum(bars[i] <= n.start < bars[i + 4] for t in tracks for n in t)
        data.append((lag_class(match), count))
    return data


def sequences(root):
    groups = {"train": [], "validation": []}
    for rec in json.loads((root / "manifest.json").read_text(encoding="utf8")):
        if rec.get("approved") and rec["split"] in groups and "research" in rec["profiles"]:
            seq = describe(Project.load(root / rec["path"]))
            if len(seq) >= 3:
                groups[rec["split"]].append(seq)
    encoded = {}
    for split, seqs in groups.items():
        encoded[split] = []
        for seq in seqs:
            thresholds = np.quantile([n for _, n in seq], [0.33, 0.67])
            encoded[split].append([(r, bisect_right(thresholds, n)) for r, n in seq])
    return encoded


class FormNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.recall = nn.Embedding(5, 8)
        self.energy = nn.Embedding(4, 8)
        self.gru = nn.GRU(17, 32, batch_first=True)
        self.head = nn.Linear(32, 7)

    def forward(self, previous, progress, state=None):
        x = torch.cat(
            [
                self.recall(previous[:, :, 0]),
                self.energy(previous[:, :, 1]),
                progress.unsqueeze(-1),
            ],
            -1,
        )
        h, state = self.gru(x, state)
        return self.head(h).split([4, 3], -1), state


def batch(seqs):
    pad = nn.utils.rnn.pad_sequence
    return (
        pad([torch.tensor([(4, 3)] + s[:-1]) for s in seqs], batch_first=True),
        pad([torch.linspace(0, 1, len(s)) for s in seqs], batch_first=True),
        pad([torch.tensor(s) for s in seqs], batch_first=True, padding_value=-100),
    )


def loss(logits, y):
    return torch.stack(
        [F.cross_entropy(z.transpose(1, 2), y[:, :, j]) for j, z in enumerate(logits)]
    )


def train(root, out):
    torch.manual_seed(71)
    torch.set_num_threads(2)
    groups = sequences(root)
    x, p, y = batch(groups["train"])
    vx, vp, vy = batch(groups["validation"])
    priors = []
    for j, size in enumerate([4, 3]):
        v = y[:, :, j]
        counts = v[v >= 0].bincount(minlength=size) + 1
        priors.append(counts.float().log().expand(*vx.shape[:2], -1))
    report = dict(
        movements={k: len(v) for k, v in groups.items()},
        blocks={k: sum(map(len, v)) for k, v in groups.items()},
        train_classes=(y[:, :, 0][y[:, :, 0] >= 0].bincount(minlength=4)).tolist(),
        baseline=loss(priors, vy).tolist(),
    )
    net = FormNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    best = float("inf")
    for epoch in range(1, 81):
        opt.zero_grad()
        score = loss(net(x, p)[0], y).mean()
        score.backward()
        opt.step()
        with torch.no_grad():
            val = loss(net(vx, vp)[0], vy)
            if val.mean().item() < best:
                best = val.mean().item()
                weights = {k: v.clone() for k, v in net.state_dict().items()}
                report.update(epoch=epoch, validation=val.tolist())
    print(report)
    with out.open("xb") as f:
        torch.save(dict(weights=weights, profile="research", report=report), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    train(**vars(parser.parse_args()))
