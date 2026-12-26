"""Learn section order and lengths from functional annotations only."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from bisect import bisect_left
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .groove import SECTIONS

START = len(SECTIONS)
BINS = 12
LABELS = {
    "Intro": "intro altintro",
    "Verse": "verse",
    "Chorus": "chorus postchorus refrain hook",
    "Build": "prechorus buildup transition",
    "Drop": "drop",
    "Breakdown": "bridge breakdown cooldown inst instrumental solo break interlude",
    "Outro": "outro altoutro",
}
IDS = {label: SECTIONS.index(key) for key, labels in LABELS.items() for label in labels.split()}


def normalize(parts):
    merged = []
    for name, bars in parts:
        kind = IDS.get(re.sub("[^a-z]", "", name.lower()))
        if kind is None or bars <= 0:
            continue
        if merged and merged[-1][0] == kind:
            merged[-1][1] += bars
        else:
            merged.append([kind, bars])
    return [(k, min(BINS, max(1, int(n / 4 + 0.5)))) for k, n in merged]


def corpus(root):
    for song in json.loads((root / "segments.json").read_text(encoding="utf8")):
        seq = normalize(
            (s["name"], (s["end"] - s["start"]) * song["average_bpm"] / 240)
            for s in song["sections"]
        )
        yield min(2, song["fold"]), 0, seq
    with zipfile.ZipFile(root / "harmonix.zip") as z:
        base = z.namelist()[0] + "dataset/"
        for song in csv.DictReader(io.StringIO(z.read(base + "metadata.csv").decode())):

            def lines(folder):
                return [
                    line.split()
                    for line in z.read(base + folder + "/" + song["File"] + ".txt")
                    .decode()
                    .splitlines()
                    if line.strip()
                ]

            beats = [float(row[0]) for row in lines("beats_and_downbeats") if int(row[1]) == 1]
            # Count downbeats inside each interval with tolerance for marker jitter.
            marks = [
                (bisect_left(beats, float(row[0]) - 0.08), row[1]) for row in lines("segments")
            ]
            marks.append((len(beats), "end"))
            seq = normalize(
                (label, end - start) for (start, label), (end, _) in zip(marks, marks[1:])
            )
            artist = song["Artist"].strip().casefold().encode()
            yield min(2, int(hashlib.sha256(artist).hexdigest(), 16) % 10), 1, seq


class SectionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.kind = nn.Embedding(START + 1, 12)
        self.length = nn.Embedding(BINS + 1, 8)
        self.source = nn.Embedding(2, 4)
        self.rnn = nn.GRU(24, 48, batch_first=True)
        self.order = nn.Linear(48, START)
        self.duration = nn.Sequential(nn.Linear(60, 48), nn.SiLU(), nn.Linear(48, BINS))

    def step(self, src, prev, size, state=None):
        x = torch.cat([self.source(src), self.kind(prev), self.length(size)], -1)
        h, state = self.rnn(x, state)
        return self.order(h), h, state

    def lengths(self, h, kind):
        return self.duration(torch.cat([h, self.kind(kind)], -1))


def batch(rows):
    return nn.utils.rnn.pad_sequence(
        [
            torch.tensor(
                [
                    [source, prev, size, k, n - 1]
                    for (prev, size), (k, n) in zip([(START, 0)] + seq, seq)
                ]
            )
            for source, seq in rows
        ],
        batch_first=True,
        padding_value=-1,
    )


def predictions(net, x):
    src, prev, size, k, n = x.clamp_min(0).unbind(-1)
    logits, h, _ = net.step(src, prev, size)
    mask = x[:, :, 0] >= 0
    return [(logits[mask], k[mask]), (net.lengths(h, k)[mask], n[mask])]


@torch.no_grad()
def metrics(net, x, train):
    s, prev, _, k, n = train[train[:, :, 0] >= 0].T
    source, previous, _, kind, _ = x[x[:, :, 0] >= 0].T
    result = {"segments": len(source)}
    for name, (logits, target), group, query in zip(
        ("order", "duration"),
        predictions(net, x),
        (s, s * START + k),
        (source, source * START + kind),
    ):
        width = logits.size(-1)

        def baseline(ids, lookup):
            counts = torch.bincount(
                ids * width + (k if name == "order" else n),
                minlength=2 * START * (START + 1) * width,
            ).reshape(-1, width)
            return (counts[lookup] + 1).float().log()

        transition = baseline(group * (START + 1) + prev, query * (START + 1) + previous)
        for model, y in (
            ("frequency", baseline(group, query)),
            ("transition", transition),
            ("gru", logits),
        ):
            result[name + "_" + model] = {
                "nll": F.cross_entropy(y, target).item(),
                "accuracy": (y.argmax(-1) == target).float().mean().item(),
            }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/sections"))
    p.add_argument("--out", type=Path, default=Path("runs/sections-v1.pt"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(3)
    splits = [[], [], []]
    for split, source, seq in corpus(a.data):
        if len(seq) >= 3:
            splits[split].append((source, seq))
    test, val, train = [batch(rows).to(a.device) for rows in splits]
    net = SectionNet().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best = float("inf")
    report = {
        key: dict(
            zip(("Raveform", "Harmonix"), [sum(src == i for src, _ in rows) for i in range(2)])
        )
        for key, rows in zip(("test", "validation", "train"), splits)
    }
    print(report, flush=True)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    for epoch in range(a.epochs):
        for x in train[torch.randperm(len(train))].split(128):
            loss = sum(F.cross_entropy(y, t) for y, t in predictions(net, x))
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores = metrics(net, val, train)
        score = scores["order_gru"]["nll"] + scores["duration_gru"]["nll"]
        if score < best:
            best = score
            report.update(epoch=epoch + 1, validation_metrics=scores)
            torch.save(dict(weights=net.state_dict(), sections=SECTIONS), a.out)
    net.load_state_dict(torch.load(a.out, weights_only=True)["weights"])
    report.update(
        test_metrics=metrics(net, test, train), parameters=sum(p.numel() for p in net.parameters())
    )
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
