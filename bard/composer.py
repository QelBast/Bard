"""Composer v4: factorized autoregressive three-voice model and genre priors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .composer_data import ROOT, SOURCES, WIDTH
from .genres import CATALOG, PROFILES
from .groove import SECTIONS
from .sections import normalize

VERSION = "composer-v4.1"
# Raveform group, drum engine, mode, note corpus, lane biases, response activity


GENRES = {
    k: (v["label"], v["style"], v["scale"], v["source"], v["bias"], v["activity"])
    for k, v in CATALOG.items()
}


def genre_stats():
    data = json.loads(Path("data/sections/segments.json").read_text(encoding="utf8"))
    result = {}
    for name, (label, *_) in GENRES.items():
        if name in PROFILES:
            continue
        songs = [s for s in data if s["genre"] == label and s["fold"] >= 2]
        hist = np.zeros((len(SECTIONS), 12))
        for s in songs:
            for k, n in normalize(
                (p["name"], (p["end"] - p["start"]) * s["average_bpm"] / 240) for p in s["sections"]
            ):
                hist[k, n - 1] += 1
        result[name] = dict(
            count=len(songs),
            bpm=round(float(np.median([s["average_bpm"] for s in songs]))),
            lengths=hist.tolist(),
        )
    return result


class Composer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(WIDTH + 1, 16)
        self.source = nn.Embedding(len(SOURCES), 8)
        self.slot = nn.Embedding(8, 8)
        self.gru = nn.GRU(64, 96, batch_first=True)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(96 + i * 16, 64), nn.SiLU(), nn.Linear(64, WIDTH))
            for i in range(3)
        )

    def step(self, previous, source, position, state=None):
        return self.gru(
            torch.cat(
                [self.token(previous).flatten(-2), self.source(source), self.slot(position)], -1
            ),
            state,
        )

    def predict(self, h, voice, context):
        if voice:
            h = torch.cat([h, self.token(context).flatten(-2)], -1)
        return self.heads[voice](h)

    def forward(self, x, swap=False):
        y = x[:, :, :3]
        prev = F.pad(y[:, :-1], (0, 0, 1, 0), value=WIDTH)
        pos = torch.arange(y.size(1), device=x.device).expand_as(x[:, :, 3]) % 8
        h, _ = self.step(prev, x[:, :, 3], pos)
        cond = y.roll(1, 0) if swap else y
        return torch.stack([self.predict(h, i, cond[:, :, :i]) for i in range(3)], 2)


def loss(net, x, swap=False):
    return F.cross_entropy(
        net(x, swap).reshape(-1, WIDTH), x[:, :, :3].flatten(), reduction="none"
    ).reshape(*x.shape[:2], 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "voices.npz")
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/composer-v4.pt"))
    a = p.parse_args()
    if a.epochs < 1:
        p.error("epochs must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(3)
    data = np.load(a.dataset, allow_pickle=False)
    train, val, test = [
        torch.tensor(data[k], device=a.device, dtype=torch.long)
        for k in ("train", "validation", "test")
    ]
    net = Composer().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    report = dict(
        parameters=sum(p.numel() for p in net.parameters()),
        windows=[len(train), len(val), len(test)],
        device=a.device,
    )
    best = float("inf")
    genres = genre_stats()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    for epoch in range(a.epochs):
        for x in train[torch.randperm(len(train))].split(96):
            opt.zero_grad()
            loss(net, x).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        with torch.no_grad():
            score = loss(net, val).mean().item()
        print(f"Epoch {epoch + 1}/{a.epochs}  val_nll={score:.5f}", flush=True)
        if score < best:
            report.update(epoch=epoch + 1, val_nll=score)
            best = score
            torch.save(dict(version=VERSION, weights=net.state_dict(), genres=genres), a.out)
    net.load_state_dict(torch.load(a.out, weights_only=True, map_location=a.device)["weights"])
    with torch.inference_mode():
        report.update(
            test_nll=loss(net, test).mean((0, 1)).tolist(),
            swapped_nll=loss(net, test, True).mean((0, 1)).tolist(),
            genres={k: [v["count"], v["bpm"]] for k, v in genres.items()},
        )
        attacked = test[:, :, :3] >= 2
        logits = net(test)
        report["interval_accuracy"] = [
            (logits[:, :, i, 2:].argmax(-1) + 2 == test[:, :, i])[attacked[:, :, i]]
            .float()
            .mean()
            .item()
            for i in range(3)
        ]
    print(report)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
