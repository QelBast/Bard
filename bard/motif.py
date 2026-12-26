"""Predict the response contour from a known call and a previous theme."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .arrangement import encode, windows
from .core import read

SCHEMA = "motif-call-v1"


class MotifNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.code = nn.Embedding(6, 12)
        self.position = nn.Embedding(16, 4)
        self.call = nn.GRU(24, 40, batch_first=True)
        self.decoder = nn.GRU(16, 40, batch_first=True, bidirectional=True)
        self.out = nn.Linear(80, 6)

    def forward(self, theme, call):
        _, state = self.call(torch.cat([self.code(theme[:, :32]), self.code(call)], -1))
        pos = torch.arange(32, device=theme.device) % 16
        x = torch.cat([self.code(theme[:, 32:]), self.position(pos).expand(len(call), -1, -1)], -1)
        y, _ = self.decoder(x, state.repeat(2, 1, 1))
        return self.out(y).scatter(-1, theme[:, 32:, None], -1e9)


def changes(x):
    return x[:, 96:] != x[:, 32:64]


def loss(net, x):
    mask = changes(x)
    return F.cross_entropy(net(x[:, :64], x[:, 64:96])[mask], x[:, 96:][mask])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("runs/arrangement-v2-final.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/motif-v1.pt"))
    args = parser.parse_args()
    torch.manual_seed(71)
    torch.set_num_threads(3)
    groups = {"train": [], "val": [], "test": []}
    seen = {}
    for f in json.loads(args.corpus.read_text(encoding="utf8"))["files"]:
        split = f["split"]
        if seen.setdefault(f["work"], split) != split:
            raise ValueError("Work leaks across splits")
        rows = encode(read(f["path"]), f["roles"])
        groups[split].append(windows(rows)[:, :, 2])
    train, val, test = [torch.cat(g) for g in groups.values()]
    if not all(changes(x).any() for x in (train, val, test)):
        raise ValueError("Each split needs changed responses")
    net = MotifNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    best = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(40):
        for x in train[torch.randperm(len(train))].split(48):
            opt.zero_grad()
            if not changes(x).any():
                continue
            loss(net, x).backward()
            opt.step()
        with torch.no_grad():
            score = loss(net, val).item()
        if score < best:
            best = score
            selected = epoch + 1
            torch.save(dict(schema=SCHEMA, weights=net.state_dict()), args.out)
    net.load_state_dict(torch.load(args.out, weights_only=True)["weights"])
    with torch.inference_mode():
        expected = test[:, 96:]
        correct = net(test[:, :64], test[:, 64:96]).argmax(-1) == expected
        copy = test[:, 32:64] == expected
        # Baseline estimates replacements from training frequencies given the original code.
        mask = changes(train)
        counts = torch.bincount((train[:, 32:64] * 6 + train[:, 96:])[mask], minlength=36).view(
            6, 6
        )
        freq = (counts + 1).float().log().fill_diagonal_(-1e9)[test[:, 32:64]][~copy]
        swapped = test.clone()
        swapped[:, 64:96] = test[:, 64:96].roll(1, 0)
        result = dict(
            parameters=sum(p.numel() for p in net.parameters()),
            epoch=selected,
            windows=[len(train), len(val), len(test)],
            val_change_nll=best,
            test_change_nll=loss(net, test).item(),
            shuffled_call_nll=loss(net, swapped).item(),
            baseline_nll=F.cross_entropy(freq, expected[~copy]).item(),
            baseline_accuracy=(freq.argmax(-1) == expected[~copy]).float().mean().item(),
            changed_steps=int((~copy).sum()),
            changed_accuracy=correct[~copy].float().mean().item(),
        )
        print(result)
        args.out.with_suffix(".json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
