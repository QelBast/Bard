"""Transfer Trap 4.2 to public beat grids and kit metadata, with rehearsal."""

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bard.trap42 import load
from trainer.trap42 import dataset


def labels(path):
    rows = []
    with tarfile.open(path) as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith(".json"):
                continue
            if item.size > 65536 or len(rows) >= 50000:
                raise ValueError("Слишком большой архив")
            r = next(iter(json.load(archive.extractfile(item)).values()))
            if r["time_signature"] != 44:
                continue
            p = set(r["pitch"])
            x = [(r["tempo"] - 140) / 40, *[float(i in p) for i in (36, 38, 42)]]
            mask = sum(1 << j for j, i in enumerate((37, 39, 40, 46)) if i in p)
            rows.append((*x, mask))
    return np.array(rows, dtype="f")


def grids(path):
    patterns = json.loads(path.read_text(encoding="utf8"))["patterns"]
    out = np.zeros((len(patterns), 3, 48), dtype="f")
    for k, p in enumerate(patterns):
        for i, key in enumerate(("kick", "snare", "hihat", "openhat")):
            if key in p:
                out[k, min(i, 2), ::3] = np.maximum(out[k, min(i, 2), ::3], p[key])
    return out.reshape(len(out), 144)


def fit(root, meta, source, out, epochs, device):
    torch.manual_seed(43)
    torch.set_num_threads(2)
    train, valid, _ = dataset(root)

    def batch(rows):
        return tuple(torch.tensor(np.stack(v), device=device) for v in zip(*rows))

    x, y, _ = batch(train)
    vx, vy, _ = batch(valid)
    model = load(source)
    head = nn.Linear(96, 144).to(device)

    def hidden(inp):
        for w, b in model[:-1]:
            inp = F.linear(
                inp, torch.tensor(w, device=device), torch.tensor(b, device=device)
            ).relu()
        return inp

    x = hidden(x)
    vx = hidden(vx)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(model[-1][0][:144]))
        head.bias.copy_(torch.tensor(model[-1][1][:144]))
    beats = torch.tensor(grids(meta / "grooves.json"), device=device)
    hh = torch.tensor(labels(meta / "labels.tar.gz"), device=device)
    # Hold out entire tempo bins to avoid duplicate label rows in both splits.
    tempos = (hh[:, 0] * 40).round().long()
    test = torch.isin(tempos, torch.unique(tempos)[2::5])
    learn = hh[~test]
    kit = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 16)).to(device)
    opt = torch.optim.AdamW(
        [dict(params=head.parameters(), lr=0.00035), dict(params=kit.parameters(), lr=0.006)]
    )
    best = float("inf")
    metrics = dict(
        hh_train=len(learn), hh_validation=int(test.sum()), grids=len(beats), replay_bars=len(x)
    )

    def score():
        return F.binary_cross_entropy_with_logits(head(vx), vy[:, :144]).item(), F.cross_entropy(
            kit(hh[test, :4]), hh[test, 4].long()
        ).item()

    metrics["initial"] = score()
    freq = torch.bincount(learn[:, 4].long(), minlength=16) + 1
    metrics["frequency_nll"] = float(-(freq / freq.sum()).log()[hh[test, 4].long()].mean())
    metrics["held_out_bpm"] = (tempos[test].unique() + 140).tolist()
    for e in range(epochs):
        chunks = torch.randperm(len(x), device=device).split(256)
        for a, b in zip(chunks, torch.randperm(len(learn), device=device).chunk(len(chunks))):
            pred = head(x[a])
            loss = F.binary_cross_entropy_with_logits(pred, y[a, :144])
            # Weak auxiliary task: match voicing of CC0 grooves on a fraction of bars.
            idx = torch.randint(len(beats), (len(a),), device=device)
            loss += 0.004 * F.binary_cross_entropy_with_logits(pred, beats[idx])
            loss += F.cross_entropy(kit(learn[b, :4]), learn[b, 4].long())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            rhythm, nll = score()
            total = nll + rhythm
            print(f"Epoch {e + 1} val_loss={total:.6f}", flush=True)
            if total < best:
                best = total
                metrics.update(epoch=e + 1, rhythm_bce=rhythm, kit_nll=nll)
                obj = json.loads(source.read_bytes())

                def array(t):
                    return np.round(t.detach().cpu().numpy().astype(float), 6).tolist()

                for param, values in zip(head.parameters(), obj["layers"][-1]):
                    values[:144] = array(param)
                obj["kit43"] = [array(t) for t in kit.parameters()]
                obj["transfer43"] = metrics
                out.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--meta", type=Path, default=Path("data/43"))
    p.add_argument("--source", type=Path, default=Path("bard/trap42.bardtrap"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    fit(a.dataset, a.meta, a.source, a.out, a.epochs, a.device)
