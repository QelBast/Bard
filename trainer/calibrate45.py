"""Create labelled examples from Bard's original exercises, then fit the note filter."""

import json
from pathlib import Path

from bard.core import Project, Track, read_midi
from bard.preview import render
from bard.producer_audio import mix_for
from bard.trap42 import KEYS


def prepare(root):
    for key in KEYS:
        for i in range(6):
            song = read_midi(Path("data/trap42") / key / f"{i:03}.mid")
            path = root / key / f"{i}.bard"
            path.parent.mkdir(parents=True, exist_ok=True)
            bpm = [140, 132, 150, 160][list(KEYS).index(key)]
            end = 8 * 1920
            for t, role in zip(song.tracks, ["drums"] * 4 + ["bass", "lead"]):
                t.role = role
                t.notes = [n for n in t.notes if n.end <= end]
                t.events = []
                t.end = end
            song.tracks.insert(
                0,
                Track(
                    "Arrangement",
                    events=[dict(type="set_tempo", time=0, tempo=round(60000000 / bpm))],
                    end=end,
                ),
            )
            song.save(path)
            mix = mix_for(json.loads(path.read_text(encoding="utf8")))
            mix["6"]["instrument"] = ["lead", "pluck", "keys", "bell", "pad", "lead"][i]
            render(path, path.with_suffix(".wav"), 0, end, mix)


def fit(root, report):
    import torch

    from .refine45 import WEIGHTS, features

    train = []
    valid = []
    for row in json.loads(report.read_text(encoding="utf8")):
        ref = Project.load(root / Path(row["file"]).with_suffix(".bard"))
        bpm = round(60000000 / ref.tracks[0].events[0]["tempo"])
        truth = [(n.start / bpm, n.pitch) for t in ref.tracks for n in t.notes if n.channel != 9]
        raw = Project.load(report.parent / row["project"])
        for n, x in features(raw):
            matches = [
                (abs(t - n.start / row["bpm"]), j)
                for j, (t, p) in enumerate(truth)
                if p == n.pitch and abs(t - n.start / row["bpm"]) <= 0.4
            ]
            if matches:
                truth.pop(min(matches)[1])
            (valid if row["file"].endswith("/5.wav") else train).append((x, float(bool(matches))))
    torch.manual_seed(45)
    torch.set_num_threads(2)
    net = torch.nn.Sequential(torch.nn.Linear(10, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)

    def tensors(rows):
        x, y = zip(*rows)
        return torch.tensor(x, dtype=torch.float), torch.tensor(y)

    x, y = tensors(train)
    a, b = tensors(valid)
    loss = torch.nn.BCEWithLogitsLoss()
    for _ in range(100):
        opt.zero_grad()
        loss(net(x).flatten(), y).backward()
        opt.step()
    with torch.no_grad():
        print(
            len(x),
            len(a),
            b.mean().item(),
            loss(net(a).flatten(), b).item(),
            ((net(a).flatten() > 0) == b).float().mean().item(),
        )
    WEIGHTS.write_text(json.dumps([p.detach().tolist() for p in net.parameters()]) + "\n")


if __name__ == "__main__":
    import sys

    root = Path("runs/calibrate45")
    if len(sys.argv) > 1:
        fit(root, Path(sys.argv[1]))
    else:
        prepare(root)
