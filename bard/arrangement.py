"""Arrangement v2: conditional accompaniment and melodic contour on a sixteenth grid."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .core import read

SCHEMA = "pack1-joint-contour-v1"
ROLES = {
    "blue channel": "lead",
    "orange channel": "bass",
    "yellow channel": "inner",
    "gray channel": "noise",
}


def contour(delta):
    return 1 + (delta >= -4) + (delta >= 0) + (delta > 0) + (delta > 4)


def encode(project, roles):
    # Rows contain percussion, joint bass/inner attacks and lead contour.
    length = max(t.length() for t in project.tracks) * 4 // project.ppq
    rows = [[0, 0, 0] for _ in range(length)]
    melody = {}
    active = set()
    for track in project.tracks:
        role = roles.get(track.name)
        if role is None or not track.notes:
            continue
        active.add(role)
        for n in track.notes:
            i = min(length - 1, round(n.start * 4 / project.ppq))
            if role == "lead":
                melody[i] = max(n.pitch, melody.get(i, 0))
            elif role == "noise":
                rows[i][0] = 1
            else:
                rows[i][1] |= {"bass": 1, "inner": 2}[role]
    if not {"lead", "bass", "inner"} <= active or length < 128:
        raise ValueError("Need lead, bass, inner voice and at least eight bars")
    prev = None
    for i, p in sorted(melody.items()):
        rows[i][2] = contour(0 if prev is None else p - prev)
        prev = p
    return torch.tensor(rows)


def windows(rows):
    # Match only the known call. Targets always follow the selected memory.
    phrases = rows.unfold(0, 64, 64).transpose(1, 2)
    result = []
    for i in range(1, len(phrases)):
        score = (phrases[:i, :32, 1:] == phrases[i, :32, 1:]).float().mean((1, 2))
        ref = phrases[score.argmax()]
        result.append(torch.cat((ref, phrases[i])))
    return torch.stack(result)


class Arrangement(nn.Module):
    def __init__(self):
        super().__init__()
        self.slot = nn.Embedding(16, 6)
        self.joint = nn.Embedding(24, 12)
        self.gru = nn.GRU(31, 64, batch_first=True)
        self.backing = nn.Linear(64, 4)
        self.lead = nn.Sequential(nn.Linear(68, 48), nn.SiLU(), nn.Linear(48, 6))

    def step(self, pos, noise, prev, memory, state=None):
        x = torch.cat(
            [self.slot(pos), noise.float().unsqueeze(-1), self.joint(prev), self.joint(memory)], -1
        )
        h, state = self.gru(x, state)
        return self.backing(h), h, state

    def response(self, h, backing):
        return self.lead(torch.cat([h, F.one_hot(backing, 4).float()], -1))

    def forward(self, data, ablate=""):
        noise, back, lead = data.unbind(-1)
        codes = back * 6 + lead
        memory = codes[:, :64]
        prev = F.pad(codes[:, 64:-1], (1, 0))
        pos = torch.arange(64, device=data.device).expand_as(memory) % 16
        noise = noise[:, 64:]
        if ablate == "memory":
            memory = memory.roll(1, 0)
        if ablate == "percussion":
            noise = noise.roll(1, 0)
        logits, h, _ = self.step(pos, noise, prev, memory)
        target = back[:, 64:]
        cond = target.roll(1, 0) if ablate == "backing" else target
        return logits, self.response(h, cond)


def losses(net, x, ablate=""):
    a, b = net(x, ablate)
    return torch.stack(
        [
            F.cross_entropy(y[:, 32:].flatten(0, 1), x[:, 96:, i].flatten())
            for i, y in enumerate((a, b), 1)
        ]
    )


@torch.no_grad()
def evaluate(net, x):
    scores = {
        mode or "intact": losses(net, x, mode).tolist()
        for mode in ("", "memory", "percussion", "backing")
    }
    for i, logits in enumerate(net(x), 1):
        ref = x[:, 32:64, i]
        target = x[:, 96:, i]
        prediction = logits[:, 32:].argmax(-1)
        changed = ref != target
        scores[("accompaniment", "contour")[i - 1]] = dict(
            copy_accuracy=(~changed).float().mean().item(),
            accuracy=(prediction == target).float().mean().item(),
            different_steps=int(changed.sum()),
            changed_accuracy=(prediction[changed] == target[changed]).float().mean().item()
            if changed.any()
            else None,
        )
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/arrangement/pack"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/arrangement-v2-final.pt"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(3)
    torch.manual_seed(42)
    groups = {"train": [], "val": [], "test": []}
    manifest = []
    if a.manifest:
        manifest = json.loads(a.manifest.read_text(encoding="utf8"))
    else:
        for f in sorted(a.root.glob("*/*.mid*")):
            work = f.parent.name
            split = {"8": "val", "10": "test", "9": "test"}.get(work, "train")
            manifest.append(dict(path=str(f), work=work, split=split, roles=ROLES))
    seen = {}
    for entry in manifest:
        split = entry["split"]
        if seen.setdefault(entry["work"], split) != split:
            raise ValueError("Work leaks across splits")
        rows = encode(read(entry["path"]), entry["roles"])
        groups[split].append(windows(rows))
    if not all(groups.values()):
        p.error("Need train, val and test works. Run python -m bard.pack or supply --manifest")
    train, val, test = [torch.cat(v).to(a.device) for v in groups.values()]
    net = Arrangement().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    report = dict(
        files=manifest,
        windows=[len(train), len(val), len(test)],
        parameters=sum(p.numel() for p in net.parameters()),
    )
    best = float("inf")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        for x in train[torch.randperm(len(train))].split(48):
            opt.zero_grad()
            losses(net, x).sum().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            score = losses(net, val).sum().item()
        print(f"Epoch {epoch+1}/{a.epochs}  val_nll={score:.5f}",flush=True)
        if score < best:
            best = score
            report.update(epoch=epoch + 1, val_nll=best)
            torch.save(dict(schema=SCHEMA, weights=net.state_dict()), a.out)
    net.load_state_dict(torch.load(a.out, map_location=a.device, weights_only=True)["weights"])
    report.update(test=evaluate(net, test))
    print({k: v for k, v in report.items() if k != "files"})
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
