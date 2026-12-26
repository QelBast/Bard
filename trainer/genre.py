"""A rank-four correction to the five onset distributions, independent of Composer weights."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from bard.core import read_midi
from bard.genres import GRID, LANES, PROFILES, SCHEMA


def histogram(song):
    cells = set()
    for track in song.tracks:
        if any(
            e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
            for e in track.events
        ):
            raise ValueError("Требуется размер 4/4")
        name = track.name.lower()
        bass = any(word in name for word in ("bass", "sub", "бас", "808")) or any(
            e["type"] == "program_change" and 32 <= e["program"] <= 39 for e in track.events
        )
        for n in track.notes:
            if n.channel == 9:
                lane = (
                    0
                    if n.pitch in (35, 36)
                    else 1
                    if n.pitch in (37, 38, 39, 40)
                    else 2
                    if n.pitch in (42, 44, 46)
                    else 3
                )
            elif bass:
                lane = 4
            else:
                continue
            bar, pos = divmod(round(n.start * 12 / song.ppq), GRID)
            cells.add((lane, bar, pos))
    if not cells:
        raise ValueError("Нет ударных на канале 10 или именованного баса")
    counts = torch.zeros(5, GRID)
    for lane, _, pos in cells:
        counts[lane, pos] += 1
    return counts / counts.sum(dim=1, keepdim=True).clamp_min(1)


def train(folder, genre, epochs, device, out):
    torch.set_num_threads(1)
    torch.manual_seed(28)
    total = torch.zeros(5, GRID)
    seen = set()
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in (".mid", ".midi", ".bard") or not path.is_file():
            continue
        if path.suffix.lower() != ".bard" and (
            path.with_suffix(".bard").is_file()
            or (path.parent.name == "parts" and (path.parent.parent / "track.bard").is_file())
        ):
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            if path.suffix.lower() == ".bard":
                from bard.core import Project
                from trainer.bass import examples

                song = Project.load(path)
                info = json.loads(path.read_text(encoding="utf8"))
                if (info.get("hook_composer") or {}).get("genre") not in (None, genre):
                    continue
                addition = histogram(song)
                rows.extend(examples(path, genre))
                total += addition
            else:
                total += histogram(read_midi(path))
            seen.add(digest)
        except (ValueError, EOFError, OSError, KeyError, TypeError, AttributeError) as exc:
            print("Пропуск", path.name, exc)
    if not seen:
        raise ValueError("Нет подходящих MIDI 4/4")
    valid = total.sum(1) > 0
    target = (total / total.sum(1, keepdim=True).clamp_min(1)).to(device)
    left = torch.nn.Parameter(torch.randn(5, 4, device=device) * 0.15)
    right = torch.nn.Parameter(torch.zeros(4, GRID, device=device))
    mask = valid.to(device)[:, None]
    opt = torch.optim.Adam([left, right], lr=0.09)
    for epoch in range(epochs):
        opt.zero_grad()
        logits = (left * mask) @ right
        loss = -(target * logits.log_softmax(1)).sum() / mask.sum()
        (loss + 0.009 * logits.square().mean()).backward()
        opt.step()
        print(f"epoch={epoch + 1} train_nll={loss.item():.5f}")
    data = dict(
        schema=SCHEMA,
        genre=genre,
        grid=GRID,
        lanes=LANES,
        files=len(seen),
        left=(left * mask).tolist(),
        right=right.tolist(),
    )
    if rows:
        from trainer.bass import personalize

        data["bass29"] = personalize(rows, epochs, device)
        data["bass_bars"] = len(rows)
        print("Bass Designer · тактов", len(rows))
    out.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    print("Проектов:", len(seen), " / ", out.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--midi", type=Path, required=True)
    p.add_argument("--genre", choices=PROFILES, required=True)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.midi, args.genre, args.epochs, args.device, args.out)
