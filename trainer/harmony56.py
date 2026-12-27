"""Train onset, gate and chord heads on procedural bars and optional local MIDI."""

import argparse
from pathlib import Path

import numpy as np
import torch

from bard.core import read_midi
from bard.harmony56 import KEYS, SCHEMA, SECTIONS, features

from .designer53 import fit


def midi_rows(path, key):
    if path.stat().st_size > 4000000:
        raise ValueError(f"Слишком большой MIDI · {path.name}")
    song = read_midi(path)
    if any(
        e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
        for t in song.tracks
        for e in t.events
    ):
        raise ValueError("Нужен размер 4/4")
    tracks = [t for t in song.tracks if any(n.channel != 9 for n in t.notes)]
    if not tracks:
        raise ValueError(f"Нет мелодии · {path.name}")
    lead = max(
        tracks,
        key=lambda t: (
            any(w in t.name.lower() for w in ("lead", "melody", "лид", "мелод")),
            len({n.start for n in t.notes}) / len(t.notes),
            len(t.notes),
        ),
    )
    bars = {}
    for n in lead.notes:
        if n.channel == 9:
            continue
        bar, step = divmod(round(n.start * 4 / song.ppq), 16)
        if bar >= 256:
            continue
        y = bars.setdefault(bar, np.zeros(37, dtype="f"))
        y[step] = 1
        y[16 + step] = max(y[16 + step], min(1, (n.end - n.start) / (song.ppq * 2)))
    chords = {}
    for t in tracks:
        for n in t.notes:
            if n.channel != 9 and n.start // (4 * song.ppq) in bars:
                chords.setdefault(n.start // (4 * song.ppq), {}).setdefault(
                    round(n.start * 4 / song.ppq), []
                ).append(n.pitch)
    for bar, y in bars.items():
        notes = max(chords.get(bar, {}).values(), key=len, default=[])
        intervals = {(p - min(notes)) % 12 for p in notes}
        minor = 3 in intervals
        color = (
            4
            if len(intervals) >= 5
            else 1
            if 2 in intervals and (minor or 4 in intervals)
            else 2
            if 2 in intervals
            else 3
            if 5 in intervals and not (minor or 4 in intervals)
            else 0
        )
        y[32 + color] = 1
        section = "Drop" if y[:16].sum() > 2 else "Verse"
        yield (
            features(
                key,
                section,
                bar,
                min(1, y[:16].sum() / 4),
                (0.3, 0.45, 0.66, 0.77, 0.88)[color],
                minor,
                bar % 8 == 7,
            ),
            y,
        )


def bank(root, genre):
    rng = np.random.default_rng(56)
    train = []
    val = []
    for i in range(6000):
        key = KEYS[int(rng.integers(4))]
        section = SECTIONS[int(rng.integers(3))]
        bar = int(rng.integers(8))
        d, t = rng.random(2)
        minor = i % 2
        arrival = bar == 7
        base = {
            "trap": [0, 6, 10, 13],
            "dark-trap": [0, 9, 12, 14],
            "hard-trap": [0, 4, 8, 11],
            "trap-metal": [0, 3, 6, 10],
        }[key]
        if bar % 2:
            base = [2, 8, 11, 13] if key == "trap" else [0, 6, 10, 12]
        if bar % 4 == 3:
            base = [0, 8, 10, 12]
        count = int(
            np.clip(
                1.45
                + d * 3
                + (section == "Drop") * 0.45
                - (key == "dark-trap") * 0.65
                - (bar % 2) * 0.7
                - arrival,
                1,
                4,
            )
        )
        y = np.zeros(37, dtype="f")
        for j, step in enumerate(base[:count]):
            y[step] = 1
            room = (base[j + 1] if j + 1 < count else 12 if bar % 2 else 16) - step
            y[16 + step] = np.clip(
                room * (0.43 if key == "trap-metal" else 0.91 - 0.32 * d + 0.1 * minor) / 8, 0.1, 1
            )
        color = 0 if t < 0.26 else 1 if t < 0.47 else 4 if t < 0.73 else 3 if bar % 2 else 2
        if arrival and t > 0.4:
            color = 3
        y[32 + color] = 1
        (val if i % 5 == 0 else train).append(
            (features(key, section, bar, d, t, minor, arrival), y)
        )
    custom = []
    if root:
        paths = sorted(
            p for p in root.iterdir() if p.suffix.lower() in (".mid", ".midi") and p.is_file()
        )
        if not 1 <= len(paths) <= 64:
            raise ValueError("Выберите папку с 1–64 MIDI")
        for p in paths:
            custom.extend(midi_rows(p, genre))
        if not custom:
            raise ValueError("Нет тактов с мелодией")
        train.extend(custom * max(1, 1600 // len(custom)))
    return train, val, len(custom)


def train(root, out, device, epochs, genre):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(56)
    torch.set_num_threads(2)
    fit(*bank(root, genre), out, device, epochs, SCHEMA, 48)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--genre", choices=KEYS, default="dark-trap")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs, a.genre)
