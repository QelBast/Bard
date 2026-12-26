"""Convert an armed VST3 performance into editable parts using the local models."""

from pathlib import Path

import numpy as np
import torch

from .core import Note, Project, Track
from .generate import Engine
from .groove import Groove, rhythm
from .model_library import active
from .phrases import voice_lead
from .polyphony import Ensemble
from .workshop import complete

BAR = 1920


def captured(file):
    lines = file.read_text(encoding="ascii").splitlines()
    if not 2 <= len(lines) <= 8193:
        raise ValueError("Пустая или слишком длинная запись")
    tempo = int(lines[0])
    if not 20 <= tempo <= 600:
        raise ValueError("Проверьте темп записи")
    notes = sorted(Note(*map(int, line.split())) for line in lines[1:])
    if notes[-1].start > 4092 * BAR or max(n.end for n in notes) > 4092 * BAR:
        raise ValueError("Слишком длинная запись")
    # Trim whole silent bars only. Keep pickups and the performer's timing.
    offset = notes[0].start // BAR * BAR
    notes = [Note(n.start - offset, n.end - offset, n.pitch, n.velocity, n.channel) for n in notes]
    end = ((max(n.end for n in notes) + BAR - 1) // BAR) * BAR
    meta = Track(
        "Arrangement",
        events=[
            dict(type="set_tempo", time=0, tempo=round(60000000 / tempo)),
            dict(type="time_signature", time=0, numerator=4, denominator=4),
            dict(type="marker", time=0, text="Input"),
        ],
        end=end,
    )
    return Project(480, [meta, Track("Lead", notes, end=end, role="lead")])


def harmonize(notes, bars):
    # Candidate major scales include their relative minors.
    scale = max(
        [[(i + k) % 12 for k in (0, 2, 4, 5, 7, 9, 11)] for i in range(12)],
        key=lambda s: sum(n.end - n.start for n in notes if n.pitch % 12 in s),
    )
    choices = [[scale[(j + k) % 7] for k in (0, 2, 4)] for j in range(7)]
    chart = []
    for b in range(bars):
        a = b * BAR
        durations = np.zeros(12)
        for n in notes:
            if n.start >= a + BAR:
                break
            if n.end > a:
                durations[n.pitch % 12] += min(n.end, a + BAR) - max(a, n.start)
        chart.append(
            max(
                choices,
                key=lambda c: (
                    durations[c].sum() + 0.2 * durations[c[0]] - 80 * bool(chart and c == chart[-1])
                ),
            )
        )
    return chart


def arrange(file, seed, genre, library):
    from .cpu import threads
    torch.set_num_threads(threads())
    song = captured(file)
    meta, lead = song.tracks
    stop = lead.end
    if stop > 256 * BAR:
        raise ValueError("Для аранжировки выберите до 256 тактов.")
    start = max(0, (max(n.start for n in lead.notes) // BAR - 7) * BAR)
    lead.notes.extend(
        complete(song, 1, start, stop, 4, seed, Engine(Path("runs/mixed-v2.int8.onnx")))
    )
    end = stop + 4 * BAR
    meta.end = lead.end = end
    meta.events.append(dict(type="marker", time=stop, text="Response"))
    chart = harmonize(lead.notes, end // BAR)
    keys = voice_lead(chart)
    slots = active(library)
    net = Ensemble.load(slots.get("composer", Path("runs/composer-v4.pt")), genre)
    groove = Groove().eval()
    groove.load_state_dict(
        torch.load(
            slots.get("groove", Path("runs/groove-v1.pt")), map_location="cpu", weights_only=True
        )["weights"]
    )
    rng = np.random.default_rng(seed)
    channels = iter(c for c in range(16) if c != 9 and c not in {n.channel for n in lead.notes})

    def part(name, role, program):
        ch = next(channels, 0)
        t = Track(
            name,
            events=[dict(type="program_change", channel=ch, program=program, time=0)],
            role=role,
            end=end,
        )
        song.tracks.append(t)
        return t, ch

    bass, bc = part("Synth Bass", "bass", 38)
    pad, pc = part("Harmony", "pad", 89)
    counter, cc = part("Countermelody", "counter", 73)
    kit = Track("Drums", role="drums", end=end)
    song.tracks.append(kit)
    for b, chord in enumerate(chart):
        t = b * BAR
        if b % 4 == 0:
            block = chart[b : b + 4]
            block += [block[-1]] * (4 - len(block))
            hits = rhythm(groove, net.style, "Chorus", rng, bias=net.bias)
            guide = [
                (min(63, (n.start - t) // 120), max(2, n.pitch), 1)
                for n in lead.notes
                if t <= n.start < t + 4 * BAR
            ]
            voices, _ = net.phrase(rng, guide, block, None, "Chorus", None, lock_lead=True)
            for pos, pitch, length in voices[1]:
                at = t + pos * 120
                if at < end:
                    counter.notes.append(Note(at, min(end, at + length * 120 - 18), pitch, 68, cc))
        for p in keys[b]:
            pad.notes.append(Note(t, t + BAR - 35, p, 57, pc))
        for j, row in enumerate(hits[b % 4 * 16 : b % 4 * 16 + 16]):
            at = t + j * 120
            for i, p in enumerate((36, 38, 42, 45)):
                if row[i] or (not i and not j):
                    kit.notes.append(Note(at, at + 85, p, (110, 96, 65, 68)[i], 9))
            if j == 0 or row[4]:
                bass.notes.append(Note(at, at + 108, 36 + chord[0], 91, bc))
    return song
