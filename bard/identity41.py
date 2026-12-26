"""Phrase rhythm and orchestration for generated material, before user overrides."""

from collections import defaultdict
from dataclasses import replace
from random import Random

# Sixteenths: call, answer, gate in ticks, arp spacing (bars), pad spacing.
PHRASES = {
    "dark-trap": ((0, 7, 13), (3, 10), 415, 8, 2),
    "hard-trap": ((0, 2, 5, 11, 14), (3, 6, 9, 12, 15), 185, 4, 8),
    "trap-metal": ((0, 1, 5, 6, 10, 12), (0, 1, 4, 6, 7, 11, 14, 15), 104, 8, 8),
    "trap": ((0, 3, 7, 10), (2, 5, 13, 15), 276, 4, 4),
    "dubstep": ((0,), (10, 13), 440, 8, 4),
    "brostep": ((2, 3, 12), (6, 9, 14, 15), 112, 4, 8),
    "riddim-dubstep": ((2, 6, 10), (2, 6, 14), 96, 8, 8),
    "brazilian-phonk": ((0, 3, 6, 7, 10, 13), (0, 3, 6, 9, 11, 14), 138, 4, 8),
    "melodic-dubstep": ((0, 6, 8), (0, 7, 12), 810, 2, 1),
    "dnb": ((0, 6, 11), (2, 7, 10, 14), 226, 2, 3),
    "deep-house": ((2, 6, 10), (2, 6, 14), 388, 2, 2),
    "tech-house": ((3, 6, 14), (3, 10), 162, 4, 4),
    "techno": ((3, 11), (3, 11, 15), 102, 4, 8),
}
BAR = 1920


def shape(song, report, key, seed, amount, pinned, manual, lines=None):
    if key not in PHRASES:
        return
    call, answer, gate, arp_period, pad_period = PHRASES[key]
    rng = Random(seed + 4100)
    roots = {}
    if lines:
        for n in song.tracks[5].notes:
            roots.setdefault(n.start // BAR, n.pitch)
    locked = set(pinned)
    if manual:
        locked.update((8, 10, 11))
    sections = [s["name"] for s in report["sections"] for _ in range(s["bars"])]
    report["identity41"] = dict(genre=key, trap_influence=amount)
    # Repeat a syncopated variation across each four-bar phrase.
    variations = [rng.randrange(100) < amount for _ in range(4)]
    for i, track in enumerate(song.tracks):
        if i in locked or i < 6:
            continue
        groups = defaultdict(list)
        for n in track.notes:
            groups[n.start // BAR].append(n)
        out = []
        for bar, notes in sorted(groups.items()):
            start = bar * BAR
            quiet = sections[bar] in ("Intro", "Breakdown", "Outro")
            accent = variations[bar % 4]
            if i == 8:
                steps = list(answer if bar % 2 else call)
                if accent and bar % 4 == 3:
                    # Short pickup, leave the next downbeat clear.
                    steps = [j for j in steps if j < 13] + [13, 15]
                if accent and bar % 4 == 2 and len(steps) > 2:
                    steps.pop(1)
                offsets = dict(lines[bar]) if lines and bar in roots else {}
                if offsets:
                    steps = sorted(offsets)
                    if accent and bar % 4 == 2 and len(steps) > 3:
                        steps.pop(1)
                # Sample the contour of the generated line, including its cadence.
                for j, pos in enumerate(steps):
                    n = notes[round(j * (len(notes) - 1) / max(1, len(steps) - 1))]
                    until = steps[j + 1] if j + 1 < len(steps) else 16
                    length = min(
                        120 * (until - pos) - 12,
                        round(gate * (1 - 0.32 * amount / 100 if accent else 1)),
                    )
                    pitch = n.pitch
                    if key in ("trap", "dubstep", "techno") and pitch >= 74:
                        pitch -= 12
                    elif key == "brazilian-phonk" and j % 3 == 1 and pitch < 79:
                        pitch += 12
                    if offsets:
                        target = {"trap-metal": 51, "dark-trap": 64, "hard-trap": 67, "trap": 69}[
                            key
                        ]
                        pc = (roots[bar] + offsets[pos]) % 12
                        pitch = min(
                            range(48 + pc, 85, 12),
                            key=lambda v: abs(v - (0.75 * target + 0.25 * pitch)),
                        )
                    if report.get("_develop47") and offsets:
                        # Lift the response, then land on a lower tonic at the cadence.
                        answer_bar = bar % 8 in (5, 6)
                        if answer_bar and j == len(steps) - 1 and pitch <= 69:
                            pitch += 12
                        if bar % 8 == 7 and pitch >= 72:
                            pitch -= 12
                        if key == "dark-trap" and j == 0:
                            length = min(120 * (until - pos) - 12, 520)
                    tick = start + pos * 120
                    out.append(
                        replace(
                            n,
                            start=tick,
                            end=tick + length,
                            pitch=pitch,
                            velocity=max(1, min(127, n.velocity + (6 if not j else -5))),
                        )
                    )
            elif i == 6:
                if bar % arp_period == arp_period - 1:
                    out.extend(notes[-(2 if accent else 3) :])
            elif i == 7:
                if (
                    key == "melodic-dubstep"
                    or bar % 2 == 0
                    or key in ("techno", "tech-house", "deep-house")
                ):
                    hit = notes[-1 if accent else 0].start
                    out.extend(n for n in notes if n.start == hit or key == "melodic-dubstep")
            elif i == 9:
                if quiet or bar % pad_period == 0:
                    out.extend(replace(n, velocity=max(1, round(n.velocity * 0.75))) for n in notes)
            elif i in (10, 11):
                if key == "melodic-dubstep" or bar % 4 == (3 if i == 10 else 1):
                    out.extend(notes if key == "melodic-dubstep" else notes[-2:])
            else:
                out.extend(notes)
        track.notes = sorted(out)
