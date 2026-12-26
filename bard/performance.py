"""Render a repeatable performance of a quantized Bard modern arrangement."""

from dataclasses import replace
from itertools import groupby
from random import Random


def humanize(project, sections, seed, amount, swing):
    """Modify notes in place. Swing is a percentage of a pair of sixteenths."""
    if not 0 <= amount <= 1 or not 50 <= swing <= 66:
        raise ValueError("Use amount 0..1 and swing 50..66")
    if not amount and swing == 50:
        return
    beat = project.ppq
    step = beat // 4
    bar = 4 * beat
    dynamics = []
    for s in sections:
        for i in range(s["bars"]):
            rise = i / max(1, s["bars"] - 1)
            level = {
                "Intro": -9 + 7 * rise,
                "Build": -8 + 16 * rise,
                "Drop": 5,
                "Breakdown": -9,
                "Outro": -3 - 11 * rise,
                "Chorus": 3,
            }.get(s["name"], 0)
            dynamics.append(level)
    breaks = {s["first_bar"] + s["bars"] - 2 for s in sections if s["name"] == "Build"}
    kicks = {n.start for t in project.tracks if t.name == "Kick" for n in t.notes}
    for track in project.tracks:
        if not track.notes:
            continue
        rng = Random(f"{seed}/{track.name}")
        pad = track.role == "pad"
        drums = track.role == "drums"
        spread = {"Hats": 9, "Percussion": 11, "Kick": 2, "Snare": 5, "Synth Bass": 4}.get(
            track.name, 7
        )
        result = []
        previous = -1
        for tick, group in groupby(sorted(track.notes), key=lambda n: n.start):
            notes = list(group)
            index = tick // bar
            slot = (tick % bar) // step
            locked = track.name == "Kick" or (track.role == "bass" and tick in kicks)
            shuffle = (
                (swing - 50) * 2 * step / 100 if tick % step == 0 and slot % 2 and not pad else 0
            )
            lag = 5 if track.name == "Snare" else 0
            jitter = amount * (lag + rng.triangular(-spread, spread, 0))
            shift = round(shuffle + (0 if locked else jitter))
            accent = 5 if slot == 0 else 2 if slot % 4 == 0 else -5 if slot % 2 else -1
            if track.name == "Hats":
                accent += 4 if slot % 4 == 2 else -3
            if track.role == "lead":
                accent += 3 if index % 4 == 2 else -3 if index % 4 == 3 else 0
            group_level = dynamics[index] + accent + rng.uniform(-3, 3)
            for voice, n in enumerate(notes):
                roll = round(voice * amount * (6 if pad else 2))
                offset = max(-step // 2 + 1, min(step // 2 - 1, shift + roll))
                start = max(index * bar, tick + offset, previous + 1)
                velocity = round(n.velocity + amount * (group_level + rng.uniform(-2, 2)))
                gate = 1 if drums or pad else 1 + amount * rng.uniform(-0.14, 0.06)
                end = start + round((n.end - tick) * gate)
                limit = (index + 1) * bar
                if index in breaks:
                    limit -= beat
                if pad:
                    end = n.end
                end = max(start + 1, min(limit, end))
                result.append(replace(n, start=start, end=end, velocity=min(127, max(1, velocity))))
            previous = result[-1].start
        # Keep monophonic parts legato-safe, including after a swung note.
        next_attack = {}
        for i in range(len(result) - 1, -1, -1):
            n = result[i]
            key = None if track.role in ("bass", "lead", "arp", "counter", "inner") else n.pitch
            if key in next_attack and n.end > next_attack[key]:
                result[i] = replace(n, end=next_attack[key])
            next_attack[key] = n.start
        track.notes = sorted(result)
