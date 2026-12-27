"""Bar-level onset, duration and chord model. Inference is NumPy only."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import designer53, realism55, timbre52
from .trap42 import KEYS

SCHEMA = "bard.harmony/1"
DEFAULT = Path(__file__).with_suffix(".json")
SECTIONS = ("Verse", "Build", "Drop")
COLORS = ("seventh", "add9", "sus2", "sus4", "ninth")
BAR = 1920


def features(genre, section, bar, density, tension, minor, arrival):
    return np.r_[
        np.eye(4)[KEYS.index(genre)],
        np.eye(3)[SECTIONS.index(section)],
        np.eye(4)[bar % 4],
        density,
        tension,
        float(minor),
        float(arrival),
    ].astype("f")


def load(path=DEFAULT):
    data = designer53.read(path, SCHEMA)
    weights = [np.asarray(v, dtype="f") for v in data.get("weights", [])]
    if [x.shape for x in weights] != [(48, 15), (48,), (37, 48), (37,)] or any(
        not np.isfinite(x).all() or abs(x).max() > 100 for x in weights
    ):
        raise ValueError("Повреждён профиль ритма и гармонии")
    return weights


def chord56(triad, scale, color):
    root, third, fifth = triad[:3]
    if root not in scale:
        return list(triad[:3])
    pos = scale.index(root)
    second, fourth, seventh = (scale[(pos + i) % len(scale)] for i in (1, 3, 6))
    if (second - root) % 12 != 2 and color in ("add9", "ninth", "sus2"):
        color = "seventh"
    if color == "sus4" and (fourth - root) % 12 != 5:
        color = "seventh"
    return {
        "sus2": [root, second, fifth],
        "sus4": [root, fourth, fifth],
        "seventh": [root, third, fifth, seventh],
        "add9": [root, third, fifth, second],
        "ninth": [root, third, fifth, seventh, second],
    }[color]


def arrange(song, report):
    cfg = report["settings"]
    profile = report.pop("_harmony_profile", None)
    locked = set(report.get("pinned", []))
    if (
        not realism55.enabled(cfg)
        or cfg.get("legacy55")
        or not cfg.get("composer56")
        or not cfg.get("phrase52")
        or (report.get("hook_composer") or {}).get("manual")
        or 8 in locked
        or len(song.tracks) < 12
    ):
        return
    weights = load(profile or DEFAULT)
    genre = cfg["genre"]
    density = cfg.get("density56", 45) / 100
    tension = cfg.get("tension56", 57) / 100
    scale = [(cfg["tonic"] + p) % 12 for p in timbre52.SCALES[cfg["scale"]]]
    chart = report["chart"]
    gaps = report.get("evolution49", {}).get("rests", [])

    def window(start, stop):
        for a, b in gaps:
            if a <= start < b:
                return start
            if a > start:
                stop = min(stop, a)
        return stop

    lead = song.tracks[8]
    chords = song.tracks[7]

    def bybar(track):
        groups = defaultdict(list)
        for n in sorted(track.notes):
            groups[n.start // BAR].append(n)
        return groups

    lines = bybar(lead)
    pads = bybar(chords)
    upper = bybar(song.tracks[11])
    colors = {}
    prev = []
    changes = []
    gates = 0
    for s in report["sections"]:
        if s["name"] not in SECTIONS:
            continue
        first = s["first_bar"] - 1
        for j in range(s["bars"]):
            bar = first + j
            start = bar * BAR
            triad = chart[bar][:3]
            arrival = j == s["bars"] - 1
            # Reuse the rhythm of the first four bars, lift tension before the cadence.
            energy = np.clip(tension + (-0.22, 0.02, -0.1, 0.24)[j % 4], 0, 1)
            x = features(
                genre, s["name"], j, density, energy, (triad[1] - triad[0]) % 12 == 3, arrival
            )
            y = designer53.predict(weights, x)
            color = COLORS[int(np.argmax(y[32:]))]
            pcs = chord56(triad, scale, color)
            colors[bar] = dict(choice=color, tones=pcs)
            old = lines[bar]
            if old:
                # Select onsets first, then reuse the contour already composed by Bard.
                candidates = sorted(range(12 if j % 2 else 15), key=lambda k: -y[k])
                steps = []
                for k in candidates:
                    if steps and (y[k] < 0.4 or len(steps) >= 1 + round(3 * density)):
                        break
                    if (
                        all(abs(k - v) >= 3 for v in steps)
                        and window(start + 120 * k, start + 120 * k + 100) >= start + 120 * k + 100
                    ):
                        steps.append(k)
                steps.sort()
                phrase = []
                for i, k in enumerate(steps):
                    tick = start + 120 * k
                    n = old[min(i, len(old) - 1)]
                    bound = (
                        start
                        + 120 * (steps[i + 1] if i + 1 < len(steps) else (12 if j % 2 else 16))
                        - 45
                    )
                    stop = window(tick, min(bound, tick + max(140, round(960 * y[16 + k]))))
                    if stop - tick < 90:
                        continue
                    pitch = n.pitch
                    if i == 0 or (i == len(steps) - 1 and j % 2):
                        pitch = timbre52.nearest(pcs, pitch)
                    if i >= len(old):
                        pitch = timbre52.nearest(triad, pitch + (3 if j % 2 == 0 else -3))
                    phrase.append(
                        replace(
                            n,
                            start=tick,
                            end=stop,
                            pitch=pitch,
                            velocity=max(30, n.velocity - (9 if i else 0)),
                        )
                    )
                if phrase:
                    lines[bar] = phrase
                    gates += len(phrase)
            if 7 in locked or not pads[bar] or genre == "trap-metal":
                continue
            groups = []
            for n in pads[bar]:
                if not groups or n.start - groups[-1][0].start > 65:
                    groups.append([])
                groups[-1].append(n)
            result = []
            for group in groups:
                if len(group) < 2:
                    result.extend(group)
                    continue
                voicing = realism55.voicing(pcs[:4], prev)
                prev = voicing
                tick = group[0].start
                for i, p in enumerate(voicing):
                    n = group[min(i, len(group) - 1)]
                    result.append(replace(n, pitch=p))
                if 11 not in locked:
                    # Replace the old simultaneous extension, leaving independent counterlines.
                    upper[bar] = [
                        n for n in upper[bar] if not (abs(n.start - tick) < 60 and n.pitch >= 66)
                    ]
                    if len(pcs) == 5:
                        note = replace(
                            group[0], pitch=timbre52.nearest([pcs[4]], 73), velocity=52, channel=6
                        )
                        if not any(
                            a.start < note.end and note.start < a.end
                            for a in upper[bar] + lines[bar]
                        ):
                            upper[bar].append(note)
            pads[bar] = result

    def flatten(groups):
        return sorted(n for row in groups.values() for n in row)

    lead.notes = flatten(lines)
    if 7 not in locked:
        chords.notes = flatten(pads)
    if 11 not in locked:
        song.tracks[11].notes = flatten(upper)
    if cfg.get("transitions56"):
        for prev_s, s in zip(report["sections"], report["sections"][1:]):
            bar = s["first_bar"] - 1
            cut = bar * BAR
            if bar < 1:
                continue
            rising = s["name"] in ("Drop", "Build")
            returning = s["name"] == "Verse"
            reserve = 480 if rising or not returning else 240
            edge = min([cut - reserve] + [a for a, b in gaps if cut - BAR < a < cut and b >= cut])
            # A response on the counter track leads into the next section's root.
            lane = song.tracks[10]
            added = 0
            if (rising or returning) and 10 not in locked and lane.notes:
                dest = timbre52.nearest(chart[bar][:1], 69)
                source = timbre52.nearest(chart[bar - 1][:3], dest - 3 if rising else dest + 3)
                if source == dest:
                    source = timbre52.nearest(chart[bar - 1][:3], dest - 5 if rising else dest + 5)
                tick = edge - (480 if rising else 600)
                stop = window(tick, edge - 30)
                if stop - tick >= 240:
                    template = lane.notes[0]
                    lane.notes = [n for n in lane.notes if not (tick <= n.start < edge)]
                    if not any(n.start < tick < n.end for n in lane.notes):
                        first = replace(
                            template,
                            start=tick,
                            end=stop,
                            pitch=source,
                            velocity=74 if rising else 61,
                        )
                        lane.notes.append(first)
                        added = 1
                        if rising and stop - tick >= 400:
                            mid = tick + 240
                            lane.notes[-1] = replace(first, end=mid - 25)
                            lane.notes.append(
                                replace(
                                    first,
                                    start=mid,
                                    pitch=timbre52.nearest(scale, round((source + dest) / 2)),
                                    velocity=86,
                                )
                            )
                            added += 1
                        lane.notes.sort()
            # Pull the rhythm section back before a verse or breakdown.
            for i in (1, 2, 3, 4, 5, 6, 7, 9):
                if i in locked:
                    continue
                track = song.tracks[i]
                release = cut - (120 if rising else 360 if returning else 480)
                track.notes = [
                    replace(n, end=release)
                    if n.start < release < n.end and n.start >= cut - BAR
                    else n
                    for n in track.notes
                    if not release <= n.start < cut
                ]
            changes.append(dict(bar=bar + 1, source=prev_s["name"], target=s["name"], pickup=added))
    for s in report["sections"]:
        a = (s["first_bar"] - 1) * BAR
        for t in song.tracks[1:]:
            s.setdefault("notes", {})[t.name] = sum(
                a <= n.start < a + s["bars"] * BAR for n in t.notes
            )
    report["harmony56"] = dict(
        gates=gates, colors=colors, transitions=changes, custom=bool(profile)
    )
