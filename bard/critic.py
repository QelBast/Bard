"""Transparent ranking heuristics for Bard modern projects in 4/4."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .core import Project

WEIGHTS = dict(harmony=24, contour=13, motifs=18, rhythm=10, bass_kick=12, contrast=12, coverage=11)


def avg(values):
    return mean(values) if values else 0.0


def score(project, report):
    bar = 4 * project.ppq
    beat = project.ppq
    chart = report["chart"]
    tracks = {t.name: sorted(t.notes) for t in project.tracks}
    if report.get("performance"):
        # Compare the written sixteenth-note pattern, independent of the played feel.
        step = beat // 4
        tracks = {
            name: [
                replace(
                    n,
                    start=round(n.start / step) * step,
                    end=max(n.end, round(n.start / step) * step + 1),
                )
                for n in notes
            ]
            for name, notes in tracks.items()
        }
    lead = tracks["Lead"]
    bass = tracks["Synth Bass"]
    kicks = {n.start for n in tracks["Kick"]}
    density = [0] * len(chart)
    aligned = []
    for t in project.tracks:
        notes = tracks[t.name]
        valid = []
        for i, n in enumerate(notes):
            idx = n.start // bar
            density[idx] += 1
            if t.role == "drums" or t.name == "Arrangement":
                continue
            chord = chart[idx]
            ok = n.pitch % 12 in chord
            if (
                not ok
                and t.name in ("Lead", "Countermelody")
                and n.start % beat
                and 0 < i < len(notes) - 1
            ):
                a, b = notes[i - 1], notes[i + 1]
                ok = (
                    a.start // bar == b.start // bar == idx
                    and b.start - a.start <= beat
                    and a.pitch % 12 in chord
                    and b.pitch % 12 in chord
                    and 0 < abs(a.pitch - n.pitch) <= 2
                    and 0 < abs(b.pitch - n.pitch) <= 2
                )
            valid.append(float(ok))
        if t.role != "drums" and t.name != "Arrangement":
            aligned.append(avg(valid))
    leaps = [abs(a.pitch - b.pitch) for a, b in zip(lead, lead[1:]) if b.start - a.start <= bar]
    contour = avg([1 if 0 < d <= 7 else 0.45 if d == 0 else 0.2 if d <= 12 else 0 for d in leaps])
    motifs = []
    roots = {}
    focus = []
    energy = {}
    for s in report["sections"]:
        start = s["first_bar"] - 1
        bars = range(start, start + s["bars"])
        energy.setdefault(s["name"], []).append(mean(density[i] for i in bars))
        if s["name"] in ("Verse", "Chorus", "Drop"):
            focus.extend(bars)
            for i in bars[::4]:
                phrase = [
                    {(n.start % bar, n.pitch) for n in lead if n.start // bar == j}
                    for j in range(i, i + 4)
                ]
                if s["name"] not in roots:
                    roots[s["name"]] = phrase
                    continue
                original = roots[s["name"]]

                def similarity(offset):
                    pairs = list(zip(original[offset : offset + 2], phrase[offset : offset + 2]))
                    return sum(len(a & b) for a, b in pairs) / max(
                        1, sum(len(a | b) for a, b in pairs)
                    )

                # Reward a recognizable call and an answer with both novelty and continuity.
                change = 1 - similarity(2)
                motifs.append(
                    similarity(0) * min(1.0, change * 3, (1 - change) * 2 + 0.3)
                    if any(phrase[2:])
                    else 0.0
                )
    low = avg(energy.get("Breakdown", []))
    high = avg(energy.get("Drop", []))
    patterns = Counter(tuple(n.start % bar for n in lead if n.start // bar == i) for i in focus)
    rhythm = 1 - max(patterns.values(), default=0) / max(1, len(focus)) if focus else 0
    coverage = avg(
        [avg([int(any(n.start // bar == i for n in part)) for i in focus]) for part in (bass, lead)]
    )
    bass_hits = {n.start for n in bass}
    pulse = avg([int(bool({x for x in bass_hits & kicks if x // bar == i})) for i in focus])
    parts = dict(
        harmony=avg(aligned),
        contour=contour,
        motifs=avg(motifs),
        rhythm=rhythm,
        bass_kick=pulse,
        contrast=max(0, min(1, (high - low) / max(1, high) * 1.7)),
        coverage=coverage,
    )
    return dict(
        total=round(sum(WEIGHTS[k] * v for k, v in parts.items()), 4),
        components={k: round(v, 4) for k, v in parts.items()},
    )


def select(generate, seed, count):
    if count < 1:
        raise ValueError("Need at least one candidate")
    winner = None
    results = []
    for current in range(seed, seed + count):
        project, report = generate(current)
        result = score(project, report)
        results.append(dict(seed=current, **result))
        if winner is None or result["total"] > winner[0]:
            winner = result["total"], current, project, report
    _, best, project, report = winner
    report["critic"] = dict(version=1, weights=WEIGHTS, selected_seed=best, candidates=results)
    return project, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    print(
        json.dumps(
            score(
                Project.load(folder / "track.bard"),
                json.loads((folder / "arrangement.json").read_text()),
            ),
            indent=2,
        )
    )
