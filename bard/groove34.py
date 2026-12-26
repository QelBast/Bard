"""CPU inference for the optional joint kick and bass profile."""

from dataclasses import replace

import numpy as np


def features(lanes):
    k, s, h = np.moveaxis(lanes, -1, 0)
    p = np.arange(16) * np.pi / 8
    return np.stack(
        [
            k,
            np.roll(k, 1, -1),
            np.roll(k, -1, -1),
            s,
            h,
            *[np.broadcast_to(f(p * n), k.shape) for n in (1, 4) for f in (np.sin, np.cos)],
        ],
        axis=-1,
    )


def validate(g):
    if not isinstance(g, dict) or type(g.get("bars")) is not int or g["bars"] <= 0:
        raise ValueError("Проверьте профиль ритма")
    for key, shape in [
        ("w", (9, 12)),
        ("b", (12,)),
        ("v", (12, 1)),
        ("c", (1,)),
        ("lanes", (4, 16)),
        ("swing", ()),
        ("together", ()),
    ]:
        a = np.asarray(g.get(key))
        lo, hi = (
            (0, 1)
            if key in ("lanes", "together")
            else (-0.25, 0.4)
            if key == "swing"
            else (-50, 50)
        )
        if (
            a.shape != shape
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or a.min() < lo
            or a.max() > hi
        ):
            raise ValueError("Повреждены параметры ритма")
    return g


def predict(g, lanes):
    hidden = np.tanh(features(lanes) @ g["w"] + g["b"])
    return 1 / (1 + np.exp(-np.clip((hidden @ g["v"] + g["c"])[..., 0], -30, 30)))


def arrange(song, sections, g, strength, pinned, seed):
    rng = np.random.default_rng(seed + 3400)
    changes = [0] * 4
    if not strength:
        return changes
    amount = strength / 100
    patterns = np.array(g["lanes"])
    parts = [1, 2, 3, 5]
    active = {
        bar
        for s in sections
        if s["name"] in ("Verse", "Drop", "Chorus")
        for bar in range(s["first_bar"] - 1, s["first_bar"] - 1 + s["bars"])
    }
    grouped = {}
    for i in parts:
        for j, n in enumerate(song.tracks[i].notes):
            grouped.setdefault((i, n.start // 1920), []).append(j)
    for bar in sorted(active):
        base = bar * 1920
        lanes = np.zeros((16, 3))
        for lane, i in enumerate(parts):
            track = song.tracks[i]
            indexes = grouped.get((i, bar), [])
            if not indexes:
                continue
            indexes.sort(key=lambda j: track.notes[j].start)
            notes = [track.notes[j] for j in indexes]

            def slot(n):
                return min(15, (n.start - base + 60) // 120)

            if i not in pinned and patterns[lane].max() > 0:
                score = patterns[lane].copy()
                if lane == 3:
                    score = 0.32 * score + 0.68 * predict(g, lanes)
                    # Reinforce the reference's tendency to attack with or between kicks.
                    score += (g["together"] - 0.5) * 0.42 * lanes[:, 0]
                score += rng.uniform(-0.055, 0.055, 16)
                for j, n in enumerate(notes):
                    current = slot(n)
                    if rng.random() > amount or n.start % 120 or current == 0:
                        continue
                    if lane == 1 and current in (4, 8, 12):
                        continue
                    left = notes[j - 1].start + 75 if j else base
                    right = notes[j + 1].start - 75 if j + 1 < len(notes) else base + 1810
                    candidates = [
                        k
                        for k in range(max(1, current - 2), min(16, current + 3))
                        if left <= base + k * 120 <= right
                    ]
                    if not candidates:
                        continue
                    pos = max(candidates, key=lambda k: score[k] - 0.025 * abs(k - current))
                    if score[pos] - score[current] < 0.08:
                        pos = current
                    when = base + pos * 120
                    if pos % 2:
                        when += round(g["swing"] * 120 * amount)
                    if not left <= when <= right or when == n.start:
                        continue
                    notes[j] = replace(n, start=when, end=when + n.end - n.start)
                    changes[lane] += 1
                for j, n in enumerate(notes):
                    stop = notes[j + 1].start if j + 1 < len(notes) else base + 1920
                    if n.end > stop and stop > n.start:
                        n = replace(n, end=stop)
                    track.notes[indexes[j]] = n
            if lane < 3:
                for n in notes:
                    lanes[slot(n), lane] = 1
    return changes
