"""Symbolic arrangement review on Studio's normalized 480 PPQ grid."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from random import Random
from statistics import median

from .core import Note
from .workshop import MEASURE as BAR

NAMES = "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split()
TRIADS = [
    (NAMES[r] + suffix, tuple((r + d) % 12 for d in (0, third, 7)))
    for r in range(12)
    for suffix, third in [("", 4), ("m", 3)]
]


def tonal_center(weights):
    if len(weights) < 3:
        return "Недостаточно нот", ()
    estimates = []
    for root in range(12):
        for label, steps in [("мажор", (0, 2, 4, 5, 7, 9, 11)), ("минор", (0, 2, 3, 5, 7, 8, 10))]:
            scale = tuple((root + d) % 12 for d in steps)
            score = (
                sum(weights[k] for k in scale)
                + 0.35 * weights[root]
                + 0.16 * weights[scale[4]]
                + 0.09 * weights[scale[2]]
            )
            estimates.append((score, NAMES[root] + " · " + label, scale))
    _, label, scale = max(estimates)
    return label, scale


def chord(weights, scale):
    if not weights:
        return "—", ()
    if len(weights) < 3:
        return " / ".join(NAMES[p] for p in sorted(weights)) + " ?", tuple(weights)

    def score(item):
        _, pcs = item
        return (
            sum(weights[k] for k in pcs)
            + 0.1 * weights[pcs[0]]
            + 0.02 * weights.total() * sum(p in scale for p in pcs)
        )

    name, pcs = max(TRIADS, key=score)
    if sum(weights[p] for p in pcs) < 0.60 * weights.total() or not all(weights[p] for p in pcs):
        return "?", tuple(k for k, _ in weights.most_common(3))
    return name, pcs


def grid(song):
    total = max(t.length() for t in song.tracks)
    if song.ppq != 480 or total % BAR:
        raise ValueError("Нужен проект Studio с сеткой 4/4.")
    bins = [[] for _ in range(total // BAR)]
    occupied = defaultdict(set)
    for i, t in enumerate(song.tracks[1:], 1):
        for n in t.notes:
            for bar in range(n.start // BAR, (n.end - 1) // BAR + 1):
                occupied[i].add(bar)
                if t.role != "drums":
                    bins[bar].append(
                        (max(n.start, bar * BAR), min(n.end, (bar + 1) * BAR), i, n.pitch)
                    )
    return bins, occupied


def harmony(bins, omit=None):
    frames = []
    overall = Counter()
    for events in bins:
        weights = Counter()
        for a, b, i, p in events:
            if i != omit:
                weights[p % 12] += b - a
        frames.append(weights)
        overall.update(weights)
    key, scale = tonal_center(overall)
    return key, scale, [chord(frame, scale) for frame in frames]


def clashes(song):
    # Sweep original intervals so overlaps crossing bar lines count once.
    events = sorted(
        (n.start, n.end, i, n.pitch)
        for i, t in enumerate(song.tracks[1:], 1)
        if t.role != "drums"
        for n in t.notes
    )
    active = {}
    for a, b, i, p in events:
        for q in (p - 1, p, p + 1):
            for j, stop in active.get(q, {}).items():
                overlap = min(stop, b) - a
                if i == j or overlap < 240 or (q == p and (p >= 55 or overlap < 480)):
                    continue
                yield a, b, i, j, p, q, overlap
        voices = active.setdefault(p, {})
        voices[i] = max(voices.get(i, 0), b)


def review(song):
    bins, occupied = grid(song)
    key, _, chords = harmony(bins)
    issues = []
    pairs = {}
    for a, b, i, j, p, q, length in clashes(song):
        pair = (a // BAR, min(i, j), max(i, j))
        if length > pairs.get(pair, (0,))[0]:
            pairs[pair] = (length, a, b, i, j, p, q)

    def name(x):
        return NAMES[x % 12] + str(x // 12 - 1)

    for length, a, b, i, j, p, q in pairs.values():
        label = "Низкий унисон" if p == q else "Малая секунда"
        issues.append(
            dict(
                index=i,
                other=j,
                first=a // BAR + 1,
                last=(b - 1) // BAR + 1,
                text=f"{label} · {name(p)} / {name(q)} · {length / 480:.2g} дол.",
            )
        )
    gaps = []
    for i in range(1, len(song.tracks)):
        used = sorted(occupied[i])
        if not used:
            if bins:
                gaps.append(dict(index=i, other=0, first=1, last=len(bins), text="Пустая партия"))
            continue
        for left, right in zip([-1] + used, used + [len(bins)]):
            if right - left <= 1:
                continue
            gaps.append(
                dict(
                    index=i,
                    other=0,
                    first=left + 2,
                    last=right,
                    text="Внутри партии" if left >= 0 and right < len(bins) else "На краю партии",
                )
            )
    gaps.sort(key=lambda g: (g["text"] != "Внутри партии", g["first"]))
    return dict(key=key, chords=[c[0] for c in chords], issues=issues, gaps=gaps)


def fill(song, index, start, end, seed):
    bins, occupied = grid(song)
    track = song.tracks[index]
    empty = [b for b in range((start + BAR - 1) // BAR, end // BAR) if b not in occupied[index]]
    if not empty:
        raise ValueError("Выделите хотя бы один полностью пустой такт.")
    if len(empty) > 64:
        raise ValueError("Выберите до 64 пустых тактов за раз.")
    _, scale, chords = harmony(bins)
    channel = (
        track.notes[0].channel
        if track.notes
        else next(
            (e["channel"] for e in track.events if "channel" in e),
            9 if track.role == "drums" else 0,
        )
    )
    center = (
        int(median(n.pitch for n in track.notes))
        if track.notes
        else (40 if track.role == "bass" else 64)
    )
    drum = track.role == "drums"
    if not drum and not scale and any(not chords[b][1] for b in empty):
        raise ValueError("Для заполнения нужны ноты в этой или соседних партиях.")
    patterns = defaultdict(list)
    for n in sorted(track.notes):
        patterns[n.start // BAR].append(n)
    variants = []
    for k, (label, amount) in enumerate(
        zip(["Деликатно", "Умеренно", "Смело"], [0.32, 0.61, 0.94])
    ):
        rng = Random(seed + k)
        notes = []
        last = center
        for bar in empty:
            origin = bar * BAR
            ref = patterns[min(patterns, key=lambda b: abs(b - bar))] if patterns else []
            if drum:
                hits = sorted({(n.start % BAR, n.pitch) for n in ref}) or [
                    (0, 36),
                    (480, 38),
                    (960, 36),
                    (1440, 38),
                ]
                if k == 0:
                    hits = hits[::2]
                if k == 2:
                    extra = (hits[-1][0] + 240) % BAR
                    if extra <= BAR - 60 and all(abs(extra - t) >= 60 for t, _ in hits):
                        hits = sorted(hits + [(extra, hits[-1][1])])
                prior = {}
                for offset, p in reversed(hits):
                    t = origin + offset
                    notes.append(
                        Note(t, min(t + 100, prior.get(p, origin + BAR)), p, 68 + k * 16, channel)
                    )
                    prior[p] = t
                continue
            pcs = chords[bar][1] or (scale[0], scale[2], scale[4])
            # Preserve expressive offsets without splitting a chord into tiny notes.
            offsets = []
            for tick in sorted({n.start % BAR for n in ref}):
                if tick <= BAR - 60 and (not offsets or tick - offsets[-1] >= 60):
                    offsets.append(tick)
                if len(offsets) == 16:
                    break
            if not offsets:
                offsets = [0, 480, 960, 1440]
            if k == 0:
                offsets = offsets[::2]
            if k == 2:
                for candidate in (720, 1680, 1440, 360):
                    if all(abs(t - candidate) >= 90 for t in offsets):
                        offsets.append(candidate)
                offsets.sort()
            for j, offset in enumerate(offsets):
                t = origin + offset
                stop = origin + (offsets + [BAR])[j + 1]
                duration = max(1, round((stop - t) * (0.95 - 0.08 * k)))
                sounding = [
                    p for a, b, i, p in bins[bar] if a < t + duration and b > t and i != index
                ]
                available = [
                    p
                    for p in range(max(0, center - 11), min(127, center + 11) + 1)
                    if p % 12 in pcs
                ]

                def cost(p):
                    return (
                        sum(18 for x in sounding if abs(x - p) == 1 or x == p < 55)
                        + abs(p - last) * 0.4
                        + abs(p - center) * 0.35
                        + 4 * (p == last)
                        + 4 * (p % 12 != pcs[0] and (j == 0 or track.role == "bass"))
                        + rng.random() * (k + 1) * 2
                    )

                last = min(available, key=cost)
                pitches = [last]
                if track.role in ("chords", "pad"):
                    pitches = [min((p for p in available if p % 12 == pc), key=cost) for pc in pcs]
                for p in pitches:
                    notes.append(
                        Note(t, t + duration, p, 73 + 10 * k + 5 * (offset % 480 == 0), channel)
                    )
        variants.append(dict(name=label, strength=amount, notes=[asdict(n) for n in sorted(notes)]))
    return dict(
        counter=False,
        neural=False,
        summary=f"Заполнить пустые такты · {len(empty)}",
        variants=variants,
    )


def repair(song, index, start, end):
    track = song.tracks[index]
    notes = sorted(n for n in track.notes if start <= n.start and n.end <= end)
    if not notes or len(notes) > 512:
        raise ValueError("Нужно выделить от 1 до 512 целых нот.")
    bins, _ = grid(song)
    _, scale, chords = harmony(bins, index)
    nearby = [
        (i, n)
        for i, t in enumerate(song.tracks[1:], 1)
        if t.role != "drums"
        for n in t.notes
        if n.start < end and n.end > start
    ]
    problems = {}
    for n in notes:
        simultaneous = [(i, m) for i, m in nearby if n.start < m.end and m.start < n.end]
        if any(
            i != index
            and (
                (abs(n.pitch - m.pitch) == 1 and overlap >= 240)
                or (n.pitch == m.pitch < 55 and overlap >= 480)
            )
            for i, m in simultaneous
            for overlap in [min(n.end, m.end) - max(n.start, m.start)]
        ):
            problems[n] = [m.pitch for i, m in simultaneous]
    if not problems:
        raise ValueError("В выделенных целых нотах нет длительных конфликтов.")
    variants = []
    seen = set()
    for k, label in enumerate(["Деликатно", "Умеренно", "Смело"]):
        out = []
        for n in notes:
            if n not in problems:
                out.append(n)
                continue
            busy = problems[n] + [m.pitch for m in out if m.end > n.start]
            pcs = chords[n.start // BAR][1]
            pool = [
                p
                for p in range(max(0, n.pitch - 12), min(128, n.pitch + 13))
                if all(abs(p - q) > 1 for q in busy)
            ]
            if not pool:
                raise ValueError("Нет свободных нот в пределах октавы.")

            def cost(p):
                return abs(p - n.pitch) + 3 * (p % 12 not in scale) + 3 * (p % 12 not in pcs)

            ranked = sorted(pool, key=cost)
            out.append(replace(n, pitch=ranked[min(k, len(ranked) - 1)]))
        fingerprint = tuple(out)
        if fingerprint not in seen:
            seen.add(fingerprint)
            variants.append(
                dict(name=label, strength=[0.32, 0.61, 0.94][k], notes=[asdict(n) for n in out])
            )
    return dict(
        counter=False,
        neural=False,
        summary=f"Смена высоты конфликтующих нот · {len(problems)}",
        variants=variants,
    )
