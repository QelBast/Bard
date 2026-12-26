"""Local before/after suggestions at section boundaries in the open project."""

from dataclasses import asdict, replace

from .neural_critic import frames, predict

BAR = 1920


def score(window):
    axes, _ = predict(window)
    return round(100 * (0.55 * axes["development"] + 0.45 * axes["interaction"]), 1)


def inspect(song):
    bars = song.tracks[0].end // BAR
    if bars < 3 or song.ppq != 480:
        return []
    marks = {
        e["time"] // BAR
        for e in song.tracks[0].events
        if e["type"] == "marker" and e["time"] % BAR == 0
    }
    boundaries = sorted(b for b in marks if 2 <= b < bars) or list(range(8, bars, 8))
    x = frames(song, bars)
    result = []
    for b in boundaries:
        before = x[b - 2 : b, :, 9].sum() / 2
        after = x[b : min(bars, b + 2), :, 9].sum() / min(2, bars - b)
        if before + after == 0:
            continue
        first, last = max(0, b - 2), min(bars, b + 2)
        rating = score(x[first:last])
        issue = (
            "Слабый контраст"
            if abs(before - after) < 0.16 * (before + after)
            else "Спад энергии"
            if after < before
            else "Подъём энергии"
        )
        result.append(dict(first=first + 1, last=last, boundary=b + 1, score=rating, text=issue))
    return sorted(result, key=lambda r: r["score"])


def produce(song, start, end, boundary):
    pivot = (boundary - 1) * BAR
    if (
        song.ppq != 480
        or not 0 <= start < pivot < end <= song.tracks[0].end
        or start % BAR
        or end % BAR
        or end - start > 8 * BAR
    ):
        raise ValueError("Выберите переход в анализе трека.")
    candidates = []
    for i, t in enumerate(song.tracks[1:], 1):
        if t.role == "lead":
            continue
        notes = [n for n in t.notes if start <= n.start and n.end <= end]
        if notes:
            candidates.append((i, t, notes))
    if not candidates:
        raise ValueError("Здесь нет целых нот сопровождения для правки.")
    priority = ["drums", "bass", "counter", "arp", "chords", "pad"]
    candidates.sort(key=lambda row: priority.index(row[1].role) if row[1].role in priority else 99)
    # Keep the proposal readable, prefer one part per role.
    parts = {}
    for i, t, notes in candidates:
        parts.setdefault(t.role, (i, t, notes))
    selected = list(parts.values())[:4]
    plans = [
        dict(
            index=i,
            key=t.role,
            actions=["producer"],
            neural=True,
            counter=False,
            summary=f"Переход к такту {boundary}",
            variants=[],
        )
        for i, t, _ in selected
    ]
    base = frames(song, song.tracks[0].end // BAR)[start // BAR : end // BAR]
    original = score(base)
    options = []
    for mode, name in enumerate(["Подъём", "Разрядка", "Акценты"]):
        trial = [song.tracks[0]]
        changes = []
        for i, t, notes in selected:
            out = []
            for n in notes:
                d = (n.start - pivot) / BAR
                if mode == 0:
                    gain = 0.73 + 0.38 * (1 + d / 2) if d < 0 else 1.13 - 0.06 * d
                elif mode == 1:
                    gain = 1 - 0.35 * (1 + d / 2) if d < 0 else 0.85 + 0.07 * d
                else:
                    gain = 1.17 if n.start % 480 < 90 else 0.84
                if (
                    mode == 1
                    and -0.25 <= d < 0
                    and t.role in ("arp", "chords", "counter", "drums")
                    and len(notes) > 1
                ):
                    continue
                out.append(replace(n, velocity=max(1, min(127, round(n.velocity * gain)))))
            if not out:
                out = [replace(notes[0], velocity=max(1, notes[0].velocity // 2))]
            if mode == 0 and t.role == "drums":
                drum = next((n for n in notes if n.pitch in (38, 39, 42)), None)
                if drum:
                    for j in range(3, 0, -1):
                        tick = pivot - 120 * j
                        if not any(
                            n.pitch == drum.pitch and n.start < tick + 75 and n.end > tick
                            for n in t.notes
                        ):
                            out.append(
                                replace(drum, start=tick, end=tick + 75, velocity=108 - 12 * j)
                            )
            changes.append(sorted(out))
        edited = {i: new for (i, _, _), new in zip(selected, changes, strict=True)}
        for i, t in enumerate(song.tracks[1:], 1):
            keep = [
                n for n in t.notes if start <= n.start < end and (i not in edited or n.end > end)
            ]
            trial.append(
                replace(
                    t,
                    notes=[
                        replace(n, start=n.start - start, end=n.end - start)
                        for n in keep + edited.get(i, [])
                    ],
                )
            )
        rating = score(frames(replace(song, tracks=trial), (end - start) // BAR))
        options.append((rating, name, changes))
    for rating, name, changes in sorted(options, key=lambda x: -x[0]):
        for plan, notes in zip(plans, changes, strict=True):
            plan["variants"].append(
                dict(name=f"{name} {rating:.1f}", notes=[asdict(n) for n in notes], strength=1.0)
            )
    plans[0]["summary"] += f"   ·   Neural Critic до правки {original:.1f} / 100"
    return dict(parts=plans)
