"""Voice leading and chord-aware development of a four-bar theme."""


def pitches(chord, low, high):
    return [n for n in range(low, high + 1) if n % 12 in chord]


def movement(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True))


def voice_lead(chart):
    # Shortest path through all close-position inversions, including section joins.
    costs = {(): 0}
    parents = []
    for chord in chart:
        notes = pitches(chord, 52, 77)
        layer = {}
        for i in range(len(notes) - 2):
            triad = tuple(notes[i : i + 3])
            layer[triad] = min(
                (cost + (movement(prev, triad) if prev else 0), prev)
                for prev, cost in costs.items()
            )
        costs = {v: c + 0.04 * abs(v[1] - 63) for v, (c, _) in layer.items()}
        parents.append({v: p for v, (_, p) in layer.items()})
    path = []
    v = min(costs, key=costs.get)
    for layer in reversed(parents):
        path.append(v)
        v = layer[v]
    return path[::-1]


def develop(theme, chords, variation):
    if not variation:
        return theme, "statement"
    # Keep the call intact. Change the answer in the chord-tone scale,
    # retaining onset times and the original phrase boundaries.
    mode = ("sequence_up", "inversion", "sequence_down")[(variation - 1) % 3]
    answer = []
    anchor = next(p for pos, p, _ in theme if pos >= 32)
    for pos, p, length in theme:
        if pos >= 32:
            choices = pitches(chords[pos // 16], 63, 86)
            if mode == "inversion":
                target = 2 * anchor - p
                if pos >= 48:
                    target -= 3
            else:
                target = p + (4 if mode == "sequence_up" else -4)
            p = min(choices, key=lambda q: abs(q - target) + 0.22 * abs(q - answer[-1][1]))
            if pos >= 48 and mode == "inversion":
                length = max(1, (length + 1) // 2)
        answer.append((pos, p, length))
    return answer, mode
