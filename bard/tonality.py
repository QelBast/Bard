"""Diatonic triads, dominant sevenths and short passing tones."""

from .planner import TRIADS

SCALES = {
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
}


def palette(mode):
    scale = SCALES[mode]
    return [i for i, c in enumerate(TRIADS[:24]) if set(c) <= set(scale)]


def passing(notes, scale):
    # Fill a weak subdivision between two adjacent chord tones. Preserve bar boundaries.
    out = []
    for i, (pos, p, length) in enumerate(notes):
        if i + 1 < len(notes):
            end, q, _ = notes[i + 1]
            mid = (pos + end) // 2
            if pos // 16 == end // 16 and 2 <= end - pos <= 4 and mid % 4 and 3 <= abs(p - q) <= 4:
                step = next(
                    (
                        x
                        for x in range(min(p, q) + 1, max(p, q))
                        if x % 12 in scale and max(abs(x - p), abs(x - q)) <= 2
                    ),
                    None,
                )
                if step is not None:
                    out.extend([(pos, p, min(length, mid - pos)), (mid, step, end - mid)])
                    continue
        out.append((pos, p, length))
    return out
