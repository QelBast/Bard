"""Portable, non-audio conditioning for quantized Bard arrangements."""

from dataclasses import replace

import numpy as np


def validate(stem):
    if not isinstance(stem, dict):
        raise ValueError("Проверьте профиль партий")
    for key, shape in (
        ("bass", (16,)),
        ("drums", (16,)),
        ("activity", ()),
        ("transitions", (24, 24)),
    ):
        a = np.asarray(stem.get(key))
        if (
            a.dtype.kind not in "iuf"
            or a.shape != shape
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
        ):
            raise ValueError("Недопустимый профиль партий")
        if key == "transitions" and (a.sum(1) > 1.001).any():
            raise ValueError("Проверьте переходы аккордов")
    return stem


def condition(song, stem, strength, pinned):
    if not strength:
        return
    for i, t in enumerate(song.tracks):
        if t.role not in ("drums", "bass") or i in pinned:
            continue
        pattern = np.array(stem[t.role])
        gain = 1 + np.clip((pattern - pattern.mean()) * 0.65, -0.28, 0.28) * strength / 100
        updated = []
        for j, n in enumerate(t.notes):
            slot = ((n.start + 60) // 120) % 16
            v = int(np.clip(round(n.velocity * gain[slot]), 1, 127))
            end = n.end
            if t.role == "bass" and pattern.max() > 0:
                factor = 1 + (stem["activity"] - 0.5) * 0.65 * strength / 100
                limit = t.notes[j + 1].start if j + 1 < len(t.notes) else t.end
                limit = min(limit, (n.start // 1920 + 1) * 1920)
                end = min(max(n.end, limit), n.start + max(1, round((end - n.start) * factor)))
            updated.append(replace(n, velocity=v, end=end))
        t.notes = updated
