"""Small deterministic per-genre preference network for four-bar hooks."""

import json
from collections import deque

import numpy as np

from .tonality import TRIADS, palette


def validate(notes):
    stop = 0
    if not isinstance(notes, list) or not 1 <= len(notes) <= 64:
        raise ValueError("Нужна мелодия длиной до четырёх тактов.")
    for n in notes:
        if not isinstance(n, list) or len(n) != 3 or any(type(v) is not int for v in n):
            raise ValueError("Некорректная нота мотива.")
        pos, p, length = n
        if pos < stop or not 2 <= p <= 127 or length <= 0 or pos + length > 64:
            raise ValueError("Нужна одноголосная мелодия на сетке 1/16.")
        stop = pos + length
    return notes


def features(notes):
    a = np.asarray(validate(notes), dtype=float)
    t, p, d = a.T
    delta = np.diff(p) if len(p) > 1 else np.zeros(1)
    pulse = np.bincount(t.astype(int) % 8, minlength=8) / len(p)
    return np.r_[
        len(p) / 24,
        np.ptp(p) / 15,
        len(np.unique(p)) / 10,
        d.mean() / 8,
        d.sum() / 64,
        np.mean(abs(delta)) / 7,
        np.mean(abs(delta) > 5),
        np.mean(delta == 0),
        np.mean(delta > 0),
        np.mean(t % 4 == 0),
        np.mean(t % 2 == 1),
        np.mean(t >= 32),
        pulse,
    ].clip(0, 2)


class HookLearner:
    """Learn scalar utility from signed ratings and pairwise logit differences."""

    def __init__(self, rows, genre):
        local = [r for r in rows if r["genre"] == genre][-256:]
        self.count = len(local)
        if not local:
            return
        left = np.array([features(r["notes"]) for r in local])
        right = np.array(
            [
                features(r["other"]) if r.get("other") else x
                for x, r in zip(left, local, strict=True)
            ]
        )
        paired = np.array([bool(r.get("other")) for r in local])[:, None]
        y = np.array([r["vote"] for r in local])[:, None]
        if not np.isin(y, [-1, 1]).all():
            raise ValueError("Некорректная оценка мотива.")
        x = np.vstack([left, right])
        self.pair_only = bool(paired.all())
        self.center = x.mean(0)
        self.scale = x.std(0).clip(0.14, None)
        x = self.normalize(x)
        rng = np.random.default_rng(230)
        w = rng.normal(0, 0.18, (x.shape[1], 12))
        v = np.zeros((12, 1))
        # Jointly fit the hidden layer and readout. A vote without an
        # opponent is relative to neutral utility, not a synthetic rejection.
        for _ in range(75):
            h = np.tanh(x @ w)
            diff = h[: self.count] - paired * h[self.count :]
            grad = -y / (1 + np.exp(np.clip(y * (diff @ v), -30, 30))) / self.count
            dv = diff.T @ grad + 0.035 * v
            back = np.vstack([grad, -paired.astype(float) * grad]) @ v.T
            dw = x.T @ (back * (1 - h * h)) + 0.012 * w
            w -= 0.12 * dw
            v -= 0.12 * dv
        self.w, self.v = w, v

    def normalize(self, x):
        return np.c_[((x - self.center) / self.scale).clip(-3, 3), np.ones(len(x))]

    def apply(self, scores):
        if not self.count:
            return
        x = self.normalize(np.array([features(s["notes"]) for s in scores]))
        u = (np.tanh(x @ self.w) @ self.v).ravel()
        # Relative votes have no absolute offset. Center across candidates.
        if self.pair_only:
            u -= u.mean()
        # With a single isolated rating prefer similarity to that example.
        radius = np.mean(x[:, :-1] ** 2, axis=1)
        delta = 0.24 * self.count / (self.count + 3) * np.tanh(u / (1 + radius))
        for s, d in zip(scores, delta, strict=True):
            s["base"] = s["total"]
            s["total"] = round(float(np.clip(s["total"] + d, 0, 1)), 5)
            s["adjustment"] = round(s["total"] - s["base"], 5)

    @classmethod
    def load(cls, path, genre):
        if not path:
            return None
        # Decode one record at a time to avoid retaining other genres' note lists.
        text = path.read_text(encoding="utf8").strip()
        if not text.startswith("[") or not text.endswith("]"):
            raise ValueError("Ожидается список оценок мотивов.")
        decoder = json.JSONDecoder()
        rows = deque(maxlen=256)
        pos = 1
        while text[pos].isspace():
            pos += 1
        while pos < len(text) - 1:
            row, pos = decoder.raw_decode(text, pos)
            if row["genre"] == genre:
                rows.append(row)
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos == len(text) - 1:
                break
            if text[pos : pos + 1] != ",":
                raise ValueError("Проверьте список оценок мотивов.")
            pos += 1
            while text[pos].isspace():
                pos += 1
            if pos == len(text) - 1:
                raise ValueError("Лишняя запятая в списке оценок.")
        return cls(rows, genre)


def harmonize(chordsets, notes, tonic, mode):
    """Constrain each section's planner choices with accented motif tones."""
    options = [[(tonic + p) % 12 for p in TRIADS[i]] for i in palette(mode)]
    for name, chords in chordsets.items():
        for bar, original in enumerate(chords):
            tones = [
                (p % 12, (min(n, 8) + 3) * (2 if t % 4 == 0 else 1))
                for t, p, n in notes
                if t // 16 == bar
            ]
            if not tones:
                continue

            def fit(chord):
                support = sum(weight for p, weight in tones if p in chord)
                return (
                    support
                    + (5 if name == "Verse" else 10) * (chord == original)
                    - 4 * (bar > 0 and chord == chords[bar - 1])
                )

            chords[bar] = max(options, key=fit).copy()
