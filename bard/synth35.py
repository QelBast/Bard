"""Seekable wavetable/FM bass, continuous LFO phase and post-fader ducking."""

from functools import lru_cache

import numpy as np

PARAMS = ("morph", "fm", "cutoff", "drive", "motion")
DEFAULT = (0.42, 0.28, 0.55, 0.25, 0.55)


@lru_cache(maxsize=16)
def bank(harmonics):
    theta = np.arange(2048) * 2 * np.pi / 2048

    def wave(exponent, odd):
        x = sum(np.sin(theta * h) / h**exponent for h in range(1, harmonics + 1, 2 if odd else 1))
        return (x / np.max(abs(x))).astype("f")

    return wave(1.05, False), wave(0.78, True)


def lookup(table, cycle):
    u = cycle * 2048
    idx = np.floor(u).astype(np.int64)
    return table[idx & 2047] + (table[(idx + 1) & 2047] - table[idx & 2047]) * (u - idx)


def synth(pitch, t, duration, phase, patch, rate):
    morph, fm, cutoff, drive, motion = patch
    hz = 440 * 2 ** ((pitch - 69) / 12)
    lfo = 0.5 - 0.5 * np.cos(phase * (2 * np.pi))
    cycle = t * hz
    rad = cycle * (2 * np.pi)
    sub = np.sin(rad)
    # Bound upper partials of both tables before frequency modulation.
    a, b = bank(min(16, max(1, int(0.24 * rate / hz))))
    idx = fm * (0.2 + 0.8 * (1 - motion + motion * lfo)) * min(1, rate / (80 * hz))
    carrier = cycle + idx * 0.05 * np.sin(rad * 2 + 0.4 * np.sin(3 * rad))
    mix = np.clip(morph + motion * (lfo - 0.5) * 0.72, 0, 1)
    wave = lookup(a, carrier) * (1 - mix) + lookup(b, carrier) * mix
    bright = cutoff * (1 - 0.84 * motion * (1 - lfo))
    mod = np.sin(rad + idx * 4.5 * np.sin(2 * rad))
    raw = 0.46 * sub + 0.54 * ((1 - bright) * mod + bright * wave)
    env = np.minimum(1, t * 235) * np.clip(1 - (t - duration) * 27, 0, 1)
    return 0.8 * env * np.tanh(raw * (1 + drive * 3.1))


def phase_curve(curve):
    if curve is None:
        return None
    ticks, values = curve
    speed = (0.5 + 3.5 * values) / 480
    return ticks, speed, np.r_[0, np.cumsum(np.diff(ticks) * (speed[1:] + speed[:-1]) * 0.5)]


def phase_at(curve, ticks):
    if curve is None:
        return ticks / 240
    x, y, integral = curve
    j = np.maximum(np.searchsorted(x, ticks, side="right") - 1, 0)
    return integral[j] + (ticks - x[j]) * (y[j] + np.interp(ticks, x, y)) * 0.5


class Follower:
    """Fast attack, exponential peak release, then a causal 2 ms smoothing window."""

    def __init__(self, rate):
        self.rate = rate
        self.tail = np.zeros(max(1, round(0.002 * rate)) - 1)
        self.peak = 0.0

    def process(self, kick, release):
        n = len(kick)
        steps = 1 / (self.rate * (0.035 + 0.255 * release))
        clock = np.cumsum(np.broadcast_to(steps, (n,)))
        # Reset the exponential origin regularly even for long offline blocks.
        if n > 4096:
            return np.concatenate(
                [
                    self.process(kick[i : i + 4096], np.broadcast_to(release, (n,))[i : i + 4096])
                    for i in range(0, n, 4096)
                ]
            )
        exp = np.exp(clock)
        envelope = np.maximum.accumulate(np.maximum(kick * exp, self.peak)) / exp
        self.peak = envelope[-1]
        signal = np.r_[self.tail, np.minimum(envelope * 3.5, 1.0)]
        width = len(self.tail) + 1
        self.tail = signal[n:].copy()
        sums = np.r_[0, np.cumsum(signal)]
        return np.clip((sums[width:] - sums[:-width]) / width, 0, 1)


def validate(patch):
    a = np.asarray(patch)
    if (
        a.shape != (5,)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("Проверьте параметры синтезатора")
    return a


def design(track, kick, sections, curves, style, seed, source, amount, controls):
    # Existing timbre network chooses the starting family and motion per bar.
    family = {
        "growl": (0.26, 0.82, 0.58),
        "wobble": (0.66, 0.27, 0.78),
        "reese": (0.18, 0.26, 0.70),
        "sub": (0.75, 0.04, 0.16),
        "808": (0.42, 0.12, 0.23),
        "fm": (0.65, 0.88, 0.3),
    }
    rng = np.random.default_rng(seed + 350)
    color = np.clip(
        np.array(family.get(style, family["wobble"])) + rng.uniform(-0.09, 0.09, 3), 0, 1
    )
    depth, duck, rate = controls
    kicks = {round(n.start / 120) for n in kick.notes}
    bars = {}
    for n in track.notes:
        bars.setdefault(n.start // 1920, []).append(n)
    drops = {
        j
        for s in sections
        if s["name"] == "Drop"
        for j in range(s["first_bar"] - 1, s["first_bar"] - 1 + s["bars"])
    }
    out = {k: [] for k in (*PARAMS, "lfo", "duck", "release")}
    for m, d in zip(curves["motion"], curves["drive"], strict=True):
        tick = m["tick"]
        i = tick // 1920
        drop = i in drops
        notes = bars[i]
        overlap = sum(round(n.start / 120) in kicks for n in notes) / len(notes)
        response = 1 if i % 4 in (2, 3) else -1
        patch = np.array([*color, d["value"], m["value"]])
        if source is not None:
            patch += (validate(source) - patch) * amount / 100
        patch += np.array(
            [
                0.12 * response,
                0.08 * response if drop else -0.12,
                0.1 if drop else -0.09,
                0.07 if drop else -0.06,
                0,
            ]
        )
        patch[-1] *= depth / 100
        cycles = rate or (4 if drop and i % 4 == 3 else 2 if drop or len(notes) > 4 else 1)
        values = [
            *patch,
            (cycles - 0.5) / 3.5,
            duck / 100 * (0.44 + 0.44 * overlap + 0.12 * drop),
            0.55 - 0.032 * min(10, len(notes)),
        ]
        for key, val in zip(out, values, strict=True):
            out[key].append(dict(tick=tick, value=round(float(np.clip(val, 0, 1)), 5)))
    return out
