"""Spectral autoencoder and seekable, pitch-limited bass tables."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .synth35 import lookup

KEYS = tuple(f"partial37_{h}" for h in range(2, 26))


def validate(x):
    a = np.asarray(x)
    if (
        a.shape != (24,)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("Некорректный спектр баса")
    return a


@lru_cache(maxsize=1)
def weights():
    return tuple(np.asarray(x) for x in json.loads(Path(__file__).with_suffix(".json").read_text()))


def design(style, source, amount, depth):
    h = np.arange(2, 26)
    center, width, edge = {
        "brostep": (10, 2, 0.91),
        "riddim-dubstep": (15, 1.6, 0.85),
        "melodic-dubstep": (6, 3, 0.49),
        "brazilian-phonk": (4, 1.3, 0.34),
    }.get(style, (8, 2.6, 0.68))
    x = np.minimum(
        1,
        0.8 / h**0.85
        + edge * np.exp(-0.5 * ((h - center) / width) ** 2) * np.where(h % 2, 1, 0.48),
    )
    if source is not None:
        x = x + (validate(source) - x) * amount / 100
    w, b, v, c = weights()
    code = 1 / (1 + np.exp(-(np.sqrt(x) @ w + b)))
    profile = (1 / (1 + np.exp(-(code @ v + c)))) ** 2
    return {
        k: [dict(tick=0, value=round(float(val), 6))]
        for k, val in zip((*KEYS, "resynth"), [*profile, depth / 100], strict=True)
    }


def spectrum(curves):
    if "resynth" in curves and all(k in curves for k in KEYS):
        return tuple(validate([curves[k][1, 0] for k in KEYS]))
    return None


@lru_cache(maxsize=128)
def tables(profile, limit):
    h = np.arange(2, limit + 1)
    amps = np.asarray(profile)[: len(h)]

    def form(center):
        coeff = amps * (0.15 + np.exp(-0.5 * ((h - center) / 2.6) ** 2))
        spec = np.zeros(1025, dtype=complex)
        spec[h] = -1j * coeff * np.exp(1j * h * h * 0.17)
        wave = np.fft.irfft(spec)
        return (wave / max(1e-7, np.abs(wave).max())).astype("f")

    return form(4), form(14)


def blend(original, profile, pitch, t, duration, phase, patch, rate, amount):
    hz = 440 * 2 ** ((pitch - 69) / 12)
    limit = min(25, int(rate * 0.39 / hz))
    if limit < 2:
        return original
    a, b = tables(profile, limit)
    morph, fm, cutoff, drive, motion = patch
    rad = 2 * np.pi * t * hz
    sweep = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
    position = np.clip(0.32 * morph + 0.33 * cutoff + motion * (sweep - 0.28), 0, 1)
    cycle = t * hz + 0.012 * fm * np.sin(rad * 2) * min(1, rate / (100 * hz))
    body = lookup(a, cycle) * (1 - position) + lookup(b, cycle) * position
    env = np.minimum(1, t * 260) * np.clip(1 - (t - duration) * 28, 0, 1)
    sound = env * (0.38 * np.sin(rad) + 0.47 * np.tanh(body * (1.9 + drive * 3)))
    return original + (sound - original) * amount
