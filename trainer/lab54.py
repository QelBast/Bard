"""Fit paired spectra from procedural tones and local isolated instrument notes."""

import argparse
import wave
from pathlib import Path

import numpy as np
import torch

from bard.lab54 import FAMILIES, SCHEMA, features

from .designer53 import fit


def extract(path):
    # Last component of the file stem is the recorded MIDI note.
    midi = int(path.stem.split("_")[-1])
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        if not (
            36 <= midi <= 84
            and ch in (1, 2)
            and w.getsampwidth() == 2
            and 22050 <= rate <= 96000
            and 0.28 * rate <= n <= 5 * rate
        ):
            raise ValueError(f"Нужен WAV PCM16, 0,28–5 сек, MIDI 36–84 · {path.name}")
        x = np.frombuffer(w.readframes(n), "<i2").reshape(-1, ch).mean(1)
    if len(x) != n or abs(x).max() < 32:
        raise ValueError(f"Пустая или повреждённая нота · {path.name}")
    x = x[np.argmax(abs(x) > 0.04 * abs(x).max()) :]
    if len(x) < rate * 0.26:
        raise ValueError(f"Слишком короткая нота · {path.name}")
    hz = 440 * 2 ** ((midi - 69) / 12)

    def spectrum(t):
        y = x[round(rate * t) : round(rate * t) + round(rate * 0.09)]
        m = 4 * len(y)
        bins = abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)), m))
        if bins.max() < len(y):
            raise ValueError(f"Нет устойчивого звука · {path.name}")
        amps = []
        for i in range(1, 13):
            k = round(hz * i * m / rate)
            width = max(3, round(0.012 * k))
            amps.append(max(bins[k - width : k + width + 1], default=0))
        if amps[0] < 0.05 * bins.max():
            raise ValueError(f"Проверьте высоту ноты · {path.name}")
        return np.array(amps) / max(amps)

    return np.r_[spectrum(0), spectrum(0.16)]


def bank(root):
    rng = np.random.default_rng(54)
    h = np.arange(1.0, 13)
    rows = []
    val = []
    custom = {}
    if root:
        paths = [(f, p) for f in FAMILIES for p in sorted((root / f).glob("*.wav"))]
        if not 1 <= len(paths) <= 256:
            raise ValueError("Укажите 1–256 WAV в подпапках keys, guitar, bell, strings, flute")
        for f, p in paths:
            custom.setdefault(f, []).append(extract(p))
    for f, tilt in zip(FAMILIES, [1.25, 0.65, 1.55, 0.84, 1.9]):
        for j in range(640):
            a, b, c = rng.random(3)
            wave0 = h ** (-tilt)
            if f == "keys":
                wave0 *= np.where(h % 4 == 0, 0.22, 1)
            if f == "bell":
                wave0[[2, 5, 8]] = [0.51, 0.32, 0.15]
            if f == "guitar":
                wave0 *= np.where(h % 2 == 0, 0.52, 1)
            if f == "strings":
                wave0[2:5] *= 1.55
            if f == "flute":
                wave0[2:] *= 0.23
            base = np.mean(custom[f], axis=0) if f in custom else np.r_[wave0, wave0 * h ** (-0.55)]
            target = base.reshape(2, 12) * h ** ((a - 0.5) * 0.85)
            target[:, 1:3] *= 0.5 + b
            target[0, 3:] *= 0.55 + c
            (val if j % 5 == 0 else rows).append(
                (features(f, a, b, c), target.ravel().clip(0.001, 0.999))
            )
    return rows, val, sum(map(len, custom.values()))


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(54)
    torch.set_num_threads(2)
    fit(*bank(root), out, device, epochs, SCHEMA, 40)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs)
