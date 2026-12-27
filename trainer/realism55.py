"""Train note response curves and package playable velocity layers."""

import argparse
import base64
import json
import wave
from pathlib import Path

import numpy as np
import torch

from bard.realism55 import FAMILIES, SCHEMA, features

from .designer53 import fit


def sample(path):
    # pitch_velocity_take.wav, or a single MIDI number from a 5.4 bank.
    parts = path.stem.split("_")
    if not parts[0].isdigit() and parts[-1].isdigit():
        parts = [parts[-1]]
    pitch = int(parts[0])
    velocity = int(parts[1]) if len(parts) > 1 else 90
    with wave.open(str(path)) as w:
        n = w.getnframes()
        rate = w.getframerate()
        channels = w.getnchannels()
        if not (
            36 <= pitch <= 84
            and 1 <= velocity <= 127
            and channels in (1, 2)
            and w.getsampwidth() == 2
            and 22050 <= rate <= 96000
            and 0.15 * rate <= n <= 5 * rate
        ):
            raise ValueError(f"Проверьте ноту WAV · {path.name}")
        x = np.frombuffer(w.readframes(n), "<i2").reshape(-1, channels).mean(1)
    if len(x) != n or abs(x).max() < 32:
        raise ValueError("Нет сигнала")
    x = x[np.argmax(abs(x) > 0.015 * abs(x).max()) :]
    if len(x) < 0.12 * rate:
        raise ValueError("Слишком короткая нота")
    # Bandlimit before decimation.
    if rate != 22050:
        spectrum = np.fft.rfft(x)
        spectrum[np.fft.rfftfreq(len(x), 1 / rate) > 10400] = 0
        x = np.fft.irfft(spectrum, n=len(x))
        x = np.interp(np.arange(0, len(x) - 1, rate / 22050), np.arange(len(x)), x)
    x = x[:44100]
    x /= abs(x).max() + 1e-9
    x[-440:] *= np.linspace(1, 0, 440)
    energy = np.sqrt(np.mean(x[: len(x) // 110 * 110].reshape(-1, 110) ** 2, axis=1))
    peak = energy.max()
    attack = np.argmax(energy > 0.82 * peak) / 30
    damping = 1 - energy[len(energy) * 2 // 3 :].mean() / peak
    brightness = np.mean(abs(np.diff(x))) / (np.mean(abs(x)) + 0.0001) * 2.5
    target = np.clip([attack, damping, brightness], 0.01, 0.99)
    return dict(
        pitch=pitch, velocity=velocity, pcm=base64.b64encode((x * 30000).astype("<i2")).decode()
    ), target


def train(root, out, device, epochs):
    if not 1 <= epochs <= 500:
        raise ValueError("1–500 эпох")
    torch.manual_seed(55)
    torch.set_num_threads(2)
    rng = np.random.default_rng(55)
    rows = []
    val = []
    bank = {}
    custom = []
    if root:
        files = [(f, p) for f in FAMILIES for p in sorted((root / f).glob("*.wav"))]
        if not 1 <= len(files) <= 64:
            raise ValueError("Нужно 1–64 WAV в папках keys, guitar, bell, strings, flute")
        for f, p in files:
            entry, y = sample(p)
            bank.setdefault(f, []).append(entry)
            custom.append((features(f, entry["pitch"], entry["velocity"]), y))
    for f, base in zip(
        FAMILIES,
        [
            (0.06, 0.53, 0.32),
            (0.04, 0.64, 0.68),
            (0.03, 0.42, 0.55),
            (0.54, 0.12, 0.4),
            (0.29, 0.17, 0.16),
        ],
    ):
        for i in range(480):
            pitch = int(rng.integers(36, 85))
            v = int(rng.integers(24, 128))
            p = (pitch - 60) / 36
            u = v / 127 - 0.6
            target = np.clip(
                np.array(base) + [-0.12 * u, 0.18 * p - 0.18 * u, 0.5 * u + 0.12 * p], 0.01, 0.99
            )
            (val if i % 5 == 0 else rows).append((features(f, pitch, v), target))
    if custom:
        rows.extend(custom * max(1, 600 // len(custom)))
    fit(rows, val, len(custom), out, device, epochs, SCHEMA, 32)
    if bank:
        data = json.loads(out.read_bytes())
        data["samples"] = bank
        out.write_text(json.dumps(data), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train(a.dataset, a.out, a.device, a.epochs)
