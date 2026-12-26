"""Export a level-matched A/B excerpt of a completed mix, without changing the masters."""

import argparse
import wave
from pathlib import Path

import numpy as np


def extract(path, start, duration):
    with wave.open(str(path)) as f:
        if f.getsampwidth() != 3 or f.getnchannels() != 2:
            raise ValueError("Expected SoundCraft stereo PCM24 WAV")
        rate = f.getframerate()
        f.setpos(round(start * rate))
        raw = f.readframes(round(duration * rate))
        a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        value = a[:, 0] + (a[:, 1] << 8) + (a[:, 2] << 16)
        return rate, ((value ^ 0x800000) - 0x800000) / 8388608.0


def compare(folder, start, seconds):
    if start < 0 or seconds <= 0:
        raise ValueError("Invalid excerpt")
    rate, a = extract(folder / "before.wav", start, seconds)
    other, b = extract(folder / "mix.wav", start, seconds)
    if rate != other or a.shape != b.shape or not len(a):
        raise ValueError("Incompatible excerpts")
    levels = [np.sqrt(np.mean(x * x)) for x in (a, b)]
    if not min(levels):
        raise ValueError("Silent excerpt")
    for name, x, rms in zip(("A", "B"), (a, b), levels):
        with wave.open(str(folder / (name + ".wav")), "wb") as f:
            f.setparams((2, 2, rate, 0, "NONE", "not compressed"))
            f.writeframes(np.rint(x * (32767 * min(levels) / rms)).astype("<i2").tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("start", type=float)
    p.add_argument("seconds", type=float)
    compare(**vars(p.parse_args()))
