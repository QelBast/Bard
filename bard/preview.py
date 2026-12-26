"""Bounded-memory stereo synthesis for Studio. VST paths come only from explicit UI choices."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from .core import Project

RATE = 44100
TAU = np.pi * 2


def voice(role, n, t, duration, rng, elapsed=None):
    f = 440 * 2 ** ((n.pitch - 69) / 12)
    phase = TAU * f * (t if elapsed is None else elapsed)
    if role == "sub":
        return (
            np.sin(phase) * np.minimum(1, t * 200) * np.clip(1 - (t - duration) * 16, 0, 1) * 0.84
        )
    if role in ("bell", "keys", "pluck"):
        depth, loss = {"bell": (2.3, 2.1), "keys": (1.2, 1.4), "pluck": (3.0, 6.5)}[role]
        ratio = 2.73 if role == "bell" else 2
        tone = np.sin(phase + depth * np.exp(-5 * t) * np.sin(phase * ratio))
        return (
            tone
            * 0.55
            * np.minimum(1, t * 400)
            * np.exp(-loss * t)
            * np.clip(1 - (t - duration) * 3, 0, 1)
        )
    if role == "drums":
        noise = rng.uniform(-1, 1, size=len(t)).astype("f")
        if n.pitch == 36:
            return np.sin(TAU * (49 * t - 3.3 * np.exp(-55 * t))) * np.exp(-10 * t)
        if n.pitch in (42, 46):
            return 0.21 * np.diff(noise, prepend=0) * np.exp(-t * (15 if n.pitch == 46 else 60))
        return (0.55 * noise + 0.5 * np.sin(phase * 2.4)) * np.exp(-22 * t)
    attack, release, decay, strength = {
        "pad": (0.12, 0.45, 0.24, 0.23),
        "bass": (0.003, 0.06, 1.6, 0.86),
        "lead": (0.01, 0.17, 1.2, 0.55),
        "counter": (0.025, 0.18, 1.7, 0.4),
        "arp": (0.003, 0.12, 9, 0.44),
        "chords": (0.007, 0.1, 6, 0.32),
    }.get(role, (0.025, 0.14, 1, 0.35))
    env = np.minimum(1, t / min(attack, duration)) * np.clip(1 - (t - duration) / release, 0, 1)
    tone = np.sin(phase)
    if role in ("lead", "pad", "counter"):
        tone = 0.6 * tone + 0.4 * np.sin(phase * 1.003)
    for k in range(2, 7):
        if k * f < RATE / 2:
            tone += np.sin(k * phase) * (0.65 / k) * np.exp(-t * k * decay)
    return tone * env * np.exp(-t * decay) * strength


def render(snapshot, out, first, last, channels):
    song = Project.load(snapshot)
    from .live import BLOCK, Engine

    if not 0 <= first < last <= song.tracks[0].end:
        raise ValueError("Проверьте диапазон тактов.")
    if not channels:
        raise ValueError("Включите хотя бы одну партию.")
    engine = Engine(song, channels)
    engine.attach(snapshot)
    engine.seek(first)
    last_frame = round(last * engine.factor)
    with wave.open(str(out), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", ""))
        while engine.frame < last_frame:
            samples = engine.pull(min(BLOCK, last_frame - engine.frame))
            wav.writeframesraw((samples * 32768).astype("<i2").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("wave", type=Path)
    parser.add_argument("mix", type=Path)
    args = parser.parse_args()
    render(args.project, args.wave, **json.loads(args.mix.read_text(encoding="utf8")))
