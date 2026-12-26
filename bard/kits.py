"""Genre kits. Only read WAV files from a folder explicitly selected for generation."""

import base64
import re
import wave
from pathlib import Path

import numpy as np

from .bass import KEYS

ROLES = ("kick", "snare", "hat", "perc")
ROOTS = (36, 38, 42, 45)
RATE = 44100
ALIASES = (
    {"kick", "bd", "бочка"},
    {"snare", "sd", "clap", "снейр"},
    {"hat", "hats", "hihat", "хэт"},
    {"perc", "percussion", "tom", "cowbell", "перкуссия"},
)


def built_in(key, index):
    family = 2 if key in ("trap", "dark-trap", "hard-trap", "trap-metal") else KEYS.index(key)
    freq, decay, snap, metal = [
        (47, 10, 0.35, 1),
        (53, 15, 0.92, 1.5),
        (58, 18, 0.65, 2.3),
        (50, 14, 0.72, 1.8),
        (49, 11, 0.52, 1.25),
    ][family]
    t = np.arange(int(RATE * [0.44, 0.31, 0.14, 0.24][index])) / RATE
    noise = np.random.default_rng(290 + family).normal(size=len(t))
    bright = np.diff(noise, prepend=0)
    tau = 2 * np.pi
    if index == 0:
        x = np.sin(tau * (freq * t + 3.6 * (1 - np.exp(-49 * t)))) * np.exp(
            -decay * t
        ) + snap * bright * 0.15 * np.exp(-520 * t)
    elif index == 1:
        x = (noise * 0.42 + np.sin(tau * (160 + freq) * t) * 0.68) * np.exp(
            -(13 + snap * 10) * t
        ) + snap * 0.23 * bright * np.exp(-37 * t)
    elif index == 2:
        x = bright * np.exp(-(45 + metal * 14) * t)
    else:
        x = (
            np.sin(tau * 320 * metal * t) + 0.67 * np.sin(tau * 491 * metal * t) + noise * 0.19
        ) * np.exp(-22 * t)
    return x


def read_wave(path):
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        if (
            w.getsampwidth() != 2
            or w.getnchannels() not in (1, 2)
            or not 8000 <= rate <= 192000
            or not 0 < w.getnframes() <= rate * 2
        ):
            raise ValueError("Use PCM16 one-shots up to 2 seconds")
        audio = (
            np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1)
        )
        if not np.max(np.abs(audio)):
            raise ValueError("Silent sample")
        return np.interp(np.arange(0, len(audio), rate / RATE), np.arange(len(audio)), audio)


def kit(key, folder, seed, design="classic", extras=None, selected=None):
    files = []
    if folder:
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError("Папка семплов недоступна")
        files = sorted(
            p
            for p in folder.iterdir()
            if p.suffix.lower() == ".wav" and p.is_file() and not p.is_symlink()
        )
    for i, role in enumerate(ROLES):
        tag = "trap" if key in ("dark-trap", "hard-trap") else key.split("-")[0]
        matches = []
        for path in files:
            tokens = set(re.findall(r"\w+", path.stem.lower().replace("_", " ")))
            if not tokens & ALIASES[i]:
                continue
            if tag == "dubstep" and tokens & {"melodic", "riddim", "brostep"}:
                continue
            if (
                tokens & {"trap", "dubstep", "brostep", "phonk", "brazilian", "riddim", "melodic"}
                and tag not in tokens
                and not (tag == "brazilian" and "phonk" in tokens)
            ):
                continue
            matches.append((tag not in tokens and "phonk" not in tokens, path))
        name = f"{key} · {role}"
        audio = None
        for priority in (False, True):
            options = [p for generic, p in matches if generic == priority]
            if options:
                k = seed % len(options)
                for p in options[k:] + options[:k]:
                    try:
                        audio = read_wave(p)
                    except (ValueError, OSError, wave.Error, EOFError):
                        continue
                    name = p.name
                    break
            if audio is not None:
                break
        layered = audio is None and design != "classic"
        if selected:
            name, audio = selected[i]
            layered = True
        elif layered:
            from .drums37 import hit

            audio = hit(key, i, seed, design, extras)
            name += f" · {design} 37"
        elif audio is None:
            audio = built_in(key, i)
        peaks = [31900, 29600, 12600, 15600] if layered else [31000, 23700, 14500, 18500]
        if (
            layered
            and design == "auto"
            and key in ("trap", "dark-trap", "hard-trap", "trap-metal")
            and i == 3
        ):
            peaks[i] = 8700
        if selected:
            peaks = [31600, 25900, 11900, 13200]
        fade = min(128, len(audio))
        audio[-fade:] *= np.linspace(1, 0, fade)
        pcm = (audio / max(1e-8, np.max(np.abs(audio))) * peaks[i]).astype("<i2")
        yield dict(
            name=name,
            pcm=base64.b64encode(pcm).decode("ascii"),
            channels=1,
            root=ROOTS[i],
            one_shot=True,
        )
