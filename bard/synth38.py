"""Neural timbre reconstruction at generation time, stereo unison at playback."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .synth35 import lookup

KEYS = tuple(f"tone38_{i}" for i in range(2, 18))
# spectral slope, pulse width, attack, decay, release, gain, detune cents
PATCHES = {
    "lead": (0.82, 0.31, 0.009, 1.06, 0.145, 0.54, 8),
    "pad": (1.12, 0.46, 0.15, 0.22, 0.45, 0.23, 13),
    "chords": (0.66, 0.24, 0.004, 7.1, 0.12, 0.32, 6),
}


def validate(profile):
    if not isinstance(profile, dict) or not profile or not profile.keys() <= PATCHES.keys():
        raise ValueError("Неверные партии синтезатора")
    for v in profile.values():
        x = np.asarray(v)
        if (
            x.shape != (16,)
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("Некорректный спектр синтезатора")


@lru_cache(maxsize=1)
def weights():
    return tuple(np.asarray(x) for x in json.loads(Path(__file__).with_suffix(".json").read_text()))


def design(data, report, mode, width, space, profile, amount):
    if mode == "classic":
        return
    if profile:
        validate(profile)
    w, b, v, c = weights()
    h = np.arange(2, 18)
    used = {}
    for i, t in enumerate(data["tracks"]):
        role = t.get("role")
        if role not in PATCHES or i in data.get("pinned", []):
            continue
        if data.get("studio_mix", {}).get(str(i), {}).get("instrument", "auto") != "auto":
            continue
        slope, pulse = PATCHES[role][:2]
        slope += {"warm": 0.52, "bright": -0.23, "auto": 0}[mode]
        genre = report.get("identity41", {}).get("genre")
        envelope = 0
        if role == "lead" and mode == "auto" and not (profile and role in profile and amount):
            slope, pulse, envelope = {
                "trap": (1.25, 0.49, 7.8),
                "dark-trap": (1.6, 0.47, 5.7),
                "hard-trap": (0.62, 0.26, 8.3),
                "trap-metal": (0.28, 0.41, 3.5),
                "brazilian-phonk": (0.49, 0.16, 11),
                "dubstep": (1.45, 0.38, 3),
                "brostep": (0.53, 0.32, 4),
                "riddim-dubstep": (0.73, 0.13, 6),
                "techno": (0.92, 0.2, 9),
                "deep-house": (1.24, 0.28, 5),
                "tech-house": (0.85, 0.46, 8),
                "dnb": (0.92, 0.39, 2),
            }.get(genre, (slope, pulse, 0))
        x = (0.5 + 0.6 * abs(np.sin(np.pi * pulse * h))) / h**slope
        personal = bool(profile and role in profile and amount)
        if personal:
            x = x + (np.asarray(profile[role]) - x) * (amount / 100)
        code = 1 / (1 + np.exp(-(np.sqrt(x) @ w + b)))
        harmonics = (1 / (1 + np.exp(-(code @ v + c)))) ** 2
        curves = t.setdefault("curves", {})
        for k, y in zip(KEYS, harmonics, strict=True):
            curves[k] = [dict(tick=0, value=round(float(y), 6))]
        if envelope and genre in ("dark-trap", "hard-trap", "trap-metal"):
            curves["drive42"] = [
                dict(tick=0, value={"dark-trap": 0.2, "hard-trap": 0.5, "trap-metal": 1}[genre])
            ]
        if envelope:
            curves["decay41"] = [dict(tick=0, value=envelope / 12)]
        curves["width38"] = [dict(tick=0, value=width / 100)]
        curves["space38"] = [dict(tick=0, value=space / 100)]
        melody = report.get("melody47")
        if melody and role == "lead" and mode == "auto" and not personal and not melody["manual"]:
            for j, key in enumerate(("bell47", "grit47")):
                curves[key] = [
                    dict(tick=1920 * k, value=round(color[j], 5))
                    for k, color in enumerate(melody["colors"])
                ]
            curves.pop("drive42", None)
            curves["decay41"] = [
                dict(
                    tick=0,
                    value={"trap": 0.34, "dark-trap": 0.18, "hard-trap": 0.36, "trap-metal": 0.25}[
                        genre
                    ],
                )
            ]
        used[role] = "reference" if personal else mode
    report["synth38"] = dict(voices=used, width=width, space=space)


def profile(curves):
    if all(k in curves for k in KEYS):
        x = tuple(curves[k][1, 0] for k in KEYS)
        validate({"lead": x})
        return x
    return None


@lru_cache(maxsize=128)
def table(partials, limit):
    coeff = np.zeros(1025, dtype=complex)
    coeff[1 : limit + 1] = -1j * np.array((1, *partials[: limit - 1]))
    x = np.fft.irfft(coeff)
    return (x / (np.sqrt(np.mean(x * x)) * 1.5)).astype("f")


def voice(
    role,
    partials,
    pitch,
    t,
    duration,
    rate,
    width,
    elapsed=None,
    drive=0,
    bell=None,
    grit=None,
    color=None,
    morph=None,
):
    _, _, attack, decay, release, gain, cents = PATCHES[role]
    hz = 440 * 2 ** ((pitch - 69) / 12)
    tab = table(partials, max(1, min(17, int((0.47 if elapsed is None else 0.415) * rate / hz))))
    cycle = (t if elapsed is None else elapsed) * hz
    if role == "lead":
        cycle = cycle + 0.000024 * hz * np.sin(2 * np.pi * 5.3 * t) * np.minimum(t * 5, 1)
    elif role == "chords":
        cycle = cycle + 0.00034 * hz * (1 - np.exp(-48 * t))
    if morph is not None:
        second, position, depth, spread = morph
        cents = 2 + spread * 20
        cycle += 0.105 * depth * np.sin(4 * np.pi * cycle) * np.exp(-10 * t)
    detune = 2 ** (cents / 1200)
    a = lookup(tab, cycle * detune + 0.08)
    b = lookup(tab, cycle / detune - 0.08)
    mid = 0.69 * lookup(tab, cycle) + 0.205 * (a + b)
    side = 0.37 * (a - b) * width
    if morph is not None:
        bright = table(second, max(1, min(17, int(0.38 * rate / hz))))
        amount = np.clip(position + 0.3 * np.exp(-7 * t) - 0.13, 0, 1)
        mid += amount * (lookup(bright, cycle) - lookup(tab, cycle)) * 0.82
    env = (
        np.minimum(1, t / min(attack, max(duration, 1 / rate)))
        * np.exp(-decay * t)
        * np.clip(1 - (t - duration) / release, 0, 1)
    )
    if role == "lead" and bell is not None:
        # A struck tine: the upper partial decays faster than the fundamental.
        chime = np.sin(
            2 * np.pi * cycle * 2.71 + 0.7 * np.exp(-21 * t) * np.sin(2 * np.pi * cycle * 1.41)
        )
        chime = chime * np.exp(-6 * t) + 0.44 * np.sin(2 * np.pi * cycle * 4.18) * np.exp(-14 * t)
        mid = mid * (1 - 0.38 * bell) + bell * (0.54 * chime + 0.36 * np.sin(2 * np.pi * cycle))
        side += 0.16 * bell * chime * width
    if role == "lead" and grit is not None:
        # Two slightly detuned strings, a fifth and a short pick transient.
        strings = lookup(tab, 0.5 * cycle) + 0.59 * lookup(tab, 0.74915 * cycle)
        pick = np.sin(2 * np.pi * cycle * 3.02) * np.exp(-65 * t)
        crunch = 0.82 * np.tanh((1 + 3 * grit) * (strings + 0.48 * mid + 0.36 * pick))
        mid = (1 - grit) * mid + grit * crunch
        side += 0.35 * width * grit * (lookup(tab, 0.502 * cycle) - lookup(tab, 0.498 * cycle))
        env *= np.exp(-4 * grit * t)
    if role == "lead" and drive:
        if drive < 0.35:
            # A short inharmonic bell transient above the dark pluck.
            mid = 0.78 * mid + 0.44 * np.sin(2 * np.pi * cycle * 2.71) * np.exp(-13 * t)
        elif drive > 0.75:
            # Palm-muted fifth and octave below, driven together before the envelope.
            chug = lookup(tab, 0.5 * cycle) + 0.65 * lookup(tab, 0.74915 * cycle)
            mid = 0.76 * np.tanh(2.8 * (chug + 0.48 * mid))
            side *= 0.55
            env *= np.exp(-6 * t)
        else:
            mid = 0.82 * np.tanh(1.95 * mid)
    if color is not None:
        # The initial pluck is bright, with a softer sustained body.
        attack_mix = color * (0.28 + 0.72 * np.exp(-9 * t))
        transient = np.sin(
            2 * np.pi * cycle * 2 + 0.95 * np.sin(2 * np.pi * cycle) * np.exp(-15 * t)
        )
        mid = mid * (1 - 0.38 * attack_mix) + attack_mix * (
            0.31 * transient + 0.46 * np.tanh(2 * mid)
        )
    return np.stack((mid + side, mid - side)) * (env * gain)
