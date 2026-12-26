"""Small timbre network and deterministic, seekable mono bass voices."""

import json
from pathlib import Path

import numpy as np

VOICES = ("wobble", "growl", "808", "reese", "sub")
# Fixed one-hot order in the original 9-input checkpoint.
KEYS = ("dubstep", "brostep", "brazilian-phonk", "riddim-dubstep", "melodic-dubstep")
SHAPES = ((9, 16), (16,), (16, 7), (7,))


def features(key, notes, drop):
    if key in ("trap", "dark-trap", "hard-trap", "trap-metal"):
        key = "brazilian-phonk"  # shared 808 family
    density = min(1, len(notes) / 8)
    gate = min(1, sum(n.end - n.start for n in notes) / 1920)
    energy = sum(n.velocity for n in notes) / (127 * max(1, len(notes)))
    return [float(key == k) for k in KEYS] + [density, gate, energy, float(drop)]


def validate(net):
    if not isinstance(net, list) or len(net) != 4:
        raise ValueError("Bass network schema")
    result = []
    for values, shape in zip(net, SHAPES, strict=True):
        a = np.asarray(values, dtype="f")
        if a.shape != shape or not np.isfinite(a).all() or np.any(abs(a) > 20):
            raise ValueError("Bass network weights")
        result.append(a)
    return result


def predict(x, net):
    w, b, v, c = validate(net)
    return np.tanh(x @ w + b) @ v + c


def default_net():
    return json.loads(Path(__file__).with_name("bass29.json").read_text())


def design(track, sections, key, adapter, strength, override):
    bins = {}
    for n in track.notes:
        bins.setdefault(n.start // 1920, []).append(n)
    bars = [
        (s["first_bar"] - 1 + i, s["name"] == "Drop") for s in sections for i in range(s["bars"])
    ]
    active = [(i, d) for i, d in bars if i in bins]
    if not active:
        return override or "sub", {}
    x = np.array([features(key, bins[i], d) for i, d in active], dtype="f")
    logits = predict(x, default_net())
    if adapter is not None and strength:
        logits += (predict(x, adapter) - logits) * (strength / 100)
    name = override or VOICES[int(logits[:, :5].mean(0).argmax())]
    curves = {}
    for j, k in enumerate(["motion", "drive"]):
        values = 1 / (1 + np.exp(-np.clip(logits[:, 5 + j], -12, 12)))
        curves[k] = [
            dict(tick=i * 1920, value=round(float(y), 4)) for (i, _), y in zip(active, values)
        ]
    return name, curves


def synth(preset, pitch, t, duration, beats, motion, drive, rate):
    f = 440 * 2 ** ((pitch - 69) / 12)
    tau = 2 * np.pi
    phase = tau * f * t
    lfo = 0.5 - 0.5 * np.cos(tau * beats * (2 if preset == "wobble" else 4))
    sine = np.sin(phase)
    if preset == "808":
        tone = np.sin(phase + tau * f * 0.037 * (1 - np.exp(-65 * t))) * np.exp(-t * (1.3 - motion))
    elif preset == "reese":
        detune = tau * t * f * 0.009
        tone = 0.45 * sine + 0.28 * (np.sin(phase + detune) + np.sin(phase - detune))
        for k in range(2, 8):
            if k * f * 1.01 < rate * 0.45:
                tone += (
                    motion
                    * (np.sin(k * (phase + detune)) + np.sin(k * (phase - detune)))
                    * (0.53 / k)
                )
    elif preset == "growl":
        depth = (0.6 + motion * 3.6) * (0.25 + 0.75 * lfo)
        tone = 0.42 * sine + 0.58 * np.sin(
            phase + depth * np.sin(phase * 2 + 0.65 * np.sin(phase * 3))
        )
    elif preset == "wobble":
        cutoff = 1 + motion * (1 + 9 * lfo)
        tone = sine * 0.71
        for k in (2, 3, 5, 7, 9, 11):
            if k * f < rate * 0.45:
                tone += np.sin(k * phase) * (0.95 / k) / (1 + (k / cutoff) ** 4)
    else:
        tone = sine * (1 - 0.15 * motion * lfo)
    env = np.minimum(1, t * 230) * np.clip(1 - (t - duration) * 25, 0, 1)
    return 0.78 * env * np.tanh(tone * (1 + drive * 3.5))
