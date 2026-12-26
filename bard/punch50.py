"""Trap articulation and portable CPU model for 808 note lengths."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .trap42 import KEYS

DEFAULT = Path(__file__).with_suffix(".json")
SCHEMA = "bard.punch/1"


def context(notes, kicks, genre, ppq):
    for n, nxt in zip(notes, notes[1:]):
        gap = nxt.start - n.start
        if gap <= 0:
            continue
        beat = n.start / ppq
        x = [float(genre == k) for k in KEYS] + [
            min(4, gap / ppq) / 4,
            float(n.start in kicks),
            float(nxt.start in kicks),
            min(12, abs(nxt.pitch - n.pitch)) / 12,
            float(beat % 1 == 0),
            float(beat % 4 == 0),
        ]
        yield n, x, min(gap, 3 * ppq)


def load(path=DEFAULT):
    if path.stat().st_size > 32000:
        raise ValueError("Профиль баса слишком большой")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Нужен профиль баса 5.0")
    params = [np.asarray(w, dtype="f") for w in data.get("weights", [])]
    if [w.shape for w in params] != [(24, 10), (24,), (1, 24), (1,)] or any(
        not np.isfinite(w).all() or abs(w).max() > 100 for w in params
    ):
        raise ValueError("Некорректная сеть баса")
    return params


def predict(params, x):
    w, b, v, c = params
    return 1 / (
        1 + np.exp(-np.clip(np.tanh(np.asarray(x, dtype="f") @ w.T + b) @ v.T + c, -20, 20))
    )


def apply(project, report):
    cfg = report["settings"]
    key = cfg.get("genre")
    if key not in KEYS or any(
        cfg.get(k) for k in ("context", "legacy46", "legacy47", "legacy48", "legacy49")
    ):
        return {}
    bass, drums = cfg.get("bass50", 0) / 100, cfg.get("drums50", 0) / 100
    if not (bass or drums):
        return {}
    locked = set(report.get("pinned", []))
    strength = dict(zip(KEYS, (0.82, 0.72, 1, 1)))
    drops = set()
    for s in report["sections"]:
        if s["name"] == "Drop":
            drops.update(range(s["first_bar"] - 1, s["first_bar"] - 1 + s["bars"]))

    def weight(t):
        return 1 if t // 1920 in drops else 0.68

    lanes = {}
    for i in range(1, 6):
        amount = (bass if i == 5 else drums) * strength[key]
        if not amount or i in locked:
            continue
        lanes[i] = {
            "bite50" if i == 5 else "punch50": [
                dict(tick=b * 1920, value=round(amount * weight(b * 1920), 4))
                for b in range(len(report["chart"]))
            ]
        }
    kicks = {n.start for n in project.tracks[1].notes}
    custom = None
    if cfg.get("feel") or cfg.get("swing", 50) != 50:
        # Humanization can move a unison off the kick by a few milliseconds.
        kicks.update(
            n.start
            for n in project.tracks[5].notes
            if any(n.start + d in kicks for d in range(-24, 25))
        )
    if 5 in lanes:
        notes = sorted(project.tracks[5].notes)
        rows = list(context(notes, kicks, key, project.ppq))
        custom = report.pop("_punch_profile", None)
        params = load(custom or DEFAULT)
        lengths = {}
        if rows:
            for (n, _, gap), y in zip(rows, predict(params, [r[1] for r in rows]).flatten()):
                limit = min(gap, 1920 - n.start % 1920)
                # Never extend a note into an arrangement break.
                for lo, hi in report.get("evolution49", {}).get("rests", []):
                    if n.start < lo < n.start + limit:
                        limit = lo - n.start
                ratio = 0.60 * float(y) + 0.40 * (0.96 if n.start in kicks else 0.60)
                lengths[n] = max(
                    1,
                    min(
                        limit,
                        round(
                            (1 - bass) * (n.end - n.start)
                            + bass * ratio * limit * cfg.get("bass_gate", 100) / 100
                        ),
                    ),
                )
        wheel = {0: 0.5}
        updated = []
        for n in notes:
            length = lengths.get(n, n.end - n.start)
            power = bass * weight(n.start)
            if length >= 180 and n.start in kicks:
                if n.start:
                    wheel[n.start - 1] = 0.5
                wheel[n.start] = 0.5 + 0.39 * power
                wheel[n.start + 40] = 0.5 + 0.10 * power
                wheel[n.start + 80] = 0.5
                if length >= 390 and n.start % 1920 >= 960:
                    wheel[n.start + length - 100] = 0.5
                    wheel[n.start + length - 30] = 0.5 - 0.42 * power
                    wheel[n.start + length] = 0.5
            updated.append(
                replace(
                    n,
                    end=n.start + length,
                    velocity=max(
                        1, min(127, round(n.velocity + power * (10 if n.start in kicks else -6)))
                    ),
                )
            )
        project.tracks[5].notes = updated
        if len(wheel) > 1:
            lanes[5]["bend39"] = [dict(tick=t, value=v) for t, v in sorted(wheel.items())]
    for i in range(1, 5):
        if i not in lanes:
            continue
        track = project.tracks[i]
        accented = []
        for n in track.notes:
            step = n.start % 480
            delta = (
                (14 if step == 0 else 6)
                if i < 3
                else (10 if step == 0 else -9 if step % 240 else 1)
            )
            accented.append(
                replace(
                    n,
                    velocity=max(1, min(127, round(n.velocity + drums * weight(n.start) * delta))),
                )
            )
        track.notes = accented
    report["punch50"] = dict(
        bass=bass, drums=drums, tracks=list(lanes), custom=bool(5 in lanes and custom)
    )
    return lanes


def color(signal, t, pitch, duration, elapsed, amount):
    hz = 440 * 2 ** ((pitch - 69) / 12)
    while hz > 72:
        hz *= 0.5
    phase = 2 * np.pi * hz * (elapsed + 0.010 * (1 - np.exp(-85 * t)))
    env = np.minimum(1, t * 210) * np.clip(1 - (t - duration) * 25, 0, 1)
    attack = np.exp(-11 * t)
    layer = np.sin(phase) + (0.23 + 0.27 * attack) * np.sin(2 * phase) + 0.16 * np.sin(3 * phase)
    grit = np.tanh(layer * (1.6 + attack * 2.1))
    return signal * (1 - 0.5 * amount) + amount * env * (0.65 * grit + 0.24 * np.sin(phase))


def transient(data, t, amount, kick):
    # Shape the transient locally, without block history or extra latency.
    env = np.exp(-t * (27 if kick else 65))
    shaped = np.tanh(data * (1.55 + 1.6 * env)) * (0.80 + 0.48 * env)
    if kick:
        shaped += (
            0.32 * np.sin(2 * np.pi * (53 * t + 1.45 * (1 - np.exp(-112 * t)))) * np.exp(-17 * t)
        )
    return data + amount * (shaped - data)
