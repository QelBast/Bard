"""Conditioned patch generation, portable presets and per-note synthesis."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import timbre52
from .trap42 import KEYS

DEFAULT = Path(__file__).with_suffix(".json")
SCHEMA = "bard.designer/1"
PRESET = "bard.voice/1"
FAMILIES = ("keys", "guitar", "bell", "strings")
ROLES = timbre52.ROLES
PARAMS = ("attack53", "decay53", "fm53", "noise53", "cutoff53", "body53", "drive53", "motion53")
PROGRAMS = (4, 29, 10, 48)
MAP = {
    "trap": ("keys", "bell", "guitar", "strings", "bell"),
    "dark-trap": ("bell", "keys", "keys", "strings", "guitar"),
    "hard-trap": ("guitar", "bell", "keys", "strings", "keys"),
    "trap-metal": ("guitar", "keys", "guitar", "strings", "bell"),
}


def features(genre, role, family, variation):
    return np.r_[
        np.eye(4)[KEYS.index(genre)],
        np.eye(5)[ROLES.index(role)],
        np.eye(4)[FAMILIES.index(family)],
        variation,
    ].astype("f")


def read(path, schema):
    if path.stat().st_size > 128000:
        raise ValueError("Слишком большой профиль инструмента")
    d = json.loads(path.read_bytes())
    if not isinstance(d, dict) or d.get("schema") != schema:
        raise ValueError("Проверьте формат инструмента")
    return d


def load(path=DEFAULT):
    weights = [np.asarray(t, dtype="f") for t in read(path, SCHEMA).get("weights", [])]
    if [t.shape for t in weights] != [(48, 16), (48,), (8, 48), (8,)] or any(
        not np.isfinite(t).all() or abs(t).max() > 100 for t in weights
    ):
        raise ValueError("Повреждены веса инструмента")
    return weights


def preset(path):
    d = read(path, PRESET)
    v = d.get("variation", [])
    if (
        d.get("genre") not in KEYS
        or d.get("role") not in ROLES
        or d.get("family") not in FAMILIES
        or not isinstance(v, list)
        or len(v) != 3
        or any(type(x) not in (float, int) or not -1 <= x <= 1 for x in v)
    ):
        raise ValueError("Неверная роль или вариант")
    p = d.get("parameters")
    if (
        not isinstance(p, dict)
        or set(p) != set(PARAMS)
        or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in p.values())
    ):
        raise ValueError("Неверные параметры пресета")
    return d


def predict(weights, x):
    w, b, v, c = weights
    return 1 / (1 + np.exp(-np.clip(v @ np.tanh(w @ x + b) + c, -20, 20)))


def enabled(cfg):
    return timbre52.enabled(cfg) and not cfg.get("legacy52")


def arrange(song, report):
    cfg = report["settings"]
    if (
        not enabled(cfg)
        or not cfg.get("identity53")
        or not cfg.get("phrase52")
        or len(song.tracks) < 12
    ):
        return
    if (report.get("hook_composer") or {}).get("manual"):
        return
    key = cfg["genre"]
    locked = set(report.get("pinned", []))
    gaps = report.get("evolution49", {}).get("rests", [])
    kicks = {n.start for n in song.tracks[1].notes}
    moves = 0
    # Leave the first statement intact and vary the reply in each four-bar phrase.
    for i in (7, 8):
        if i in locked:
            continue
        t = song.tracks[i]
        out = []
        for n in t.notes:
            bar, pos = divmod(n.start, 1920)
            section = next(
                s
                for s in report["sections"]
                if s["first_bar"] - 1 <= bar < s["first_bar"] - 1 + s["bars"]
            )
            idx = bar - section["first_bar"] + 1
            if section["name"] not in ("Drop", "Verse"):
                out.append(n)
                continue
            if i == 7:
                if key in ("trap", "dark-trap"):
                    # Roll chord attacks from the bottom up.
                    delay = sum(m.start == n.start and m.pitch < n.pitch for m in t.notes) * (
                        17 if key == "dark-trap" else 10
                    )
                    if delay and n.end - n.start > delay + 30:
                        n = replace(n, start=n.start + delay)
                        moves += 1
                elif key == "hard-trap":
                    n = replace(n, end=min(n.end, n.start + 106))
                    moves += 1
                elif key == "trap-metal":
                    # Leave the low power interval exposed.
                    pcs = report["chart"][bar]
                    if n.pitch % 12 not in (pcs[0], pcs[2]):
                        continue
                    n = replace(n, end=min(n.end, n.start + 160))
                    moves += 1
            elif key == "trap-metal":
                n = replace(
                    n,
                    end=min(n.end, n.start + (145 if n.start in kicks else 92)),
                    velocity=max(1, min(127, n.velocity + (8 if n.start in kicks else -6))),
                )
                moves += 1
            elif idx % 4 in (1, 3) and pos >= 480:
                if key == "dark-trap":
                    if idx % 4 == 3 and pos >= 960:
                        moves += 1
                        continue
                    n = replace(n, velocity=max(24, n.velocity - 18))
                    moves += 1
                elif key == "hard-trap" and n.end - n.start >= 155:
                    moves += 1
                    out.append(replace(n, end=n.start + 64))
                    n = replace(n, start=n.start + 86, velocity=max(25, n.velocity - 20))
                elif key == "trap" and pos >= 960 and n.pitch <= 77:
                    # A quiet scale pickup can precede the answer if there is room.
                    tick = n.start - 80
                    if (
                        tick >= bar * 1920
                        and (not out or out[-1].end <= tick)
                        and not any(a < n.start and b > tick for a, b in gaps)
                    ):
                        chord = report["chart"][bar]
                        pitch = timbre52.nearest(chord, n.pitch + 4)
                        out.append(
                            replace(
                                n,
                                start=tick,
                                end=n.start - 14,
                                pitch=pitch,
                                velocity=max(24, n.velocity - 32),
                            )
                        )
                        moves += 1
            out.append(n)
        t.notes = sorted(out)
        for s in report["sections"]:
            left = (s["first_bar"] - 1) * 1920
            s.setdefault("notes", {})[t.name] = sum(
                left <= n.start < left + 1920 * s["bars"] for n in out
            )
    report["identity53"] = dict(genre=key, edits=moves)


def design(song, data, report, seed, directory):
    cfg = report["settings"]
    profile = report.pop("_designer_profile", None)
    path = report.pop("_voice_preset", None)
    if not enabled(cfg) or not cfg.get("designer53") or cfg.get("synth_mode") != "auto":
        return
    params = load(profile or DEFAULT)
    custom = preset(path) if path else None
    key = cfg["genre"]
    strength = cfg["designer53"] / 100
    bank = {}
    for i, t in enumerate(data["tracks"]):
        role = t["role"]
        if role not in ROLES or not t["notes"] or i in report.get("pinned", []):
            continue
        if role == "lead" and (report.get("hook_composer") or {}).get("manual"):
            continue
        if data.get("studio_mix", {}).get(str(i), {}).get("instrument", "auto") != "auto":
            continue
        if report.get("synth38", {}).get("voices", {}).get(role) == "reference":
            continue
        curves = t.setdefault("curves", {})
        if "tone38_2" not in curves:
            continue
        family = MAP[key][ROLES.index(role)]
        if role == "lead" and cfg.get("instrument53", "auto") != "auto":
            family = cfg["instrument53"]
        rng = np.random.default_rng(
            (seed + 5300 + i * 41 + cfg.get("variation53", 0) * 113) % 2**32
        )
        variant = rng.uniform(-1, 1, 3).tolist()
        values = predict(params, features(key, role, family, variant))
        patch = dict(
            schema=PRESET,
            genre=key,
            role=role,
            family=family,
            variation=variant,
            parameters={k: round(float(y), 5) for k, y in zip(PARAMS, values)},
        )
        if custom and role == custom["role"]:
            patch = custom
            family = patch["family"]
        for k, v in patch["parameters"].items():
            curves[k] = [dict(tick=0, value=v)]
        curves["family53"] = [dict(tick=0, value=FAMILIES.index(family) / 3)]
        curves["genre53"] = [dict(tick=0, value=KEYS.index(key) / 3)]
        for j, x in enumerate(patch["variation"]):
            curves[f"var53_{j}"] = [dict(tick=0, value=(x + 1) / 2)]
        curves["mix53"] = [dict(tick=0, value=strength)]
        for events in (t["events"], song.tracks[i].events):
            for e in events:
                if e["type"] == "program_change" and e["time"] == 0:
                    e["program"] = PROGRAMS[FAMILIES.index(family)]
        bank[role] = family
        target = directory / "presets"
        target.mkdir(exist_ok=True)
        (target / (role + ".bardvoice")).write_text(json.dumps(patch, indent=2), encoding="utf8")
    if custom and custom["role"] not in bank:
        raise ValueError("Для пресета нет свободной партии " + custom["role"])
    report["designer53"] = dict(
        instruments=bank, profile=bool(profile), preset=bool(custom), strength=strength
    )


def voice(family, params, t, elapsed, hz, duration, velocity, rate):
    attack, decay, fm, noise, cutoff, body, drive, motion, amount = params
    phase = 2 * np.pi * hz * (elapsed if elapsed is not None else t)
    transient = np.exp(-t * (16 + 14 * decay))
    # Analytic one-pole magnitude at each partial, with a closing cutoff.
    corner = 260 + cutoff**2 * 7300 * (0.35 + 0.65 * transient)

    def lp(ratio):
        if ratio * hz > 0.45 * rate:
            return 0.0
        return 1 / np.sqrt(1 + (ratio * hz / corner) ** 2)

    x = phase + 0.014 * motion * np.sin(33 * t) * np.minimum(t * 8, 1)
    if family != 2:
        x = x + fm * 0.45 * transient * np.sin(2 * x)
    tone = np.sin(x) * lp(1)
    if family == 0:
        # Hammer attack and slightly inharmonic piano strings.
        tone += 0.46 * np.sin(x * 1.0023) * lp(1)
        tone += 0.59 * body * np.sin(2.004 * x) * np.exp(-2 * t) * lp(2)
        tone += (0.18 + 0.55 * transient) * np.sin(3.014 * x + fm * transient) * lp(3)
        tone += 0.25 * np.sin(x * 6.034) * transient * lp(6)
        amp = 0.52
    elif family == 1:
        # Muted pick, lower octave and fifth through soft clipping.
        pick = transient * np.sin(x * 3) * lp(3)
        tone = 0.65 * tone + body * np.sin(0.5 * x) + 0.55 * np.sin(0.749 * x) + fm * pick
        tone = np.tanh(tone * (1 + drive * 5)) * (0.74 + 0.26 * transient)
        amp = 0.85
    elif family == 2:
        tone = np.sin(x + fm * (0.6 + velocity * 2) * np.exp(-4 * t) * np.sin(x * 2.73)) * lp(1)
        tone += body * np.sin(4.17 * x) * np.exp(-6 * t) * lp(4.17)
        amp = 0.73
    else:
        tone = 0.55 * tone + 0.37 * np.sin(x * 1.005) + 0.33 * np.sin(x * 0.996)
        for k in (2, 3, 4, 5):
            tone += (0.55 + body) * np.sin(x * k) / k * lp(k)
        amp = 0.48
    # Frame-indexed noise is identical across playback buffer sizes.
    idx = np.rint(t * rate).astype(np.uint32) + np.uint32(hz * 100)
    idx = (idx ^ (idx >> 16)) * np.uint32(0x7FEB352D)
    hiss = ((idx ^ (idx >> 15)) & 65535).astype("f") / 32768 - 1
    tone += noise * 0.38 * hiss * transient
    env = (
        np.minimum(1, t / (0.002 + 0.17 * attack**2))
        * np.exp(-t * (0.26 + decay * 5))
        * np.clip(1 - (t - duration) / (0.12 if family != 3 else 0.4), 0, 1)
    )
    tone = amp * env * np.tanh(tone * (1 + 0.8 * drive))
    return tone, amount
