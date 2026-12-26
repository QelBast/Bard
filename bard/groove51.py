"""Trap drum performance and seeded spectral palettes. No torch at playback."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import synth38
from .trap42 import KEYS

SCHEMA = "bard.groove/1"
DEFAULT = Path(__file__).with_suffix(".json")
WIDTH = 22


def features(key, bar, kick, bass):
    steps = np.arange(48)
    x = np.zeros((48, WIDTH), dtype="f")
    x[:, KEYS.index(key)] = 1
    x[steps, 4 + steps // 12] = 1
    x[:, 8:12] = np.stack([steps % j == 0 for j in (3, 4, 6, 12)], axis=1)
    x[:, 12:16] = np.eye(4)[bar % 4]
    for j, hits in enumerate((kick, bass)):
        x[:, 16 + j * 3 : 19 + j * 3] = np.stack(
            [np.isin(steps + d, list(hits)) for d in (-3, 0, 3)], axis=1
        )
    return x


def load(path=DEFAULT):
    if path.stat().st_size > 64000:
        raise ValueError("Слишком большой профиль грува")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Нужен профиль грува 5.1")
    params = [np.asarray(w, dtype="f") for w in data.get("weights", [])]
    if [w.shape for w in params] != [(32, WIDTH), (32,), (4, 32), (4,)] or any(
        not np.isfinite(w).all() or abs(w).max() > 100 for w in params
    ):
        raise ValueError("Проверьте веса грува")
    return params


def predict(params, x):
    w, b, v, c = params
    raw = np.tanh(x @ w.T + b) @ v.T + c
    raw[:, :2] = 1 / (1 + np.exp(-np.clip(raw[:, :2], -20, 20)))
    return raw.clip(-1, 1)


def enabled(cfg):
    return cfg.get("genre") in KEYS and not any(
        cfg.get(k) for k in ("context", "legacy46", "legacy47", "legacy48", "legacy49", "legacy50")
    )


def exchange(song, report, seed):
    cfg = report["settings"]
    locked = set(report.get("pinned", []))
    if (
        not enabled(cfg)
        or not cfg.get("palette51")
        or cfg.get("no_relay")
        or cfg.get("synth_mode") != "auto"
        or 8 in locked
        or len(song.tracks) < 11
        or (report.get("hook_composer") or {}).get("manual")
    ):
        return
    lead = song.tracks[8]
    transfers = []
    for section in report["sections"]:
        if section["name"] not in ("Verse", "Drop"):
            continue
        for j in range(2, section["bars"], 4):
            b = section["first_bar"] - 1 + j
            left = b * 1920
            phrase = sorted(n for n in lead.notes if left <= n.start < left + 1920)
            if len(phrase) < 2 or phrase[-1].start < left + 720:
                continue
            tail = (
                phrase[-2:] if len(phrase) > 3 and phrase[-2].start >= left + 960 else phrase[-1:]
            )
            targets = [6, 10] if (seed + j // 4 + section["first_bar"]) % 2 else [10, 6]
            for i in targets:
                dest = song.tracks[i]
                if i in locked or any(
                    n.start < left + 1920 and n.end > tail[0].start - 120 for n in dest.notes
                ):
                    continue
                for n in tail:
                    lead.notes.remove(n)
                    dest.notes.append(replace(n, channel=i - 5, velocity=min(127, n.velocity + 5)))
                dest.notes.sort()
                transfers.append([b + 1, i, len(tail)])
                break
        for i in (6, 8, 10):
            t = song.tracks[i]
            lo = (section["first_bar"] - 1) * 1920
            section.setdefault("notes", {})[t.name] = sum(
                lo <= n.start < lo + section["bars"] * 1920 for n in t.notes
            )
    report["relay51"] = transfers


def apply(song, report, seed):
    cfg = report["settings"]
    exchange(song, report, seed)
    custom = report.pop("_groove_profile", None)
    if not enabled(cfg) or len(song.tracks) < 6:
        return
    amount = cfg.get("groove51", 0) / 100
    if not amount:
        return
    params = load(custom or DEFAULT)
    rng = np.random.default_rng(seed % 2**32)
    key = cfg["genre"]
    locked = set(report.get("pinned", []))
    gaps = report.get("evolution49", {}).get("rests", [])
    bins = [[[] for _ in report["chart"]] for _ in range(6)]
    for i, t in enumerate(song.tracks[:6]):
        for n in t.notes:
            bins[i][n.start // 1920].append(n)
    fills = ghosts = accents = 0
    for section in report["sections"]:
        if section["name"] not in ("Drop", "Verse", "Build"):
            continue
        drop = section["name"] == "Drop"
        for j in range(section["bars"]):
            bar = section["first_bar"] - 1 + j
            start = bar * 1920

            def step(t):
                return min(47, round((t - start) / 40))

            def clear(a, b):
                return all(b <= left or a >= right for left, right in gaps)

            grid = [{step(n.start) for n in part[bar]} for part in bins]
            score = predict(params, features(key, bar, grid[1], grid[5]))
            hats = bins[3][bar]
            snares = bins[2][bar]
            if hats and 3 not in locked:
                # Restore likely missing accents in sparse grooves.
                for k in range(0, 48, 6):
                    t = start + 40 * k
                    if (
                        score[k, 0] > 0.52
                        and rng.random() < amount * 0.62
                        and clear(t, t + 48)
                        and all(abs(n.start - t) >= 95 for n in hats)
                    ):
                        hats.append(replace(hats[0], start=t, end=t + 48, velocity=57))
                        accents += 1
                if (j % 4 == 3 or (drop and j % 4 == 1)) and rng.random() < amount:
                    candidates = [
                        k for k in (24, 30, 36) if clear(start + k * 40, start + k * 40 + 480)
                    ]
                    if candidates:
                        k = max(
                            candidates,
                            key=lambda x: score[x, 0] + 0.35 * score[x, 1] + rng.random() * 0.45,
                        )
                        t = start + k * 40
                        count = 6 if drop and key != "dark-trap" else 3
                        hit = hats[0]
                        hats[:] = [n for n in hats if not t - 30 <= n.start < t + 460]
                        for q in range(count):
                            pos = t + 480 * q // count
                            hats.append(
                                replace(
                                    hit,
                                    start=pos,
                                    end=pos + 46,
                                    velocity=48
                                    + round(38 * q / (count - 1))
                                    + (8 if q % 3 == 0 else 0),
                                )
                            )
                        fills += 1
            if snares and 2 not in locked and j % 2 and rng.random() < amount:
                main = max(snares, key=lambda n: score[step(n.start), 1])
                pos = main.start - int(rng.choice([120, 160, 240]))
                if (
                    pos >= start + 30
                    and clear(pos, pos + 60)
                    and all(abs(n.start - pos) > 90 for n in snares)
                ):
                    snares.append(
                        replace(main, start=pos, end=pos + 52, velocity=int(rng.integers(27, 46)))
                    )
                    ghosts += 1
            for i in (2, 3, 4):
                if i in locked:
                    continue
                notes = sorted(bins[i][bar])
                changed = []
                for idx, n in enumerate(notes):
                    k = step(n.start)
                    lane = 1 if i == 2 else 0
                    timing = 20 * float(score[k, 2 + lane]) if i != 4 else 0
                    lag = (8 if key == "dark-trap" else 4) if i == 2 else (6 if k % 6 else -2)
                    delta = round(amount * (lag + timing + rng.uniform(-3, 3)))
                    t = max(start, min(start + 1919, n.start + delta))
                    if not clear(min(t, n.start), max(t, n.start) + 1):
                        t = n.start
                    if idx and t <= changed[-1].start:
                        continue
                    end = min(start + 1920, t + n.end - n.start)
                    power = round(amount * (12 * (score[k, lane] - 0.45) + rng.uniform(-5, 5)))
                    if changed and changed[-1].end > t:
                        changed[-1] = replace(changed[-1], end=t)
                    changed.append(
                        replace(n, start=t, end=end, velocity=max(1, min(127, n.velocity + power)))
                    )
                bins[i][bar] = changed
    for i in (2, 3, 4):
        if i not in locked:
            song.tracks[i].notes = sorted(n for bar in bins[i] for n in bar)
    for s in report["sections"]:
        lo = (s["first_bar"] - 1) * 1920
        for t in song.tracks[2:5]:
            s.setdefault("notes", {})[t.name] = sum(
                lo <= n.start < lo + s["bars"] * 1920 for n in t.notes
            )
    report["groove51"] = dict(rolls=fills, ghosts=ghosts, accents=accents, custom=bool(custom))


# GM program, harmonic slope, even-harmonic attenuation, resonant partial, decay.
VOICES = {
    "reed": (71, 0.84, 0.12, 3, 1.5),
    "glass": (10, 1.65, 0.87, 5, 6.2),
    "wire": (25, 0.89, 0.8, 4, 4.4),
    "brass": (61, 0.65, 1, 2, 1.1),
    "organ": (16, 1.15, 0.52, 4, 0.42),
    "bow": (48, 1.05, 0.86, 6, 0.3),
    "mallet": (12, 1.5, 0.85, 3, 8.5),
}


def palette(song, data, report, seed):
    cfg = report["settings"]
    amount = cfg.get("palette51", 0) / 100
    if not enabled(cfg) or not amount or cfg.get("synth_mode") != "auto":
        return
    genre = KEYS.index(cfg["genre"])
    rng = np.random.default_rng((seed + 5100) % 2**32)
    selected = {}
    families = {
        "lead": ("wire", "glass", "brass", "reed"),
        "arp": ("glass", "mallet", "wire", "organ"),
        "counter": ("reed", "wire", "organ", "glass"),
        "pad": ("bow", "organ", "bow", "organ"),
        "chords": ("organ", "reed", "wire", "brass"),
    }
    for i, track in enumerate(data["tracks"]):
        role = track["role"]
        if role == "lead" and (report.get("hook_composer") or {}).get("manual"):
            continue
        if role not in families or not track["notes"] or i in report.get("pinned", []):
            continue
        if data.get("studio_mix", {}).get(str(i), {}).get("instrument", "auto") != "auto":
            continue
        if report.get("synth38", {}).get("voices", {}).get(role) == "reference":
            continue
        options = families[role]
        name = options[(genre + int(rng.choice([0, 0, 0, 1, -1]))) % 4]
        if name in selected.values():
            name = next((n for n in options if n not in selected.values()), name)
        selected[role] = name
        program, slope, even, peak, decay = VOICES[name]
        curves = track.setdefault("curves", {})
        h = np.arange(2, 18)
        x = np.where(h % 2 == 0, even, 1.0) / h ** (slope + rng.uniform(-0.13, 0.13))
        x *= 1 + 1.5 * np.exp(-(((h - peak) / 0.8) ** 2))
        x = np.clip(x * rng.uniform(0.79, 1.21, len(h)), 0, 1)
        for k, v in zip(synth38.KEYS, x):
            base = curves.get(k, [{"value": 0}])[0]["value"]
            curves[k] = [dict(tick=0, value=round(float(base + amount * (v - base)), 6))]
        if role == "lead" and name in ("glass", "reed", "brass", "wire"):
            for k in ("bell47", "grit47"):
                for point in curves.get(k, []):
                    point["value"] *= 1 - 0.55 * amount
        if role != "pad":
            base = curves.get("decay41", [{"value": 0.08}])[0]["value"]
            curves["decay41"] = [dict(tick=0, value=(1 - amount) * base + amount * decay / 12)]
        curves["color51"] = [
            dict(
                tick=(s["first_bar"] - 1) * 1920,
                value=round(amount * (0.85 if s["name"] == "Drop" else 0.38), 4),
            )
            for s in report["sections"]
        ]
        for events in (track["events"], song.tracks[i].events):
            for e in events:
                if e["type"] == "program_change" and not e["time"]:
                    e["program"] = program
    report["palette51"] = selected
