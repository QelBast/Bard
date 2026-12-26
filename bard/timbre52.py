"""Role-conditioned neural wavetable decoder and Trap phrase shaping."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import groove51, synth38
from .tonality import SCALES

ROLES = ("lead", "arp", "chords", "pad", "counter")
SCHEMA = "bard.timbre/1"
DEFAULT = Path(__file__).with_suffix(".json")


SECOND = tuple(f"wave52_{h}" for h in range(2, 18))


def load(path=DEFAULT):
    if path.stat().st_size > 96000:
        raise ValueError("Профиль тембров слишком большой")
    d = json.loads(path.read_bytes())
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise ValueError("Нужен профиль тембров 5.2")
    weights = [np.asarray(x, dtype="f") for x in d.get("weights", [])]
    if [x.shape for x in weights] != [(48, 11), (48,), (16, 48), (16,)] or any(
        not np.isfinite(x).all() or abs(x).max() > 100 for x in weights
    ):
        raise ValueError("Повреждены веса тембров")
    return weights


def decode(params, role, z):
    w, b, v, c = params
    x = np.r_[z, np.eye(len(ROLES))[ROLES.index(role)]]
    return (1 / (1 + np.exp(-np.clip(v @ np.tanh(w @ x + b) + c, -20, 20)))) ** 2


def enabled(cfg):
    return groove51.enabled(cfg) and not cfg.get("legacy51")


def design(data, report, seed):
    cfg = report["settings"]
    path = report.pop("_timbre_profile", None)
    if not enabled(cfg) or not cfg.get("timbre52") or cfg.get("synth_mode") != "auto":
        return
    params = load(path or DEFAULT)
    rng = np.random.default_rng((seed + 5200) % 2**32)
    strength = cfg["timbre52"] / 100
    key = cfg["genre"]
    used = {}
    for i, t in enumerate(data["tracks"]):
        role = t["role"]
        if role not in ROLES or not t["notes"] or i in report.get("pinned", []):
            continue
        if data.get("studio_mix", {}).get(str(i), {}).get("instrument", "auto") != "auto":
            continue
        if report.get("synth38", {}).get("voices", {}).get(role) == "reference":
            continue
        if role == "lead" and (report.get("hook_composer") or {}).get("manual"):
            continue
        curves = t.setdefault("curves", {})
        # Select contrasting tables from the same conditional latent space.
        options = sorted(
            [decode(params, role, rng.normal(size=6)) for _ in range(12)],
            key=lambda x: float(x @ np.arange(2, 18)),
        )
        rank = {"dark-trap": 0, "trap": 2, "hard-trap": 4, "trap-metal": 6}[key]
        a, b = options[rank], options[-1]
        for k, second_key, x, y in zip(synth38.KEYS, SECOND, a, b, strict=True):
            base = curves.get(k, [{"value": 0}])[0]["value"]
            curves[k] = [dict(tick=0, value=round(float(base + (x - base) * strength), 6))]
            curves[second_key] = [dict(tick=0, value=round(float(base + (y - base) * strength), 6))]
        shift = {"dark-trap": 0.12, "trap": 0.24, "hard-trap": 0.47, "trap-metal": 0.66}[key]
        curves["scan52"] = [
            dict(
                tick=(s["first_bar"] - 1) * 1920,
                value=round(
                    min(
                        0.98,
                        shift + (0.26 if s["name"] == "Drop" else 0) + rng.uniform(-0.08, 0.08),
                    ),
                    4,
                ),
            )
            for s in report["sections"]
        ]
        curves["detune52"] = [dict(tick=0, value=round(float(rng.uniform(0.13, 0.82)), 4))]
        curves["mod52"] = [
            dict(tick=0, value=round(float(strength * (shift + 0.13) * rng.uniform(0.65, 1.2)), 4))
        ]
        if role == "lead":
            for k in ("bell47", "grit47"):
                for point in curves.get(k, []):
                    point["value"] *= 1 - 0.72 * strength
        used[role] = i
    report["timbre52"] = dict(voices=used, custom=bool(path))


# Sixteenth-note attacks, maximum gate and melodic register.
STYLE = {
    "trap": (((0, 6, 10), (2, 8, 14)), 300, 70),
    "dark-trap": (((0, 9), (4, 10)), 530, 66),
    "hard-trap": (((0, 3, 8, 11), (0, 6, 10)), 195, 71),
    "trap-metal": (((0, 3, 6, 10), (0, 4, 7, 12)), 156, 61),
}


def nearest(pcs, target):
    return min((p for p in range(51, 85) if p % 12 in pcs), key=lambda p: abs(p - target))


def arrange(song, report, seed):
    cfg = report["settings"]
    if not enabled(cfg) or not cfg.get("phrase52") or len(song.tracks) < 12:
        return
    key = cfg["genre"]
    scale = [(cfg["tonic"] + p) % 12 for p in SCALES[cfg["scale"]]]
    chart = report["chart"]
    pinned = set(report.get("pinned", []))
    manual = (report.get("hook_composer") or {}).get("manual")
    gaps = report.get("evolution49", {}).get("rests", [])
    patterns, gate, register = STYLE[key]
    tracks = song.tracks
    # Reuse the generated drop's contour, rhythm and anchor throughout later phrases.
    source = next((s["first_bar"] - 1 for s in report["sections"] if s["name"] == "Drop"), 0)
    lead = sorted(tracks[8].notes)
    sample = [n.pitch for n in lead if source * 1920 <= n.start < (source + 2) * 1920] or [
        n.pitch for n in lead[:4]
    ]
    if not sample:
        return
    anchor = nearest(chart[source], round((register + sample[0]) / 2))
    direction = 1 if sample[-1] > sample[0] else -1
    if sample[-1] == sample[0]:
        direction = 1 if seed % 2 else -1
    span = min(5, max(3, abs(sample[-1] - sample[0])))
    contour = (0, direction * span, direction * 2, 0) if key != "trap-metal" else (0, 0, 3, 0)
    # Retain a syncopation from the source or use a seeded pickup.
    rng = np.random.default_rng((seed + 521) % 2**32)
    variants = []
    for idx, pattern in enumerate(patterns):
        row = list(pattern)
        candidates = [round(n.start % 1920 / 120) for n in lead if n.start // 1920 == source + idx]
        choices = [k for k in candidates if row[-2] + 2 <= k <= 14 and k != row[-1]]
        row[-1] = (
            int(rng.choice(choices))
            if choices
            else max(row[-2] + 2, min(14, row[-1] + int(rng.choice([-1, 1]))))
        )
        variants.append(tuple(row))
    bybar = defaultdict(list)
    for n in lead:
        bybar[n.start // 1920].append(n)
    changed = set()
    new = []
    harmonies = {}
    drop_number = 0
    for s in report["sections"]:
        if s["name"] == "Drop":
            drop_number += 1
        first = s["first_bar"] - 1
        if s["name"] not in ("Verse", "Drop", "Build"):
            continue
        for j in range(s["bars"]):
            bar = first + j
            chord = chart[bar]
            root = chord[0]
            if root in scale:
                ix = scale.index(root)
                seventh = scale[(ix + 6) % 7]
                ninth = scale[(ix + 1) % 7]
                extra = [seventh]
                if (ninth - root) % 12 == 2 and key != "trap-metal":
                    extra.append(ninth)
                harmonies[bar] = list(dict.fromkeys([*chord[:3], *extra]))
            if 8 in pinned or manual or not bybar[bar]:
                continue
            changed.add(bar)
            variation = j % 8 >= 4 or (s["name"] == "Drop" and drop_number > 1 and j % 4 >= 2)
            rhythm = variants[j % 2] if variation else patterns[j % 2]
            if s["name"] == "Verse" and j % 2:
                rhythm = rhythm[:-1]
            if j % 4 == 3:
                rhythm = rhythm[:2]
            prev = anchor
            for k, step in enumerate(rhythm):
                tick = bar * 1920 + step * 120
                stop = min(
                    bar * 1920 + (rhythm[k + 1] if k + 1 < len(rhythm) else 16) * 120 - 20,
                    tick + gate,
                )
                if any(lo <= tick < hi for lo, hi in gaps):
                    continue
                stop = min([stop] + [lo for lo, _ in gaps if lo > tick])
                offset = contour[k] if j % 2 == 0 else contour[(k + 1) % 4]
                if j % 4 == 3 and k == len(rhythm) - 1:
                    offset = 0
                target = anchor + offset
                if variation:
                    if k == 1:
                        target = anchor - 3 * direction
                    if j % 4 == 2 and k == 0:
                        target += 3 * direction
                if key == "trap-metal" and k == 2:
                    target = anchor + (5 if j % 2 == 0 else -2)
                if drop_number > 1 and s["name"] == "Drop" and j % 8 in (4, 5):
                    target += 3
                pcs = chord[:3] if k == 0 or k == len(rhythm) - 1 else scale
                pitch = nearest(pcs, min(prev + 5, max(prev - 5, target)))
                src = bybar[bar][min(k, len(bybar[bar]) - 1)]
                new.append(
                    replace(
                        src,
                        start=tick,
                        end=stop,
                        pitch=pitch,
                        velocity=max(35, min(120, src.velocity - (6 if k else 0))),
                    )
                )
                prev = pitch
    if changed:
        tracks[8].notes = sorted(new + [n for n in lead if n.start // 1920 not in changed])
    # Keep a playable seventh on the stab track and give the extension its own lane.
    upper = []
    counts = 0
    if 7 not in pinned:
        groups = defaultdict(list)
        for n in tracks[7].notes:
            groups[n.start].append(n)
        out = []
        for tick, notes in sorted(groups.items()):
            bar = tick // 1920
            pcs = harmonies.get(bar)
            if not pcs or len(pcs) < 4 or len(notes) < 2:
                out.extend(notes)
                continue
            src = notes[0]
            tones = sorted(53 + (pc - 53) % 12 for pc in pcs[:4])
            if tones[1] - tones[0] == 1:
                tones = sorted([tones[0] + 12, *tones[1:]])
            out.extend(
                replace(src, pitch=pitch, velocity=max(30, round(src.velocity * 0.8)))
                for pitch in tones
            )
            counts += 1
            if 11 not in pinned and not manual and (len(pcs) > 4 or key == "trap-metal"):
                upper.append(
                    replace(
                        src,
                        pitch=66 + ((pcs[4] if len(pcs) > 4 else pcs[2]) - 66) % 12,
                        channel=6,
                        velocity=min(76, src.velocity),
                        end=min((bar + 1) * 1920, src.end),
                    )
                )
        tracks[7].notes = sorted(out)
    if upper:
        t = tracks[11]
        t.notes = sorted(
            t.notes
            + [
                n
                for n in upper
                if not any(other.start < n.end and other.end > n.start for other in t.notes)
            ]
        )
    for s in report["sections"]:
        lo = (s["first_bar"] - 1) * 1920
        for t in tracks[6:]:
            s.setdefault("notes", {})[t.name] = sum(
                lo <= n.start < lo + s["bars"] * 1920 for n in t.notes
            )
    report["phrase52"] = dict(
        anchor=anchor, bars=len(changed), extended=counts, extensions=harmonies
    )
