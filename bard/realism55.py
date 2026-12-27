"""Phrase rhythm, voice leading and velocity-dependent instrument performance."""

import base64
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import designer53, lab54, timbre52

DEFAULT = Path(__file__).with_suffix(".json")
SCHEMA = "bard.realism/1"
FAMILIES = lab54.FAMILIES
BAR = 1920


def features(family, pitch, velocity):
    return np.r_[np.eye(5)[FAMILIES.index(family)], (pitch - 60) / 36, velocity / 127].astype("f")


def decode(bank):
    if not isinstance(bank, list) or len(bank) > 64:
        raise ValueError("Слишком много семплов")
    result = defaultdict(list)
    for row in bank:
        key, vel = row["pitch"], row["velocity"]
        if (
            type(key) is not int
            or type(vel) is not int
            or not 36 <= key <= 84
            or not 1 <= vel <= 127
            or len(row["pcm"]) > 120000
        ):
            raise ValueError("Некорректный семпл")
        pcm = np.frombuffer(base64.b64decode(row["pcm"], validate=True), "<i2")
        if not 256 <= len(pcm) <= 44100:
            raise ValueError("Длина семпла вне диапазона")
        result[key, vel].append(pcm.astype("f") / 32768)
    return result


def load(path=DEFAULT):
    if path.stat().st_size > 8000000:
        raise ValueError("Профиль больше 8 МБ")
    return validate(json.loads(path.read_bytes()))


def validate(data):
    if (
        not isinstance(data, dict)
        or data.get("schema") != SCHEMA
        or not isinstance(data.get("weights"), list)
    ):
        raise ValueError("Нужен профиль исполнения")
    w = [np.asarray(x, dtype="f") for x in data["weights"]]
    if [x.shape for x in w] != [(32, 7), (32,), (3, 32), (3,)] or any(
        not np.isfinite(x).all() or abs(x).max() > 100 for x in w
    ):
        raise ValueError("Неверные веса исполнения")
    bank = data.get("samples", {})
    if (
        not isinstance(bank, dict)
        or set(bank) - set(FAMILIES)
        or any(not isinstance(v, list) for v in bank.values())
        or sum(map(len, bank.values())) > 64
    ):
        raise ValueError("Проверьте банк")
    for items in bank.values():
        decode(items)
    return w, bank


def enabled(cfg):
    return lab54.enabled(cfg) and not cfg.get("legacy54")


def voicing(pcs, previous):
    # Compare all closed inversions and drop-2 voicings, penalizing low seconds.
    choices = []
    for bass in range(48, 61):
        if bass % 12 not in pcs:
            continue
        block = sorted(bass + (pc - bass) % 12 for pc in pcs)
        for row in (block, sorted([block[0], block[1] + 12, *block[2:]])):
            if row[-1] > 76:
                continue
            target = (
                previous if len(previous) == len(row) else [52 + 4 * i for i in range(len(row))]
            )
            cost = sum(abs(a - b) for a, b in zip(row, target))
            cost += sum(
                10 if b - a == 1 else 3 if b - a == 2 and a < 57 else 0
                for a, b in zip(row, row[1:])
            )
            choices.append((cost, row))
    return min(choices)[1]


def arrange(song, report):
    cfg = report["settings"]
    if (
        not enabled(cfg)
        or not cfg.get("rhythm55")
        or not cfg.get("phrase52")
        or len(song.tracks) < 12
        or (report.get("hook_composer") or {}).get("manual")
    ):
        return
    locked = set(report.get("pinned", []))
    if 8 in locked:
        return
    key = cfg["genre"]
    metal = key == "trap-metal"
    dark = key == "dark-trap"
    hard = key == "hard-trap"
    sections = {
        s["first_bar"] - 1 + j: (j, s["name"])
        for s in report["sections"]
        if s["name"] in ("Verse", "Drop", "Build")
        for j in range(s["bars"])
    }
    gaps = report.get("evolution49", {}).get("rests", [])

    def cap(start, end):
        return min([end] + [a for a, b in gaps if start < a < end])

    lead = song.tracks[8]
    before = len(lead.notes)
    bars = defaultdict(list)
    for n in sorted(lead.notes):
        bars[n.start // BAR].append(n)
    out = []
    for bar, notes in bars.items():
        if bar not in sections:
            out.extend(notes)
            continue
        index, section = sections[bar]
        answer = index % 2
        # Leave the last beat of each second bar clear for the response.
        cutoff = BAR - (480 if answer else 120)
        limit = 2 if dark or answer else 3
        if section == "Verse" or index % 4 == 3:
            limit = max(1, limit - 1)
        keep = []
        for n in notes:
            if n.start % BAR + 78 > cutoff or n.end - n.start < 78:
                continue
            if keep and (
                n.start - keep[-1].start < (320 if metal else 420)
                or (n.pitch == keep[-1].pitch and n.start - keep[-1].start < 720)
            ):
                continue
            keep.append(n)
            if len(keep) >= limit:
                break
        if not keep:
            keep = [n for n in notes if n.start % BAR + 78 <= cutoff][:1]
        for k, n in enumerate(keep):
            last = k == len(keep) - 1
            bound = bar * BAR + cutoff if last else keep[k + 1].start - 65
            gate = (
                (300 if last else 174)
                if metal
                else (720 if last else 440)
                if hard
                else (1080 if last else 695)
            )
            if not k and not last:
                gate += 90
            end = cap(n.start, max(n.start + 1, min(n.start + gate, bound)))
            pitch = n.pitch
            if last and answer:
                pitch = timbre52.nearest(report["chart"][bar][:3], n.pitch)
            out.append(
                replace(
                    n,
                    end=end,
                    pitch=pitch,
                    velocity=max(1, min(124, n.velocity + (4 if k == 0 else -8))),
                )
            )
    lead.notes = sorted(out)
    # Retain the chord rhythm and minimize movement between voicings.
    chords = song.tracks[7]
    previous = []
    count = 0
    if 7 not in locked:
        result = []
        groups = defaultdict(list)
        for n in chords.notes:
            if n.start // BAR in sections:
                groups[(n.start + 50) // 120 * 120].append(n)
            else:
                result.append(n)
        starts = sorted(groups)
        for j, tick in enumerate(starts):
            ns = sorted(groups[tick])
            bar = ns[0].start // BAR
            pcs = report.get("phrase52", {}).get("extensions", {}).get(bar)
            if metal or not pcs or len(ns) < 3:
                pitches = sorted(n.pitch for n in ns)
            else:
                pitches = voicing(pcs[:4], previous)
                previous = pitches
            stop = cap(
                tick,
                min(
                    tick + (245 if metal else 415 if hard else 860 if dark else 695),
                    (bar + 1) * BAR - 45,
                    starts[j + 1] - 36 if j + 1 < len(starts) else (bar + 1) * BAR,
                ),
            )
            if stop <= ns[-1].start or any(a <= tick < b for a, b in gaps):
                result.extend(ns)
                continue
            for k, pitch in enumerate(pitches):
                n = ns[min(k, len(ns) - 1)]
                result.append(
                    replace(n, pitch=pitch, end=stop, velocity=max(1, round(n.velocity * 0.85)))
                )
            count += 1
        chords.notes = sorted(result)
    # Arpeggios and answering voices get room between lead statements.
    removed = 0
    for i in (6, 10, 11):
        if i in locked:
            continue
        lane = song.tracks[i]
        kept = []
        for n in lane.notes:
            if n.start // BAR in sections:
                if i == 11 and n.end - n.start <= 110:
                    matching = [m for m in chords.notes if abs(m.start - n.start) < 60]
                    if matching:
                        n = replace(n, end=min(n.start + 480, matching[0].end))
                overlap = [m for m in lead.notes if n.start < m.end and n.end > m.start]
                if overlap and (i == 6 or any(abs(m.pitch - n.pitch) <= 1 for m in overlap)):
                    removed += 1
                    continue
                if overlap:
                    n = replace(n, velocity=max(1, round(n.velocity * 0.72)))
            kept.append(n)
        lane.notes = kept
    for s in report["sections"]:
        lo = (s["first_bar"] - 1) * BAR
        for tr in song.tracks[6:]:
            s.setdefault("notes", {})[tr.name] = sum(
                lo <= n.start < lo + s["bars"] * BAR for n in tr.notes
            )
    report["rhythm55"] = dict(
        before=before, after=len(lead.notes), chords=count, overlaps_removed=removed
    )


def design(data, report):
    profile = report.pop("_realism_profile", None)
    cfg = report["settings"]
    if not enabled(cfg) or not cfg.get("realism55") or not report.get("lab54"):
        return
    weights, bank = load(profile or DEFAULT)
    used = set()
    for i, tr in enumerate(data["tracks"]):
        if i in report.get("pinned", []):
            continue
        curves = tr.setdefault("curves", {})
        if "type54" in curves and tr["role"] in report["lab54"]["families"]:
            used.add(report["lab54"]["families"][tr["role"]])
            curves["realism55"] = [dict(tick=0, value=cfg["realism55"] / 100)]
        elif i in (1, 2, 5) and ("punch50" in curves or "bite50" in curves):
            curves["impact55"] = [dict(tick=0, value=cfg["realism55"] / 100)]
    data["realism55"] = dict(
        schema=SCHEMA,
        weights=[x.tolist() for x in weights],
        samples={k: v for k, v in bank.items() if k in used},
    )
    report["realism55"] = dict(
        custom=bool(profile), samples=sum(map(len, data["realism55"]["samples"].values()))
    )


def prepare(notes, rate, family, weights, bank):
    result = {}
    prev = None
    counts = defaultdict(int)
    for a, b, n in notes:
        params = designer53.predict(weights, features(family, n.pitch, n.velocity))
        mode = "pick"
        delta = 0
        if family == "guitar":
            if (
                prev is not None
                and 0 <= a - prev[1] < rate * 0.095
                and 0 < abs(n.pitch - prev[2].pitch) <= 7
            ):
                delta = prev[2].pitch - n.pitch
                mode = "slide" if abs(delta) >= 3 else "hammer" if delta < 0 else "pull"
            elif b - a < rate * 0.145:
                mode = "mute"
        root = n.pitch
        pcm = None
        if bank:
            key = min(bank, key=lambda k: (abs(k[0] - n.pitch), abs(k[1] - n.velocity)))
            root = key[0]
            pcm = bank[key][counts[key] % len(bank[key])]
            counts[key] += 1
        result[id(n)] = (params, mode, delta, root, pcm, counts[n.pitch] % 3)
        counts[n.pitch] += 1
        prev = (a, b, n)
    return result


def play(tone, n, t, elapsed, duration, info, amount):
    (rise, damp, bright), mode, delta, root, pcm, take = info
    hz = 440 * 2 ** ((n.pitch - 69) / 12)
    clock = t if elapsed is None else elapsed
    tau = 0.032 if mode == "slide" else 0.008
    if delta:
        clock = clock + (2 ** (delta / 12) - 1) * tau * (1 - np.exp(-t / tau))
    phase = 2 * np.pi * clock * hz
    touch = (0.26 if mode in ("hammer", "pull", "slide") else 1) * (0.88 + 0.12 * take)
    # Inharmonic, damped resonant modes of the string and bridge.
    hit = np.exp(-t * (14 + 15 * damp))
    body = np.sin(phase) + bright * 0.57 * np.sin(phase * (2.001 + take * 0.001)) * np.exp(-3 * t)
    body += touch * hit * (0.34 * np.sin(phase * 3.011) + 0.23 * np.sin(phase * 5.05))
    env = (
        np.minimum(1, t / (0.002 + 0.11 * rise))
        * np.exp(-t * (0.4 + 3 * damp))
        * np.clip(1 - (t - duration) * 10, 0, 1)
    )
    struck = body * env * 0.67
    if mode == "mute":
        struck = np.tanh(2 * struck) * np.exp(-t * 9)
    elif mode == "pull":
        struck *= 0.8
    if pcm is not None:
        pos = clock * 22050 * 2 ** ((n.pitch - root) / 12)
        index = np.clip(pos.astype(int), 0, len(pcm) - 2)
        sample = pcm[index] + (pcm[index + 1] - pcm[index]) * (pos - index)
        blend = np.clip((len(pcm) - pos) / 660, 0, 1)
        struck = sample * np.clip(1 - (t - duration) * 12, 0, 1) * blend + struck * (1 - blend)
    strength = amount * (0.96 if pcm is not None else 0.8 if mode != "pick" else 0.55)
    return tone * (1 - strength) + struck * strength


def percussion(t, kick):
    f = 53 if kick else 185
    phase = 2 * np.pi * (f * t + (2.3 if kick else 0.9) * (1 - np.exp(-50 * t)))
    return np.sin(phase) * np.exp(-t * (19 if kick else 27)) * np.minimum(t * 700, 1)
