"""Learned attack/sustain spectra, CPU wavetable synthesis and phrase shaping."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import designer53 as ds
from . import timbre52

SCHEMA = "bard.lab/1"
DEFAULT = Path(__file__).with_suffix(".json")
FAMILIES = (*ds.FAMILIES, "flute")
PARTIALS = tuple(f"lab54_{s}{i}" for s in "ab" for i in range(1, 13))
CONTROLS = {
    "lab54": 64,
    "morph54": 42,
    "unison54": 27,
    "fm54": 18,
    "speed54": 38,
    "scan54": 26,
    "vibrato54": 18,
    "env54": 65,
    "velocity54": 38,
}


def features(family, brightness, body, edge):
    return np.r_[np.eye(5)[FAMILIES.index(family)], brightness, body, edge].astype("f")


def load(path=DEFAULT):
    weights = [np.asarray(t, dtype="f") for t in ds.read(path, SCHEMA).get("weights", [])]
    if [t.shape for t in weights] != [(40, 8), (40,), (24, 40), (24,)] or any(
        not np.isfinite(t).all() or abs(t).max() > 100 for t in weights
    ):
        raise ValueError("Повреждён профиль лаборатории")
    return weights


def enabled(cfg):
    return ds.enabled(cfg) and not cfg.get("legacy53")


def design(data, report):
    profile = report.pop("_lab_profile", None)
    cfg = report["settings"]
    if not enabled(cfg) or not cfg.get("lab54") or not report.get("designer53"):
        return
    weights = load(profile or DEFAULT)
    families = {}
    for i, track in enumerate(data["tracks"]):
        if (
            i in report.get("pinned", [])
            or track["role"] not in report["designer53"]["instruments"]
        ):
            continue
        c = track.get("curves", {})
        if "family53" not in c:
            continue

        def first(k):
            return c[k][0]["value"]

        f = FAMILIES[round(first("family53") * 3)]
        if track["role"] == "lead" and cfg.get("lab_family", "auto") != "auto":
            f = cfg["lab_family"]
        x = features(f, first("cutoff53"), first("body53"), first("drive53"))
        spectrum = ds.predict(weights, x)
        for k, v in zip(PARTIALS, spectrum):
            c[k] = [dict(tick=0, value=round(float(v), 6))]
        for k, default in CONTROLS.items():
            c[k] = [dict(tick=0, value=cfg.get(k, default) / 100)]
        c["type54"] = [dict(tick=0, value=FAMILIES.index(f) / 4)]
        families[track["role"]] = f
    report["lab54"] = dict(families=families, custom=bool(profile))


def tables(spectrum):
    # Mip levels limit the highest harmonic on high notes.
    coeff = np.array(spectrum).reshape(2, 12)
    out = {}
    for count in (1, 2, 4, 8, 12):
        bins = np.zeros((2, 1025), complex)
        bins[:, 1 : count + 1] = -1j * coeff[:, :count]
        wave = np.fft.irfft(bins, axis=1)
        wave /= np.maximum(0.000001, abs(wave).max(axis=1)[:, None])
        out[count] = np.c_[wave, wave[:, 0]]
    return out


def voice(bank, family, controls, t, elapsed, hz, duration, velocity, rate):
    mix, morph, unison, fm, speed, scan, vibrato, env, vel = controls
    phase = hz * (elapsed if elapsed is not None else t)
    lfo = np.sin(2 * np.pi * (0.4 + speed * 9) * t)
    attack = np.exp(-t * (17 if family != 3 else 5))
    pos = np.clip(morph + scan * lfo * 0.46 + env * (0.55 - attack) - vel * (velocity - 0.5), 0, 1)
    phase = phase + 0.011 * vibrato * lfo * np.minimum(1, t * 9)
    phase += 0.13 * fm * (0.12 + attack) * np.sin(4 * np.pi * phase)
    a, b = bank[max(k for k in bank if k == 1 or k * hz < rate * 0.42)]

    def osc(p):
        u = (p % 1) * 2048
        i = np.minimum(u.astype(np.int32), 2047)
        frac = u - i
        return (1 - pos) * (a[i] + frac * (a[i + 1] - a[i])) + pos * (
            b[i] + frac * (b[i + 1] - b[i])
        )

    detune = t * hz * 0.009 * unison
    signal = osc(phase) * 0.56 + 0.22 * (osc(phase + detune) + osc(phase - detune))
    if family == 1:
        signal = np.tanh(signal * 2.2) * 0.91
    elif family == 4:
        signal += 0.06 * np.sin(phase * 2 * np.pi * 1.004) * np.sin(phase * 2 * np.pi * 4.03)
    rise = (0.006, 0.003, 0.003, 0.105, 0.045)[family]
    decay = (2.45, 3.1, 1.9, 0.26, 0.75)[family]
    envelope = (
        np.minimum(1, t / rise)
        * np.exp(-t * decay)
        * np.clip(1 - (t - duration) / (0.35 if family == 3 else 0.12), 0, 1)
    )
    return signal * envelope * (0.7 + 0.3 * velocity) * mix


def arrange(song, report):
    cfg = report["settings"]
    if (
        not enabled(cfg)
        or not cfg.get("phrasing54")
        or not cfg.get("phrase52")
        or len(song.tracks) < 12
        or (report.get("hook_composer") or {}).get("manual")
    ):
        return
    pinned = set(report.get("pinned", []))
    if 8 in pinned:
        return
    lead = song.tracks[8]
    rows = defaultdict(list)
    for n in sorted(lead.notes):
        rows[n.start // 1920].append(n)
    gaps = report.get("evolution49", {}).get("rests", [])
    scale = [(cfg["tonic"] + p) % 12 for p in timbre52.SCALES[cfg["scale"]]]
    phrases = 0
    metal = cfg["genre"] == "trap-metal"
    for s in report["sections"]:
        if s["name"] not in ("Verse", "Drop", "Build"):
            continue
        start = s["first_bar"] - 1
        anchor = None
        for j in range(s["bars"]):
            bar = start + j
            if j % 8 == 0:
                anchor = None
            ns = rows[bar]
            if not ns:
                continue
            step = j % 8
            chord = report["chart"][bar][:3]
            # Keep the opening call. Move the answer to a new register and land on a chord tone.
            if anchor is None:
                anchor = ns[0].pitch
                phrases += 1
            if step in (3, 7) or j == s["bars"] - 1:
                last = ns[-1]
                goal = chord[0] if step == 7 else chord[2]
                pitch = timbre52.nearest([goal], anchor)
                if abs(pitch - last.pitch) > 6:
                    pitch = timbre52.nearest(chord, last.pitch)
                end = min((bar + 1) * 1920 - 120, last.start + (190 if metal else 600))
                end = min([end] + [lo for lo, _ in gaps if lo > last.start])
                ns[-1] = replace(
                    last,
                    pitch=pitch,
                    end=max(last.start + 1, end),
                    velocity=max(1, last.velocity - 10),
                )
            elif step in (4, 5, 6):
                for k, n in enumerate(ns):
                    target = n.pitch + (2 if metal else (3, 5, 2)[step - 4])
                    if k:
                        target = min(ns[k - 1].pitch + 5, max(ns[k - 1].pitch - 5, target))
                    ns[k] = replace(
                        n,
                        pitch=timbre52.nearest(chord if k == 0 else scale, target),
                        velocity=min(127, n.velocity + 6),
                    )
            elif step == 2 and len(ns) > 2 and not metal:
                # Give the reply breathing room by tying through the last attack.
                last = ns[-1]
                if not any(lo < last.end and hi > ns[-2].end for lo, hi in gaps):
                    ns.pop()
                    ns[-1] = replace(ns[-1], end=last.end)
    lead.notes = sorted(n for group in rows.values() for n in group)
    # Resolve simultaneous seconds and doubled unisons on supporting melodic tracks.
    conflicts = 0
    for i in (10, 11):
        if i in pinned:
            continue
        lane = song.tracks[i]
        out = []
        for n in lane.notes:
            active = [
                m.pitch
                for bar in range(max(0, n.start // 1920 - 1), (n.end - 1) // 1920 + 1)
                for m in rows.get(bar, [])
                if n.start < m.end and m.start < n.end
            ]
            if any(abs(n.pitch - p) <= 1 for p in active):
                conflicts += 1
                chord = report["chart"][n.start // 1920][:3]
                options = [
                    p
                    for p in range(max(48, n.pitch - 7), min(89, n.pitch + 8))
                    if p % 12 in chord
                    and all(abs(p - q) >= 3 for q in active)
                    and not any(
                        a.start < n.end and a.end > n.start and a.pitch == p
                        for a in lane.notes + out
                    )
                ]
                if options:
                    n = replace(n, pitch=min(options, key=lambda p: abs(n.pitch - p)))
                else:
                    n = replace(n, velocity=max(1, round(n.velocity * 0.54)))
            out.append(n)
        lane.notes = sorted(out)
    for s in report["sections"]:
        lo = (s["first_bar"] - 1) * 1920
        s.setdefault("notes", {})[lead.name] = sum(
            lo <= n.start < lo + 1920 * s["bars"] for n in lead.notes
        )
    report["phrasing54"] = dict(phrases=phrases, conflicts=conflicts)
