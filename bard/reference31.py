"""Relative-time audio descriptors, section inference and constrained form transfer."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from .producer_audio import SPREAD, TARGET, Model, measure

N = 32
LABELS = ("Intro", "Verse", "Chorus", "Build", "Drop", "Breakdown", "Outro")
VERSION = "bard.reference/1"
DEFAULT = Path(__file__).with_name("sections31.json")


def descriptor(path):
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        ch = w.getnchannels()
        length = w.getnframes()
        if (
            w.getsampwidth() != 2
            or ch not in (1, 2)
            or not 16000 <= rate <= 192000
            or length < rate * 4
        ):
            raise ValueError("Нужен WAV PCM16 от 4 с, 16–192 кГц, моно или стерео")
        # At most three seconds per bin, never load the complete file.
        size = min(length // N, rate * 3)
        raw = []
        for j in range(N):
            w.setpos(int((j + 0.5) * length / N - size / 2))
            data = np.frombuffer(w.readframes(size), "<i2").reshape(-1, ch).astype("f") / 32768
            if len(data) != size:
                raise ValueError("Неполный WAV")
            measured = measure(
                data if size >= 2048 else np.pad(data, ((0, 2048 - size), (0, 0))), rate
            )
            raw.append(measured if measured is not None else [-80, 0, 0, 0, 0])
        seconds = length / rate
    raw = np.array(raw)
    active = raw[:, 0] > -55
    if active.sum() < 4:
        raise ValueError("Недостаточно слышимого сигнала")
    target = np.median(raw[active], axis=0)
    relative = np.clip((raw[:, 0] - target[0]) / 10, -2, 1)
    energy = np.clip(0.55 + 0.44 * relative + 0.2 * (raw[:, 2] - target[2]), 0, 1)
    features = np.column_stack(
        [
            relative,
            raw[:, 1] / 15,
            raw[:, 2],
            raw[:, 3] * 4,
            raw[:, 4],
            energy,
            np.gradient(energy),
            np.linspace(0, 1, N),
        ]
    )
    return features, energy, target, seconds


def context(features):
    padded = np.pad(features, ((1, 1), (0, 0)), mode="edge")
    return np.column_stack([features, padded[:-2], padded[2:]])


def predict(features, net):
    w, b, v, c = [np.array(net[k]) for k in ("w", "b", "v", "c")]
    x = context(features)
    logits = (np.tanh(x @ w + b) @ v + c) / 1.6
    probs = np.exp(logits - logits.max(1, keepdims=True))
    return probs / probs.sum(1, keepdims=True)


def validate(profile):
    if (
        not isinstance(profile, dict)
        or profile.get("reference") != VERSION
        or profile.get("labels") != list(LABELS)
    ):
        raise ValueError("Нужен профиль .bardref версии 3.1")
    if type(profile.get("files")) is not int or not 1 <= profile["files"] <= 1000000:
        raise ValueError("Проверьте число источников")
    for key, shape in (("energy", (N,)), ("sections", (N, 7)), ("target", (5,))):
        x = np.asarray(profile.get(key), dtype=float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Повреждён профиль")
        if key == "target":
            if np.any(abs(x - TARGET) > SPREAD * 1.1):
                raise ValueError("Недопустимый баланс")
        elif (
            x.min() < 0
            or x.max() > 1
            or (key == "sections" and not np.allclose(x.sum(1), 1, atol=0.001))
        ):
            raise ValueError("Недопустимая структура")
    if "synth38" in profile:
        from .synth38 import validate as validate_synth

        validate_synth(profile["synth38"])
    if "spectrum37" in profile:
        from .resynth37 import validate as validate_spectrum

        validate_spectrum(profile["spectrum37"])
    if "bass35" in profile:
        from .synth35 import validate as validate_bass

        validate_bass(profile["bass35"])
    if "groove34" in profile:
        from .groove34 import validate as check_groove

        check_groove(profile["groove34"])
    if "stem33" in profile:
        from .stem33 import validate as check_stems

        check_stems(profile["stem33"])
    if "audio32" in profile:
        from .audio32 import validate as check_audio

        check_audio(profile["audio32"])
    return profile


def load(path):
    Model(path)
    return validate(json.loads(path.read_text(encoding="utf8")))


def read_sources(items):
    seen = set()
    rows = []
    for file, weight in items:
        if not 0 <= weight <= 100:
            raise ValueError("Вес от 0 до 100")
        if not weight:
            continue
        path = Path(file)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").digest()
        if digest in seen:
            continue
        seen.add(digest)
        if path.suffix.lower() == ".bardref":
            rows.append((weight, load(path), None))
        else:
            try:
                desc = descriptor(path)
            except (ValueError, wave.Error, EOFError) as e:
                raise ValueError(f"{path.name} · {e}") from e
            rows.append((weight, desc, path))
    if not rows:
        raise ValueError("Выберите хотя бы один источник с ненулевым весом")
    return rows


def combine(rows, net=None, base=None):
    if net is None:
        net = json.loads(DEFAULT.read_text())
    weights = []
    parts = []
    for weight, item, path in rows:
        if path is None:
            parts.append(item)
        else:
            x, energy, target, seconds = item
            parts.append(dict(sections=predict(x, net), energy=energy, target=target, files=1))
        weights.append(weight)

    def mean(k):
        return np.average([p[k] for p in parts], axis=0, weights=weights)

    target = TARGET + np.clip(mean("target") - TARGET, -SPREAD, SPREAD)
    target[0] = TARGET[0]
    if base is None:
        base = json.loads(Path(__file__).with_name("producer30.json").read_text())
        if len(rows) == 1 and rows[0][2] is None:
            base = dict(rows[0][1])
    return validate(
        dict(
            **{k: base[k] for k in ("schema", "w", "b", "v", "c")},
            target=target.tolist(),
            reference=VERSION,
            labels=list(LABELS),
            files=sum(p["files"] for p in parts),
            sources=len(parts),
            sections=mean("sections").round(6).tolist(),
            energy=mean("energy").round(6).tolist(),
        )
    )


def align(plan, profile, strength):
    # Dynamic programming over section ends, preserving the selected genre grammar.
    if not strength:
        return plan
    sizes = [s["bars"] // 4 for s in plan]
    blocks = sum(sizes)
    if blocks < len(plan) or any(s["name"] not in LABELS for s in plan):
        return plan
    x = (np.arange(blocks) + 0.5) * N / blocks - 0.5
    energy = np.interp(x, np.arange(N), profile["energy"])
    probs = np.array(profile["sections"])
    power = (0.2, 0.45, 0.73, 0.54, 0.93, 0.19, 0.18)
    states = {0: (0, [])}
    for i, s in enumerate(plan):
        j = LABELS.index(s["name"])
        score = np.interp(x, np.arange(N), probs[:, j]) - 0.85 * abs(energy - power[j])
        sums = np.r_[0, np.cumsum(score)]
        following = {}
        for start, (base, lengths) in states.items():
            for end in range(start + 1, blocks - (len(plan) - i - 1) + 1):
                deviation = end - start - sizes[i]
                cost = (
                    base
                    + (strength / 100) * (sums[end] - sums[start])
                    - (1.05 - 0.96 * strength / 100) * deviation**2
                )
                if end not in following or cost > following[end][0]:
                    following[end] = (cost, lengths + [end - start])
        states = following
    result = []
    first = 1
    for s, n in zip(plan, states[blocks][1], strict=True):
        result.append(dict(s, first_bar=first, bars=4 * n))
        first += 4 * n
    return result


def dynamics(song, profile, strength, pinned):
    from dataclasses import replace

    values = np.array(profile["energy"])
    progress = (np.arange(song.tracks[0].end // 1920) + 0.5) * N / (
        song.tracks[0].end // 1920
    ) - 0.5
    gain = 1 + np.clip(
        (np.interp(progress, np.arange(N), values) - values.mean()) * 0.9, -0.35, 0.24
    ) * (strength / 100)
    for i, t in enumerate(song.tracks):
        if i == 0 or i in pinned or t.role == "lead":
            continue
        t.notes = [
            replace(n, velocity=max(1, min(127, round(n.velocity * gain[n.start // 1920]))))
            for n in t.notes
        ]


def mix(data, target, strength, measured=TARGET):
    if not strength:
        return
    delta = np.clip((np.array(target) - measured) / SPREAD, -1, 1) * strength / 100
    for i, t in enumerate(data["tracks"][1:], 1):
        if i in data.get("pinned", []):
            continue
        m = data.setdefault("studio_mix", {}).setdefault(str(i), {})
        if m.get("plugins"):
            continue
        for key, value in [("low", delta[2] * 5), ("high", delta[3] * 5)]:
            m[key] = int(np.clip(m.get(key, 0) + round(value), -12, 12))
        m["compression"] = int(np.clip(m.get("compression", 0) - round(delta[1] * 30), 0, 100))
        if t["role"] in ("arp", "counter", "pad", "chords"):
            m["pan"] = int(
                np.clip(
                    round(
                        (1 if i % 2 else -1)
                        * strength
                        / 100
                        * np.clip(target[4] - measured[4], 0, 0.5)
                        * 100
                    ),
                    -100,
                    100,
                )
            )


def calibrate(project, path, data, target, strength):
    from copy import deepcopy

    from .live import RATE, Engine
    from .producer_audio import mix_for

    def listen(doc):
        engine = Engine(project, mix_for(doc))
        engine.attach(path)
        stats = []
        bars = project.tracks[0].end // 1920
        for fraction in (0.16, 0.35, 0.55, 0.74, 0.88):
            engine.seek(int(bars * fraction) * 1920)
            audio = np.concatenate([engine.pull(1024) for _ in range(44)])
            x = measure(audio, RATE)
            if x is not None:
                stats.append(x)
        return np.median(stats, axis=0) if stats else None

    src = listen(data)
    if src is None:
        return {"applied": False}

    def distance(x):
        return float(np.linalg.norm(((x - target) / SPREAD)[1:]))

    before = distance(src)
    best = before
    chosen = None
    for ratio in (1, 0.5):
        candidate = deepcopy(data)
        mix(candidate, target, strength * ratio, src)
        if candidate == data:
            continue
        result = listen(candidate)
        if result is not None and distance(result) < best:
            best = distance(result)
            chosen = candidate
    if chosen is not None:
        data["studio_mix"] = chosen["studio_mix"]
    return dict(applied=chosen is not None, before=round(before, 5), after=round(best, 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    items = json.loads(a.request.read_text(encoding="utf8"))
    from .audio32 import request

    profile = request(items)
    a.output.write_text(json.dumps(profile, allow_nan=False), encoding="utf8")
