"""Bounded analysis of pulse, pitch classes and relative triad preferences."""

import json
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

from .producer_audio import SPREAD, TARGET

ROLES = ("all", "bass", "drums", "pad", "form", "harmony")
NAMES = "C C# D D# E F F# G G# A A# B".split()
TRIADS = np.array([np.roll(np.eye(12)[[0, t, 7]].sum(0), i) for t in (4, 3) for i in range(12)])
KEYS = np.array(
    [
        np.roll(row, i)
        for row in (
            [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
            [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        )
        for i in range(12)
    ]
)
KEYS = (KEYS - KEYS.mean(1, keepdims=True)) / KEYS.std(1, keepdims=True)


def name(index):
    return NAMES[index % 12] + ("m" if index >= 12 else "")


def pulse(x):
    # Positive spectral changes at 100 Hz. Sum correlations within windows only.
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::100]
    spec = abs(np.fft.rfft(frames * np.hanning(400)))
    flux = np.maximum(np.diff(np.log1p(spec * 20), axis=0), 0).mean(1)
    onset = np.maximum(flux - np.median(flux) * 1.4, 0)
    onset = np.minimum(onset, np.percentile(onset, 99.7))
    y = np.convolve(onset, [0.25, 0.5, 0.25], mode="same")
    y -= y.mean()
    ac = np.correlate(y, y, "full")[len(y) - 1 :][:360]
    return ac / max(1e-10, ac[0])


def tonal(x):
    # Local spectral peaks, parabolic interpolation, 0.6 second windows.
    frames = np.lib.stride_tricks.sliding_window_view(x, 6000)[::3000]
    s = abs(np.fft.rfft(frames * np.hanning(6000), n=8192))[:, :1100]
    j, k = np.where(
        (s[:, 1:-1] > s[:, :-2])
        & (s[:, 1:-1] >= s[:, 2:])
        & (s[:, 1:-1] > s.max(1, keepdims=True) * 0.07)
    )
    k += 1
    a, b, c = s[j, k - 1], s[j, k], s[j, k + 1]
    hz = (k + 0.5 * (a - c) / (a + c - 2 * b)) * 10000 / 8192
    pc = 69 + 12 * np.log2(hz / 440)
    w = (hz >= 45) * (1 - abs(pc - np.rint(pc))) ** 2 * b**0.7
    chroma = np.zeros((len(s), 12))
    np.add.at(chroma, (j, np.rint(pc).astype(int) % 12), w)
    chroma /= np.maximum(chroma.sum(1, keepdims=True), 1e-8)
    return chroma


@lru_cache(maxsize=1)
def classifier():
    return [
        np.asarray(a) for a in json.loads(Path(__file__).with_name("triads32.json").read_text())
    ]


def classify(chroma):
    w, b, v, c = classifier()
    x = np.stack([np.roll(chroma, -i, axis=1) for i in range(12)], axis=1)
    logits = np.tanh(x @ w + b) @ v + c
    return (logits[:, :, 1:] - logits[:, :, :1]).transpose(0, 2, 1).reshape(len(x), 24)


def analyze(path):
    ac = []
    chunks = []
    with wave.open(str(path), "rb") as f:
        rate = f.getframerate()
        n = min(f.getnframes(), 16 * rate)
        # At most six evenly spaced excerpts; block averaging before resampling.
        for start in np.linspace(0, f.getnframes() - n, min(6, f.getnframes() // n), dtype=int):
            f.setpos(int(start))
            x = np.frombuffer(f.readframes(n), "<i2").reshape(-1, f.getnchannels()).mean(1) / 32768
            if len(x) != n:
                raise ValueError("Неполный WAV")
            step = rate // 10000
            x = x[: n // step * step].reshape(-1, step).mean(1)
            x = np.interp(
                np.arange(n * 10000 // rate) * rate / (step * 10000), np.arange(len(x)), x
            )
            if np.std(x) < 1e-4:
                continue
            ac.append(pulse(x))
            chunks.append(tonal(x))
    if not ac:
        return {}
    corr = np.mean(ac, 0)
    bpms = np.arange(60, 201)
    lag = 6000 / bpms
    scores = sum(
        weight * np.interp(lag * i, np.arange(len(corr)), corr)
        for i, weight in ((1, 1), (2, 0.55), (3, 0.3))
    )
    scores *= 1 - 0.12 * ((bpms - 125) / 75) ** 2
    best = int(scores.argmax())
    # Correct half-time only when there is comparable evidence on every intervening beat.
    if bpms[best] <= 94:
        twice = int(bpms[best] * 2 - 60)
        choice = twice - 1 + int(scores[twice - 1 : twice + 2].argmax())
        if (
            scores[choice] >= 0.84 * scores[best]
            and np.interp(lag[choice], np.arange(len(corr)), corr) > 0.55 * corr[round(lag[best])]
        ):
            best = choice
    result = {}
    if scores[best] > 0.12:
        result["bpm"] = int(bpms[best])
    chroma = np.concatenate(chunks)
    chroma = chroma[chroma.max(1) > 0.18]
    if len(chroma) < 4:
        return result
    hist = chroma.mean(0)
    if hist.std() < 0.021 or (hist > 0.07).sum() < 3:
        return result
    chords = chroma @ TRIADS.T
    good = (chords.max(1) > 0.54) & (np.sort(chroma, axis=1)[:, -3] > 0.075)
    if good.sum() < 3:
        return result
    votes = classify(chroma[good])
    counts = np.bincount(votes.argmax(1), minlength=24)
    if counts.sum() < 3:
        return result
    counts = counts / counts.sum()
    # Tonic evidence at the boundaries helps distinguish a frequent dominant.
    ends = np.r_[chroma[:5], chroma[-5:]].mean(0)
    key = int((KEYS @ hist + 0.65 * counts + 1.6 * (TRIADS @ ends) + np.tile(ends, 2)).argmax())
    result.update(
        tonic=key % 12,
        mode="minor" if key >= 12 else "major",
        key=name(key),
        chords=[name(int(i)) for i in counts.argsort()[::-1][:5] if counts[i] > 0.045],
        degrees=np.roll(counts.reshape(2, 12), -key % 12, axis=1).flatten().round(6).tolist(),
    )
    return result


def validate(audio):
    if not isinstance(audio, dict):
        raise ValueError("Некорректный анализ")
    if "bpm" in audio and (type(audio["bpm"]) is not int or not 60 <= audio["bpm"] <= 200):
        raise ValueError("Некорректный BPM")
    if any(k in audio for k in ("degrees", "key", "mode", "tonic", "chords")):
        d = np.asarray(audio.get("degrees"))
        tonic = audio.get("tonic")
        if (
            d.shape != (24,)
            or d.dtype.kind not in "fiu"
            or not np.isfinite(d).all()
            or d.min() < 0
            or abs(d.sum() - 1) > 0.001
            or type(tonic) is not int
            or not 0 <= tonic < 12
            or audio.get("mode") not in ("major", "minor")
            or audio.get("key") != name(tonic + 12 * (audio["mode"] == "minor"))
            or not isinstance(audio.get("chords"), list)
            or any(c not in [name(i) for i in range(24)] for c in audio["chords"])
        ):
            raise ValueError("Некорректная гармония")
    if not isinstance(audio.get("targets", {}), dict) or any(
        type(audio.get(k, True)) is not bool for k in ("form", "global_mix")
    ):
        raise ValueError("Некорректные назначения")
    for role, t in audio.get("targets", {}).items():
        a = np.asarray(t)
        if (
            role not in ROLES[1:4]
            or a.shape != (5,)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or np.any(abs(a - TARGET) > SPREAD * 1.1)
        ):
            raise ValueError("Некорректные цели дорожек")
    return audio


def routed(groups, net=None, base=None, audit=None):
    from .reference31 import combine

    pairs = [(role, row) for role, rows in groups.items() for row in rows]
    if not pairs or any(role not in ROLES for role, _ in pairs):
        raise ValueError("Проверьте назначения записей")

    def pool(role):
        return groups.get(role) or groups.get("all", [])

    profile = combine([row for _, row in pairs], net, base)
    if len(pairs) == 1 and pairs[0][0] == "all" and pairs[0][1][2] is None:
        return dict(pairs[0][1][1])
    if pool("form"):
        form = combine(pool("form"), net)
        for k in ("sections", "energy"):
            profile[k] = form[k]
    if groups.get("all"):
        profile["target"] = combine(groups["all"], net)["target"]
    info = {}
    for role, (weight, item, path) in pairs:
        info[id(item)] = analyze(path) if path else item.get("audio32", {})

        if audit is not None and path:
            values = info[id(item)]
            audit.append(
                dict(
                    file=path.name,
                    role=role,
                    bpm=values.get("bpm"),
                    key=values.get("key"),
                    chords=values.get("chords", []),
                )
            )

    def primary(order, field):
        for role in order:
            options = [
                (w, info[id(item)])
                for w, item, _ in groups.get(role, [])
                if field in info[id(item)]
            ]
            if options:
                return max(options, key=lambda x: x[0])[1]
        return {}

    audio = {"form": bool(pool("form")), "global_mix": bool(groups.get("all")), "targets": {}}
    tempo = primary(("drums", "all", "form", "harmony", "bass", "pad"), "bpm")
    if tempo:
        audio["bpm"] = tempo["bpm"]
    musical = primary(("harmony", "all", "pad", "bass", "form"), "degrees")
    if musical:
        audio.update({k: musical[k] for k in ("key", "tonic", "mode", "chords", "degrees")})
        for role in ("harmony", "all", "pad", "bass", "form"):
            valid = [
                (w, info[id(x)]["degrees"])
                for w, x, _ in groups.get(role, [])
                if "degrees" in info[id(x)]
            ]
            if valid:
                audio["degrees"] = (
                    np.average([d for w, d in valid], axis=0, weights=[w for w, d in valid])
                    .round(6)
                    .tolist()
                )
                break
    for role in ROLES[1:4]:
        selected = groups.get(role) or [
            r for r in groups.get("all", []) if role in info[id(r[1])].get("targets", {})
        ]
        if selected:
            values = [
                info[id(item)].get("targets", {}).get(role, item[2] if path else item["target"])
                for _, item, path in selected
            ]
            audio["targets"][role] = (
                TARGET
                + np.clip(
                    np.average(values, axis=0, weights=[r[0] for r in selected]) - TARGET,
                    -SPREAD,
                    SPREAD,
                )
            ).tolist()
    # Keep split-source attributes when profiles are blended or reassigned.
    selected = {}
    for k, role in (
        ("drums", "drums"),
        ("bass", "bass"),
        ("activity", "bass"),
        ("transitions", "harmony"),
    ):
        src = [
            (weight, x["stem33"][k])
            for weight, x, path in pool(role)
            if path is None and "stem33" in x
        ]
        if src:
            selected[k] = (
                np.average([v for _, v in src], axis=0, weights=[w for w, _ in src])
                .round(6)
                .tolist()
            )
    if selected:
        profile["stem33"] = {
            "drums": [0] * 16,
            "bass": [0] * 16,
            "activity": 0.5,
            "transitions": np.zeros((24, 24)).tolist(),
            **selected,
        }

    def groove(role):
        choices = [
            (w, item["groove34"])
            for w, item, path in pool(role)
            if path is None and "groove34" in item
        ]
        return max(choices, key=lambda t: t[0])[1] if choices else None

    bass = groove("bass")
    kit = groove("drums")
    if kit or bass:
        merged = dict(bass or kit)
        merged["lanes"] = (kit["lanes"][:3] if kit else [[0] * 16] * 3) + [
            bass["lanes"][3] if bass else [0] * 16
        ]
        merged["swing"] = kit["swing"] if kit else 0
        profile["groove34"] = merged
    patches = [
        (w, item["bass35"]) for w, item, path in pool("bass") if path is None and "bass35" in item
    ]
    if patches:
        profile["bass35"] = (
            np.average([v for w, v in patches], axis=0, weights=[w for w, v in patches])
            .round(6)
            .tolist()
        )
    patches = [
        (w, item["spectrum37"])
        for w, item, path in pool("bass")
        if path is None and "spectrum37" in item
    ]
    if patches:
        profile["spectrum37"] = (
            np.average([v for w, v in patches], axis=0, weights=[w for w, v in patches])
            .round(6)
            .tolist()
        )
    for role in ("lead", "pad", "chords"):
        spectra = [
            (w, item["synth38"][role])
            for w, item, path in pool("pad")
            if path is None and role in item.get("synth38", {})
        ]
        if spectra:
            profile.setdefault("synth38", {})[role] = (
                np.average([v for w, v in spectra], axis=0, weights=[w for w, v in spectra])
                .round(6)
                .tolist()
            )
    profile["audio32"] = validate(audio)
    return profile


def request(items):
    from .reference31 import read_sources

    grouped = {}
    for x in items:
        if x["weight"] != 0:
            grouped.setdefault(x.get("role", "all"), []).append((x["file"], x["weight"]))
    return routed({k: read_sources(v) for k, v in grouped.items()})


def apply_tracks(data, targets, strength):
    from .reference31 import mix

    for index, t in enumerate(data["tracks"][1:], 1):
        role = t.get("role")
        if role not in targets or index in data.get("pinned", []):
            continue
        settings = data.setdefault("studio_mix", {}).setdefault(str(index), {})
        if settings.get("plugins"):
            continue
        target = targets[role]
        mix({"tracks": [{}, t], "studio_mix": {"1": settings}}, target, strength)
        if role == "pad":
            settings["pan"] = int(np.clip((target[4] - TARGET[4]) * strength * 2, -55, 55))
