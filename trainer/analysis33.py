"""Summarize separated parts on a shared 4/4 grid. Detailed labels stay in Trainer."""

import wave

import numpy as np

from bard.audio32 import TRIADS, classify, name, tonal


def mono(src, start, end):
    src.setpos(start)
    x = np.frombuffer(src.readframes(end - start), "<i2").reshape(-1, 2)
    return x.mean(1) / 32768


def envelope(path):
    values = []
    with wave.open(str(path), "rb") as f:
        for pos in range(0, f.getnframes(), 441000):
            x = mono(f, pos, min(pos + 441000, f.getnframes()))
            values.extend(np.sqrt(np.mean(x[: len(x) // 441 * 441].reshape(-1, 441) ** 2, axis=1)))
    return np.asarray(values)


def grid(path, bpm):
    level = envelope(path)
    attacks = np.maximum(level - np.roll(level, 2), 0)
    attacks[:2] = level[:2]
    step = 1500 / bpm
    offset = max(
        np.arange(round(step * 4)),
        key=lambda i: np.interp(
            np.arange(i, len(level), 4 * step), np.arange(len(level)), attacks
        ).sum(),
    )
    if offset > step * 3.5:
        offset -= round(step * 4)
    start = max(0, int(offset) - 2)
    transitions = np.arange(start, len(level) - step, step).round().astype(int)
    ticks = np.array(
        [attacks[max(0, i - round(step * 0.4)) : i + round(step * 0.6)].max() for i in transitions]
    )
    accents = np.array([t.mean() if len(t) else 0 for t in (ticks[i::16] for i in range(16))])
    return start / 100, accents / max(accents.max(), 1e-6)


def bass(path, bpm, start):
    level = envelope(path)
    threshold = max(0.001, np.percentile(level, 90) * 0.23)
    active = level > threshold
    step = 1500 / bpm
    marks = np.arange(round(start * 100), len(level) - step, step)
    energy = np.interp(marks + step * 0.4, np.arange(len(level)), level)
    pattern = np.array([p.mean() if len(p) else 0 for p in (energy[i::16] for i in range(16))])
    notes = []
    with wave.open(str(path), "rb") as f:
        for pos in range(0, f.getnframes() - 8820, 8820):
            x = mono(f, pos, pos + 8820)
            if np.std(x) < threshold:
                continue
            spec = abs(np.fft.rfft(x * np.hanning(len(x)), n=16384))
            hz = (11 + np.argmax(spec[11:67])) * 44100 / 16384
            notes.append(round(69 + 12 * np.log2(hz / 440)))
    return (
        pattern / max(pattern.max(), 1e-6),
        float(active.mean()),
        int(np.median(notes)) if notes else None,
    )


def timeline(path, start, bpm):
    result = []
    with wave.open(str(path), "rb") as f:
        total = f.getnframes()
        for pos in np.arange(start, total / 44100, 120 / bpm):
            x = mono(f, round(pos * 44100), min(total, round((pos + 120 / bpm) * 44100)))
            index = None
            if len(x) >= 26460 and np.std(x) > 0.001:
                xx = np.interp(np.arange(int(len(x) * 10000 / 44100)) * 4.41, np.arange(len(x)), x)
                chroma = tonal(xx).mean(0)
                if (TRIADS @ chroma).max() > 0.5 and np.sort(chroma)[-3] > 0.055:
                    index = int(classify(chroma[None]).argmax())
            result.append(
                dict(
                    seconds=round(float(pos), 3),
                    chord=name(index) if index is not None else None,
                    index=index,
                )
            )
    return result


def describe(folder, bpm, tonic):
    start, drums = grid(folder / "drums.wav", bpm)
    pattern, gate, register = bass(folder / "bass.wav", bpm, start)
    seq = timeline(folder / "other.wav", start, bpm)
    counts = np.zeros((24, 24))
    prev = None
    for item in seq:
        idx = item.pop("index")
        curr = None if idx is None or tonic is None else (idx - tonic) % 12 + 12 * (idx // 12)
        if curr is not None and prev is not None and curr != prev:
            counts[prev, curr] += 1
        prev = curr
    report = dict(
        offset=start,
        drums=drums.round(3).tolist(),
        bass=pattern.round(3).tolist(),
        activity=round(gate, 4),
        median_note=register,
        timeline=seq,
    )
    return report, counts


def resolve_tempo(path, drums, original):
    override = path.with_suffix(".bpm")
    if override.is_file():
        value = int(override.read_text(encoding="utf-8-sig").strip())
        if not 60 <= value <= 200:
            raise ValueError(f"{override.name} · укажите BPM от 60 до 200")
        return value
    if original and drums and drums <= 95 and abs(original - 2 * drums) <= 1:
        return original
    return drums or original
