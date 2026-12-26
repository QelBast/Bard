"""Offline audio to a 480 PPQ multitrack project, CPU only."""

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .core import Note, Project, Track

RATE = 22050
MODES = ("mix", "melody", "bass", "drums")


@lru_cache(maxsize=1)
def network():
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 2
    cfg.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(Path(__file__).with_name("basic_pitch.onnx")), cfg, providers=["CPUExecutionProvider"]
    )


def audio(path):
    sys.path.insert(0, str(Path("runs/audio-libs").resolve()))
    try:
        from pedalboard.io import AudioFile
    finally:
        sys.path.pop(0)
    with AudioFile(str(path)) as f:
        if not 0.2 <= f.frames / f.samplerate <= 600 or f.num_channels > 2:
            raise ValueError("Нужен моно- или стереофайл от 0,2 секунды до 10 минут.")
        with f.resampled_to(RATE) as reader:
            x = reader.read(round(f.frames * RATE / f.samplerate)).mean(axis=0)
    if not np.isfinite(x).all() or np.max(abs(x), initial=0) < 0.0001:
        raise ValueError("Нет слышимого сигнала.")
    return np.ascontiguousarray(x * (0.9 / np.abs(x).max()), dtype="f")


def tempo(x):
    from .audio32 import pulse

    if len(x) < RATE * 3:
        return 120
    n = min(12 * RATE, len(x))
    windows = []
    for s in np.linspace(0, len(x) - n, min(6, len(x) // n), dtype=int):
        windows.append(
            pulse(
                np.interp(np.arange(n * 10000 // RATE) * RATE / 10000, np.arange(n), x[s : s + n])
            )
        )
    corr = np.mean(windows, axis=0)
    bpm = np.arange(65, 201)
    lag = 6000 / bpm
    scores = sum(
        w * np.interp(lag * i, np.arange(len(corr)), corr, right=0)
        for i, w in [(0.5, 0.3), (1, 1), (2, 0.6), (3, 0.22), (4, 0.95)]
    )
    scores *= 1 - 0.15 * ((bpm - 130) / 75) ** 2
    best = int(scores.argmax())
    return int(bpm[best]) if scores[best] > 0.12 else 120


def pitched(x, threshold):
    # Each block has 16 frames of left/right context. Keep a continuous time base.
    step = 140 * 256
    padded = np.pad(x, (4096, 43844))
    results = []
    for i in range(0, len(x), step):
        frames, onsets = network().run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": padded[None, i : i + 43844, None]},
        )
        results.append(np.stack([frames[0, 16:-16], onsets[0, 16:-16]]))
    frames, onsets = np.concatenate(results, axis=1)[:, : (len(x) + 255) // 256]
    for k in range(88):
        f = frames[:, k]
        o = onsets[:, k]
        active = np.flatnonzero(f > threshold * 0.65)
        if not len(active):
            continue
        starts = np.flatnonzero((o[1:-1] > threshold) & (o[1:-1] >= o[:-2]) & (o[1:-1] > o[2:])) + 1
        for run in np.split(active, np.flatnonzero(np.diff(active) > 3) + 1):
            a, b = run[0], run[-1] + 1
            cuts = (
                [a]
                + [
                    int(j)
                    for j in starts[starts.searchsorted(a + 5) : starts.searchsorted(b - 4)]
                    if o[j] > 0.52
                ]
                + [b]
            )
            for left, right in zip(cuts, cuts[1:]):
                peak = f[left:right].max()
                if right - left < 5 or peak < threshold:
                    continue
                yield int(left) * 256 / RATE, int(right) * 256 / RATE, k + 21, int(40 + 80 * peak)


def spectra(x):
    # One 46 ms spectrum every 10 ms, with four neighbouring frames each side.
    win = np.hanning(1024)
    edges = np.array([1, 4, 7, 10, 14, 19, 26, 36, 50, 70, 95, 130, 180, 240, 320, 400, 480])
    chunks = []
    padded = np.pad(x, (512, 512))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::220]
    for block in np.array_split(windows, max(1, len(x) // (RATE * 4))):
        power = abs(np.fft.rfft(block * win)) ** 2
        chunks.append(np.log1p(np.add.reduceat(power, edges, axis=1)))
    spec = np.vstack(chunks).astype("f")
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(spec, ((4, 4), (0, 0))), 9, axis=0
    ).reshape(len(spec), -1)


def percussion(x, sensitivity=50):
    with np.load(Path(__file__).with_name("hits43.npz"), allow_pickle=False) as model:
        y = spectra(x)
        for i in range(3):
            y = np.einsum("ij,kj->ik", y, model[f"w{i}"]) + model[f"b{i}"]
            if i < 2:
                np.maximum(0, y, out=y)
    for i, pitch in enumerate((36, 38, 42)):
        z = y[:, i]
        for j in np.flatnonzero(z > 1.5 - 0.03 * sensitivity):
            if j != max(0, j - 3) + np.argmax(z[max(0, j - 3) : j + 4]):
                continue
            t = j * 220 / RATE
            yield t, t + 0.065, pitch, int(np.clip(65 + z[j] * 5, 40, 120))


def convert(path, mode="mix", bpm=0, sensitivity=50):
    if mode not in MODES or not 0 <= sensitivity <= 100 or (bpm and not 40 <= bpm <= 240):
        raise ValueError("Темп 40–240 или 0 для авто, чувствительность 0–100.")
    x = audio(path)
    bpm = bpm or tempo(x)
    ticks = 480 * bpm / 60
    length = round(len(x) / RATE * ticks)
    end = max(4, (length + 1919) // 1920) * 1920
    parts = [
        Track(
            "Arrangement",
            events=[
                dict(type="set_tempo", time=0, tempo=round(60000000 / bpm)),
                dict(type="time_signature", time=0, numerator=4, denominator=4),
            ],
            end=end,
        )
    ]

    def lane(name, role, channel, program=0):
        track = Track(name, end=end, role=role)
        if channel != 9:
            track.events = [dict(type="program_change", time=0, channel=channel, program=program)]
        parts.append(track)
        return track

    bass = lane("Bass", "bass", 1, 38)
    lead = lane("Lead", "lead", 0)
    drum = lane("Drums", "drums", 9)

    def add(track, event, ch):
        a, b, p, v = event
        start = max(0, round(a * ticks))
        if start < length:
            track.notes.append(Note(start, min(length, max(start + 1, round(b * ticks))), p, v, ch))

    if mode != "drums":
        for e in pitched(x, 0.53 - 0.0036 * sensitivity):
            if mode == "bass" and e[2] > 59:
                continue
            low = mode == "bass" or (mode == "mix" and e[2] < 48)
            add(bass if low else lead, e, int(low))
    if mode in ("mix", "drums"):
        for e in percussion(x, sensitivity):
            add(drum, e, 9)
    for track in parts:
        track.notes.sort()
    parts = [parts[0]] + [t for t in parts[1:] if t.notes]
    if len(parts) == 1:
        raise ValueError("Ноты не найдены. Проверьте режим и чувствительность.")
    return Project(480, parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=MODES, default="mix")
    p.add_argument("--bpm", type=int, default=0)
    p.add_argument("--sensitivity", type=int, default=50)
    a = p.parse_args()
    if a.out.exists():
        p.error("Укажите новое имя MIDI")
    convert(a.source, a.mode, a.bpm, a.sensitivity).midi(a.out)
