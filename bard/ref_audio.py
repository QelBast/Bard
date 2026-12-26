"""Measure repeating sixteenth-note accents in local screen captures."""

import json
from pathlib import Path

import av
import numpy as np
from scipy.signal import find_peaks

# Estimates from FL Playlist ruler displacement at 2 and 10 seconds, assuming 4/4.
TEMPOS = {"0": 130, "1": 140, "2": 140, "3": 140, "4": 150, "5": 135, "6": 140, "litvin": 132}


def analyze(path):
    with av.open(str(path)) as c:
        audio = np.concatenate([frame.to_ndarray().mean(0) for frame in c.decode(audio=0)])
        sr = c.streams.audio[0].codec_context.sample_rate
    hop = sr // 200
    size = 2048
    frames = np.lib.stride_tricks.sliding_window_view(audio, size)[::hop]
    spec = np.abs(np.fft.rfft(frames * np.hanning(size).astype("f")))
    bins = np.fft.rfftfreq(size, 1 / sr)
    bands = []
    for lo, hi in [(25, 160), (160, 2500), (2500, 12000)]:
        sub = spec[:, (bins >= lo) & (bins < hi)]
        flux = np.maximum(0, np.diff(np.log1p(10 * sub), axis=0)).mean(1)
        bands.append(flux / max(np.percentile(flux, 97), 1e-6))
    flux = np.array(bands)
    energy = flux.mean(0)
    peaks = find_peaks(energy, distance=12, prominence=0.17)[0]
    times = ((peaks + 1) * hop + size / 2) / sr
    weights = energy[peaks].clip(0, 2)
    bpm0 = TEMPOS[path.stem]

    def lock(bpm):
        return np.average(np.exp(2j * np.pi * times * bpm / 15), weights=weights)

    bpm = max(range(bpm0 - 5, bpm0 + 6), key=lambda b: abs(lock(b)))
    phase = np.angle(lock(bpm)) / (2 * np.pi)
    steps = np.rint(times * bpm / 15 - phase).astype(int)
    accents = np.array(
        [np.bincount(steps % 16, weights=x[peaks].clip(0, 2), minlength=16) for x in flux]
    )
    # The ruler estimates establish tempo, not the exact downbeat.
    first = max(range(16), key=lambda k: accents[0, k] + sum(accents[:, k % 4 :: 4].sum(0)))
    accents = np.roll(accents, -first, axis=1)
    accents /= np.maximum(accents.max(1, keepdims=True), 1e-6)
    return dict(
        file=path.name,
        seconds=round(len(audio) / sr, 2),
        bpm=bpm,
        grid_lock=round(abs(lock(bpm)), 3),
        peaks=len(peaks),
        bands=accents.round(3).tolist(),
    )


if __name__ == "__main__":
    root = Path("runs/refs")
    root.mkdir(parents=True, exist_ok=True)
    for name in TEMPOS:
        result = analyze(Path("data/refs") / (name + ".mp4"))
        print({k: v for k, v in result.items() if k != "bands"})
        (root / (name + ".json")).write_text(json.dumps(result, indent=2))
