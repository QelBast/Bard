"""Estimate synthesis controls from harmonic features without embedding source audio."""

import json
import wave
from pathlib import Path

import numpy as np

from bard.synth35 import synth

WEIGHTS = Path(__file__).with_name("timbre35.json")


def features(x, rate):
    frames = x.reshape(4, -1)
    n = frames.shape[-1]
    spectrum = abs(np.fft.rfft(frames * np.hanning(n), n * 2))
    # 5 Hz bins for 100 ms frames. Reject silence and low-confidence windows.
    roots = 6 + np.argmax(spectrum[:, 6:34], axis=1)
    peaks = spectrum[np.arange(4), roots]
    if np.median(peaks) < 1e-3 or np.std(x) < 0.001:
        return None
    values = []
    for h in range(2, 9):
        idx = roots[:, None] * h + np.arange(-((h + 1) // 2), (h + 1) // 2 + 1)
        values.append(spectrum[np.arange(4)[:, None], idx].max(1) / np.maximum(peaks, 0.001))
    ratios = np.clip(values, 0, 1)
    return np.r_[ratios.mean(1), ratios.std(1), np.std(x) / max(0.001, np.max(abs(x)))]


def analyze(path):
    vectors = []
    with wave.open(str(path), "rb") as f:
        rate = f.getframerate()
        size = rate // 10 * 4
        for pos in np.linspace(
            0, f.getnframes() - size, min(120, f.getnframes() // size), dtype=int
        ):
            f.setpos(int(pos))
            x = (
                np.frombuffer(f.readframes(size), "<i2").reshape(-1, f.getnchannels()).mean(1)
                / 32768
            )
            if np.std(x) < 0.008:
                continue
            v = features(x, rate)
            if v is not None:
                vectors.append(v)
    if not vectors:
        return None
    w, b, v, c = [np.asarray(a) for a in json.loads(WEIGHTS.read_text())]
    logits = np.tanh(np.asarray(vectors) @ w + b) @ v + c
    return np.median(1 / (1 + np.exp(-np.clip(logits, -20, 20))), axis=0).round(5).tolist()


def attach(profile, paths):
    from .resynth37 import attach as spectral_attach

    paths = list(paths)
    spectral_attach(profile, paths)
    patches = [x for p in paths if (x := analyze(p)) is not None]
    if patches:
        profile["bass35"] = np.mean(patches, axis=0).round(5).tolist()
        print("Bass 3.5", len(patches), profile["bass35"], flush=True)


def train():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(35)
    rng = np.random.default_rng(35)
    rate = 16000
    t = np.arange(6400) / rate + 0.012
    params = rng.uniform(0.02, 0.98, (3000, 5))
    data = []
    for p in params:
        x = synth(int(rng.integers(28, 50)), t, 0.5, t * rng.uniform(2, 9) + rng.random(), p, rate)
        data.append(features(x, rate))
    x = torch.tensor(np.stack(data), dtype=torch.float32)
    y = torch.tensor(params, dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(15, 32), torch.nn.Tanh(), torch.nn.Linear(32, 5), torch.nn.Sigmoid()
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    for _ in range(110):
        for idx in torch.randperm(2700).split(128):
            loss = (net(x[idx]) - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        print("Held-out MAE", (net(x[2700:]) - y[2700:]).abs().mean(0).tolist())
    WEIGHTS.write_text(
        json.dumps(
            [p.detach().numpy().T.astype(float).round(6).tolist() for p in net.parameters()]
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    train()
