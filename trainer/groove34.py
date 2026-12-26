"""Extract onset lanes from separated drums and bass, fit conditional bass attacks."""

import wave

import numpy as np
import torch

from bard.groove34 import features

from .analysis33 import mono


def bands(path, edges):
    window = np.hanning(2048)
    hz = np.fft.rfftfreq(2048, 1 / 44100)
    result = []
    with wave.open(str(path), "rb") as src:
        for pos in range(0, src.getnframes(), 441000):
            left = max(0, pos - 1024)
            end = min(src.getnframes(), pos + 441000)
            x = mono(src, left, min(src.getnframes(), end + 1024))
            x = np.pad(x, (1024 - (pos - left), 1024))
            frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[: end - pos : 441]
            mag = abs(np.fft.rfft(frames * window))
            result.append(
                np.stack(
                    [np.linalg.norm(mag[:, (hz >= a) & (hz < b)], axis=1) for a, b in edges], axis=1
                )
            )
    energy = np.concatenate(result)
    delta = np.maximum(energy - np.pad(energy, ((2, 0), (0, 0)))[:-2], 0)
    return np.clip(delta / np.maximum(np.percentile(delta, 99.7, axis=0), 0.25), 0, 1)


def extract(folder, bpm, start):
    drums = bands(folder / "drums.wav", [(35, 140), (1600, 5000), (6000, 14500)])
    bass = bands(folder / "bass.wav", [(35, 350)])
    flux = np.column_stack([drums, bass])
    step = 1500 / bpm
    centers = np.arange(round(start * 100), len(flux), step)
    values = []
    timing = []
    for t in centers:
        left = max(0, round(t - 0.45 * step))
        region = flux[left : round(t + 0.55 * step)]
        values.append(region.max(0))
        timing.append((left + region.argmax(0) - t) * 10)
    v = np.array(values)
    # Broadband snare transients also contain high frequencies.
    v[:, 2] = np.maximum(0, v[:, 2] - 0.73 * np.where(v[:, 1] > 0.44, v[:, 1], 0))
    hits = (v > np.array([0.26, 0.44, 0.235, 0.24])).astype(float)
    offsets = np.array(timing)
    count = len(v) // 16
    if not count:
        raise ValueError("Нужен хотя бы один полный такт")
    bars = hits[: 16 * count].reshape(count, 16, 4)
    slots = np.arange(len(v)) % 2

    def lag(which):
        delays = offsets[(slots == which) & (v[:, 2] > 0.25), 2]
        return np.median(delays) if len(delays) >= 3 else 0

    swing = float(np.clip((lag(1) - lag(0)) / (step * 10), -0.25, 0.4))
    return bars, swing


def learn(examples, epochs, device):
    torch.manual_seed(34)
    bars = np.concatenate([b for b, _ in examples])
    x = features(bars[:, :, :3]).reshape(-1, 9)
    y = bars[:, :, 3].reshape(-1, 1)
    net = torch.nn.Sequential(torch.nn.Linear(9, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1)).to(
        device
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.035)
    inputs = torch.tensor(x, dtype=torch.float32, device=device)
    labels = torch.tensor(y, dtype=torch.float32, device=device)
    if y.sum() and bars[:, :, 0].sum():
        for _ in range(epochs):
            optim.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(inputs), labels)
            loss.backward()
            optim.step()
    else:
        return None
    w, b, v, c = [
        p.detach().cpu().numpy().T.astype(float).round(6).tolist() for p in net.parameters()
    ]
    return dict(
        w=w,
        b=b,
        v=v,
        c=c,
        lanes=bars.mean(0).T.round(5).tolist(),
        swing=round(float(np.mean([s for _, s in examples])), 4),
        together=round(float((bars[:, :, 0] * bars[:, :, 3]).sum() / y.sum()), 4),
        bars=len(bars),
    )
