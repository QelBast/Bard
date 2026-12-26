"""Train the harmonic bottleneck and extract timbre from isolated synth parts."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np


def analyze(path):
    frames = []
    with wave.open(str(path), "rb") as f:
        rate = f.getframerate()
        n = rate // 10
        if f.getsampwidth() != 2 or f.getnchannels() not in (1, 2) or not 8000 <= rate <= 192000:
            raise ValueError("Нужны WAV PCM16")
        for pos in np.linspace(0, f.getnframes() - n, min(150, f.getnframes() // n), dtype=int):
            f.setpos(int(pos))
            x = (
                np.frombuffer(f.readframes(n), "<i2").reshape(-1, f.getnchannels()).astype(float)
                / 32768
            )
            if x.std() < 0.004:
                continue
            fft = np.sqrt(
                np.mean(abs(np.fft.rfft(x * np.hanning(n)[:, None], 4 * n, axis=0)) ** 2, axis=1)
            )
            root = 32 + np.argmax(fft[32:561])
            if fft[root] < fft.max() * 0.15:
                continue
            peaks = []
            for h in range(2, 18):
                center = root * h
                delta = max(2, round(center * 0.012))
                peaks.append(fft[center - delta : center + delta + 1].max(initial=0) / fft[root])
            frames.append(np.clip(peaks, 0, 1))
    return np.mean(frames, axis=0) if frames else None


def attach(profile, paths):
    patches = {}
    for role, files in paths.items():
        rows = [v for p in files if (v := analyze(p)) is not None]
        if rows:
            patches[role] = np.mean(rows, axis=0).round(6).tolist()
    if patches:
        profile["synth38"] = patches
        print("Synth 3.8", list(patches), flush=True)


def train(out, epochs, device):
    import torch

    torch.manual_seed(38)
    torch.set_num_threads(2)
    rng = np.random.default_rng(38)
    h = np.arange(2, 18)

    def sample(a, b):
        return rng.uniform(a, b, (4096, 1))

    pulse = abs(np.sin(np.pi * h * sample(0.14, 0.5)))
    amount = sample(0, 1)
    data = (1 - amount + amount * pulse) * sample(0.5, 1.4) / h ** sample(0.48, 1.9)
    data += sample(0, 0.31) * np.exp(-0.5 * ((h - sample(2, 14)) / sample(0.7, 3)) ** 2)
    x = torch.tensor(np.sqrt(data.clip(0, 1)), dtype=torch.float32, device=device)
    net = torch.nn.Sequential(
        torch.nn.Linear(16, 5), torch.nn.Sigmoid(), torch.nn.Linear(5, 16), torch.nn.Sigmoid()
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.022)
    for epoch in range(epochs):
        for idx in torch.randperm(3840, device=device).split(256):
            y = x[idx]
            loss = (net(y) - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(
        "Synthetic holdout MAE",
        float((net(x[3840:]).square() - x[3840:].square()).abs().mean().detach()),
    )
    out.write_text(
        json.dumps(
            [p.detach().cpu().numpy().T.astype(float).round(6).tolist() for p in net.parameters()]
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=110)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    train(a.out, a.epochs, a.device)
