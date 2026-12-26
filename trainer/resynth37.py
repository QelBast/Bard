"""Learn compact spectral codes. Optional personal corpus: isolated PCM16 bass WAVs."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np


def spectra(path):
    with wave.open(str(path), "rb") as f:
        rate = f.getframerate()
        if f.getsampwidth() != 2 or f.getnchannels() not in (1, 2) or not 8000 <= rate <= 192000:
            raise ValueError("Нужны дорожки баса WAV PCM16")
        n = rate // 5
        for pos in np.linspace(0, f.getnframes() - n, min(180, f.getnframes() // n), dtype=int):
            f.setpos(int(pos))
            x = np.frombuffer(f.readframes(n), "<i2").reshape(-1, f.getnchannels()).mean(1) / 32768
            if np.std(x) < 0.008:
                continue
            bins = abs(np.fft.rfft((x - x.mean()) * np.hanning(n), n * 4))
            root = 22 + np.argmax(bins[22:113])
            if bins[root] < 0.08 * bins.max():
                continue
            # Measure local peaks around integer multiples of the estimated fundamental.
            peaks = np.array(
                [
                    bins[root * h - max(2, h // 2) : root * h + max(2, h // 2) + 1].max()
                    for h in range(2, 26)
                ]
            )
            yield np.minimum(1, peaks / bins[root])


def attach(profile, paths):
    rows = []
    for path in paths:
        frames = list(spectra(path))
        if frames:
            rows.append(np.mean(frames, axis=0))
    if rows:
        profile["spectrum37"] = np.mean(rows, axis=0).round(6).tolist()
        print("Bass spectrum 3.7", len(rows), flush=True)


def train(out, epochs, device, dataset=None):
    import torch

    torch.manual_seed(37)
    torch.set_num_threads(2)
    rng = np.random.default_rng(37)
    h = np.arange(2, 26)

    def rand(lo, hi):
        return rng.uniform(lo, hi, (4096, 1))

    base = rand(0.12, 1.1) / h ** rand(0.3, 1.6)
    for _ in range(2):
        base += rand(0.02, 0.85) * np.exp(-0.5 * ((h - rand(2, 24)) / rand(0.5, 4)) ** 2)
    data = np.clip(base * np.where(h % 2, 1, rand(0.05, 1)), 0, 1)
    if dataset:
        personal = [x for p in sorted(dataset.rglob("*.wav"))[:128] for x in spectra(p)]
        if not personal:
            raise ValueError("Нет пригодных фрагментов баса")
        data = np.vstack((data, personal))
    x = torch.tensor(np.sqrt(data), device=device, dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(24, 6), torch.nn.Sigmoid(), torch.nn.Linear(6, 24), torch.nn.Sigmoid()
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.026)
    for epoch in range(epochs):
        for batch in torch.randperm(len(x) - 256, device=device).split(256):
            y = x[batch + 256]
            loss = (net(y) - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            print(f"epoch={epoch + 1} loss={loss.item():.6f}")
    print(
        "Synthetic holdout MAE",
        float((net(x[:256]).square() - x[:256].square()).abs().mean().detach()),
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
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    train(a.out, a.epochs, a.device, a.dataset)
