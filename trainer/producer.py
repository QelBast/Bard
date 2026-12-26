"""Fit a compact technical mix scorer from local, authorized PCM reference files."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch

from bard.producer_audio import SCHEMA, SPREAD, TARGET, measure


def reference(path):
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        if channels not in (1, 2) or w.getsampwidth() != 2 or not 16000 <= rate <= 192000:
            raise ValueError("Нужен PCM16 WAV 16–192 кГц")
        size = rate * 3
        frames = w.getnframes()
        rows = []
        for pos in np.linspace(
            0, max(0, frames - size), min(32, max(1, frames // size)), dtype=int
        ):
            w.setpos(int(pos))
            raw = w.readframes(size)
            x = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype("f") / 32768
            if len(x) < rate:
                continue
            v = measure(x, rate)
            if v is not None and v[0] > -45:
                rows.append(v)
        if not rows:
            raise ValueError("Нет пригодных фрагментов")
        return np.median(rows, axis=0)


def sections(path):
    """Use explicitly labelled WAV folders or markers from an aligned Bard project."""
    from bard.production40 import OFFSETS

    sidecar = path.with_suffix(".bard")
    if not sidecar.is_file() or sidecar.is_symlink():
        return {
            name: reference(path)
            for name in OFFSETS
            if path.parent.name.casefold() == name.casefold()
        }
    data = json.loads(sidecar.read_text(encoding="utf8"))
    track = data["tracks"][0]
    tempo = [e["tempo"] for e in track["events"] if e["type"] == "set_tempo"]
    if len(tempo) != 1:
        raise ValueError("Нужен единый темп проекта")
    marks = sorted((e["time"], e["text"]) for e in track["events"] if e["type"] == "marker")
    marks.append((track["end"], ""))
    result = {}
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        factor = rate * tempo[0] / (data["ppq"] * 1e6)
        if abs(wav.getnframes() - track["end"] * factor) > rate * 0.25:
            raise ValueError("Длина WAV не совпадает с проектом")
        for (a, name), (b, _) in zip(marks, marks[1:]):
            if name not in OFFSETS or not 0 <= a < b <= track["end"]:
                continue
            size = min(round((b - a) * factor), rate * 3)
            if size < rate:
                continue
            for pos in np.linspace(round(a * factor), round(b * factor) - size, 3, dtype=int):
                wav.setpos(int(pos))
                block = (
                    np.frombuffer(wav.readframes(size), "<i2")
                    .reshape(-1, wav.getnchannels())
                    .astype("f")
                    / 32768
                )
                x = measure(block, rate)
                if x is not None and x[0] > -45:
                    result.setdefault(name, []).append(x)
    return {name: np.median(rows, axis=0) for name, rows in result.items()}


def train(folder, epochs, device, out):
    torch.set_num_threads(1)
    torch.manual_seed(30)
    vectors = []
    seen = set()
    centers = {}
    if folder is not None:
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() != ".wav" or not path.is_file() or path.is_symlink():
                continue
            try:
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").digest()
                if digest in seen:
                    continue
                vectors.append(reference(path))
                seen.add(digest)
                try:
                    for name, x in sections(path).items():
                        centers.setdefault(name, []).append(x)
                except (ValueError, KeyError, TypeError, IndexError, OSError) as e:
                    print("Без секций", path.name, e)
            except (wave.Error, ValueError, EOFError, OSError) as e:
                print("Пропуск", path.name, e)
        if not vectors:
            raise ValueError("Не найдено пригодных WAV PCM16")
    payload = fit(vectors, epochs, device)
    if centers:
        from bard.production40 import OFFSETS

        payload["sections40"] = {}
        for name, rows in centers.items():
            center = np.median(rows, axis=0)
            # Keep the contrast of the reference, without copying its absolute loudness.
            center[0] = TARGET[0] + np.clip(
                center[0] - np.median(vectors, axis=0)[0], OFFSETS[name] - 2, OFFSETS[name] + 2
            )
            payload["sections40"][name] = (
                (TARGET + np.clip(center - TARGET, -SPREAD, SPREAD)).round(6).tolist()
            )
        print("Sections", list(centers))
    out.write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
    print("WAV files", len(vectors))


def fit(vectors, epochs, device):
    target = TARGET.copy()
    weights = np.array([0.8, 0.7, 0.8, 0.6, 0.25])
    if vectors:
        data = np.array(vectors)
        target[1:] = np.clip(np.median(data, axis=0) - TARGET, -SPREAD, SPREAD)[1:] + TARGET[1:]
        weights /= 1 + np.minimum(1, np.std(data, axis=0) / SPREAD)
    # Synthetic deviations from target, never waveform prediction.
    rng = np.random.default_rng(30)
    x = np.clip(rng.exponential(0.85, (4096, 5)), 0, 4)
    y = 2.6 - x @ weights
    x = torch.tensor(x, dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.float32, device=device)
    m = torch.nn.Sequential(torch.nn.Linear(5, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1)).to(
        device
    )
    optimizer = torch.optim.Adam(m.parameters(), lr=0.025)
    for epoch in range(epochs):
        for batch in range(0, len(x), 256):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                m(x[batch : batch + 256]).flatten(), y[batch : batch + 256].sigmoid()
            )
            loss.backward()
            optimizer.step()
        print(f"epoch={epoch + 1} train_nll={loss.item():.5f}")
    w, b, v, c = [t.detach().cpu().numpy().T for t in m.parameters()]
    payload = dict(
        schema=SCHEMA,
        target=target.tolist(),
        files=len(vectors),
        w=w.tolist(),
        b=b.tolist(),
        v=v.flatten().tolist(),
        c=c.tolist(),
    )
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=32)
    args = p.parse_args()
    train(args.dataset, args.epochs, args.device, args.out)
