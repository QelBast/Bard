"""Fine-tune Composer output heads from a local MIDI folder, without changing the base."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bard.composer import VERSION, Composer, loss
from bard.composer_data import SOURCES, encode
from bard.workshop import midi


def extract(path):
    song = midi(path)

    def rank(t):
        name = t.name.lower()
        priority = next(
            (
                i
                for i, names in enumerate(
                    (("lead", "melody", "мелоди", "лид"), ("counter", "контр"), ("inner", "внутр"))
                )
                if any(word in name for word in names)
            ),
            3,
        )
        if "counter" in name or "контр" in name:
            priority = 1
        return (priority, -np.median([n.pitch for n in t.notes]))

    parts = sorted(
        [t for t in song.tracks if t.notes and t.role not in ("drums", "bass")], key=rank
    )[:3]
    if not parts:
        raise ValueError("Нет мелодических партий")
    rows = encode(parts, song.ppq)
    if (rows >= 2).sum() < 3:
        raise ValueError("Нужно хотя бы три атаки после квантования")
    digest = hashlib.sha256(rows.tobytes()).hexdigest()
    windows = []
    for start in range(0, len(rows), 32):
        line = rows[start : start + 32]
        if not (line >= 2).any():
            continue
        data = np.zeros((32, 4), np.int64)
        mask = np.zeros((32, 3), bool)
        data[: len(line), :3] = line
        mask[: len(line)] = np.any(line >= 2, axis=0)
        windows.append((data, mask))
    return digest, windows, [t.name for t in parts]


def corpus(folder):
    files = sorted(
        f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in (".mid", ".midi")
    )
    groups = {}
    skipped = []
    for f in files:
        try:
            digest, windows, names = extract(f)
            if digest in groups:
                raise ValueError("Повтор MIDI")
            groups[digest] = (f.name, windows, names)
        except Exception as e:
            skipped.append([f.name, str(e)])
    if not groups:
        raise ValueError("Нет подходящих MIDI 4/4 с постоянным темпом. " + str(skipped[:2]))
    holdout = max(1, len(groups) // 5) if len(groups) >= 2 else 0
    train, val = [], []
    report = dict(files=[], skipped=skipped)
    for i, digest in enumerate(sorted(groups)):
        name, windows, names = groups[digest]
        split = "validation" if i < holdout else "train"
        (val if i < holdout else train).extend(windows)
        report["files"].append(dict(file=name, voices=names, windows=len(windows), split=split))
    return train, val, report


def adapt(folder, base, out, epochs, device):
    if epochs < 1 or out.exists() or out.resolve() == base.resolve():
        raise ValueError("Укажите новый файл и число эпох")
    torch.set_num_threads(3)
    torch.manual_seed(53)
    train, val, report = corpus(folder)
    state = torch.load(base, map_location="cpu", weights_only=True)
    if state["version"] != VERSION:
        raise ValueError("Нужен Composer v4")
    net = Composer()
    net.load_state_dict(state["weights"])
    net.to(device).requires_grad_(False)
    net.heads.requires_grad_(True)
    optimizer = torch.optim.AdamW(net.heads.parameters(), lr=0.0007, weight_decay=0)

    def batches(data, shuffle):
        order = torch.randperm(len(data)).tolist() if shuffle else list(range(len(data)))
        for i in range(0, len(order), 24):
            x, mask = map(np.stack, zip(*(data[j] for j in order[i : i + 24])))
            x = torch.as_tensor(x, device=device).repeat(len(SOURCES), 1, 1)
            x[:, :, 3] = torch.arange(len(SOURCES), device=device).repeat_interleave(len(mask))[
                :, None
            ]
            yield x, torch.as_tensor(mask, device=device).repeat(len(SOURCES), 1, 1)

    @torch.no_grad()
    def measure():
        total = n = 0
        for x, mask in batches(val or train, False):
            total += loss(net, x)[mask].sum().item()
            n += mask.sum().item()
        return total / n

    metric = "val_nll" if val else "train_nll"
    report.update(
        base=base.name,
        metric=metric,
        before=measure(),
        history=[],
        train_windows=len(train),
        validation_windows=len(val),
    )
    print(f"Train {len(train)} · validation {len(val)} · skipped {len(report['skipped'])}")
    if not val:
        print("Один проект. Ошибка рассчитана на обучающих примерах.")
    best = float("inf")
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        for x, mask in batches(train, True):
            optimizer.zero_grad()
            loss(net, x)[mask].mean().backward()
            torch.nn.utils.clip_grad_norm_(net.heads.parameters(), 1)
            optimizer.step()
        score = measure()
        report["history"].append(score)
        print(f"Epoch {epoch}/{epochs}  {metric}={score:.5f}", flush=True)
        if score < best:
            best = score
            report.update(epoch=epoch, best=best)
            torch.save(dict(version=VERSION, weights=net.state_dict(), genres=state["genres"]), out)
        if val and epoch - report.get("epoch", 0) >= 3:
            print("Остановка после трёх эпох без улучшения.")
            break
    if not out.exists():
        raise ValueError("Не удалось подобрать веса")
    from .adapter import export

    adapter = out.with_suffix(".style.pt")
    export(base, out, adapter)
    report.update(adapter=adapter.name, adapter_bytes=adapter.stat().st_size)
    out.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--midi", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("runs/composer-v4.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--epochs", type=int, default=5)
    a = p.parse_args()
    adapt(a.midi, a.base, a.out, a.epochs, a.device)
