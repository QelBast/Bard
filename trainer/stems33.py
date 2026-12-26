"""CUDA preparation of reusable, CPU-only Bard profiles."""

import argparse
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import torch

from bard.audio32 import analyze, routed
from bard.reference31 import load, read_sources

from . import cache34, groove34
from .analysis33 import describe, resolve_tempo
from .producer import fit
from .separate33 import RATE, SHA, network, separate


def train(dataset, out, epochs, device, limit=4096, days=30, keep=False):
    root = out.parent.parent / cache34.NAME
    if not 1 <= limit <= 1048576 or not 1 <= days <= 3650:
        raise ValueError("Проверьте лимиты кэша")
    with cache34.locked(root):
        try:
            process(dataset, out, epochs, device, root, limit * 2**20, days, keep)
        finally:
            freed = cache34.cleanup(root, limit * 2**20, days)
            used = sum(info[1] for p in root.iterdir() if (info := cache34.inspect(p)))
            print(
                f"Очистка · {freed / 2**20:.1f} МиБ · кэш {used / 2**20:.1f} из {limit} МиБ",
                flush=True,
            )


def process(dataset, out, epochs, device, root, limit, days, keep):
    if device != "cuda":
        raise ValueError("Выберите CUDA для разделения")
    torch.set_num_threads(1)
    files = []
    seen = set()
    cost = 0
    additional = 0
    for path in sorted(dataset.rglob("*")):
        if path.is_symlink() or path.suffix.lower() != ".wav" or not path.is_file():
            continue
        if (
            root.resolve() in path.resolve().parents
            or out.parent.resolve() in path.resolve().parents
        ):
            continue
        digest = cache34.key(path, SHA)
        if digest in seen:
            continue
        seen.add(digest)
        with wave.open(str(path), "rb") as f:
            size = round(f.getnframes() / f.getframerate() * RATE) * 16
            additional += size * int(not (root / digest).exists())
            cost += size * int(keep)
        files.append((path, digest))
    if not files:
        raise ValueError("Нет WAV")
    cache34.cleanup(root, max(0, limit - additional), days, seen)
    cost += additional
    if shutil.disk_usage(out.parent).free < cost + 256 * 1024**2:
        raise ValueError("Недостаточно места для WAV")
    print(f"{len(files)} WAV · выход {cost / 2**20:.0f} MiB", flush=True)
    model = None
    examples = []
    rows = {"form": [], "bass": [], "pad": [], "drums": []}
    reports = []
    counts = np.zeros((24, 24))
    for i, (path, digest) in enumerate(files, 1):
        folder = out.parent / "stems" / f"{i:03}"
        print(i, path.name, flush=True)
        original = read_sources([(path, 1)])
        rows["form"].extend(original)

        def produce(dest, source=path):
            nonlocal model
            if model is None:
                model = network()
            separate(model, source, dest)

        cached, hit = cache34.obtain(root, digest, produce)
        print("cache hit" if hit else "cache miss", digest[:12], flush=True)
        if keep:
            folder.mkdir(parents=True)
            for filename in cache34.FILES:
                shutil.copyfile(cached / filename, folder / filename)
        else:
            folder = cached
        for role, part in (("drums", "drums"), ("bass", "bass"), ("pad", "other")):
            try:
                rows[role].extend(read_sources([(folder / (part + ".wav"), 1)]))
            except ValueError as e:
                print(e)
        source = analyze(path)
        drums = analyze(folder / "drums.wav")
        other = analyze(folder / "other.wav")
        bpm = resolve_tempo(path, drums.get("bpm"), source.get("bpm"))
        key = other if "tonic" in other else source
        if not bpm:
            raise ValueError(f"{path.name} · не удалось определить пульс для сетки")
        report, transitions = describe(folder, bpm, key.get("tonic"))
        bars, swing = groove34.extract(folder, bpm, report["offset"])
        examples.append((bars, swing))
        report.update(
            file=path.name,
            folder=f"{i:03}",
            cache=None if keep else digest,
            hit=hit,
            bpm=bpm,
            key=key.get("key"),
            lanes=bars.mean(0).T.round(4).tolist(),
            swing=swing,
        )
        reports.append(report)
        counts += transitions
        print("BPM", bpm, "Key", key.get("key"), "half-bars", len(report["timeline"]), flush=True)
    scorer = fit([r[1][2] for r in rows["form"]], epochs, device)
    profile = routed({k: v for k, v in rows.items() if v}, base=scorer)
    from .timbre35 import attach

    attach(profile, [r[2] for r in rows.get("bass", [])])
    profile["files"] = len(files)
    profile["audio32"]["bpm"] = reports[0]["bpm"]

    def average(k):
        return np.mean([r[k] for r in reports], axis=0).round(5).tolist()

    profile["stem33"] = dict(
        drums=average("drums"),
        bass=average("bass"),
        activity=average("activity"),
        transitions=(counts / np.maximum(counts.sum(1, keepdims=True), 1)).round(6).tolist(),
    )
    groove = groove34.learn(examples, epochs, device)
    if groove:
        profile["groove34"] = groove
        print("groove", groove["bars"], "bars · together", groove["together"])
    out.with_suffix(".analysis.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf8"
    )
    from .report33 import write_report

    write_report(out.with_suffix(".html"), reports, profile.get("bass35"))
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(profile, allow_nan=False), encoding="utf8")
    load(tmp)
    tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache-mib", type=int, default=4096)
    p.add_argument("--cache-days", type=int, default=30)
    p.add_argument("--keep-stems", action="store_true")
    a = p.parse_args()
    train(a.dataset, a.out, a.epochs, a.device, a.cache_mib, a.cache_days, a.keep_stems)
