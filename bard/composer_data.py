"""Prepare transposition-invariant three-voice examples for local research."""

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import Project, read

ROOT = Path("data/composer-v4")
SOURCES = ("chorale", "quartet", "madrigal", "chip")
SPLITS = ("train", "validation", "test")
# Attack tokens encode signed semitone steps, with rest and tie reserved.
ZERO = 14
WIDTH = 27


def encode(parts, ppq):
    size = round(max(n.end for part in parts for n in part.notes) * 2 / ppq)
    rows = np.zeros((size, 3), dtype=np.uint8)
    for voice, part in enumerate(parts):
        attacks = {}
        for n in part.notes:
            i = round(n.start * 2 / ppq)
            attacks[i] = max(attacks.get(i, (-1, 0)), (n.pitch, max(i + 1, round(n.end * 2 / ppq))))
        prev = None
        for i, (pitch, end) in sorted(attacks.items()):
            if i >= size:
                continue
            rows[i, voice] = ZERO + (0 if prev is None else min(12, max(-12, pitch - prev)))
            rows[i + 1 : end, voice] = 1
            prev = pitch
    return rows


def madrigal(path):
    from .score import read_score

    cached = ROOT / (path.stem + ".bard")
    if not cached.exists():
        read_score(path, skip_grace=True, skip_zero=True).save(cached)
    return str(cached)


def sources():
    import music21

    root = Path(music21.__file__).parent / "corpus/monteverdi"
    paths = [root / f"madrigal.{book}.{i}.mxl" for book in (3, 4) for i in range(1, 21)]
    with ProcessPoolExecutor(4) as pool:
        for i, path in enumerate(pool.map(madrigal, paths)):
            yield path, 2, Path(path).stem, SPLITS[1 if i % 10 == 8 else 2 if i % 10 == 9 else 0]
    base = Path("data/mixed-v2")
    for f in json.loads((base / "manifest.json").read_text(encoding="utf8")):
        if f["approved"]:
            yield str(base / f["path"]), int("Gutenberg" in f["source"]), f["work_id"], f["split"]
    for f in json.loads(Path("runs/arrangement-v2-final.json").read_text())["files"]:
        yield (
            f["path"],
            3,
            "chip/" + str(f["work"]),
            ("validation" if f["split"] == "val" else f["split"]),
        )


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    groups = {name: [] for name in SPLITS}
    seen = {}
    records = []
    for path, source, work, split in sources():
        project = read(path) if source == 3 else Project.load(path)
        parts = [t for t in project.tracks if t.notes]
        if source == 3:
            parts = [
                next(t for t in parts if t.name == color + " channel")
                for color in ("blue", "yellow", "orange")
            ]
        elif source == 2:
            parts = sorted(parts, key=lambda t: -np.median([n.pitch for n in t.notes]))
        rows = encode(parts[:3], project.ppq)
        digest = hashlib.sha256(rows.tobytes()).hexdigest()
        if seen.setdefault(work, split) != split or seen.setdefault(digest, split) != split:
            raise ValueError(f"Split overlap for {work}")
        windows = rows[: len(rows) // 32 * 32].reshape(-1, 32, 3)
        windows = windows[(windows > 1).sum((1, 2)) >= 5]
        groups[split].extend(np.pad(windows, ((0, 0), (0, 0), (0, 1)), constant_values=source))
        records.append(
            dict(
                path=path,
                source=SOURCES[source],
                work=work,
                split=split,
                windows=len(windows),
                digest=digest,
            )
        )
    np.savez_compressed(ROOT / "voices.npz", **{k: np.stack(v) for k, v in groups.items()})
    (ROOT / "manifest.json").write_text(json.dumps(records, indent=2))
    print(Counter(f["source"] for f in records), {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    prepare()
