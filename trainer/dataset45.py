"""Build an auditable Trap training corpus only from explicitly selected folders."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bard.core import read
from bard.trap42 import KEYS

from .trap42 import examples


def build(dataset, out):
    root = out.parent / "corpus"
    if out.exists() or root.exists():
        raise FileExistsError(out)
    if not dataset.is_dir():
        raise ValueError("Выберите папку с жанрами")
    files = sorted(
        p
        for p in dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in (".mid", ".midi", ".bard")
    )
    if not files:
        raise ValueError("Нет MIDI или проектов Bard")
    counts = dict.fromkeys(KEYS, 0)
    seen = {}
    rows = []
    root.mkdir(parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / "track.mid"
        for path in files:
            rel = path.relative_to(dataset)
            key = rel.parts[0]
            row = dict(source=rel.as_posix())
            rows.append(row)
            try:
                if key not in KEYS:
                    raise ValueError("Не указан жанр в имени папки")
                song = read(path)
                song.midi(target)
                bars = examples(target, key)
                digest = hashlib.sha256(
                    b"".join(y.tobytes() + z.tobytes() for _, y, z in bars)
                ).hexdigest()
                row.update(bars=len(bars), fingerprint=digest)
                if len(bars) < 2:
                    raise ValueError("Нужно хотя бы два совместных такта")
                if digest in seen:
                    row["duplicate"] = seen[digest]
                    continue
                dest = root / key / (digest + ".mid")
                dest.parent.mkdir(exist_ok=True)
                target.replace(dest)
                counts[key] += 1
                row["midi"] = dest.relative_to(out.parent).as_posix()
                seen[digest] = row["source"]
            except (
                ValueError,
                EOFError,
                OSError,
                KeyError,
                TypeError,
                IndexError,
                AttributeError,
                OverflowError,
            ) as exc:
                row["error"] = str(exc) or type(exc).__name__
    report = dict(ready=min(counts.values()) >= 2, counts=counts, files=rows)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(counts, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.dataset, args.out)
