"""Batch transcription, preserving dataset hierarchy and keeping an audit per file."""

import argparse
import json
from pathlib import Path

from bard.transcribe43 import MODES, convert


def batch(root, out, mode="mix", bpm=0, sensitivity=50):
    if not root.is_dir() or out.exists():
        raise ValueError("Нужны папка аудио и новое имя отчёта")
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".mp3", ".aif", ".aiff"}
    )
    rows = []
    dest = out.parent / "midi"
    dest.mkdir(parents=True, exist_ok=False)
    for j, path in enumerate(files):
        relative = path.relative_to(root)
        item = dict(file=relative.as_posix())
        try:
            song = convert(path, mode, bpm, sensitivity)
            mid = dest / relative.with_name(relative.name + ".mid")
            mid.parent.mkdir(parents=True, exist_ok=True)
            song.midi(mid)
            item.update(
                midi=mid.relative_to(out.parent).as_posix(),
                bpm=round(60000000 / song.tracks[0].events[0]["tempo"]),
                notes={t.name: len(t.notes) for t in song.tracks[1:]},
            )
        except (RuntimeError, OSError, ValueError, EOFError) as e:
            item["error"] = str(e)
        rows.append(item)
        print(j + 1, "/", len(files), item, flush=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    if not any("midi" in row for row in rows):
        raise ValueError("Нет успешно распознанных записей")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, default="mix")
    p.add_argument("--bpm", type=int, default=0)
    p.add_argument("--sensitivity", type=int, default=50)
    a = p.parse_args()
    batch(a.dataset, a.out, a.mode, a.bpm, a.sensitivity)
