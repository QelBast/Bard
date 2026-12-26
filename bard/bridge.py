"""Isolated CPU worker for Bard Bridge. The host never imports torch."""

import argparse
import json
import secrets
import struct
import sys
import uuid
from pathlib import Path

from .core import Project


def publish(song, root, ident):
    folder = root / ident
    folder.mkdir(parents=True, exist_ok=True)
    for index, track in enumerate(song.tracks):
        if index and not track.notes:
            continue
        name = (
            "All" if not index else "".join(c for c in track.name if c.isalnum() or c in " -")[:48]
        )
        path = folder / f"{index:02} - {name}.mid"
        tracks = song.tracks if not index else [song.tracks[0], track]
        Project(song.ppq, tracks).midi(path)
        with path.with_suffix(".seq").open("wb") as out:
            out.write(struct.pack("<ii", 1, song.ppq))
            for part in tracks:
                for n in part.notes:
                    out.write(struct.pack("<iiBBB", n.start, n.end, n.pitch, n.velocity, n.channel))
    temp = root / (ident + ".tmp")
    temp.write_text(ident, encoding="ascii")
    temp.replace(root / "current.txt")
    return folder


def extend(source, seed):
    from .generate import Engine
    from .workshop import complete, midi

    song = midi(source)
    voices = [(i, t) for i, t in enumerate(song.tracks) if t.notes and t.role != "drums"]
    if len(voices) != 1:
        raise ValueError("Выберите MIDI с одной мелодической партией.")
    i, part = voices[0]
    stop = ((max(n.end for n in part.notes) + 1919) // 1920) * 1920
    notes = complete(
        song, i, max(0, stop - 8 * 1920), stop, 4, seed, Engine(Path("runs/mixed-v2.int8.onnx"))
    )
    part.notes.extend(notes)
    for t in song.tracks:
        t.end = max(t.end, stop + 4 * 1920)
    return song


def main():
    from .genres import CATALOG
    from .modern import main as modern

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--genre", choices=CATALOG, default="trance")
    p.add_argument("--bpm", type=int, default=120)
    p.add_argument("--extend", type=Path)
    p.add_argument("--capture", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    ident = uuid.uuid4().hex
    seed = secrets.randbelow(99999999)
    root.mkdir(parents=True, exist_ok=True)
    if a.capture:
        from .live_phrase import arrange

        song = arrange(a.capture, seed, a.genre, root.parent / "models-v1")
        folder = root / ident
        folder.mkdir()
        song.save(folder / "track.bard")
    elif a.extend:
        song = extend(a.extend, seed)
    else:
        path = root / ident / "Project"
        args = [
            "bard.modern",
            str(path),
            "--genre",
            a.genre,
            "--bpm",
            str(max(40, min(220, a.bpm))),
            "--bars",
            "64",
            "--seed",
            str(seed),
            "--arranger",
            "runs/arrangement-v2-final.pt",
            "--motif",
            "runs/motif-v1.pt",
            "--feel",
            "0.5",
        ]
        base = root.parent / "styles-v1.json"
        config = Path(str(base) + ".composer")
        prefs = json.loads(config.read_text(encoding="utf8")) if config.exists() else {}
        if prefs.get("enabled", True):
            for key in ("ratings", "pairs"):
                file = Path(str(base) + "." + key)
                if file.exists():
                    args.extend(["--" + key, str(file)])
            args.extend(["--preference-strength", *map(str, prefs.get("levels", [70] * 4))])
        library = root.parent / "models-v1"
        if (library / "active.json").exists():
            args += ["--library", str(library)]
        sys.argv = args
        modern()
        song = Project.load(path / "track.bard")
    publish(song, root, ident)


if __name__ == "__main__":
    main()
