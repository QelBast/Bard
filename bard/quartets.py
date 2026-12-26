"""Build a research split from installed Project Gutenberg quartet movements."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .dataset import build, digest
from .score import read_score

WORKS = {
    "beethoven": ["opus18no1", "opus59no1", "opus59no2", "opus59no3"],
    "haydn": ["opus1no1", "opus74no1"],
    "mozart": ["k80", "k155", "k156", "k458"],
}
HOLDOUT = {"mozart/k155": "validation", "haydn/opus1no1": "test"}


def convert(args):
    root, path, dest = args
    rel = path.relative_to(root)
    work = rel.parent.as_posix()
    name = "-".join(rel.with_suffix(".bard").parts)
    record = dict(
        work_id=work,
        source="music21 / Project Gutenberg",
        original=rel.as_posix(),
        original_sha256=digest(path.read_bytes()),
        path=name,
        split=HOLDOUT.get(work, "train"),
        approved=True,
        profiles=["research"],
        license="Public domain quartets, see music21 corpus credits",
        source_url="https://music21.org/music21docs/about/about.html",
        grace_policy="skip",
    )
    try:
        project = read_score(path, skip_grace=True)
        if len(project.tracks) != 5 or any(not t.notes for t in project.tracks[1:]):
            raise ValueError("Expected four non-empty instrument parts")
        for track, program in zip(project.tracks[1:], (40, 40, 41, 42), strict=True):
            for e in track.events:
                if e["type"] == "program_change":
                    e["program"] = program
        project.save(dest / name)
    except Exception as exc:
        record.update(approved=False, error=str(exc))
    return record


def main():
    import music21

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(music21.__file__).parent / "corpus"
    paths = [
        p
        for composer, works in WORKS.items()
        for work in works
        for p in sorted((root / composer / work).glob("movement*.mxl"))
    ]
    if len(paths) != 40:
        raise ValueError(f"Expected 40 local movements, got {len(paths)}")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(convert, [(root, p, out) for p in paths]):
            records.append(r)
            print(r["original"], r.get("error", "ok"), flush=True)
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps(records, indent=2), encoding="utf8")
    report = build(manifest, out / "dataset", profile="research")
    print(report["counts"])
    if not all(f["status"] == "accepted" for f in report["files"]):
        raise SystemExit("Some movements were not accepted, inspect report.json")


if __name__ == "__main__":
    main()
