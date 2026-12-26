"""Compare 2.1 and 2.2 on identical seeds, genre and arrangement settings."""

import json
import sys
import time
from pathlib import Path

from memory21 import measure

from bard.core import Project
from bard.modern import GENRES, main


def run(root):
    root.mkdir(exist_ok=False, parents=True)
    rows = []
    for genre in GENRES:
        for seed in [31, 73, 105, 191]:
            for count in [0, 4] if seed in (31, 105) else [4, 0]:
                path = root / f"{genre}-{seed}-{count}"
                sys.argv = [
                    "bard.modern",
                    str(path),
                    "--genre",
                    genre,
                    "--bars",
                    "64",
                    "--seed",
                    str(seed),
                    "--hooks",
                    str(count),
                    "--arranger",
                    "runs/arrangement-v2-final.pt",
                    "--motif",
                    "runs/motif-v1.pt",
                    "--sound",
                    "auto",
                ]
                start = time.perf_counter()
                main()
                elapsed = time.perf_counter() - start
                song = Project.load(path / "track.bard")
                hook = json.loads((path / "track.bard").read_text(encoding="utf8")).get(
                    "hook_composer"
                )
                if hook:
                    assert len(hook["candidates"]) == count
                    for event in hook["transfers"]:
                        part = next(t for t in song.tracks if t.role == event["role"])
                        notes = {(n.start, n.pitch) for n in part.notes}
                        assert all(
                            ((event["bar"] - 1) * 1920 + i * 240, p) in notes
                            for i, p in enumerate(event["tokens"])
                            if p > 1
                        )
                lead = next(t for t in song.tracks if t.role == "lead")
                first = min(n.start for n in lead.notes) // 1920
                pitches = [n.pitch for n in lead.notes if n.start // 1920 == first]
                rows.append(
                    dict(
                        genre=genre,
                        seed=seed,
                        hooks=count,
                        seconds=round(elapsed, 3),
                        pitches=len(set(pitches)),
                        attacks=len(pitches),
                        transfers=len(hook["transfers"]) if hook else 0,
                        winner=hook["winner"] if hook else 1,
                        **measure(song),
                    )
                )
                (root / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
