"""Paired test using the same genre, seed, form, models and CPU settings."""

import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.modern import GENRES, main
from bard.neural_critic import frames, predict
from bard.score_review import clashes


def measure(song):
    lead = next(t for t in song.tracks if t.role == "lead")
    size = 16 * song.ppq
    blocks = [
        frozenset(
            (round((n.start % size) * 4 / song.ppq), n.pitch)
            for n in lead.notes
            if n.start // size == i
        )
        for i in range(16)
    ]
    first = next(b for b in blocks if b)
    later = [b for b in blocks[blocks.index(first) + 2 :] if b]
    sim = [len(first & b) / len(first | b) for b in later]
    active = [b for b in blocks if b]
    critic, _ = predict(frames(song, 64))
    return dict(
        best=max(sim),
        mean=mean(sim),
        distinct=len(set(active)) / len(active),
        clashes=len(list(clashes(song))),
        **critic,
    )


def compare(root):
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for genre in GENRES:
        for seed in [31, 73, 105, 191]:
            for memory in [0, 70]:
                path = root / f"{genre}-{seed}-{memory}"
                if not (path / "track.bard").exists():
                    sys.argv = [
                        "bard.modern",
                        str(path),
                        "--genre",
                        genre,
                        "--seed",
                        str(seed),
                        "--bars",
                        "64",
                        "--hooks",
                        "0",
                        "--memory",
                        str(memory),
                        "--arranger",
                        "runs/arrangement-v2-final.pt",
                        "--motif",
                        "runs/motif-v1.pt",
                        "--sound",
                        "auto",
                    ]
                    main()
                song = Project.load(path / "track.bard")
                results.append(dict(genre=genre, seed=seed, memory=memory, **measure(song)))
                (root / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
