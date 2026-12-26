"""Exercise per-genre synthetic feedback and rebuilds using original Bard candidates."""

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.modern import GENRES, main


def run(root):
    root.mkdir(exist_ok=False, parents=True)

    def generate(genre, seed, name, extra):
        folder = root / genre / name
        sys.argv = [
            "bard.modern",
            str(folder),
            "--genre",
            genre,
            "--bars",
            "64",
            "--seed",
            str(seed),
            "--arranger",
            "runs/arrangement-v2-final.pt",
            "--motif",
            "runs/motif-v1.pt",
            "--sound",
            "auto",
            "--feel",
            "0.8",
            "--swing",
            "58",
            *extra,
        ]
        main()
        return json.loads((folder / "track.bard").read_text(encoding="utf8"))["hook_composer"]

    results = []
    for genre in GENRES:
        votes = []
        for seed in (31, 73, 105):
            path = Path(f"runs/Hooks22/{genre}-{seed}-4/track.bard")
            takes = json.loads(path.read_text(encoding="utf8"))["hook_composer"]["candidates"]
            for a, b in combinations(takes, 2):
                if len(a["notes"]) != len(b["notes"]):
                    votes.append(
                        dict(
                            genre=genre,
                            notes=a["notes"],
                            other=b["notes"],
                            vote=1 if len(a["notes"]) < len(b["notes"]) else -1,
                        )
                    )
        file = root / f"{genre}.json"
        file.write_text(json.dumps(votes))
        args = ["--hook-feedback", str(file)]
        baseline = generate(genre, 191, "before", [])
        learned = generate(genre, 191, "after", args)
        assert learned["examples"] == len(votes)
        assert [t["notes"] for t in baseline["candidates"]] == [
            t["notes"] for t in learned["candidates"]
        ]
        selected = min(learned["candidates"], key=lambda t: t["total"])["notes"]
        chosen = root / f"{genre}-chosen.json"
        chosen.write_text(json.dumps(selected))
        rebuilt = generate(genre, 230, "rebuilt", [*args, "--chosen-hook", str(chosen)])
        assert rebuilt["manual"] and rebuilt["winner"] == 1
        song = Project.load(root / genre / "rebuilt/track.bard")
        lead = next(t for t in song.tracks if t.role == "lead")
        start = (rebuilt["bar"] - 1) * 1920
        assert [
            [n.start - start, n.pitch, n.end - n.start]
            for n in lead.notes
            if start <= n.start < start + 7680
        ] == [[i * 120, p, d * 120 - 16] for i, p, d in selected]
        assert sum(bool(t.notes) for t in song.tracks) == 11
        right = total = 0
        for a, b in combinations(learned["candidates"], 2):
            diff = len(a["notes"]) - len(b["notes"])
            if diff:
                total += 1
                right += int(diff * (a["adjustment"] - b["adjustment"]) < 0)
        results.append(
            dict(
                genre=genre,
                votes=len(votes),
                before=baseline["winner"],
                after=learned["winner"],
                right=right,
                total=total,
                notes=len(selected),
                bar=rebuilt["bar"],
                transfers=len(rebuilt["transfers"]),
            )
        )
        (root / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
