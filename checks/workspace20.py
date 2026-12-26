"""Reproducible cold-start checks of Studio's local generation path."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.neural_critic import frames, predict
from bard.score_review import clashes


def audit(root, memory=0):
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (genre, seed) in enumerate([("trance", 31), ("techno", 73), ("dnb", 105)]):
        profiles = ["eco", "balanced", "fast"]
        for mode in profiles[i:] + profiles[:i]:
            path = root / f"{genre}-{mode}"
            env = dict(os.environ, BARD_CPU=mode)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[key] = str({"eco": 1, "balanced": 2, "fast": 4}[mode])
            start = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bard.modern",
                    str(path),
                    "--hooks",
                    "0",
                    "--memory",
                    str(memory),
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
                ],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            elapsed = round(time.perf_counter() - start, 3)
            song = Project.load(path / "track.bard")
            nonempty = sum(bool(t.notes) for t in song.tracks)
            estimate, _ = predict(frames(song, 64))
            rows.append(
                dict(
                    profile=mode,
                    genre=genre,
                    seed=seed,
                    seconds=elapsed,
                    tracks=nonempty,
                    notes=sum(len(t.notes) for t in song.tracks),
                    clashes=len(list(clashes(song))),
                    **estimate,
                )
            )
            (root / "audit.json").write_text(json.dumps(rows, indent=2))
    for mode in profiles:
        print(mode, median(r["seconds"] for r in rows if r["profile"] == mode))


def details(root):
    import hashlib

    import torch

    result = {"models": {}, "songs": {}}
    for name in ("composer-v4", "arrangement-v2-final", "groove-v1", "motif-v1"):
        f = Path("runs") / (name + ".pt")
        state = torch.load(f, map_location="cpu", weights_only=True)
        result["models"][name] = dict(
            bytes=f.stat().st_size,
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            state_elements=sum(v.numel() for v in state["weights"].values()),
        )
    for g in ("trance", "techno", "dnb"):
        hashes = {
            k: hashlib.sha256((root / f"{g}-{k}" / "track.mid").read_bytes()).hexdigest()
            for k in ["eco", "balanced", "fast"]
        }
        song = Project.load(root / f"{g}-balanced" / "track.bard")
        lead = next(t for t in song.tracks if t.role == "lead")
        size = 16 * song.ppq
        blocks = [
            {
                (round((n.start % size) * 4 / song.ppq), n.pitch)
                for n in lead.notes
                if n.start // size == i
            }
            for i in range(16)
        ]
        first = next(b for b in blocks if b)
        similar = max(len(first & b) / len(first | b) for b in blocks[blocks.index(first) + 2 :])
        result["songs"][g] = dict(
            hashes=hashes,
            lead_blocks=sum(bool(b) for b in blocks),
            unique=len({frozenset(b) for b in blocks if b}),
            return_similarity=round(similar, 3),
        )
    (root / "details.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--details" not in sys.argv:
        audit(root, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    details(root)
