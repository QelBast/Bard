"""Run from the repository root with a local Bard-generated track."""

import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from types import SimpleNamespace

from bard.arrangement_learning import ArrangementLearner
from bard.core import Project
from bard.groove import SECTIONS
from bard.hook_learning import HookLearner
from bard.live import BLOCK, RATE, Engine
from bard.personal import Personal, profile
from bard.personal_composer import PersonalComposer, history

results = {}


def measure(label, fn, files):
    if "--worker" in sys.argv:
        return
    fn()
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        fn()
        elapsed.append((time.perf_counter() - start) * 1000)
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results[label] = dict(
        ms=round(statistics.median(elapsed), 3),
        peak_KiB=round(peak / 1024),
        bytes=sum(p.stat().st_size for p in files),
    )


def run(tmp, src):
    def save(name, data):
        p = tmp / name
        p.write_text(json.dumps(data, separators=(",", ":")))
        return p

    rng = np.random.default_rng(25)
    style = save("style", profile([src]))
    measure(
        "style", lambda: Personal(json.loads(style.read_text()), 0.5, 0.5, 0.5, [0.5] * 3), [style]
    )
    for size in (0, 32, 1024):
        ratings = save(
            "ratings",
            {
                f"{i:064x}": dict(vector=rng.uniform(-1, 1, 24).tolist(), stars=1 + i % 5)
                for i in range(size)
            },
        )
        pairs = save(
            "pairs",
            {
                f"{i:0128x}": dict(
                    scope="Full",
                    choice=1 if i % 2 else -1,
                    a=rng.random(8).tolist(),
                    b=rng.random(8).tolist(),
                    reason="all",
                )
                for i in range(size)
            },
        )

        def listener():
            return PersonalComposer(
                history(SimpleNamespace(ratings=ratings, pairs=pairs))[0], [70] * 4
            )

        measure(f"listener-{size}", listener, [ratings, pairs])
        genres = ["dnb", "trance", "tech-house", "deep-house", "techno"]

        def phrase():
            return [[j, int(rng.integers(55, 80)), 1] for j in range(64)]

        hooks = save(
            "hooks",
            [
                dict(genre=g, notes=phrase(), other=phrase(), vote=1)
                for g in genres
                for i in range(min(size, 256))
            ],
        )

        def hook():
            return HookLearner.load(hooks, "dnb")

        measure(f"hook-{min(256, size)}", hook, [hooks])
        edits = save(
            "edits",
            dict(
                version=1,
                strength=80,
                examples=[
                    dict(
                        genre="dnb",
                        track=i % 11 + 1,
                        section=SECTIONS[i % 7],
                        phase=i % 4,
                        delta=rng.uniform(-1, 1, 20).tolist(),
                    )
                    for i in range(4 * size)
                ],
            ),
        )

        def arrangement():
            return ArrangementLearner(json.loads(edits.read_text()), "dnb")

        measure(f"arrangement-{4 * size}", arrangement, [edits])
        measure(
            f"combined-{size}",
            lambda: (listener(), hook(), arrangement()),
            [ratings, pairs, hooks, edits],
        )
    if "--worker" in sys.argv:
        import os
        import subprocess

        worker = []
        for i in range(6):
            full = i % 2 == 1
            args = [
                sys.executable,
                __file__,
                "--process",
                str(tmp / str(i)),
                "--genre",
                "dnb",
                "--bars",
                "64",
                "--seed",
                "204",
                "--arranger",
                "runs/arrangement-v2-final.pt",
                "--motif",
                "runs/motif-v1.pt",
                "--feel",
                "0.8",
                "--swing",
                "58",
                "--sound",
                "auto",
                "--memory",
                "80",
                "--hooks",
                "4",
            ]
            if full:
                args += [
                    "--ratings",
                    str(ratings),
                    "--pairs",
                    str(pairs),
                    "--hook-feedback",
                    str(hooks),
                    "--arrangement-profile",
                    str(edits),
                ]
            start = time.perf_counter()
            text = subprocess.check_output(args, env=dict(os.environ, BARD_CPU="eco"), text=True)
            worker.append(
                dict(
                    full=full,
                    seconds=round(time.perf_counter() - start, 3),
                    peak_MiB=float(text.splitlines()[-1]),
                    cpu_seconds=float(text.splitlines()[-2]),
                )
            )
        Path("runs/learning25-worker.json").write_text(json.dumps(worker, indent=2))
        print(worker)
        return
    song = Project.load(src)
    for active in (0, 1, 11):
        engine = Engine(
            song,
            {
                str(i): dict(level=80, pan=0, echo=10, low=-2, mid=2, high=3, compression=50)
                if i <= active
                else dict(level=80, pan=0, echo=10)
                for i in range(1, 12)
            },
        )
        elapsed = []
        for _ in range(3):
            engine.seek(20 * 1920)
            start = time.perf_counter()
            for i in range(240):
                engine.pull(BLOCK)
            elapsed.append(time.perf_counter() - start)
        results[f"audio-{active}"] = round(
            100 * statistics.median(elapsed) / (240 * BLOCK / RATE), 2
        )
    print(json.dumps(results, indent=2))
    Path("runs/learning25.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--process":
        import ctypes

        from bard.modern import main

        sys.argv.pop(1)
        main()

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("faults", ctypes.c_uint32),
                ("peak", ctypes.c_size_t),
                ("remaining", ctypes.c_size_t * 7),
            ]

        counters = Counters()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), ctypes.sizeof(counters)
        )
        print(round(time.process_time(), 3))
        print(round(counters.peak / 1048576, 2))
        sys.exit()
    with TemporaryDirectory() as d:
        run(Path(d), Path(sys.argv[1]))
