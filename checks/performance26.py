"""Compare pre-fader cache and real-time DSP on a local Bard demo."""

import json
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.freeze import render
from bard.live import BLOCK, RATE, Engine


def run(src, directory):
    song = Project.load(src)
    base = {
        str(i): dict(level=80, pan=0, echo=10, low=-2, mid=2, high=3, compression=50)
        for i in range(1, 12)
    }
    frozen = base.copy()
    start = time.perf_counter()
    for i in (5, 6, 7, 8, 9, 10, 11):
        path = directory / f"{i}.f32"
        render(src, path, str(i), base[str(i)])
        frozen[str(i)] = dict(base[str(i)], frozen=str(path), cache_bytes=path.stat().st_size)
    result = dict(render_s=round(time.perf_counter() - start, 3), stem_bytes=path.stat().st_size)
    dry, wet = Engine(song, base), Engine(song, frozen)
    for engine in (dry, wet):
        engine.seek(0)
    frames = round(song.tracks[0].end * dry.factor)
    diff = 0.0
    for t in range(0, frames, BLOCK):
        n = min(BLOCK, frames - t)
        diff = max(diff, float(np.abs(dry.pull(n) - wet.pull(n)).max()))
    result.update(max_abs_diff=diff, frames=frames)
    assert diff < 1e-6
    for key, engine in [("live", dry), ("frozen", wet)]:
        times = []
        for _ in range(5):
            engine.seek(20 * 1920)
            start = time.process_time()
            for _ in range(360):
                engine.pull(BLOCK)
            times.append(time.process_time() - start)
        result[key] = round(statistics.median(times) * 100 / (360 * BLOCK / RATE), 3)
    print(result)
    Path("runs/performance26.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]), Path(tmp))
