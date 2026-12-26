"""Optional developer check using the two local SDK test plugins."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.freeze import render
from bard.live import BLOCK, Engine

src = Path("runs/studio-check/routing.bard")
song = Project.load(src)
plugins = [
    dict(
        path=str(Path("runs/plugins/mda-vst3.vst3").resolve()),
        name="mda DX10",
        id="synth",
        values={},
        bypass=False,
    ),
    dict(
        path=str(Path("runs/plugins/again-sample-accurate.vst3").resolve()),
        name="AGain Sample Accurate",
        id="fx",
        values={"gain": 0.55},
        bypass=False,
    ),
]
cfg = dict(level=85, pan=0, echo=12, plugins=plugins)
with TemporaryDirectory() as d:
    raw = Path(d) / "melody.f32"
    render(src, raw, "8", cfg)
    dry = Engine(song, {"8": cfg})
    wet = Engine(song, {"8": dict(cfg, frozen=str(raw), cache_bytes=raw.stat().st_size)})
    assert len(dry.channels["8"].plugins) == 2 and not wet.channels["8"].plugins
    dry.seek(0)
    wet.seek(0)
    frames = round(song.tracks[0].end * dry.factor)
    peak = delta = 0.0
    for t in range(0, frames, BLOCK):
        n = min(BLOCK, frames - t)
        a, b = dry.pull(n), wet.pull(n)
        peak = max(peak, float(np.abs(a).max()))
        delta = max(delta, float(np.abs(a - b).max()))
    result = dict(frames=frames, peak=peak, delta=delta)
    print(result)
    Path("runs/vst-performance26.json").write_text(json.dumps(result))
    del wet
    assert peak > 0 and delta < 1e-5
