"""Generate comparable CPU demos from the bundled Bard models."""

import json
import sys
import time
import wave
import zipfile
from pathlib import Path

import numpy as np

from bard.bass import KEYS, VOICES
from bard.core import Project
from bard.live import BLOCK, Engine
from bard.modern import main


def preview(folder):
    path = folder / "track.bard"
    doc = json.loads(path.read_text(encoding="utf8"))
    info = json.loads((folder / "arrangement.json").read_text())
    drop = next(s["first_bar"] - 1 for s in info["sections"] if s["name"] == "Drop")
    cfg = {}
    for i, t in enumerate(doc["tracks"][1:], 1):
        mix = doc["studio_mix"].get(str(i), {})
        cfg[str(i)] = dict(
            level=mix.get("level", 85),
            pan=0,
            echo=0,
            instrument=mix.get("instrument", "auto"),
            one_shot=mix.get("sample", {}).get("one_shot", False),
            curves={
                key: [[k["tick"], k["value"]] for k in knots]
                for key, knots in t.get("curves", {}).items()
            },
        )
    engine = Engine(Project.load(path), cfg)
    engine.attach(path)
    engine.seek(drop * 1920)
    blocks = []
    cost = []
    while engine.frame < round((drop + 4) * 1920 * engine.factor):
        start = time.perf_counter()
        blocks.append(engine.pull(BLOCK))
        cost.append(100 * (time.perf_counter() - start) * 44100 / BLOCK)
    data = np.concatenate(blocks)
    data[:250] *= np.linspace(0, 1, 250)[:, None]
    data[-2700:] *= np.linspace(1, 0, 2700)[:, None]
    assert np.isfinite(data).all() and data.std() > 0.01
    print(
        folder.name,
        info["sound29"]["bass"],
        "RMS",
        round(float(data.std()), 4),
        "median and p95",
        np.percentile(cost, [50, 95]).round(2),
    )
    with wave.open(str(folder / "drop.wav"), "wb") as wav:
        wav.setparams((2, 2, 44100, 0, "NONE", ""))
        wav.writeframes((data * 32767).astype("<i2").tobytes())
    return data


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True)
    clips = []
    with zipfile.ZipFile(root / "Bard-2.9-Demos.zip", "w", zipfile.ZIP_DEFLATED) as out:
        for key, voice in zip(KEYS, VOICES, strict=True):
            folder = root / key
            sys.argv = [
                "bard.modern",
                str(folder),
                "--genre",
                key,
                "--bars",
                "64",
                "--seed",
                "29",
                "--arranger",
                "runs/arrangement-v2-final.pt",
                "--motif",
                "runs/motif-v1.pt",
                "--hooks",
                "4",
                "--memory",
                "70",
                "--feel",
                "0.55",
                "--sound",
                "auto",
            ]
            main()
            clips.append(preview(folder))
            assert json.loads((folder / "arrangement.json").read_text())["sound29"]["bass"] == voice
            for name in ("track.bard", "track.mid", "drop.wav", "arrangement.json"):
                out.write(folder / name, key + "/" + name)
    with wave.open(str(root / "Bard-2.9.wav"), "wb") as w:
        w.setparams((2, 2, 44100, 0, "NONE", ""))
        for clip in clips:
            w.writeframes((clip * 32767).astype("<i2").tobytes())
            w.writeframes(bytes(44100))
