"""Blind MIDI pairs with short, identically voiced lead-only WAV examples."""

import json
import random
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.preview import RATE, voice


def preview(folder, target):
    song = Project.load(folder / "track.bard")
    lead = next(t for t in song.tracks if t.role == "lead")
    bpm = json.loads((folder / "arrangement.json").read_text())["settings"]["bpm"]
    step = 60 / bpm / song.ppq
    samples = []
    for bar in (5, 37, 57):
        start = (bar - 1) * song.ppq * 4
        size = 16 * song.ppq
        clip = np.zeros(round((size * step + 0.65) * RATE))
        for n in lead.notes:
            if start <= n.start < start + size:
                first = round((n.start - start) * step * RATE)
                dur = (n.end - n.start) * step
                t = np.arange(round(RATE * (dur + 0.35))) / RATE
                clip[first : first + len(t)] += voice("keys", n, t, dur, None)
        assert np.max(abs(clip)) > 0.05
        samples.append(clip)
    with wave.open(str(target), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes((np.clip(np.concatenate(samples), -1, 1) * 30000).astype("<i2").tobytes())


def pack(root):
    rows = json.loads((root / "results.json").read_text())
    key = []
    rng = random.Random(2117)
    with zipfile.ZipFile(root.parent / "Bard-Memory-2.1.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "README.txt",
            "Сравните A и B в каждой папке. Для seed 31 есть короткие WAV с одной мелодией в одинаковом тембре. По порядку звучат четыре такта с 5-го, 37-го и 57-го тактов. В MIDI и .bard находятся все 64 такта и 11 партий. Какой мотив легче напеть? Какой финал интереснее? После выбора откройте key.txt.",
        )
        for i in range(0, len(rows), 2):
            pair = rows[i : i + 2]
            rng.shuffle(pair)
            for tag, row in zip("AB", pair, strict=True):
                name = f"{row['genre']}-{row['seed']}"
                folder = root / f"{name}-{row['memory']}"
                for suffix in ("mid", "bard"):
                    z.write(folder / ("track." + suffix), f"{name}/{tag}.{suffix}")
                if row["seed"] == 31:
                    out = root / f"{name}-{tag}.wav"
                    preview(folder, out)
                    z.write(out, f"{name}/{tag}.wav")
                if row["memory"]:
                    key.append(f"{name}   2.1 = {tag}")
        z.writestr("key.txt", "\n".join(key))
        z.write(root / "results.json", "results.json")
        z.write("AUDIT-2.1.md")


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
