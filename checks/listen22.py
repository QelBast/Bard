"""Package paired Studio projects and render short listening examples."""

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


def render(path, target, relay=False):
    song = Project.load(path / "track.bard")
    tempo = next(e["tempo"] for e in song.tracks[0].events if e["type"] == "set_tempo")
    unit = tempo / 1e6 / song.ppq
    clips = []
    if relay:
        hook = json.loads((path / "track.bard").read_text(encoding="utf8"))["hook_composer"]
        clipspec = [("lead", hook["bar"], 1)] + [
            (x["role"], x["bar"], 1) for x in hook["transfers"]
        ]
    else:
        clipspec = [("lead", bar, 4) for bar in [5, 37, 57]]
    for role, bar, length in clipspec:
        start = (bar - 1) * 1920
        size = length * 1920
        clip = np.zeros(round((size * unit + 0.5) * RATE))
        for n in next(t for t in song.tracks if t.role == role).notes:
            if start <= n.start < start + size:
                first = round((n.start - start) * unit * RATE)
                dur = (n.end - n.start) * unit
                t = np.arange(round(RATE * (dur + 0.35))) / RATE
                clip[first : first + len(t)] += voice(role if relay else "keys", n, t, dur, None)
        assert np.max(abs(clip)) > 0.05
        clips.append(clip)
    with wave.open(str(target), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes((np.clip(np.concatenate(clips), -1, 1) * 30000).astype("<i2").tobytes())


def pack(root):
    rows = json.loads((root / "results.json").read_text())
    rng = random.Random(2201)
    key = []
    with zipfile.ZipFile(root.parent / "Bard-Hooks-2.2.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "README.txt",
            "Сначала послушайте A.wav и B.wav в папках с номером 31. Это мелодии в одинаковом тембре из тактов 5–8, 37–40 и 57–60. Попробуйте напеть начало и сравнить развитие. В файле Relay.wav отдельно звучат главный мотив 2.2 и пять ответов двух других партий. Пары полных проектов доступны в .mid и .bard. Порядок версий указан в key.txt.",
        )
        for i in range(0, len(rows), 2):
            pair = rows[i : i + 2]
            rng.shuffle(pair)
            for tag, row in zip("AB", pair, strict=True):
                name = f"{row['genre']}-{row['seed']}"
                folder = root / f"{name}-{row['hooks']}"
                for suffix in ("mid", "bard"):
                    z.write(folder / ("track." + suffix), f"{name}/{tag}.{suffix}")
                if row["seed"] == 31:
                    out = root / f"{name}-{tag}.wav"
                    render(folder, out)
                    z.write(out, f"{name}/{tag}.wav")
                    if row["hooks"]:
                        out = root / f"{name}-Relay.wav"
                        render(folder, out, True)
                        z.write(out, f"{name}/Relay.wav")
                if row["hooks"]:
                    key.append(f"{name}   2.2 = {tag}")
        z.writestr("key.txt", "\n".join(key))
        z.write(root / "results.json", "results.json")
        z.write("AUDIT-2.2.md")


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
