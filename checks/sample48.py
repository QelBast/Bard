"""Compare instrument design on identical MIDI performances."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bard.core import read_midi
from bard.trap42 import KEYS


def check(root, generate=False, render=False):
    for i, key in enumerate(KEYS):
        form = None
        for version in ("47", "48"):
            out = root / key / version
            if generate:
                if out.exists():
                    raise FileExistsError(out)
                cmd = [
                    sys.executable,
                    "-m",
                    "bard.modern",
                    str(out),
                    "--genre",
                    key,
                    "--bpm",
                    str([144, 134, 152, 162][i]),
                    "--seed",
                    str(481 + i),
                    "--bars",
                    "64",
                    "--tonic",
                    str([2, 8, 5, 0][i]),
                    "--scale",
                    "minor",
                    "--arranger",
                    "runs/arrangement-v2-final.pt",
                    "--motif",
                    "runs/motif-v1.pt",
                    "--memory",
                    "70",
                    "--hooks",
                    "4",
                    "--sound",
                    "auto",
                ]
                cmd += ["--legacy48"]
                if version == "47":
                    cmd += ["--legacy47"]
                subprocess.run(cmd, check=True)
            report = json.loads((out / "arrangement.json").read_text(encoding="utf8"))
            assert ("samples48" in report) == (version == "48")
            sections = [(r["name"], r["first_bar"] - 1, r["bars"]) for r in report["sections"]]
            if form is not None:
                assert sections == form
            form = sections
            song = read_midi(out / "track.mid")
            if version == "48":
                assert (out / "track.mid").read_bytes() == (
                    root / key / "47" / "track.mid"
                ).read_bytes()
                assert len(report["samples48"]["kit"]) == 4
                assert song.ppq == 480
                print(key, report["sound29"]["samples"])
            if render:
                from bard.preview import render as synthesize
                from bard.producer_audio import mix_for

                path = out / "track.bard"
                doc = json.loads(path.read_text(encoding="utf8"))
                synthesize(path, out / "track.wav", 0, doc["tracks"][0]["end"], mix_for(doc))


def export_bank(root):
    import wave

    from bard.sample48 import RATE, ROLES, original

    root.mkdir(exist_ok=False, parents=True)
    for g, key in enumerate(KEYS):
        for i, role in enumerate(ROLES):
            folder = root / key / role
            folder.mkdir(parents=True)
            for j in range(4):
                with wave.open(str(folder / f"{key}_{role}_{j + 1:02}.wav"), "wb") as stream:
                    stream.setparams((1, 2, RATE, 0, "NONE", ""))
                    stream.writeframes((original(g, i, 100 + j) * 31700).astype("<i2").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--bank", action="store_true")
    args = parser.parse_args()
    if args.bank:
        export_bank(args.root)
        raise SystemExit(0)
    check(args.root, args.generate, args.render)
