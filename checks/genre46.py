"""Regenerate paired 64-bar projects and measure drop variation."""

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
        for version in ("45", "46"):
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
                    str([140, 132, 150, 160][i]),
                    "--seed",
                    str(461 + i),
                    "--bars",
                    "64",
                    "--tonic",
                    str([5, 2, 7, 4][i]),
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
                if version == "45":
                    cmd += ["--trap-model", "bard/trap43.bardtrap", "--legacy47"]
                else:
                    cmd += ["--legacy46"]
                subprocess.run(cmd, check=True)
            report = json.loads((out / "arrangement.json").read_text(encoding="utf8"))
            assert ("genre46" in report) == (version == "46")
            sections = [(r["name"], r["first_bar"] - 1, r["bars"]) for r in report["sections"]]
            if form is not None:
                assert sections == form
            form = sections
            song = read_midi(out / "track.mid")
            voices = [t for t in song.tracks if t.name in ("Kick", "Synth Bass", "Lead")]
            assert len(voices) == 3 and song.ppq == 480
            bars = [
                b
                for name, start, count in sections
                if name == "Drop"
                for b in range(start, start + count)
            ]
            patterns = {
                tuple(
                    tuple(
                        sorted(
                            (n.start % 1920 // 40, n.pitch) for n in t.notes if n.start // 1920 == b
                        )
                    )
                    for t in voices
                )
                for b in bars
            }
            print(key, version, len(patterns), "/", len(bars), round(report["compute_seconds"], 3))
            if render:
                from bard.preview import render as synthesize
                from bard.producer_audio import mix_for

                path = out / "track.bard"
                doc = json.loads(path.read_text(encoding="utf8"))
                synthesize(path, out / "track.wav", 0, doc["tracks"][0]["end"], mix_for(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    check(args.root, args.generate, args.render)
