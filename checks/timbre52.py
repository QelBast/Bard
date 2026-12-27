"""Compare arrangement development with matched seeds and form."""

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
        for version in ("51", "52"):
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
                    str([141, 132, 150, 160][i]),
                    "--seed",
                    str(491 + i),
                    "--bars",
                    "64",
                    "--tonic",
                    str([7, 2, 0, 5][i]),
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
                cmd += ["--legacy52"]
                if version == "51":
                    cmd += ["--legacy51"]
                subprocess.run(cmd, check=True)
            report = json.loads((out / "arrangement.json").read_text(encoding="utf8"))
            assert ("timbre52" in report) == (version == "52")
            sections = [(r["name"], r["first_bar"] - 1, r["bars"]) for r in report["sections"]]
            if form is not None:
                assert sections == form
            form = sections
            song = read_midi(out / "track.mid")
            if version == "52":
                assert report["phrase52"]["extended"] and report["timbre52"]["voices"]
                assert report["relay51"]
                assert (
                    report["groove51"]["rolls"]
                    and report["groove51"]["ghosts"]
                    and report["palette51"]
                )
                info = report["evolution49"]
                assert info["answers"] and info["recalls"]
                assert all(v["audio"] is not None for v in info["scores"].values())
                assert (out / "track.mid").read_bytes() != (
                    root / key / "51" / "track.mid"
                ).read_bytes()
                assert any(e["type"] == "pitchwheel" for e in song.tracks[5].events)
                assert song.ppq == 480
                print(key, info["selected"], info["audition_bar"])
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
