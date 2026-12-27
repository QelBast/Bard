"""Compare arrangement development with matched seeds and form."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bard.core import read_midi
from bard.trap42 import KEYS


def check(root, generate=False, render=False, lab=False, realism=False, harmony=False):
    before, after = (
        ("55", "56")
        if harmony
        else ("54", "55")
        if realism
        else ("53", "54")
        if lab
        else ("52", "53")
    )
    for i, key in enumerate(KEYS):
        form = None
        for version in (before, after):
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
                if version == "55":
                    cmd += ["--legacy55"]
                if version == "54":
                    cmd += ["--legacy54"]
                if version == "53":
                    cmd += ["--legacy53"]
                if version == "52":
                    cmd += ["--legacy52"]
                subprocess.run(cmd, check=True)
            report = json.loads((out / "arrangement.json").read_text(encoding="utf8"))
            assert ("designer53" in report) == (version != "52")
            assert ("lab54" in report) == (version in ("54", "55", "56"))
            assert ("realism55" in report) == (version in ("55", "56"))
            assert ("harmony56" in report) == (version == "56")
            sections = [(r["name"], r["first_bar"] - 1, r["bars"]) for r in report["sections"]]
            if form is not None:
                assert sections == form
            form = sections
            song = read_midi(out / "track.mid")
            if version == after:
                if realism:
                    info = report["rhythm55"]
                    assert info["after"] < info["before"] and info["chords"] > 0
                    assert len(song.tracks[8].notes) < len(
                        read_midi(root / key / before / "track.mid").tracks[8].notes
                    )
                if harmony:
                    h = report["harmony56"]
                    assert h["gates"] > 0 and len(h["transitions"]) == len(sections) - 1
                    assert any(x["target"] == "Verse" and x["pickup"] for x in h["transitions"])
                if lab or realism or harmony:
                    assert report["phrasing54"]["phrases"] and "lead" in report["lab54"]["families"]
                    assert (
                        song.tracks[8].notes
                        != read_midi(root / key / before / "track.mid").tracks[8].notes
                    )
                assert report["phrase52"]["extended"] and report["timbre52"]["voices"]
                assert (
                    report["identity53"]["edits"] and (out / "presets" / "lead.bardvoice").exists()
                )
                assert (
                    report["groove51"]["rolls"]
                    and report["groove51"]["ghosts"]
                    and report["palette51"]
                )
                info = report["evolution49"]
                assert info["answers"] and info["recalls"]
                assert all(v["audio"] is not None for v in info["scores"].values())
                assert (out / "track.mid").read_bytes() != (
                    root / key / before / "track.mid"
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
    parser.add_argument("--lab", action="store_true", help="Compare 5.3 and 5.4")
    parser.add_argument("--realism", action="store_true", help="Compare 5.4 and 5.5")
    parser.add_argument("--harmony", action="store_true", help="Compare 5.5 and 5.6")
    args = parser.parse_args()
    check(args.root, args.generate, args.render, args.lab, args.realism, args.harmony)
