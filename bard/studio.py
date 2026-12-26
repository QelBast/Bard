"""Export an edited Studio snapshot with the installed SoundCraft engine."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import Project
from .design import design
from .soundcraft import LEVELS, SYNTHS, export


def soundcraft(snapshot, destination, cli):
    song = Project.load(snapshot)
    if not any(t.role == "lead" for t in song.tracks):
        raise ValueError("Expected a Bard modern arrangement")
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp)
        song.save(root / "track.bard")
        song.midi(root / "track.mid")
        markers = [e for e in song.tracks[0].events if e["type"] == "marker"]
        starts = [e["time"] // (song.ppq * 4) for e in markers] + [
            song.tracks[0].end // (song.ppq * 4)
        ]
        sections = [
            dict(name=e["text"], first_bar=a + 1, bars=b - a)
            for e, a, b in zip(markers, starts, starts[1:])
        ]
        bpm = round(60000000 / song.tracks[0].events[0]["tempo"])
        report = dict(
            sections=sections, settings=dict(bpm=bpm, style="breaks" if bpm >= 150 else "house")
        )
        plan = design(song, report, "auto", SYNTHS, LEVELS)
        (root / "sound.json").write_text(json.dumps(plan))
        export(root, cli)
        (root / "track.scraft").replace(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--cli", type=Path, default=Path(r"D:\ArtCraft\SoundCraft\soundcraft-cli.exe"))
    soundcraft(**vars(p.parse_args()))
