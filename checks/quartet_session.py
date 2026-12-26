"""Verify editable notes after a Bard -> MIDI -> SoundCraft session round trip."""

import json
import sys
from pathlib import Path

from bard.core import Project, read
from checks.soundcraft import run


def check(directory):
    project = Project.load(directory / "quartet.bard")
    midi = directory / "quartet.mid"
    scraft = directory / "quartet.scraft"
    if scraft.exists():
        raise FileExistsError(scraft)
    assert [t.notes for t in read(midi).tracks] == [t.notes for t in project.tracks]
    run("--cmd", "file.import_midi=" + json.dumps({"path": str(midi.resolve())}), "--save", scraft)
    session = json.loads(run("--in", scraft, "--inspect"))
    assert abs(session["tempo"][0]["bpm"] - 60000000 / project.tracks[0].events[0]["tempo"]) < 0.001
    for t, src in zip(session["tracks"], project.tracks[1:], strict=True):
        assert t["name"] == src.name
        (clip,) = t["clips"]
        data = run("--in", scraft, "--cmd", "midi.notes=" + json.dumps({"clip": clip["id"]}))
        notes = json.loads(data.split(": ", 1)[1])["notes"]
        observed = sorted((n["start"], n["length"], n["pitch"], n["velocity"]) for n in notes)
        expected = sorted(
            (n.start * 2, (n.end - n.start) * 2, n.pitch, n.velocity) for n in src.notes
        )
        assert observed == expected, src.name
        print(src.name, len(notes), "OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
