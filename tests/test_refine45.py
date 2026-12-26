import json

import numpy as np
import pytest

from bard.core import Note, Project, Track, read_midi
from trainer.corpus42 import build as exercises
from trainer.dataset45 import build
from trainer.main import Job
from trainer.refine45 import RATE, bends, confidence, refine, split_voice
from trainer.stem44 import export
from trainer.trap42 import dataset


def test_voice_and_bass(tmp_path):
    high = Note(10, 240, 72, 100)
    low = Note(0, 240, 60, 95)
    sub = Note(10, 240, 36, 95)
    assert split_voice([high, low]) == ([high], [low])
    project = Project(
        480, [Track("Arrangement", end=1920), Track("Lead", [low, high, sub], role="lead")]
    )
    assert all(0 < v < 1 for v in confidence(project).values())
    details = dict(skipped=["bass"], bpm=140)
    result = refine(project, tmp_path, details)
    assert [t.name for t in result.tracks] == ["Arrangement", "Bass", "Lead", "Chords"]
    assert [t.notes[0].channel for t in result.tracks[1:]] == [1, 0, 3]
    assert details["reassigned"] == 1


def test_slide_roundtrip(tmp_path):
    note = Note(0, 960, 45, 100, 1)
    x = np.arange(RATE) / RATE
    signal = np.sin(2 * np.pi * np.cumsum(110 * 2 ** (x / 12)) / RATE)
    assert not bends(np.sin(2 * np.pi * 110 * x), [note], 120)
    assert not bends(signal, [note, Note(15, 130, 48, 90, 1)], 120)
    wheel = bends(signal, [note], 120)
    assert wheel[-1]["pitch"] == 0 and wheel[-1]["time"] == 960
    assert 3400 < max(e["pitch"] for e in wheel) < 4400
    p = Project(480, [Track("Arrangement", end=1920), Track("Bass", [note], wheel, 1920, "bass")])
    dest = tmp_path / "song"
    export(p, dest)
    assert read_midi(dest / "Bass.mid").tracks[1].events == wheel
    track = json.loads((dest / "track.bard").read_text())["tracks"][1]
    assert not track["events"]
    assert track["curves"]["bend39"][-1] == {"tick": 960, "value": 0.5}


def test_corpus(tmp_path):
    root = tmp_path / "review"
    exercises(root, 2)
    (root / "trap" / "copy.mid").write_bytes((root / "trap" / "000.mid").read_bytes())
    (root / "trap" / "broken.mid").write_bytes(b"bad")
    (root / "unknown.mid").write_bytes(b"bad")
    out = tmp_path / "job" / "dataset.json"
    report = build(root, out)
    assert report["ready"] and sum(report["counts"].values()) == 8
    assert sum("duplicate" in r for r in report["files"]) == 1
    assert sum("error" in r for r in report["files"]) == 2
    train, valid, _ = dataset(out.parent / "corpus")
    assert train and valid
    with pytest.raises(FileExistsError):
        build(root, out)
    with pytest.raises(ValueError, match="CUDA"):
        Job("refine45", "cpu", 1, root)


def test_bass_curve_changes_render(tmp_path):
    from bard.preview import render
    from bard.producer_audio import mix_for

    note = Note(0, 960, 45, 100, 1)
    t = Track("Arrangement", events=[dict(type="set_tempo", time=0, tempo=500000)], end=1920)
    song = Project(480, [t, Track("Bass", [note], [], 1920, "bass")])
    path = tmp_path / "test.bard"
    song.save(path)
    mix = mix_for(json.loads(path.read_text()))
    render(path, tmp_path / "straight.wav", 0, 960, mix)
    mix["1"]["curves"] = {"bend39": [[0, 0.5], [480, 0.8], [960, 0.5]]}
    render(path, tmp_path / "slide.wav", 0, 960, mix)
    assert (tmp_path / "straight.wav").read_bytes() != (tmp_path / "slide.wav").read_bytes()
