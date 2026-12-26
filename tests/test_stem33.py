import json
import wave

import numpy as np
import pytest

from bard.audio32 import request
from bard.core import Note, Project, Track
from bard.stem33 import condition, validate
from trainer.analysis33 import describe
from trainer.report33 import write_report


def example():
    return dict(drums=[1, 0] * 8, bass=[0, 1] * 8, activity=0.9, transitions=np.eye(24).tolist())


def test_malformed():
    s = example()
    assert validate(s) == s
    for key, value in [
        ("activity", -1),
        ("drums", [1] * 12),
        ("bass", [np.nan] * 16),
        ("transitions", np.ones((24, 24))),
    ]:
        with pytest.raises(ValueError):
            validate(dict(s, **{key: value}))


def test_performance():
    n = [Note(0, 110, 40, 90), Note(120, 180, 43, 88)]
    song = Project(
        480,
        [
            Track("tempo"),
            Track("a", n, role="drums"),
            Track("b", n, role="bass", end=200),
            Track("c", n, role="drums"),
        ],
    )
    condition(song, example(), 0, [])
    assert song.tracks[1].notes == n
    condition(song, example(), 100, [3])
    assert song.tracks[1].notes[0].velocity > 90
    assert song.tracks[2].notes[0].velocity < 90
    assert song.tracks[2].notes[0].end == 120 and song.tracks[2].notes[1].end <= 200
    assert song.tracks[3].notes == n


def test_timeline(tmp_path):
    rate = 44100
    t = np.arange(4 * rate) / rate
    drums = np.exp(-70 * (t % 0.5)) * 0.6 * np.sin(t * 3000)
    bass = np.sin(t * 2 * np.pi * 55) * 0.35
    chord = sum(0.13 * np.sin(t * 2 * np.pi * f) for f in (220, 261.6256, 329.6276))
    for name, x in [("other", chord), ("drums", drums), ("bass", bass)]:
        with wave.open(str(tmp_path / (name + ".wav")), "wb") as w:
            w.setparams((2, 2, rate, 0, "NONE", ""))
            w.writeframes(np.repeat((x * 32767).astype("<i2"), 2).tobytes())
    r, matrix = describe(tmp_path, 120, 9)
    assert r["median_note"] == 33 and r["drums"][0] > 0.95
    assert [v["chord"] for v in r["timeline"]] == ["Am"] * 4
    assert not matrix.any()
    r.update(folder="001", file="<track>.wav", bpm=120, key="Am")
    write_report(tmp_path / "report.html", [r])
    text = (tmp_path / "report.html").read_text(encoding="utf8")
    assert "&lt;track&gt;" in text and text.count("<audio") == 4
    p = request([dict(file=str(tmp_path / "other.wav"), weight=100)])
    p["stem33"] = example()
    path = tmp_path / "example.bardref"
    path.write_text(json.dumps(p))
    assert request([dict(file=str(path), weight=100)])["stem33"] == example()
    drums_only = request([dict(file=str(path), weight=100, role="drums")])
    assert drums_only["stem33"]["bass"] == [0] * 16
    assert drums_only["stem33"]["drums"] == example()["drums"]


def test_half_time(tmp_path):
    from trainer.analysis33 import resolve_tempo

    p = tmp_path / "demo.wav"
    assert resolve_tempo(p, 70, 140) == 140
    assert resolve_tempo(p, 70, 70) == 70
    p.with_suffix(".bpm").write_text("85")
    assert resolve_tempo(p, 70, 140) == 85
    p.with_suffix(".bpm").write_text("300")
    with pytest.raises(ValueError):
        resolve_tempo(p, 70, 140)
