import json
import wave

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.production40 import Model, analyze, choices, groups, mix_for, target
from trainer.producer import train


def fixture(path):
    marks = [dict(type="marker", time=i * 1920, text=n) for i, n in [(0, "Verse"), (3, "Drop")]]
    meta = Track(
        "Tempo", events=[dict(type="set_tempo", tempo=500000, time=0), *marks], end=5 * 1920
    )
    song = Project(
        480,
        [
            meta,
            Track(
                "Bass",
                [Note(i * 480, i * 480 + 360, 38, 28 if i < 12 else 111) for i in range(20)],
                end=meta.end,
                role="bass",
            ),
        ],
    )
    song.save(path)
    return song


def test_review(tmp_path):
    path = tmp_path / "source.bard"
    song = fixture(path)
    assert [(b - a, n) for a, b, n in groups(song)] == [
        (3840, "Verse"),
        (1920, "Verse"),
        (3840, "Drop"),
    ]
    initial = path.read_bytes()
    out = tmp_path / "mix"
    report = analyze(path, out)
    assert report["after"] > report["before"] and report["changes"]
    assert path.read_bytes() == initial
    mixed = json.loads((out / "track.bard").read_text())
    assert mixed["tracks"][1]["notes"] == json.loads(initial)["tracks"][1]["notes"]
    points = mixed["tracks"][1]["curves"]["level"]
    assert all(0 <= p["value"] <= 120 for p in points)
    assert all(a["tick"] < b["tick"] for a, b in zip(points, points[1:]))
    with pytest.raises(FileExistsError):
        analyze(path, out)
    repeat = analyze(out / "track.bard", tmp_path / "again")
    assert repeat["attempts"] == 0 and not repeat["changes"]


def test_protected(tmp_path):
    path = tmp_path / "a.bard"
    song = fixture(path)
    routing = mix_for(json.loads(path.read_text()))
    goal = Model().target

    def options(pins):
        return list(choices(song, routing, pins, goal, goal))

    assert not options([1])
    for key, value in [
        ("plugins", [{}]),
        ("frozen", "stem"),
        ("level", 0),
        ("curves", {"level": [[0, 90]]}),
    ]:
        old = routing["1"].get(key)
        routing["1"][key] = value
        assert not options([])
        routing["1"][key] = old


def test_section_profile(tmp_path):
    fixture(tmp_path / "example.bard")
    rate = 16000
    x = np.arange(rate * 10) / rate
    with wave.open(str(tmp_path / "example.wav"), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(
            (np.sin(2 * np.pi * 105 * x) * np.where(x < 6, 3400, 9000)).astype("<i2").tobytes()
        )
    file = tmp_path / "p.bardproducer"
    train(tmp_path, 2, "cpu", file)
    m = Model(file)
    assert set(m.sections) == {"Verse", "Drop"}
    assert target(m, "Drop")[0] > target(m, "Verse")[0]
    payload = json.loads(file.read_text())
    payload["sections40"]["Drop"] = [float("nan")] * 5
    file.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        Model(file)
