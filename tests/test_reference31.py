import json
import wave
from pathlib import Path

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.producer_audio import Model
from bard.reference31 import align, combine, dynamics, load, mix, read_sources, validate


def audio(path, reverse=False):
    rate = 16000
    t = np.arange(4 * rate) / rate
    env = np.linspace(0.05, 0.65, len(t))
    if reverse:
        env = env[::-1]
    signal = env * np.sin(2 * np.pi * (5000 if reverse else 80) * t)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes((signal * 32767).astype("<i2").tobytes())
    return path


def test_weights_and_reload(tmp_path):
    a = audio(tmp_path / "private.wav")
    b = audio(tmp_path / "fall.wav", True)
    src = read_sources([(a, 60), (b, 40), (a, 80), (Path("invalid"), 0)])
    assert len(src) == 2
    profile = combine(src)
    assert profile["files"] == 2
    np.testing.assert_allclose(
        profile["energy"], 0.6 * src[0][1][1] + 0.4 * src[1][1][1], atol=1e-6
    )
    path = tmp_path / "bundle.bardref"
    path.write_text(json.dumps(profile))
    assert "private" not in path.read_text()
    assert load(path) == profile
    assert combine(read_sources([(path, 50)]))["sections"] == profile["sections"]
    Model(path)
    profile["energy"][0] = float("nan")
    with pytest.raises(ValueError):
        validate(profile)
    with pytest.raises(ValueError):
        read_sources([(a, 0)])


def test_structure_transfer():
    plan = [
        dict(name=k, bars=16, first_bar=1 + i * 16)
        for i, k in enumerate(("Intro", "Build", "Drop", "Outro"))
    ]
    sections = np.eye(7)[[0] * 2 + [3] * 4 + [4] * 24 + [6] * 2]
    profile = dict(sections=sections, energy=[0.1] * 6 + [0.9] * 24 + [0.1] * 2)
    assert align(plan, profile, 0) == plan
    result = align(plan, profile, 100)
    assert [r["name"] for r in result] == [r["name"] for r in plan]
    assert result[2]["bars"] > 16
    assert sum(r["bars"] for r in result) == 64
    assert all(
        s["bars"] >= 4
        and s["bars"] % 4 == 0
        and s["first_bar"] == 1 + sum(r["bars"] for r in result[:i])
        for i, s in enumerate(result)
    )


def test_locks():
    n = Note(0, 200, 64, 90)
    song = Project(
        480,
        [
            Track("tempo", end=64 * 1920),
            Track("a", [n], role="lead"),
            Track("b", [n], role="bass"),
            Track("c", [n], role="chords"),
        ],
    )
    dynamics(song, dict(energy=[0] * 16 + [1] * 16), 100, [2])
    assert song.tracks[1].notes == song.tracks[2].notes == [n]
    assert song.tracks[3].notes[0].velocity < 90
    d = dict(tracks=[{}, dict(role="bass"), dict(role="chords")], pinned=[1])
    mix(d, [-16, 8, 0.5, 0.1, 0.15], 90)
    assert "1" not in d["studio_mix"] and d["studio_mix"]["2"]["low"] > 0


def test_trainer(tmp_path):
    pytest.importorskip("torch")
    from trainer.reference31 import train

    audio(tmp_path / "custom.wav")
    t = Track(
        "tempo",
        events=[
            dict(type="set_tempo", tempo=500000, time=0),
            dict(type="marker", text="Verse", time=0),
        ],
        end=3840,
    )
    Project(480, [t]).save(tmp_path / "custom.bard")
    out = tmp_path / "profile.bardref"
    train(tmp_path, out, 2, "cpu")
    assert load(out)["paired"] == 1
    t.end = 1920
    Project(480, [t]).save(tmp_path / "custom.bard")
    with pytest.raises(ValueError, match="длительность"):
        train(tmp_path, out, 2, "cpu")
