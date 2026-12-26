import wave

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.live import Engine
from bard.synth35 import DEFAULT, Follower, design, phase_at, phase_curve, synth, validate
from trainer.timbre35 import analyze


def test_phase_and_seek():
    curve = phase_curve(np.array([[0, 480, 960], [0, 1, 0]]))
    np.testing.assert_allclose(phase_at(curve, np.array([0, 480, 960, 1440])), [0, 2.25, 4.5, 5])
    t = np.arange(4410) / 44100

    def tone(t, patch):
        return synth(41, t, 0.1, phase_at(curve, t * 960), patch, 44100)

    x = tone(t, DEFAULT)
    assert np.isfinite(x).all() and 0.1 < abs(x).max() < 1
    np.testing.assert_allclose(x[1000:], tone(t[1000:], DEFAULT))
    for i in range(5):
        p = list(DEFAULT)
        p[i] = 1
        assert np.std(x - tone(t, p)) > 0.001
    with pytest.raises(ValueError):
        validate([0, 0, 1, 2, 0])


def test_envelope_blocks():
    x = np.zeros(12000)
    x[0:800] = 0.5
    r = np.linspace(0, 1, len(x))
    e = Follower(44100)
    y = e.process(x, r)
    assert y[1] < y[200] and y[800] > y[-1]
    e = Follower(44100)
    z = np.concatenate([e.process(x[j : j + 237], r[j : j + 237]) for j in range(0, len(x), 237)])
    np.testing.assert_allclose(y, z, atol=1e-6)


def test_keyed_by_audio(tmp_path):
    song = Project(
        480,
        [
            Track("Tempo", events=[dict(type="set_tempo", time=0, tempo=500000)], end=1920),
            Track("Bass", role="bass"),
            Track("Kick", role="drums"),
        ],
    )

    def channel(name, signal):
        path = tmp_path / name
        np.repeat(signal.astype("<f4"), 2).tofile(path)
        return dict(frozen=str(path), cache_bytes=path.stat().st_size, level=100, pan=0)

    bass = channel("bass", np.full(12000, 0.3))
    kick = channel("kick", np.r_[np.zeros(1000), np.ones(1200) * 0.55, np.zeros(9800)])
    engine = Engine(song, {})

    def pull(depth, level=100):
        engine.update(
            {"1": dict(bass, curves={"duck": [[0, depth]]}), "2": dict(kick, level=level)}
        )
        engine.seek(0)
        return engine.pull(10000)

    dry = pull(0)
    wet = pull(1)
    assert np.allclose(dry[:1000], wet[:1000])
    assert wet[2300, 0] < dry[2300, 0] * 0.5 and wet[-1, 0] > wet[2300, 0]
    np.testing.assert_allclose(pull(0, 0), pull(1, 0))
    np.testing.assert_allclose(wet, pull(1))


def test_designer():
    track = Track("Bass", [Note(0, 380, 41, 112), Note(1920, 2200, 44, 100)])
    kick = Track("Kick", [Note(0, 80, 36, 114)])
    curves = {
        key: [dict(tick=0, value=0.4), dict(tick=1920, value=0.8)] for key in ("drive", "motion")
    }
    result = design(
        track,
        kick,
        [dict(name="Drop", first_bar=1, bars=2)],
        curves,
        "growl",
        23,
        None,
        70,
        (100, 80, 2),
    )
    assert result["duck"][0]["value"] > result["duck"][1]["value"]
    assert all(0 <= p["value"] <= 1 for points in result.values() for p in points)
    assert len(result) == 8


def test_timbre(tmp_path):
    path = tmp_path / "bass.wav"
    size = 16000
    t = np.arange(size) / size
    for amp in (0, 0.65):
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, size, 0, "NONE", ""))
            f.writeframes(
                (amp * synth(38, t, 1, t * 4, DEFAULT, size) * 32767).astype("<i2").tobytes()
            )
        estimate = analyze(path)
        if not amp:
            assert estimate is None
        else:
            assert validate(estimate).shape == (5,)
