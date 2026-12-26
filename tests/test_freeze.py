import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.freeze import render
from bard.live import BLOCK, Engine


@pytest.fixture
def stem(tmp_path):
    song = Project(
        480,
        [
            Track("Arrangement", events=[dict(type="set_tempo", time=0, tempo=500000)], end=1920),
            Track("Lead", [Note(0, 1440, 63, 97)], role="lead"),
            Track("Hats", [Note(0, 120, 42, 100, 9)], role="drums"),
        ],
    )
    src = tmp_path / "song.bard"
    song.save(src)
    cfg = dict(
        level=70,
        pan=-16,
        echo=20,
        curves={"echo": [[0, 15], [480, 40]], "pan": [[0, -40], [960, 30]]},
    )
    raw = tmp_path / "audio.f32"
    render(src, raw, "1", cfg)
    frozen = dict(cfg, frozen=str(raw), cache_bytes=raw.stat().st_size)
    return song, cfg, frozen, raw


def test_exact_mix(stem):
    song, cfg, frozen, raw = stem
    assert raw.stat().st_size == 88200 * 8
    dry = Engine(song, {"1": cfg, "2": cfg})
    cached = Engine(song, {"1": frozen, "2": cfg})
    assert cached.channels["1"].frozen is not None
    for engine in (dry, cached):
        engine.seek(0)
    for n in range(87):
        if n == 4:
            dry.update({"1": dict(cfg, level=95), "2": cfg})
            cached.update({"1": dict(frozen, level=95), "2": cfg})
        size = min(BLOCK, 88200 - n * BLOCK)
        np.testing.assert_array_equal(dry.pull(size), cached.pull(size))
    cached.update({"1": cfg})
    assert cached.channels["1"].frozen is None


def test_seek_and_rate(stem):
    song, cfg, frozen, raw = stem
    engine = Engine(song, {"1": frozen}, 48000)
    engine.seek(420)
    out = engine.pull(1024)
    assert np.isfinite(out).all() and np.abs(out).max() > 0
    engine.seek(420)
    np.testing.assert_array_equal(engine.pull(1024), out)
    engine.seek(1919)
    assert np.isfinite(engine.pull(50)).all()


def test_evicted(stem):
    song, cfg, frozen, raw = stem
    raw.write_bytes(b"bad")
    for _ in range(2):
        engine = Engine(song, {"1": frozen})
        assert engine.channels["1"].frozen is None
        engine.seek(0)
        assert np.abs(engine.pull(BLOCK)).max() > 0
        raw.unlink(missing_ok=True)


def test_bypass_plugin_load(stem):
    song, cfg, frozen, raw = stem
    engine = Engine(
        song, {"1": dict(frozen, plugins=[dict(id="test", path="missing.vst3", bypass=False)])}
    )
    assert engine.channels["1"].plugins == {}
    engine.seek(0)
    assert np.abs(engine.pull(1024)).max() > 0
