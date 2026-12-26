import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.live import BLOCK, Engine, stream
from bard.optimizer import Forecaster, Monitor, Prefetch


def test_forecast():
    model = Forecaster()
    for i in range(2500):
        model.observe(1, 0, 0)
        model.observe(8, 6, 3)
    channel = SimpleNamespace(starts=[0, 0, 0, BLOCK, BLOCK, BLOCK], rate=44100, lookback=BLOCK)
    assert model.forecast(channel, 0, BLOCK) > model.forecast(channel, 44100, BLOCK)
    assert len(model.weights) == 5


def test_monitor():
    c = SimpleNamespace(starts=[], rate=44100, lookback=100, plugins={"a": 1}, frozen=None)
    monitor = Monitor()
    for _ in range(4):
        monitor.record(c, 0, BLOCK, 1)
    monitor.times = {"a": 0.001, "b": 0.002}
    monitor.record(c, 0, BLOCK, 0.003)
    report = monitor.snapshot(c, 0, BLOCK)
    assert report["plugins"] == {"a": round(4410 / BLOCK, 3)}
    assert report["load"] == round(13230 / BLOCK, 3)


def test_window():
    seen = []

    class Probe:
        def __getitem__(self, k):
            seen.append(k)
            return np.zeros(2)

    engine = SimpleNamespace(
        frame=48000, rate=48000, enabled=["1"], channels={"1": SimpleNamespace(frozen=Probe())}
    )
    with Prefetch() as reader:
        reader.request(engine, 44100)
        reader.pending.result(timeout=3)
    assert seen == [(slice(44100, 132300, 512), 0)]


@pytest.mark.parametrize("safe", [False, True])
def test_ahead_has_no_missing_or_extra_frames(tmp_path, monkeypatch, safe):
    song = Project(
        480,
        [
            Track("Tempo", events=[dict(time=0, type="set_tempo", tempo=500000)], end=1920),
            Track("Lead", [Note(0, 1440, 64, 100)], role="lead"),
        ],
    )
    path = tmp_path / "sample.bard"
    song.save(path)
    frames = []

    class Output:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def write(self, block):
            frames.append(block)
            return False

        def stop(self):
            pass

    cfg = {"1": dict(level=70, echo=15, pan=0)}
    settings = dict(file=str(path), channels=cfg, seek=0, loop=None, safe=safe)

    class Inbox:
        def get(self):
            return settings

        def empty(self):
            return True

    monkeypatch.setattr(
        "bard.live.threading.Thread", lambda **kw: SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr("bard.live.queue", SimpleNamespace(SimpleQueue=Inbox))
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            OutputStream=lambda **kw: Output(),
            query_devices=lambda **kw: {"default_samplerate": 44100},
        ),
    )
    stream()
    engine = Engine(song, cfg)
    engine.seek(0)
    reference = np.concatenate([engine.pull(min(BLOCK, 88200 - n)) for n in range(0, 88200, BLOCK)])
    np.testing.assert_array_equal(np.concatenate(frames), reference)
