import wave

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.guide import extract
from bard.preview import RATE, render


def demo():
    events = [
        dict(type="set_tempo", tempo=500000, time=0),
        dict(type="marker", time=0, text="Verse"),
    ]
    return Project(
        480,
        [
            Track("Arrangement", events=events, end=7680),
            Track("Pad", [Note(0, 480, p, 86) for p in [60, 64, 67]], role="pad"),
            Track("Lead", [Note(0, 480, 66, 120)], role="lead"),
        ],
    )


def test_context_ignores_replaced_part():
    song = demo()
    sections, guide = extract(song, "Lead", 4)
    assert sections == [dict(first_bar=1, bars=4, name="Verse")]
    assert guide == [[0, 4, 7], None, None, None]
    song.tracks[2].notes.clear()
    assert (sections, guide) == extract(song, "Lead", 4)
    with pytest.raises(ValueError):
        extract(song, "Lead", 8)


def test_preview_pan_and_echo(tmp_path):
    path = tmp_path / "test.bard"
    target = tmp_path / "mix.wav"
    demo().save(path)
    render(path, target, 0, 1920, {"2": dict(pan=-100, level=90, echo=80)})
    with wave.open(str(target)) as wav:
        assert (wav.getnframes(), wav.getframerate(), wav.getnchannels()) == (2 * RATE, RATE, 2)
        left, right = np.frombuffer(wav.readframes(2 * RATE), "<i2").reshape(-1, 2).T
    assert not np.any(right)
    assert np.max(np.abs(left[int(0.71 * RATE) : int(0.83 * RATE)])) > 1000
    assert not np.any(left[RATE * 3 // 2 :])
    with pytest.raises(ValueError):
        render(path, target, 0, 1920, {})


def test_stream_mix_and_instruments():
    from bard.live import Engine

    channel = dict(pan=0, level=90, echo=30, instrument="sub")
    engine = Engine(demo(), {"2": channel}, rate=48000)
    rendered = []
    for preset in [
        "sub",
        "keys",
        "bell",
        "pluck",
        "bass",
        "lead",
        "counter",
        "pad",
        "arp",
        "chords",
        "drums",
    ]:
        engine.update({"2": dict(channel, instrument=preset)})
        engine.seek(0)
        samples = engine.pull(1024)
        assert samples.shape == (1024, 2) and np.isfinite(samples).all() and np.any(samples)
        assert all(not np.array_equal(samples, other) for other in rendered)
        rendered.append(samples)
    engine.update({})
    assert not engine.pull(512).any()
    engine.update({"2": dict(channel, pan=100)})
    assert np.max(np.abs(engine.pull(1024)[:, 0])) < 1e-6
    engine.seek(960)
    assert not engine.pull(1024).any()


def test_plugin_chain_bypass_and_order(monkeypatch):
    from bard import live

    class Plugin:
        is_instrument = False

        def __init__(self, operation):
            self.operation = operation

        def __call__(self, samples, *args, **kwargs):
            return self.operation(samples)

    operations = {"boost": lambda a: a * 2, "bias": lambda a: a + 0.1}
    monkeypatch.setattr(live, "load", lambda path, name: Plugin(operations[path]))
    chain = [dict(path=name, id=name, bypass=False, values={}) for name in operations]
    settings = {"2": dict(level=100, pan=0, echo=0, plugins=chain)}
    engine = live.Engine(demo(), settings)

    def silence():
        engine.update(settings)
        engine.seek(1920)
        return engine.pull(1024)[0, 0]

    normal = silence()
    chain.reverse()
    assert silence() > normal > 0
    chain[0]["bypass"] = True
    assert silence() == 0


def test_stream_and_export_match(tmp_path):
    from bard.live import Engine

    song = demo()
    song.save(tmp_path / "input.bard")
    settings = {
        "1": dict(level=80, pan=20, echo=80),
        "2": dict(level=55, pan=-50, echo=0, instrument="bell"),
    }
    engine = Engine(song, settings)
    engine.seek(0)
    signal = np.concatenate([engine.pull(1024) for _ in range(30)])
    render(tmp_path / "input.bard", tmp_path / "result.wav", 0, 1920, settings)
    with wave.open(str(tmp_path / "result.wav")) as wav:
        assert (signal * 32768).astype("<i2").tobytes() == wav.readframes(len(signal))
