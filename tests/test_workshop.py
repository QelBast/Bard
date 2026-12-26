import json
import wave
from pathlib import Path

import mido
import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.generate import Engine as Network
from bard.live import Engine
from bard.workshop import complete, midi, sample


def sketch():
    return Project(
        480,
        [
            Track("Tempo", events=[dict(type="set_tempo", tempo=500000, time=0)], end=7680),
            Track(
                "Lead",
                [
                    Note(480 * i, 480 * i + 360, pitch, 95)
                    for i, pitch in enumerate([60, 65, 62, 67, 69, 65, 62, 64])
                ],
                end=7680,
                role="lead",
            ),
        ],
    )


def test_midi_import_channel_split_and_scale(tmp_path):
    path = tmp_path / "sketch.mid"
    f = mido.MidiFile(type=0, ticks_per_beat=960)
    t = f.add_track()
    t.append(mido.Message("control_change", channel=0, control=1, value=64))
    t.append(mido.Message("note_on", channel=0, note=72))
    t.append(mido.Message("note_on", channel=9, note=36))
    t.append(mido.Message("note_off", channel=0, note=72, time=960))
    t.append(mido.Message("note_off", channel=9, note=36))
    f.save(path)
    project = midi(path)
    assert len(project.tracks) == 3
    assert project.tracks[1].notes[0].end == 480
    assert project.tracks[1].events[0]["value"] == 64
    assert project.tracks[2].role == "drums"
    t.append(mido.MetaMessage("time_signature", numerator=3, denominator=4))
    f.save(path)
    with pytest.raises(ValueError, match="4/4"):
        midi(path)


def test_mixer_envelope():
    channel = {"1": dict(level=0, pan=0, echo=0, curves={"level": [[0, 0], [240, 100], [480, 0]]})}
    engine = Engine(sketch(), channel)
    engine.seek(0)
    data = engine.pull(12000)
    assert np.std(data[8000:10000]) > np.std(data[:1000]) * 2
    engine.update({"1": dict(level=0, pan=0, echo=0)})
    assert not engine.pull(512).any()


def test_vst_envelope_restores_manual_setting(monkeypatch):
    from types import SimpleNamespace

    from bard import live

    class Gain:
        is_instrument = False
        parameters = {"gain": SimpleNamespace(raw_value=0.8)}

        def __call__(self, data, *args, **kwargs):
            return data * self.parameters["gain"].raw_value

    effect = Gain()
    monkeypatch.setattr(live, "load", lambda *_: effect)
    plugin = dict(id="a", name="Gain", path="gain.vst3", bypass=False, values={"gain": 0.8})
    settings = dict(
        level=80, pan=0, echo=0, plugins=[plugin], curves={"a/gain": [[0, 0], [480, 1]]}
    )
    engine = Engine(sketch(), {"1": settings})
    engine.seek(240)
    engine.pull(256)
    assert effect.parameters["gain"].raw_value == pytest.approx(0.5)
    engine.update({"1": dict(settings, curves={})})
    engine.pull(256)
    assert effect.parameters["gain"].raw_value == pytest.approx(0.8)


def test_embedded_sample_without_source(tmp_path):
    audio = tmp_path / "pulse.wav"
    with wave.open(str(audio), "wb") as w:
        w.setparams((1, 2, 22050, 0, "NONE", ""))
        w.writeframes((12000 * np.sin(np.arange(11025) * 0.08)).astype("<i2").tobytes())
    project = tmp_path / "sketch.bard"
    sketch().save(project)
    data = json.loads(project.read_text())
    data["studio_mix"] = {"1": {"sample": sample(audio)}}
    audio.unlink()
    project.write_text(json.dumps(data))
    engine = Engine(
        Project.load(project), {"1": dict(instrument="sample", root=60, pan=0, level=100, echo=0)}
    )
    engine.attach(project)
    engine.seek(0)
    assert engine.pull(1024).std() > 0.05


def test_completion_uses_phrase():
    model = Path("runs/mixed-v2.int8.onnx")
    if not model.exists():
        pytest.skip("Local Bard checkpoint required")
    song = sketch()
    before = song.tracks[1].notes.copy()
    network = Network(model)
    result = complete(song, 1, 0, 3840, 2, 31, network)
    assert song.tracks[1].notes == before
    assert all(3840 <= n.start < n.end <= 7680 for n in result)
    assert result == complete(song, 1, 0, 3840, 2, 31, network)
    song.tracks[1].notes = [Note(n.start, n.end, n.pitch + 12, n.velocity) for n in before]
    assert result != complete(song, 1, 0, 3840, 2, 31, network)
