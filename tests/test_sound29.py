import json
import wave
from pathlib import Path

import numpy as np
import pytest

from bard.bass import KEYS, VOICES, design, synth, validate
from bard.core import Note, Project, Track
from bard.kits import kit
from bard.live import Channel


def test_bass_profiles():
    notes = [Note(i * 240, i * 240 + 200, 40, 102) for i in range(16)]
    track = Track("Bass", notes, role="bass")
    sections = [dict(name="Verse", first_bar=1, bars=1), dict(name="Drop", first_bar=2, bars=1)]
    sounds = []
    for key, expected in zip(KEYS, VOICES, strict=True):
        preset, curves = design(track, sections, key, None, 100, None)
        assert preset == expected
        for lane in curves.values():
            assert 0 < lane[0]["value"] < lane[1]["value"] < 1
        t = np.arange(4096) / 44100
        x = synth(preset, 40, t, 0.08, t * 2, 0.6, 0.45, 44100)
        assert np.isfinite(x).all() and 0.05 < np.max(abs(x)) < 1
        assert all(np.mean(abs(prev - x)) > 0.005 for prev in sounds)
        sounds.append(x)
        np.testing.assert_allclose(
            x[1024:], synth(preset, 40, t[1024:], 0.08, t[1024:] * 2, 0.6, 0.45, 44100)
        )
    with pytest.raises(ValueError):
        validate([[[0]]] * 4)


def test_samples(tmp_path):
    for name in ["kick", "brostep_kick", "melodic_dubstep_kick"]:
        with wave.open(str(tmp_path / (name + ".wav")), "wb") as w:
            w.setparams((1, 2, 22050, 0, "NONE", ""))
            w.writeframes(np.arange(1000, dtype="<i2").tobytes())
    drums = list(kit("brostep", tmp_path, 0))
    assert drums[0]["name"] == "brostep_kick.wav"
    assert list(kit("dubstep", tmp_path, 0))[0]["name"] == "kick.wav"
    assert len(drums) == 4 and all(s["one_shot"] for s in drums)
    ch = Channel(Track("Kick", [Note(0, 20, 36, 100)]), 1, 1200, 44100)
    ch.sample = np.ones((1, 2000), dtype="f")
    ch.configure(dict(instrument="sample", one_shot=True, echo=0))
    assert ch.synthesize(1000, 100, np.random.default_rng()).min() > 0.5


def test_timbre_training(tmp_path):
    pytest.importorskip("torch")
    from trainer.genre import train

    path = tmp_path / "demo.bard"
    song = Project(480, [Track("Tempo"), Track("Bass", [Note(0, 340, 40, 100)], role="bass")])
    song.save(path)
    data = json.loads(path.read_text())
    data["studio_mix"] = {"1": {"instrument": "reese"}}
    path.write_text(json.dumps(data))
    song.midi(tmp_path / "demo.mid")
    out = tmp_path / "dubstep.bardgenre"
    train(tmp_path, "dubstep", 64, "cpu", out)
    info = json.loads(out.read_text())
    assert info["files"] == 1 and info["bass_bars"] == 1
    assert out.stat().st_size < 65536
    assert (
        design(
            song.tracks[1],
            [dict(name="Verse", first_bar=1, bars=1)],
            "dubstep",
            info["bass29"],
            100,
            None,
        )[0]
        == "reese"
    )


def test_plugin_automation():
    path = Path("runs/plugins/again-sample-accurate.vst3").resolve()
    if not path.exists():
        pytest.skip("Local AGain fixture")
    pytest.importorskip("pedalboard")
    ch = Channel(Track("Bass", [Note(0, 4000, 41, 120)]), 1, 2048, 44100)
    slot = dict(
        id="a", path=str(path), name="AGain Sample Accurate", bypass=False, values={"gain": 0.4}
    )
    cfg = dict(instrument="wobble", echo=0, plugins=[slot])
    ch.configure(dict(**cfg, curves={"a/gain": [[0, 0], [768, 0.8]]}))
    audio = ch.synthesize(0, 1024, np.random.default_rng())
    assert np.max(abs(audio[:, -256:])) > np.max(abs(audio[:, :256]))
    assert ch.plugins["a"].parameters["gain"].raw_value == pytest.approx(0.8)
    ch.configure(cfg)
    ch.synthesize(1024, 1024, np.random.default_rng())
    assert ch.plugins["a"].parameters["gain"].raw_value == pytest.approx(0.4)
