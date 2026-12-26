import json
import wave
from pathlib import Path

import numpy as np
import pytest

from bard.core import read_midi
from bard.drums37 import hit
from bard.transcribe43 import RATE, convert, percussion
from bard.trap42 import choose_kit, load
from trainer.transcribe43 import batch


def clip(path, hz):
    t = np.arange(RATE * 3) / RATE
    x = 0.7 * np.sin(2 * np.pi * hz * t) * np.exp(-2 * t)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes((32767 * x).astype("<i2").tobytes())


def test_kit_compatibility():
    assert choose_kit(load(Path("bard/trap42.bardtrap")), 140, 36) is None
    assert choose_kit(load(), 140, 36) == [37, 39]
    assert choose_kit(load(), 132, 37) == [39, 40]


def test_hits():
    x = np.zeros(RATE * 3, dtype="f")
    for i in range(3):
        signal = hit("trap", i, 71, "auto")[::2]
        start = RATE * i + 2200
        x[start : start + len(signal)] = signal
    notes = list(percussion(x))
    for i, p in enumerate((36, 38, 42)):
        assert any(e[2] == p and abs(e[0] - i - 0.1) < 0.05 for e in notes)


def test_solo_and_batch(tmp_path):
    pytest.importorskip("onnxruntime")
    if not Path("runs/audio-libs").exists():
        pytest.importorskip("pedalboard")
    data = tmp_path / "in"
    data.mkdir()
    clip(data / "bass.wav", 110)
    clip(data / "silent.wav", 0)
    song = convert(data / "bass.wav", "bass", 132)
    assert any(n.pitch == 45 for n in song.tracks[1].notes)
    assert song.tracks[1].role == "bass"
    assert song.tracks[0].events[0]["tempo"] == round(60000000 / 132)
    batch(data, tmp_path / "report.json")
    result = json.loads((tmp_path / "report.json").read_text(encoding="utf8"))
    assert len(result) == 2 and "error" in result[1]
    assert read_midi(tmp_path / result[0]["midi"]).ppq == 480
    with pytest.raises(ValueError):
        batch(data, tmp_path / "report.json")


@pytest.mark.parametrize("args", [("unknown", 0, 50), ("mix", 12, 50), ("bass", 120, 101)])
def test_settings(args):
    with pytest.raises(ValueError):
        convert(None, *args)
