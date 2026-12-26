import json
import wave

import numpy as np
import pytest

from bard import sample48 as bank
from trainer.main import Job


def test_local_kit(tmp_path):
    for i in range(4):
        y = bank.original(1, i, 100)
        with wave.open(str(tmp_path / f"{i}.wav"), "wb") as f:
            f.setparams((1, 2, 44100, 0, "NONE", ""))
            f.writeframes((y * 30000).astype("<i2").tobytes())
    (tmp_path / "bad.wav").write_bytes(b"bad")
    report = {}
    selected = bank.select("dark-trap", tmp_path, 48, None, report)
    assert [name for name, _ in selected] == [f"{i}.wav" for i in range(4)]
    assert report["samples48"]["skipped"] == 1
    assert len(report["samples48"]["kit"]) == 4


def test_builtin_kit_and_validation(tmp_path):
    a = bank.select("hard-trap", None, 5, None, {})
    b = bank.select("hard-trap", None, 5, None, {})
    for (name, y), (other, z) in zip(a, b):
        assert name == other and y.size > 1000
        np.testing.assert_array_equal(y, z)
        np.testing.assert_allclose(bank.features(y), bank.features(0.25 * y), atol=1e-5)
    with pytest.raises(ValueError):
        bank.features(np.zeros(256))
    p = tmp_path / "bad.bardsamples"
    data = json.loads(bank.DEFAULT.read_bytes())
    data["weights"][0][0][0] = float("nan")
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        bank.load(p)


def test_trainer_job(tmp_path, monkeypatch):
    monkeypatch.setattr("trainer.main.ROOT", tmp_path)
    exe = tmp_path / ".venv/Scripts/python.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    job = Job("sample48", "cpu", 1, tmp_path, "dark-trap")
    assert "trainer.sample48" in job.args and job.weights.suffix == ".bardsamples"
    assert job.state["genre"] == "dark-trap"


def test_render_curves(tmp_path):
    from bard.core import Note, Project, Track
    from bard.kits import kit
    from bard.preview import render
    from bard.producer_audio import mix_for

    t = Track("Arrangement", events=[dict(type="set_tempo", time=0, tempo=500000)], end=1920)
    song = Project(
        480,
        [
            t,
            Track("Percussion", [Note(0, 240, 45, 110, 9)], [], 1920, "drums"),
            Track("Bass", [Note(0, 960, 36, 105, 1)], [], 1920, "bass"),
        ],
    )
    path = tmp_path / "test.bard"
    song.save(path)
    data = json.loads(path.read_text())
    data["studio_mix"] = {
        "1": dict(instrument="sample", sample=list(kit("trap", None, 48, "auto"))[3]),
        "2": dict(instrument="808"),
    }
    path.write_text(json.dumps(data))
    mix = mix_for(data)
    mix["1"]["curves"] = {
        "rise": [[0, 0], [920, 0.6], [960, 0]],
        "impact48": [[0, 0.7]],
        "reverse48": [[0, 0.9]],
        "room48": [[0, 0.35]],
    }
    mix["2"]["curves"] = {"sub48": [[0, 0.5]]}
    render(path, tmp_path / "wet.wav", 0, 1440, mix)
    for i, key in [(1, "impact48"), (1, "reverse48"), (1, "room48"), (2, "sub48")]:
        points = mix[str(i)]["curves"][key]
        mix[str(i)]["curves"][key] = [[0, 0]]
        render(path, tmp_path / "dry.wav", 0, 1440, mix)
        assert (tmp_path / "wet.wav").read_bytes() != (tmp_path / "dry.wav").read_bytes(), key
        mix[str(i)]["curves"][key] = points
