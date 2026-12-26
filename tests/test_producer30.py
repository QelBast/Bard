import json
import wave

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.producer_audio import Model, analyze, measure, mix_for, proposals, scan


def fixture(path):
    bar = 1920
    tempo = Track("Conductor", events=[dict(type="set_tempo", tempo=500000, time=0)], end=bar * 6)
    bass = Track(
        "Bass",
        [Note(j * 480, j * 480 + 350, 38, 104 if j >= 8 else 31) for j in range(24)],
        end=bar * 6,
        role="bass",
    )
    song = Project(480, [tempo, bass])
    song.save(path)
    return song


def test_spectrum_and_profile(tmp_path):
    pytest.importorskip("torch")
    from trainer.producer import train

    x = np.sin(2 * np.pi * 87 * np.arange(44100 * 2) / 44100) * 0.4
    assert measure(np.stack([x, x], axis=1))[2] > 0.97
    assert measure(np.zeros((4096, 2))) is None
    for f in ("ref.wav", "copy.wav"):
        with wave.open(str(tmp_path / f), "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", ""))
            wav.writeframes((x * 32767).astype("<i2").tobytes())
    out = tmp_path / "profile.bardproducer"
    train(tmp_path, 8, "cpu", out)
    data = json.loads(out.read_text())
    assert data["files"] == 1 and Model(out).target[2] > Model().target[2]
    assert out.stat().st_size < 65536 and "ref.wav" not in out.read_text()
    data["w"][0][0] = float("nan")
    out.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Model(out)


def test_render_and_protect(tmp_path):
    path = tmp_path / "demo.bard"
    song = fixture(path)
    original = path.read_bytes()
    routing = mix_for(json.loads(original))
    report = analyze(path, tmp_path / "review", routing=routing)
    assert report["windows"] == 3 and report["attempts"] >= 2
    assert report["after"] >= report["before"]
    assert path.read_bytes() == original
    for f in ("a.wav", "b.wav"):
        with wave.open(str(tmp_path / "review" / f)) as w:
            assert w.getnframes() == 44100 * 4
    model = Model()
    rows, _ = scan(song, path, routing, model)
    assert list(proposals(song, routing, [1], rows, model)) == []
    routing["1"]["curves"]["level"] = [[0, 60]]
    routing["1"]["instrument"] = "sample"
    for _, c in proposals(song, routing, [], rows, model):
        assert c["1"]["curves"]["level"] == [[0, 60]] and c["1"]["instrument"] == "sample"
    routing["1"]["plugins"] = [dict(id="ignore")]
    assert list(proposals(song, routing, [], rows, model)) == []


def test_silence(tmp_path):
    path = tmp_path / "silence.bard"
    song = fixture(path)
    song.tracks[1].notes.clear()
    song.save(path)
    with pytest.raises(ValueError, match="сигнала"):
        analyze(path, tmp_path)


def test_focus_respects_breakdowns():
    from bard.producer_audio import focus_windows

    rows = [
        dict(section="Intro", score=5),
        dict(section="Drop", score=40),
        dict(section="Breakdown", score=10),
    ]
    assert focus_windows(rows) == [rows[1]]
    assert focus_windows(rows[:1]) == [rows[0]]


def test_pinned_no_change(tmp_path):
    p = tmp_path / "protected.bard"
    fixture(p)
    data = json.loads(p.read_text())
    data["pinned"] = [1]
    p.write_text(json.dumps(data))
    report = analyze(p, tmp_path / "out")
    assert report["before"] == report["after"]
    assert not report["changes"] and not report["attempts"]
    assert (tmp_path / "out/a.wav").read_bytes() == (tmp_path / "out/b.wav").read_bytes()
