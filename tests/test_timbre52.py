import copy
import json
import wave
import zipfile

import numpy as np
import pytest

from bard import timbre52 as net
from bard.core import Note, Project, Track
from bard.preview import render
from trainer.timbre52 import cycle


def fixture():
    s = Project(480, [Track(str(i), end=4 * 1920) for i in range(12)])
    s.tracks[0].events = [dict(type="set_tempo", tempo=400000, time=0)]
    for i in range(4):
        tick = i * 1920
        s.tracks[8].notes.append(Note(tick, tick + 180, 72, 96, 3))
        s.tracks[7].notes.extend(Note(tick, tick + 240, p, 90, 2) for p in (60, 63, 67))
    s.tracks[8].role = "lead"
    s.tracks[7].role = "chords"
    r = dict(
        settings=dict(
            genre="trap", phrase52=True, timbre52=90, tonic=0, scale="minor", synth_mode="auto"
        ),
        chart=[[0, 3, 7]] * 4,
        sections=[dict(name="Drop", first_bar=1, bars=4)],
    )
    return s, r


def test_parts():
    s, r = fixture()
    net.arrange(s, r, 35)
    assert len(s.tracks[8].notes) > 4
    assert {n.pitch % 12 for n in s.tracks[7].notes} == {0, 3, 7, 10}
    assert all(n.channel == 6 and n.pitch % 12 == 2 for n in s.tracks[11].notes)
    assert len(s.tracks[11].notes) == 4
    assert all(a.end <= b.start for a, b in zip(s.tracks[8].notes, s.tracks[8].notes[1:]))


def test_pins_and_legacy():
    s, r = fixture()
    orig = copy.deepcopy(s)
    r["settings"]["legacy51"] = True
    net.arrange(s, r, 5)
    assert s == orig
    r["settings"]["legacy51"] = False
    r.update(pinned=[7], hook_composer={"manual": True})
    net.arrange(s, r, 3)
    assert s == orig


def test_decoder(tmp_path):
    w = net.load()
    a = net.decode(w, "lead", np.ones(6))
    assert a.shape == (16,) and np.all((0 <= a) & (a <= 1))
    assert not np.allclose(a, net.decode(w, "pad", np.ones(6)))
    assert not np.allclose(a, net.decode(w, "lead", np.zeros(6)))
    f = tmp_path / "bad.bardtimbre"
    f.write_text('{"schema":"bard.timbre/1","weights":[]}')
    with pytest.raises(ValueError):
        net.load(f)


def test_single_cycle(tmp_path):
    path = tmp_path / "wave.wav"
    t = np.arange(512) * 2 * np.pi / 512
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 44100, 0, "NONE", ""))
        f.writeframes(((np.sin(t) + 0.4 * np.sin(2 * t)) * 20000).astype("<i2").tobytes())
    assert cycle(path)[0] == pytest.approx(0.4, abs=0.001)


def test_wav_stems(tmp_path):
    from bard.producer_audio import mix_for

    s, r = fixture()
    p = tmp_path / "test.bard"
    s.save(p)
    d = json.loads(p.read_bytes())
    net.design(d, r, 15)
    assert all(k in d["tracks"][8]["curves"] for k in net.SECOND)
    p.write_text(json.dumps(d))
    mix = mix_for(d)
    out = tmp_path / "stems.zip"
    render(p, out, 0, 480, {k: mix[k] for k in ("7", "8")}, stems=True)
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist()) == 2
        for f in z.namelist():
            with z.open(f) as stream, wave.open(stream) as w:
                assert w.getnframes() == 17640
                assert any(w.readframes(w.getnframes()))
