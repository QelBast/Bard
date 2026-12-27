import json
import wave

import numpy as np
import pytest

from bard import lab54 as lab
from bard.core import Note, Project, Track


@pytest.mark.parametrize("family", lab.FAMILIES)
def test_lab_is_seekable(family):
    spectrum = lab.ds.predict(lab.load(), lab.features(family, 0.5, 0.4, 0.8))
    assert spectrum.shape == (24,)
    bank = lab.tables(spectrum)

    def play(t):
        knobs = [x / 100 for x in lab.CONTROLS.values()]
        return lab.voice(bank, lab.FAMILIES.index(family), knobs, t, None, 440, 0.3, 0.85, 44100)

    t = np.arange(10240) / 44100
    y = play(t)
    assert 0.01 < y.std() < 1 and y[0] == 0
    np.testing.assert_allclose(play(t[382:]), y[382:], atol=1e-7)


def test_pins_and_profile(tmp_path):
    d = {
        "tracks": [
            dict(
                role="lead",
                curves={k: [dict(value=0)] for k in ("family53", "body53", "drive53", "cutoff53")},
            )
        ]
    }
    r = dict(
        settings=dict(genre="trap", lab54=50, lab_family="flute"),
        designer53=dict(instruments={"lead": "keys"}),
        pinned=[0],
    )
    lab.design(d, r)
    c = d["tracks"][0]["curves"]
    assert "lab54" not in c
    r["pinned"] = []
    lab.design(d, r)
    assert c["type54"][0]["value"] == 1 and c["lab54"][0]["value"] == 0.5
    p = tmp_path / "x.bardlab"
    p.write_text(json.dumps({"schema": lab.SCHEMA, "weights": [[]]}))
    with pytest.raises(ValueError):
        lab.load(p)


def test_wav_bank(tmp_path):
    from trainer.lab54 import bank, extract

    d = tmp_path / "flute"
    d.mkdir()
    p = d / "note_69.wav"

    def save(x):
        with wave.open(str(p), "wb") as w:
            w.setparams((1, 2, 44100, 0, "NONE", ""))
            w.writeframes((x * 13000).astype("<i2").tobytes())

    t = np.arange(22050) / 44100
    save(np.sin(t * 2 * np.pi * 440) + np.exp(-25 * t) * np.sin(t * 2 * np.pi * 880))
    h = extract(p)
    assert h[0] == 1 and h[1] > h[13] + 0.15
    train, val, n = bank(tmp_path)
    assert (len(train), len(val), n) == (2560, 640, 1)
    save(t * 0)
    with pytest.raises(ValueError):
        extract(p)


def test_phrasing_preserves_gaps_and_manual():
    song = Project(480, [Track(str(i)) for i in range(12)])
    ns = [Note(i * 1920, i * 1920 + 160, 60, 90) for i in range(8)]
    song.tracks[8].notes = ns
    song.tracks[10].notes = [Note(0, 140, 61, 80)]
    r = dict(
        settings=dict(genre="trap", phrase52=True, phrasing54=True, tonic=0, scale="minor"),
        sections=[dict(first_bar=1, name="Drop", bars=8)],
        chart=[[0, 3, 7]] * 8,
        evolution49=dict(rests=[(6000, 6200)]),
    )
    for extra in [
        dict(pinned=[8]),
        dict(hook_composer=dict(manual=True)),
        dict(settings=dict(r["settings"], legacy53=True)),
    ]:
        lab.arrange(song, {**r, **extra})
        assert song.tracks[8].notes == ns
    lab.arrange(song, r)
    out = song.tracks[8].notes
    assert out[0] == ns[0] and out[3].end == 6000 and out[4].pitch == 63 and out[7].pitch == 60
    assert song.tracks[10].notes[0].pitch == 63
    assert r["phrasing54"] == dict(phrases=1, conflicts=1)
