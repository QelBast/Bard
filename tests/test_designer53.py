import json
from dataclasses import asdict

import numpy as np
import pytest

from bard import designer53 as ds
from bard.core import Note, Project, Track


@pytest.mark.parametrize("family", ds.FAMILIES)
def test_synth_continuity(family):
    weights = ds.load()

    def predict(key):
        return ds.predict(weights, ds.features(key, "lead", family, [0, 0, 0]))

    params = predict("dark-trap")
    assert np.all((params > 0) & (params < 1))
    assert not np.allclose(params, predict("trap-metal"))

    def render(t):
        return ds.voice(ds.FAMILIES.index(family), [*params, 0.7], t, None, 440, 0.12, 0.75, 44100)[
            0
        ]

    t = np.arange(12000) / 44100
    y = render(t)
    assert 0.01 < y.std() < 1 and y[0] == 0
    np.testing.assert_allclose(y, np.concatenate([render(t[:403]), render(t[403:])]), atol=1e-6)


def test_voice_roundtrip(tmp_path):
    song = Project(
        480,
        [
            Track(
                "Lead",
                [Note(0, 180, 62, 70)],
                [dict(type="program_change", time=0, program=1)],
                role="lead",
            )
        ],
    )
    data = asdict(song)
    data["tracks"][0]["curves"] = {"tone38_2": []}
    r = dict(settings=dict(genre="trap", designer53=80, synth_mode="auto", instrument53="strings"))
    ds.design(song, data, r, 1, tmp_path)
    path = tmp_path / "presets/lead.bardvoice"
    patch = ds.preset(path)
    assert patch["family"] == "strings"
    r["settings"]["instrument53"] = "bell"
    r["_voice_preset"] = path
    ds.design(song, data, r, 2, tmp_path)
    assert ds.preset(path) == patch
    assert song.tracks[0].events[0]["program"] == 48
    r["pinned"] = [0]
    r["_voice_preset"] = path
    with pytest.raises(ValueError, match="свободной"):
        ds.design(song, data, r, 3, tmp_path)
    patch["parameters"]["fm53"] = 1.3
    path.write_text(json.dumps(patch))
    with pytest.raises(ValueError):
        ds.preset(path)
    path.write_bytes(b" " * 128001)
    with pytest.raises(ValueError):
        ds.load(path)


@pytest.mark.parametrize("genre", ds.KEYS)
def test_genre_reply(genre):
    song = Project(480, [Track(str(i)) for i in range(12)])
    notes = [Note(3 * 1920 + 1200, 3 * 1920 + 1500, 65, 4)]
    song.tracks[8].notes = notes
    r = dict(
        settings=dict(genre=genre, identity53=True, phrase52=True),
        chart=[[0, 3, 7]] * 4,
        sections=[dict(name="Verse", first_bar=1, bars=4)],
    )
    for opt in [
        dict(pinned=[8]),
        dict(hook_composer=dict(manual=True)),
        dict(settings=dict(r["settings"], legacy52=True)),
    ]:
        ds.arrange(song, {**r, **opt})
        assert song.tracks[8].notes == notes
    ds.arrange(song, r)
    new = song.tracks[8].notes
    assert len(new) == {"trap": 2, "hard-trap": 2, "dark-trap": 0, "trap-metal": 1}[genre]
    if genre == "trap-metal":
        assert new[0].velocity == 1
    assert r["identity53"]["edits"] == 1
