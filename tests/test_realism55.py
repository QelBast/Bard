import json
import wave

import numpy as np
import pytest

from bard import realism55 as r
from bard.core import Note, Project, Track
from bard.live import Engine
from trainer.realism55 import sample


def test_response_and_round_robin(tmp_path):
    def recording(vel, take):
        path = tmp_path / f"60_{vel}_{take}.wav"
        x = np.arange(10000) / 44100
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 44100, 0, "NONE", ""))
            f.writeframes((np.sin(x * 1644) * np.exp(-4 * x) * 12000).astype("<i2").tobytes())
        return sample(path)[0]

    bank = r.decode([recording(40, 1), recording(100, 1), recording(100, 2)])
    notes = [
        (i * 4000, i * 4000 + 3700, Note(i * 100, i * 100 + 90, 60, v))
        for i, v in enumerate([30, 98, 94, 97])
    ]
    weights, _ = r.load()
    info = r.prepare(notes, 44100, "keys", weights, bank)
    picked = [info[id(n)][4] for _, _, n in notes]
    assert picked[0] is bank[60, 40][0]
    assert picked[1] is picked[3] and picked[1] is not picked[2]
    n = notes[0][2]

    def play(t):
        return r.play(0, n, t, None, 0.7, info[id(n)], 0.8)

    t = np.arange(14000) / 44100
    assert np.isfinite(play(t)).all() and play(t).std() > 0.01
    np.testing.assert_allclose(play(t[731:]), play(t)[731:])


def test_articulation():
    notes = [
        (i * 4500, i * 4500 + 4300, Note(i * 100, i * 100 + 90, p, 90))
        for i, p in enumerate([60, 62, 61, 66])
    ]
    result = r.prepare(notes, 44100, "guitar", r.load()[0], {})
    assert [v[1] for v in result.values()] == ["mute", "hammer", "pull", "slide"]


def test_track_solo(tmp_path):
    song = Project(
        480,
        [
            Track("Tempo", events=[dict(type="set_tempo", time=0, tempo=480000)]),
            Track("lead", [Note(0, 140, 60, 80)], role="lead"),
        ],
    )
    p = tmp_path / "solo.bard"
    song.save(p)
    d = json.loads(p.read_bytes())
    d["realism55"] = json.loads(r.DEFAULT.read_bytes())
    p.write_text(json.dumps(d))
    e = Engine(Project.load(p), {})
    e.attach(p)
    channel = e.channels["1"]
    assert channel.performance is None
    channel.configure({"curves": {"type54": [[0, 0]], "realism55": [[0, 0.8]]}})
    assert len(channel.performance) == 1


@pytest.mark.parametrize("genre", r.designer53.KEYS)
def test_cadence(genre):
    song = Project(480, [Track(str(i)) for i in range(12)])
    ns = [Note(1920 + t, 1920 + t + 120, 60, 80) for t in [0, 120, 480, 960, 1440]]
    song.tracks[8].notes = ns
    chord = [Note(0, 108, p, 90) for p in [60, 63, 67, 70]]
    song.tracks[7].notes = chord
    report = dict(
        settings=dict(genre=genre, rhythm55=True, phrase52=True),
        chart=[[0, 3, 7]] * 2,
        sections=[dict(first_bar=1, name="Drop", bars=2)],
        phrase52=dict(extensions={0: [0, 3, 7, 10]}),
        evolution49=dict(rests=[(2100, 2300)]),
    )
    for extra in [
        dict(pinned=[8]),
        dict(hook_composer={"manual": True}),
        dict(settings=dict(report["settings"], legacy54=True)),
    ]:
        r.arrange(song, {**report, **extra})
        assert song.tracks[8].notes == ns and song.tracks[7].notes == chord
    r.arrange(song, report)
    out = song.tracks[8].notes
    assert len(out) == 2 and out[0].end <= 2100 and out[-1].end <= 3360
    assert all(n.end > 108 for n in song.tracks[7].notes)
    assert {n.pitch % 12 for n in song.tracks[7].notes} == {0, 3, 7, 10}


def test_invalid_response():
    with pytest.raises(ValueError):
        r.validate(dict(schema=r.SCHEMA, weights=[]))
    with pytest.raises(ValueError):
        r.decode([dict(pitch=67, velocity=128, pcm="")])
