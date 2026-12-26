import json

import numpy as np
import pytest

from bard.arrangement_learning import BAR, ArrangementLearner, Pins, edit_bar
from bard.core import Note, Project, Track


def profile():
    return dict(
        version=1,
        strength=100,
        examples=[dict(genre="dnb", track=1, section="Intro", phase=0, delta=[0, -0.5] + [0] * 18)],
        sounds=[
            dict(genre="dnb", track=1, instrument="bell"),
            dict(genre="dnb", track=2, instrument="file.vst3"),
        ],
        forms=[
            dict(genre="dnb", sections=[dict(name="Intro", bars=4), dict(name="Verse", bars=60)])
        ],
    )


def test_scope():
    p = profile()
    learner = ArrangementLearner(p, "dnb")
    assert learner.sounds == {"1": "bell"}
    assert learner.plan(64)[1]["first_bar"] == 5 and learner.plan(96) is None
    for inactive in (
        ArrangementLearner(p, "techno"),
        ArrangementLearner(dict(p, strength=0), "dnb"),
    ):
        assert not inactive.sounds and not inactive.predictions and not inactive.plan(64)
    part = Track("Hats", [Note(i * BAR, i * BAR + 80, 42, 90, 9) for i in range(8)], role="drums")
    song = Project(480, [Track("Arrangement"), part])
    report = dict(
        sections=[dict(name="Intro", bars=4, first_bar=1), dict(name="Verse", bars=4, first_bar=5)],
        chart=[[0, 4, 7]] * 8,
    )
    learner.apply(song, report)
    assert [n.velocity for n in part.notes] == [66] + [90] * 7
    assert report["arrangement_learning"]["changed_bars"] == 1


def test_bad_profile():
    p = profile()
    p["examples"][0]["delta"][0] = float("nan")
    with pytest.raises(ValueError):
        ArrangementLearner(p, "dnb")


def test_rhythm():
    hats = Track("Hats", [Note(0, 60, 42, 80, 9)], role="drums")
    assert (
        edit_bar(hats.notes, 0, np.array([0] * 4 + [-1, 1] + [0] * 14), hats, [0, 4, 7])[0].start
        == 120
    )
    assert edit_bar(hats.notes, 0, np.array([-1] + [0] * 19), hats, [0, 4, 7]) == []
    pad = Track("Atmosphere", events=[dict(type="program_change", channel=4)], role="pad")
    notes = edit_bar([], 0, np.array([3] + [0] * 19), pad, [9, 0, 4])
    assert {(n.pitch % 12, n.channel) for n in notes} == {(9, 4), (0, 4), (4, 4)}


def test_pin_roundtrip(tmp_path):
    p = tmp_path / "input.bard"
    t = Track("Arrangement", events=[dict(type="marker", time=0, text="Intro")], end=64 * BAR)
    Project(480, [t, Track("Lead", [Note(0, 60, 64, 90)], role="lead")]).save(p)
    raw = json.loads(p.read_text())
    raw["pinned"] = [1]
    raw["studio_mix"] = {"1": {"instrument": "bell"}, "2": {"instrument": "sub"}}
    raw["tracks"][1].update(cuts=[480], curves={"pan": []})
    p.write_text(json.dumps(raw))
    parts = [("Lead", 3, 80, "lead")]
    pins = Pins(p, 64, parts)
    dest = Project(480, [t, Track("Lead")])
    pins.restore(dest)
    dest.save(p)
    pins.save(p)
    saved = json.loads(p.read_text())
    assert saved["tracks"] == raw["tracks"] and saved["pinned"] == [1]
    assert saved["studio_mix"] == {"1": {"instrument": "bell"}}
    with pytest.raises(ValueError):
        Pins(p, 96, parts)
