import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from bard.core import Note, Project, Track, read_midi
from bard.director import BAR, PRIORITIES, align_bass, contrast, direct, improve, recall, tune


def example(seed=0):
    end = 12 * BAR
    meta = Track(
        "Arrangement",
        events=[
            dict(type="set_tempo", time=0, tempo=500000),
            dict(type="time_signature", time=0, numerator=4, denominator=4),
        ],
        end=end,
    )
    kick = Track(
        "Kick", [Note(i * BAR, i * BAR + 80, 36, 100, 9) for i in range(8)], end=end, role="drums"
    )
    hats = Track(
        "Hats",
        [Note(i * BAR + 120, i * BAR + 180, 42, 90, 9) for i in range(12)],
        end=end,
        role="drums",
    )
    bass = Track(
        "Synth Bass",
        [Note(i * BAR + 480, i * BAR + 720, 36, 95) for i in range(8)],
        end=end,
        role="bass",
    )
    lead = Track(
        "Lead",
        [Note(i * BAR, i * BAR + 440, 72 if i < 4 else 76, 85, 3) for i in range(8)],
        end=end,
        role="lead",
    )
    lead.notes[2] = Note(2 * BAR, 2 * BAR + 440, 73, 90, 3)
    report = dict(
        chart=[[0, 4, 7]] * 12,
        sections=[
            dict(first_bar=1, bars=8, name="Drop"),
            dict(first_bar=9, bars=4, name="Breakdown"),
        ],
    )
    return Project(480, [meta, kick, hats, bass, lead]), report


@pytest.mark.parametrize("priority", PRIORITIES)
def test_revision(priority):
    p, r = example()
    ref = deepcopy(p)
    assert sum(PRIORITIES[priority].values()) == 100
    improved, info = improve(p, r, 10, 0.7, 55, priority)
    assert p == ref and improved != p
    assert info["final"]["total"] > info["before"]["total"]
    assert info["final"]["conflicts"] <= info["before"]["conflicts"]
    assert info["final"]["components"]["harmony"] >= info["before"]["components"]["harmony"]
    assert all(e["after"] > e["before"] for e in info["edits"] if e["accepted"])
    assert all(n.end <= 8 * BAR for n in improved.tracks[3].notes)


def test_targeted_edits():
    song, plan = example()
    assert tune(song, plan)[1] == 1
    assert recall(song, plan)[1] == 2
    assert contrast(song, plan)[1] == 4
    bass, n = align_bass(song, plan)
    assert n == 8 and align_bass(bass, plan)[1] == 0


def test_shortlist(tmp_path):
    opt = SimpleNamespace(
        candidates=4,
        out=tmp_path / "out",
        context=None,
        seed=5,
        feel=0.65,
        swing=58,
        director="theme",
        personal=None,
        sound=None,
    )
    data = direct(example, opt)
    assert (
        data["finalists"]
        == sorted(data["candidates"], key=lambda r: (-r["final"]["total"], r["seed"]))[:3]
    )
    assert len(data["candidates"]) == 4
    for i in range(1, 4):
        folder = opt.out / f"rank-{i}"
        song = Project.load(folder / "track.bard")
        midi = read_midi(folder / "track.mid")
        assert [t.notes for t in song.tracks] == [t.notes for t in midi.tracks]
        assert (
            json.loads((folder / "arrangement.json").read_text())["director"]["seed"]
            == data["finalists"][i - 1]["seed"]
        )
    with pytest.raises(FileExistsError):
        direct(example, opt)


def test_form_priority_and_diversity():
    from bard.director import plan_form

    a = [dict(name="Chorus", bars=12), dict(name="Drop", bars=4)]
    b = [dict(name="Drop", bars=12), dict(name="Chorus", bars=4)]
    previous = []
    assert plan_form([a, b], "theme", None, previous)[0] == a
    assert plan_form([a, b], "balanced", None, previous)[0] == b
    assert plan_form([a, b], "dance", None, [])[0] == b


def test_roll_back_regressive_pass(monkeypatch):
    from bard import director

    song, report = example()

    def degrade(source, _):
        track = source.tracks[3]
        return director.substitute(source, track, []), len(track.notes)

    monkeypatch.setattr(director, "PASSES", [("bass_kick", 1, degrade)])
    output, log = improve(song, report, 4, 0.6, 50, "balanced")
    assert output == song and not log["edits"][0]["accepted"]
    assert log["before"] == log["final"]
