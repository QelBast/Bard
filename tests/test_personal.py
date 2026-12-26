import json

import pytest

from bard.core import Note, Project, Track
from bard.personal import Personal, profile


def sketch(transpose=0, ppq=480):
    size = 4 * ppq
    meta = Track("Time", end=4 * size)
    lead = Track("Lead", role="lead")
    pad = Track("Chords", role="chords")
    drums = Track("Kick", role="drums")
    for b, root in enumerate((48, 53, 48, 55)):
        t = b * size
        for interval in [0, 4, 7]:
            pad.notes.append(Note(t, t + size, root + interval + transpose, 90, 1))
        for i, p in enumerate((72, 74, 72)):
            lead.notes.append(Note(t + i * ppq, t + (i + 1) * ppq, p + transpose, 80, 2))
        drums.notes.append(Note(t + ppq // 2, t + ppq, 36, 112, 9))
    return Project(ppq, [meta, lead, pad, drums])


def test_midi_and_bard_scale_invariance(tmp_path):
    a, b = tmp_path / "один.mid", tmp_path / "two.bard"
    sketch().midi(a)
    sketch(2, 960).save(b)
    data = profile([a])
    assert data == profile([b]) == profile([a, a])
    assert data["intervals"][10] == 4 and data["intervals"][14] == 4
    assert sum(data["intervals"]) == 11
    assert data["moves"][5] + data["moves"][7] == 3
    both = profile([a, b])
    assert both["files"] == 2 and both["intervals"] == [2 * n for n in data["intervals"]]
    assert both["groove"][0][2] == 8
    assert "один" not in json.dumps(data, ensure_ascii=False)


def test_controls(tmp_path):
    f = tmp_path / "example.mid"
    sketch().midi(f)
    data = profile([f])
    rhythm = Personal(data, 0, 0, 1)
    assert rhythm.groove[2][0] > rhythm.groove[0][0]
    assert rhythm.interval(2) == rhythm.chord(0, 5) == 0
    melody = Personal(data, 1, 0, 0)
    assert melody.interval(2) > melody.interval(5)
    assert melody.groove[2][0] == melody.chord(0, 5) == 0
    harmony = Personal(data, 0, 1, 0)
    assert harmony.chord(0, 5) > harmony.chord(0, 1)
    assert harmony.interval(2) == harmony.groove[2][0] == 0
    with pytest.raises(ValueError):
        Personal(data, -1, 0, 1)


def test_percussion_only(tmp_path):
    p = sketch()
    p.tracks = p.tracks[:1] + p.tracks[-1:]
    f = tmp_path / "kick.mid"
    p.midi(f)
    data = profile([f])
    assert not sum(data["roots"] + data["intervals"])
    assert data["active"] == [4] + [0] * 7


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        profile([])
    f = tmp_path / "empty.bard"
    Project(480, [Track("Time")]).save(f)
    with pytest.raises(ValueError, match="нет нот"):
        profile([f])
    p = sketch()
    p.tracks[0].events.append(dict(type="time_signature", time=0, numerator=3, denominator=4))
    p.save(f)
    with pytest.raises(ValueError, match="4/4"):
        profile([f])


def test_guard_repeated_attacks_and_respect_disabled_control(tmp_path):
    f = tmp_path / "source.mid"
    sketch().midi(f)
    data = profile([f])
    phrase = [(i, 76, 1) for i in range(9)]
    assert Personal(data, 1, 0, 0).repeat_adjustment(phrase) < 0
    assert Personal(data, 0, 1, 1).repeat_adjustment(phrase) == 0


def test_named_drums_off_channel_ten(tmp_path):
    f = tmp_path / "kit.mid"
    Project(480, [Track("Kick", [Note(0, 60, 60, 100, 2)])]).midi(f)
    data = profile([f])
    assert data["groove"][0][0] == 1
    assert sum(data["roots"]) == 0
