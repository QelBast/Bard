import json

import pytest

from bard import drop36 as d
from bard.core import Note, Project, Track
from trainer.drop36 import examples


def make(mode="dialog", strength=95, locked=()):
    parts = [
        Track(str(i), [Note(j * d.BAR, j * d.BAR + 240, 36, 100) for j in range(9)])
        for i in range(12)
    ]
    song = Project(480, parts)
    report = {
        "sections": [dict(name="Drop", first_bar=j, bars=4) for j in [2, 6]],
        "chart": [[2]] * 9,
    }
    d.plan(song, report, d.load(), mode, strength, 36, locked, True)
    return parts, report


def test_repeat_and_variation():
    a, r = make()
    assert (a, r) == make()
    assert len({tuple(make(m)[0][5].notes) for m in d.MODES[1:4]}) == 3
    notes = a[5].notes
    assert notes[0] == Note(0, 240, 36, 100)
    assert all(n.end <= 9 * d.BAR and n.pitch % 12 == 2 for n in notes[1:])
    assert [n.start for n in notes if d.BAR <= n.start < 5 * d.BAR] != [
        n.start - 4 * d.BAR for n in notes if n.start >= 5 * d.BAR
    ]
    assert r["drop36"]["phrases"][4]["returning"]


def test_locks_and_bypass():
    orig = make("off")
    assert orig == make(strength=0)
    parts, r = make(locked=[1, 5])
    for i in (1, 5, 8, 10, 11):
        assert parts[i] == orig[0][i]
    data = {"tracks": [{} for _ in parts], "studio_mix": {"5": {"instrument": "neural"}}}
    data["tracks"][5]["curves"] = {"fm": [dict(tick=d.BAR, value=0.5)]}
    d.automate(data, r)
    assert len(data["tracks"][5]["curves"]["fm"]) == 2
    assert data["tracks"][4]["curves"]["rise"][2] == dict(tick=d.BAR, value=0)
    data.update(pinned=[4, 5], tracks=[{} for _ in parts])
    d.automate(data, r)
    assert not any(data["tracks"])


def test_bad_model(tmp_path):
    obj = json.loads(d.DEFAULT.read_text())
    obj["w"][0][0] = float("inf")
    path = tmp_path / "bad.barddrop"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        d.load(path)


def test_training_markers():
    doc = {
        "ppq": 96,
        "tracks": [
            {
                "events": [dict(time=i * 384, text="Дроп", type="marker") for i in range(2)],
                "end": 768,
            },
            {"role": "bass", "notes": [dict(start=0), dict(start=408)]},
            {"role": "drums", "notes": [dict(start=48, pitch=36)]},
        ],
    }
    a, b = list(examples(doc))
    assert a[0][2] and a[1][0] and not a[0][-1]
    assert b[0][-1] and b[1][1]
