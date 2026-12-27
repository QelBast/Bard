import json

import pytest

from bard import harmony56 as h
from bard.core import Note, Project, Track
from trainer.harmony56 import midi_rows


def song():
    tracks = [Track(str(i), end=8 * 1920) for i in range(12)]
    tracks[8].name = "Lead"
    for j in range(8):
        a = j * 1920
        tracks[8].notes.append(Note(a, a + 460, 60, 90))
        tracks[7].notes.extend(Note(a, a + 600, p, 70, 4) for p in [48, 51, 55, 58])
    tracks[10].notes = [Note(0, 120, 72, 60, 3)]
    return Project(480, tracks)


def report(genre="trap", density=45):
    return dict(
        settings=dict(
            genre=genre,
            scale="minor",
            tonic=0,
            phrase52=True,
            composer56=True,
            transitions56=True,
            density56=density,
        ),
        sections=[dict(first_bar=1, bars=4, name="Drop"), dict(first_bar=5, bars=4, name="Verse")],
        chart=[[0, 3, 7]] * 8,
        evolution49=dict(rests=[[7200, 7680]]),
    )


@pytest.mark.parametrize("genre", h.KEYS)
def test_breath(genre):
    counts = []
    for density in [0, 100]:
        s = song()
        r = report(genre, density)
        h.arrange(s, r)
        ns = s.tracks[8].notes
        assert all(a.end <= b.start for a, b in zip(ns, ns[1:]))
        assert not any(n.start < 7680 and n.end > 7200 for n in ns + s.tracks[10].notes)
        assert r["harmony56"]["transitions"][0]["pickup"] == 1
        counts.append(len(ns))
    assert counts[1] > counts[0]


def test_protection():
    for setting in ("pinned", "manual", "legacy55", "composer56"):
        s = song()
        r = report()
        if setting == "pinned":
            r["pinned"] = [8]
        elif setting == "manual":
            r["hook_composer"] = dict(manual=True)
        else:
            r["settings"][setting] = setting == "legacy55"
        h.arrange(s, r)
        assert s == song()
    s = song()
    r = report()
    r["pinned"] = [7, 10]
    h.arrange(s, r)
    for i in [7, 10]:
        assert s.tracks[i] == song().tracks[i]


def test_chords_and_midi(tmp_path):
    scale = [0, 2, 3, 5, 7, 8, 10]
    assert h.chord56([0, 3, 7], scale, "ninth") == [0, 3, 7, 10, 2]
    assert h.chord56([0, 3, 7], scale, "sus4") == [0, 5, 7]
    path = tmp_path / "demo.mid"
    song().midi(path)
    rows = list(midi_rows(path, "trap"))
    assert len(rows) == 8 and rows[0][1][0] == 1 and rows[0][1][16] == pytest.approx(460 / 960)
    assert rows[0][1][32] == 1


def test_bad_model(tmp_path):
    p = tmp_path / "bad.bardharmony"
    p.write_text(json.dumps({"schema": h.SCHEMA, "weights": []}))
    with pytest.raises(ValueError):
        h.load(p)
