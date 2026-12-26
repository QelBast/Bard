import numpy as np
import pytest

from bard import expression39 as e
from bard.core import Note, Project, Track, read_midi
from trainer.expression39 import examples


def lead():
    return Project(
        480,
        [
            Track("tempo", end=1920),
            Track(
                "Lead",
                [Note(0, 224, 65, 83, 3), Note(240, 680, 67, 87, 3), Note(960, 1200, 72, 88, 3)],
                end=1920,
                role="lead",
            ),
        ],
    )


def test_render_and_midi(tmp_path):
    p = lead()
    r = {}
    curves = e.apply(p, r, e.load(), 95, 90, 80, [], False)[1]
    assert r["expression39"]["slides"] == 1
    t = p.tracks[1]
    t.events.extend(e.midi_events(curves, 3))
    path = tmp_path / "voice.mid"
    p.midi(path)
    rendered = read_midi(path).tracks[1]
    assert rendered.notes == t.notes
    assert [n.pitch for n in t.notes] == [65, 67, 72]
    bends = [m for m in rendered.events if m["type"] == "pitchwheel"]
    assert min(m["pitch"] for m in bends) < -1000 and bends[-1]["pitch"] == 0
    assert rendered.events[-1]["value"] == 127
    assert len(list(examples(path, False))) == 3


@pytest.mark.parametrize("case", ["poly", "pins", "manual", "off", "shared", "existing"])
def test_preserve(case):
    p = lead()
    t = p.tracks[1]
    if case == "poly":
        t.notes.append(Note(5, 120, 63, 80, 3))
    if case == "shared":
        p.tracks.append(Track("other", [Note(5, 120, 63, 80, 3)]))
    if case == "existing":
        t.events.append(dict(type="pitchwheel", channel=3, time=0, pitch=100))
    old = list(t.notes)
    assert not e.apply(
        p,
        {},
        e.load(),
        0 if case == "off" else 80,
        60,
        60,
        [1] if case == "pins" else [],
        case == "manual",
    )
    assert t.notes == old


def test_seekable_phase():
    c = e.phase_curve(np.array([[0, 120, 360], [0.5, 1, 0.5]]))
    x = e.phase_at(c, np.arange(600))
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(x[250:], e.phase_at(c, np.arange(250, 600)))
    assert x[-1] - x[-101] == pytest.approx(100)


def test_bad_weights(tmp_path):
    path = tmp_path / "bad.bardexpr"
    path.write_text('{"schema":"bard.expression/1","w":[1]}')
    with pytest.raises(ValueError):
        e.load(path)
