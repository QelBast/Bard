import pytest

from bard.core import Note
from bard.expand import split
from bard.generate import Sampler, quartet

torch = pytest.importorskip("torch")
from bard.compose import attacks, plan  # noqa: E402
from bard.planner import SIZES, Planner, extract, inputs, unpack  # noqa: E402


def test_groups():
    records = [
        dict(title=t, melody=m, exact=e)
        for t, m, e in [
            ("Alpha", "a", "x"),
            ("Alpha!", "b", "y"),
            ("Beta", "b", "z"),
            ("Gamma", "c", "z"),
        ]
    ]
    split(records)
    assert len({r["work_id"] for r in records}) == 1


def test_frames():
    p = quartet(1, 100)
    for i, t in enumerate(p.tracks[1:]):
        t.notes = [Note(0, 600, 60, 90, i), Note(840, 960, 62, 90, i)]
    frames = extract(p, [4])
    assert [r[-1] for r in frames] == [1, 2]
    assert unpack(frames[0][1]) == [1, 2, 2, 2]
    assert unpack(frames[1][1]) == [2, 0, 0, 1]
    assert attacks(frames) == [(0, i, 5) for i in range(1, 5)] + [(7, i, 8) for i in range(1, 5)]
    seq = list(inputs(frames))
    assert seq[0][:6] == list(SIZES)
    assert seq[1][:6] == frames[0]
    assert seq[1][6] == 0


def test_stops():
    model = Planner().eval()
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.bias[-1] = 1000
    seq = plan(model, Sampler(2, 1, 4, 1), 8, 1)
    assert len(seq) == 4 and seq[-1][-1] == 2
    with torch.no_grad():
        model.output.bias[-1] = -1000
    assert len(plan(model, Sampler(2, 1, 4, 1), 3, 1)) == 12
