import numpy as np
import pytest

from bard.core import Note
from bard.generate import Sampler
from bard.tokens import VOCAB

torch = pytest.importorskip("torch")
from bard.form import FormNet, lag_class, signature  # noqa: E402
from bard.longform import HIT, arrange, compose, motif_prefix  # noqa: E402


def test_signatures():
    def sample(shift):
        return [Note(t * 480, t * 480 + 120, 60 + shift + t, 80) for t in range(6)]

    assert signature(sample(0), 0, 3840) == signature(sample(5), 0, 3840)
    assert [lag_class(x) for x in [0, 1, 2, 4, 5]] == [0, 1, 2, 2, 3]


def test_length_and_form():
    torch.set_num_threads(2)
    net = FormNet()
    for bars in [32, 33, 39, 40, 55, 72, 84, 120, 319, 320]:
        sections = arrange(net, bars, np.random.default_rng(88))
        assert sum(s["bars"] for s in sections) == bars
        assert [s["theme"] for s in sections[:3]] == ["Prelude", "A", "B"]
        assert sections[-2]["mode"] == "reprise" and sections[-1]["theme"] == "Coda"
        for a, b in zip(sections, sections[1:]):
            assert a["first_bar"] + a["bars"] == b["first_bar"]
    with pytest.raises(ValueError):
        arrange(net, 31, np.random.default_rng())


def test_transforms():
    memory = dict(notes=[(0, 67), (12, 84), (18, 74)], frames=[[0, HIT, HIT, HIT, HIT, 0]] * 8)
    frames, anchors = motif_prefix(memory, "echo")
    assert anchors == {(0, 3): 55, (12, 3): 72, (18, 3): 62}
    assert frames[0][1] is None and frames[0][3] == HIT
    assert motif_prefix(memory, "sequence")[1][0, 1] == 65
    assert motif_prefix(memory, "answer")[1] == {(0, 1): 67, (24, 1): 84}
    assert motif_prefix(memory, "reprise")[1][18, 1] == 74


def test_full_score(monkeypatch):
    class Engine:
        def reset(self):
            pass

        def push(self, _):
            return {k: np.zeros(VOCAB[k]) for k in ("pitch", "velocity")}

    def fixed(net, sampler, bars, temp, prefix, full):
        return [[0, HIT, HIT, HIT, HIT, 0] for _ in range(bars * 4)]

    monkeypatch.setattr("bard.longform.plan", fixed)
    project, report = compose(None, FormNet(), Engine(), Sampler(1, 1, 5, 0.9), 72, 96, 2)
    assert len(project.bars()) == 73
    for t in project.tracks[1:]:
        assert t.notes[-1].end == 1920 * 72
        assert all(a.end <= b.start for a, b in zip(t.notes, t.notes[1:]))
    assert report["sections"][-2]["motif_origin"] == 5
