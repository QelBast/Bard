import numpy as np
import pytest
import torch

from bard.composer import Composer
from bard.hook_composer import HookComposer, grade, transfer
from bard.polyphony import Ensemble

CHORDS = [[0, 4, 7], [2, 5, 9], [0, 5, 9], [2, 7, 11]]


@pytest.mark.parametrize("inverted", [False, True])
def test_chord_transfer(inverted):
    original = [72, 1, 76, 0, 79, 1, 76, 0]
    result = transfer(original, CHORDS[0], 60, 69, inverted)
    assert [(i, p) for i, p in enumerate(result) if p <= 1] == [
        (i, p) for i, p in enumerate(original) if p <= 1
    ]
    assert all(60 <= p <= 69 and p % 12 in CHORDS[0] for p in result if p > 1)
    assert (result[4] < result[0]) == inverted
    assert transfer([0] * 8, CHORDS[0], 60, 69) == [0] * 8


def test_neural_ranking_and_rng():
    torch.manual_seed(257)
    torch.set_num_threads(1)
    model = Ensemble(Composer().eval(), "trance", {})

    def decode(rng, hook_variant=0):
        return model.phrase(rng, [], CHORDS, None, "Verse", None, hook_variant=hook_variant)

    baseline = np.random.default_rng(65)
    original = decode(baseline)
    expected = baseline.random()
    runs = []
    for count in [2, 4, 8]:
        rng = np.random.default_rng(65)
        picker = HookComposer(11, count, True)
        best = picker.choose(rng, decode, 5)
        assert rng.random() == expected
        report = picker.report
        assert report["candidates"][0] == grade(*original)
        assert grade(*best)["total"] == max(r["total"] for r in report["candidates"])
        assert report["candidates"][: len(runs)] == runs
        runs = report["candidates"]
        for section, voice in [("Drop", 2), ("Chorus", 1), ("Verse", 1)]:
            relay = picker.response(section, 9, CHORDS, True)
            assert relay[0] == voice
            trio, _ = model.phrase(rng, [], CHORDS, None, section, None, relay=relay)
            assert all(
                (2 * (relay[1] + i), p) in [(pos, k) for pos, k, _ in trio[voice]]
                for i, p in enumerate(relay[2])
                if p > 1
            )
        picker.relay = False
        assert picker.response("Drop", 21, CHORDS, True) is None


def test_reject_monotone():
    flat = [72, 1, 72, 1, 72, 1, 72, 1] * 4
    shaped = [72, 1, 76, 0, 79, 1, 76, 0] * 4

    def parts(x):
        return [[(2 * i, p, 2) for i, p in enumerate(x) if p > 1], [], []]

    assert grade(parts(shaped), shaped)["total"] > grade(parts(flat), flat)["total"]
