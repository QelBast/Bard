import numpy as np
import pytest
import torch

from bard.composer import Composer
from bard.motif import MotifNet
from bard.musical_memory import MusicalMemory, adapt, codes
from bard.polyphony import Ensemble

CHORDS = [[0, 4, 7], [2, 5, 9], [0, 5, 9], [2, 7, 11]]
THEME = [72, 1, 76, 1, 79, 0, 76, 0] * 4


def test_memory_is_local_and_immutable():
    bank = MusicalMemory(70, MotifNet().eval())
    tokens = THEME.copy()
    bank.remember("Verse", 5, tokens, None)
    tokens[0] = 0
    bridge = bank.retrieve("Chorus", 9, 0, CHORDS, False)
    assert bridge.tokens[0] == 72 and bridge.length == 8
    bank.remember("Chorus", 9, THEME, bridge)
    assert bank.retrieve("Chorus", 29, 0, CHORDS, False).source == 9
    final = bank.retrieve("Drop", 41, 0, CHORDS, True)
    assert final.source == 5 and final.mode == "reprise"
    assert MusicalMemory(70, None).retrieve("Verse", 1, 0, CHORDS, False) is None


def test_reharmonization_preserves_rhythm_and_verse_gap():
    result = adapt(THEME, CHORDS, True)
    assert result[8:16] == [0] * 8
    assert all(p % 12 in CHORDS[i // 8] for i, p in enumerate(result) if p > 1)
    assert codes(result)[:8] == [3, 0, 0, 0, 4, 0, 0, 0]
    assert adapt([1] * 32, CHORDS, False) == [0] * 32


@pytest.mark.parametrize("strength", [1, 70, 100])
def test_neural_response(strength):
    torch.manual_seed(82)
    torch.set_num_threads(1)
    ensemble = Ensemble(Composer().eval(), "trance", {})
    bank = MusicalMemory(strength, MotifNet().eval())
    bank.remember("Chorus", 1, THEME, None)
    plan = bank.retrieve("Chorus", 33, 0, CHORDS, True)
    parts, memory = ensemble.phrase(
        np.random.default_rng(15), [], CHORDS, None, "Chorus", None, plan=plan
    )
    assert len(plan.distribution) == 16
    assert memory[: plan.length] == plan.tokens[: plan.length]
    assert plan.length <= 24 and len(memory) == 32
    assert all(p % 12 in CHORDS[pos // 16] for pos, p, _ in parts[0])
    assert any(pos >= 48 for pos, _, _ in parts[0])
    bank.remember("Chorus", 33, memory, plan)
    assert bank.events[-1]["neural"]
