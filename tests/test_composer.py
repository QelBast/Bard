import numpy as np
import pytest

from bard.composer_data import ZERO, encode
from bard.core import Note, Track
from bard.meter import BALANCE, balance_for

torch = pytest.importorskip("torch")
from bard.composer import GENRES, WIDTH, Composer  # noqa: E402
from bard.polyphony import Ensemble  # noqa: E402


def test_transposition_and_holds():
    def part(root):
        return Track("Part", [Note(0, 480, root, 90), Note(720, 960, root + 4, 90)])

    x = encode([part(65), part(60), part(55)], 480)
    y = encode([part(67), part(62), part(57)], 480)
    np.testing.assert_array_equal(x, y)
    assert list(x[:, 0]) == [ZERO, 1, 0, ZERO + 4]


def test_order_and_streaming():
    torch.manual_seed(27)
    torch.set_num_threads(2)
    net = Composer().eval()
    data = torch.randint(WIDTH, (4, 32, 4))
    data[:, :, 3] = 1
    logits = net(data)
    other = data.clone()
    other[:, 13:, 1:3] = 0
    second = net(other)
    torch.testing.assert_close(logits[:, :13], second[:, :13])
    torch.testing.assert_close(logits[:, 13, :2], second[:, 13, :2])
    state = None
    previous = torch.full((4, 1, 3), WIDTH)
    for i in range(32):
        current = data[:, i : i + 1]
        h, state = net.step(previous, current[:, :, 3], torch.full((4, 1), i % 8), state)
        for voice in range(3):
            torch.testing.assert_close(
                net.predict(h, voice, current[:, :, :voice]), logits[:, i : i + 1, voice]
            )
        previous = current[:, :, :3]


@pytest.mark.parametrize("genre", GENRES)
def test_trio(genre):
    torch.manual_seed(1)
    torch.set_num_threads(2)
    rng = np.random.default_rng(14)
    ensemble = Ensemble(Composer(), genre, {})
    chords = [[0, 4, 7], [9, 0, 4], [5, 9, 0], [7, 11, 2]]
    call = [(0, 72, 2), (16, 76, 4)]
    parts, memory = ensemble.phrase(rng, call, chords, None, "Chorus", None)
    new, _ = ensemble.phrase(rng, call, chords, None, "Chorus", memory)
    assert [n for n in new[0] if n[0] < 32] == [n for n in parts[0] if n[0] < 32]
    for voice in parts:
        assert voice
        end = 0
        for pos, p, length in voice:
            assert end <= pos and length > 0 and pos + length <= 64
            assert p % 12 in chords[pos // 16]
            end = pos + length
    assert min(p for _, p, _ in parts[0]) > max(p for _, p, _ in parts[1])
    assert min(p for _, p, _ in parts[1]) > max(p for _, p, _ in parts[2])
    assert len(balance_for(BALANCE)) == 9
    assert len(balance_for([*BALANCE, "Countermelody", "Inner Voice"])) == 11
