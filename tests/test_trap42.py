import json

import numpy as np
import pytest

from bard.trap42 import DEFAULT, KEYS, Player, features, load, predict
from trainer.corpus42 import build


def test_voices():
    weights = load()
    patterns = set()
    for key in KEYS:
        a, b = [Player(weights, key, 17) for _ in range(2)]
        for j in range(8):
            lanes = a.bar("Drop", j, False)
            assert lanes == b.bar("Drop", j, False)
            assert 24 in lanes[1] and 0 in lanes[0] and 0 in lanes[4]
            assert all(0 <= i < 48 for lane in lanes for i in lane)
        assert a.lines == b.lines
        patterns.add(str(a.lines))
    assert len(patterns) == 4


def test_invalid(tmp_path):
    path = tmp_path / "bad.bardtrap"
    data = json.loads(DEFAULT.read_text())
    data["layers"][1][0][0][0] = float("nan")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)


def test_split_and_parity(tmp_path):
    torch = pytest.importorskip("torch")
    from trainer.trap42 import dataset

    build(tmp_path, 3)
    (tmp_path / "trap/copy.mid").write_bytes((tmp_path / "trap/000.mid").read_bytes())
    train, valid, counts = dataset(tmp_path)
    assert len(train) == 256 and len(valid) == 128
    assert all(v == {"train": 2, "validation": 1} for v in counts.values())
    x = features("trap-metal", 1, True, np.zeros((6, 48)))
    net = load()
    t = torch.tensor(x)
    for j, (w, b) in enumerate(net):
        t = torch.tensor(w) @ t + torch.tensor(b)
        if j < 2:
            t = t.relu()
    p, y = predict(net, x)
    np.testing.assert_allclose(p.flatten(), t[:288].sigmoid().numpy(), atol=1e-5)
    np.testing.assert_allclose(y.flatten(), t[288:].numpy(), atol=1e-5)
