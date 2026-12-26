import json

import numpy as np
import pytest

from bard import genre46 as genre
from bard import trap42
from bard.genres import rhythm
from trainer.main import Job


def test_history_is_causal_and_bounded():
    history = [np.full(112, i) for i in range(6)]
    x = genre.context(history, 2, True, False, False, True)
    assert np.all(x[:112] == 5) and np.all(x[336:448] == 2)
    assert x[450] == 1 and x[-4:].tolist() == [1, 0, 0, 1]
    model = genre.load()
    p, _ = model.predict(x, 1)
    x[336:448] = 0
    assert not np.allclose(p, model.predict(x, 1)[0])


def test_compatibility_and_validation(tmp_path):
    assert isinstance(genre.load(trap42.DEFAULT), trap42.Layers)
    data = json.loads(genre.DEFAULT.read_bytes())
    data["params"][4][0][0][0] = float("nan")
    path = tmp_path / "bad.bardtrap"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        genre.load(path)


def test_genre_and_transition():
    def sequence(key):
        player = genre.Player(genre.load(), key, 127)
        rng = np.random.default_rng(42)
        for i in range(8):
            lanes, _ = rhythm(key, "Verse", i, 8, False, rng, player=player, next_name="Drop")
            assert 0 in lanes[0] and 0 in lanes[4]
        assert not any(j >= 42 for j in lanes[4])
        assert len(player.history) == 4 and player.transitions == 1
        return str(player.lines)

    assert sequence("trap") == sequence("trap")
    assert len({sequence(k) for k in genre.KEYS}) == 4


def test_torch_numpy_parity():
    torch = pytest.importorskip("torch")
    from trainer.genre46 import Composer

    net = Composer()
    params = net.export()
    model = genre.Model({"schema": genre.SCHEMA, "genres": list(genre.KEYS), "params": params})
    x = np.random.default_rng(23).random((4, 456), dtype=np.float32)
    with torch.no_grad():
        pred = net(torch.tensor(x), torch.arange(4))
    for j in range(4):
        hits, tones = model.predict(x[j], j)
        np.testing.assert_allclose(hits.flatten(), pred[j, :288].sigmoid().numpy(), atol=2e-5)
        np.testing.assert_allclose(tones.flatten(), pred[j, 288:].numpy(), atol=2e-5)


def test_trainer_selects_preview_genre(tmp_path, monkeypatch):
    monkeypatch.setattr("trainer.main.ROOT", tmp_path)
    exe = tmp_path / ".venv/Scripts/python.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    job = Job("genre46", "cpu", 3, tmp_path, "trap-metal")
    assert job.state["genre"] == "trap-metal"
    assert "trainer.genre46" in job.args
    with pytest.raises(ValueError):
        Job("genre46", "cpu", 3, tmp_path, "house")
