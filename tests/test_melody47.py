import json

import numpy as np
import pytest

from bard import genre46 as g
from bard import synth38
from trainer.main import Job


def test_16_bar_parity():
    torch = pytest.importorskip("torch")
    from trainer.genre46 import Composer

    net = Composer(16)
    model = g.Model(dict(schema=g.MELODY, genres=list(g.KEYS), params=net.export()))
    x = g.context([np.ones(112)] * 16, 2, True, False, False, True, 16)
    with torch.no_grad():
        logits = net(torch.tensor(x[None]), torch.tensor([2]))[0]
    p, y, c = model.predict(x, 2)
    np.testing.assert_allclose(p.ravel(), logits[:288].sigmoid().numpy(), atol=2e-5)
    np.testing.assert_allclose(y.ravel(), logits[288:480].numpy(), atol=2e-5)
    np.testing.assert_allclose(c, logits[480:].sigmoid().numpy(), atol=2e-5)
    x[15 * 112 : 16 * 112] = 0
    assert not np.allclose(y, model.predict(x, 2)[1])


def test_theme_and_sound():
    model = g.load(g.CURRENT)
    assert model.depth == 16
    palettes = []
    for key in g.KEYS:
        player = g.Player(model, key, 472)
        for b in range(24):
            player.compose("Verse", b, 24, False, "Drop")
        assert player.recalls >= 4 and len(player.history) == 16
        assert [p for p in player.lines[0] if p[0] < 10] == [
            p for p in player.lines[8] if p[0] < 10
        ]
        palettes.append(np.mean(player.colors, axis=0))
    assert np.argmax(np.array(palettes)[:, 0]) == 1
    assert np.argmax(np.array(palettes)[:, 1]) == 3
    assert g.load().depth == 4


def test_bad_weights():
    data = json.loads(g.CURRENT.read_bytes())
    data["params"][-1].pop()
    with pytest.raises(ValueError):
        g.Model(data)


def test_automation_respects_manual_choices():
    report = dict(
        identity41=dict(genre="dark-trap"), melody47=dict(colors=[[0.8, 0.1, 0.25]], manual=False)
    )
    for mode, locked, personal, enabled in [
        ("auto", False, False, True),
        ("auto", True, False, False),
        ("bright", False, False, False),
        ("auto", False, True, False),
    ]:
        data = dict(tracks=[dict(role="lead")], pinned=[0] if locked else [])
        synth38.design(data, report, mode, 70, 30, {"lead": [0.3] * 16} if personal else None, 100)
        assert ("bell47" in data["tracks"][0].get("curves", {})) == enabled


def test_trainer(tmp_path, monkeypatch):
    monkeypatch.setattr("trainer.main.ROOT", tmp_path)
    exe = tmp_path / ".venv/Scripts/python.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    job = Job("melody47", "cpu", 3, tmp_path, "dark-trap")
    assert "trainer.genre46" in job.args and "--melody" in job.args
