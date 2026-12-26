import base64
import wave

import numpy as np
import pytest

from bard import resynth37 as r
from bard.kits import kit
from trainer.resynth37 import attach


def test_resynth_seek():
    c = r.design("brostep", None, 70, 78)
    a = r.spectrum({k: np.array([[0], [v[0]["value"]]]) for k, v in c.items()})
    assert len(a) == 24 and 0 < min(a) < max(a) <= 1
    assert r.spectrum({}) is None

    def chunk(start, end, depth):
        t = np.arange(start, end) / 44100
        return r.blend(np.zeros_like(t), a, 38, t, 0.2, t * 3, [0.6] * 5, 44100, depth)

    x = chunk(0, 12000, 0.78)
    assert 0.06 < x.std() < 0.5 and np.max(abs(x)) < 1
    assert not chunk(0, 12000, 0).any()
    np.testing.assert_allclose(x[100:], chunk(100, 12000, 0.78))


def test_spectral_reference(tmp_path):
    path = tmp_path / "bass.wav"
    t = np.arange(44100) / 44100
    y = np.sin(2 * np.pi * 55 * t) + 0.5 * np.sin(2 * np.pi * 165 * t)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 44100, 0, "NONE", ""))
        f.writeframes((y * 15000).astype("<i2").tobytes())
    d = {}
    attach(d, [path])
    a = d["spectrum37"]
    assert a[1] == pytest.approx(0.5, abs=0.01) and a[0] < 0.01
    assert (
        r.design("brostep", a, 100, 90)
        != r.design("brostep", a, 0, 90)
        == r.design("brostep", None, 0, 90)
    )


@pytest.mark.parametrize("x", [[float("nan")] * 24, [0] * 23, [2] * 24, ["str"] * 24])
def test_invalid(x):
    with pytest.raises(ValueError):
        r.validate(x)


def test_layers():
    def build(mode):
        return list(kit("brostep", None, 37, mode))

    hard = build("impact")
    assert hard == build("impact")
    auto = build("auto")
    assert [s["pcm"] for s in hard[:3]] == [s["pcm"] for s in auto[:3]]
    assert auto[3]["pcm"] != hard[3]["pcm"]
    assert auto == build("auto")
    assert (
        len(
            {
                list(kit(k, None, 37, "auto"))[3]["pcm"]
                for k in ("trap", "brostep", "dubstep", "riddim-dubstep", "brazilian-phonk")
            }
        )
        == 5
    )
    assert hard != build("soft") != build("classic")
    for sample in hard:
        pcm = np.frombuffer(base64.b64decode(sample["pcm"]), "<i2")
        assert pcm[-1] == 0 and 10000 < np.max(abs(pcm)) < 32767
