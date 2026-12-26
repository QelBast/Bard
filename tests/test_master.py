import wave

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("scipy")
from bard.master import acceptable, limit, master, peak_frames, preview, split
from bard.master_meter import RATE, db, decode, meter, save, spectrum


def fixture():
    t = np.arange(RATE * 5 + 73) / RATE
    x = (0.12 * np.sin(2 * np.pi * 440 * t)).astype("f")
    return np.stack([x, x * 0.75])


def test_split_and_mono():
    x = fixture()
    np.testing.assert_allclose(sum(split(x)), x, atol=1e-6)
    assert spectrum(x)["correlation"] == pytest.approx(1, abs=0.0001)
    x[1] = -x[0]
    assert spectrum(x)["mono_loss_db"] < -80


def test_meter_and_edges():
    x = fixture()
    assert meter(x * 0.5)["lufs"] - meter(x)["lufs"] == pytest.approx(-6.02, abs=0.03)
    with pytest.raises(ValueError):
        meter(np.zeros_like(x))
    x[:, [0, 4 * RATE - 1, 4 * RATE, -1]] = 0.96
    y, _ = limit(x, peak_frames(x), 4, -1)
    assert db(peak_frames(y).max()) <= -1


def test_limits():
    stats = dict(true_peak_db=-1.3, lra_lu=8, plr_db=14)
    limit_info = dict(max_reduction_db=3, over_1db_percent=7)
    assert acceptable(stats, stats, limit_info, -1)
    for key, v in [("lra_lu", 6), ("plr_db", 9), ("true_peak_db", -0.9)]:
        assert not acceptable(stats, {**stats, key: v}, limit_info, -1)
    assert not acceptable(stats, stats, dict(limit_info, over_1db_percent=23), -1)


def test_render_and_preview(tmp_path):
    x = fixture()
    x[:, ::RATE] = 0.62
    source = tmp_path / "x.wav"
    save(source, x)
    ref = tmp_path / "ref.wav"
    save(ref, fixture() * 1.4)
    out = tmp_path / "final"
    record = master(source, out, [ref])
    with wave.open(str(out / "master.wav")) as f:
        assert f.getsampwidth() == 3 and f.getnframes() == x.shape[1]
    assert record["goal_lufs"] == meter(decode(ref))["lufs"]
    assert record["after"]["true_peak_db"] <= -1
    assert record["attempts"][-1]["peak_4x_db"] <= -1
    a, b = preview(source, out, 0, 4)
    assert abs(a - b) < 0.05
    with pytest.raises(FileExistsError):
        master(source, out, [ref])
    with pytest.raises(ValueError):
        master(source, tmp_path / "empty", [])
