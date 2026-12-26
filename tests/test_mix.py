import wave

import numpy as np
import pytest

from bard.meter import BALANCE, analyze, measure, overlap
from bard.mix import duck_curve, gain_step, run_mix


def tone(path, freq, db):
    t = np.arange(48000) / 48000
    x = np.rint(32767 * 10 ** (db / 20) * np.sin(2 * np.pi * freq * t)).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(np.repeat(x, 2).tobytes())
    return path


def test_meter(tmp_path):
    a = tone(tmp_path / "bass.wav", 60, -12)
    stats, low, _ = measure(a)
    assert stats["active_db"] == pytest.approx(-15, abs=0.15)
    assert stats["fractions"][0] > 0.99
    assert stats["correlation"] == pytest.approx(1)
    assert overlap(low, low) == pytest.approx(1)
    assert overlap(low, low * 0) == 0
    b = tone(tmp_path / "hats.wav", 8100, -22)
    assert measure(b)[0]["fractions"][-1] > 0.99
    files = {k: tone(tmp_path / (k + ".wav"), 220, -15 + v) for k, v in BALANCE.items()}
    assert analyze(files)["balance_mae_db"] < 0.1
    files["Lead"] = tone(tmp_path / "loud.wav", 220, -8)
    assert analyze(files)["correction_db"]["Lead"] == pytest.approx(-11, abs=0.1)


def test_ducking():
    points = duck_curve([0, 120, 480], 480, 48000, 500000, 3)
    assert all(a[0] < b[0] for a, b in zip(points, points[1:]))
    assert all(dict(points)[x] == -3 for x in [0, 6000, 24000])
    assert points[-1][1] == 0 and points[-1][0] < 48000
    assert set(v for _, v in points) == {0, -3}


@pytest.mark.parametrize("level,peak,expected", [(-23, -10, 5), (-24, -3, 1.35), (-14, -2, -4)])
def test_headroom(level, peak, expected):
    assert gain_step({"lufs": level, "true_peak_db": peak}, -18, -1.5) == expected


def test_existing_project_is_protected(tmp_path):
    with pytest.raises(FileExistsError):
        run_mix(tmp_path, tmp_path, None)
