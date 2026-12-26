import wave

import numpy as np
import pytest

from bard.audio32 import TRIADS, analyze, apply_tracks, classify, request, validate
from bard.reference31 import descriptor


def fixture(path, bpm, root, minor):
    rate = 22050
    t = np.arange(rate * 12) / rate
    x = np.zeros_like(t)
    for step in [0, 3 if minor else 4, 7]:
        x += 0.12 * np.sin(2 * np.pi * 220 * 2 ** ((root + step - 9) / 12) * t)
    phase = t % (60 / bpm)
    x += 0.46 * np.exp(-phase * 80) * np.sin(phase * 2 * np.pi * 1900)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes((x * 32767).astype("<i2").tobytes())
    return str(path)


@pytest.mark.parametrize(
    "bpm,root,minor", [(90, 0, False), (120, 9, True), (150, 6, False), (174, 5, True)]
)
def test_musical_analysis(tmp_path, bpm, root, minor):
    a = analyze(fixture(tmp_path / "a.wav", bpm, root, minor))
    assert abs(a["bpm"] - bpm) <= 1
    assert a["tonic"] == root and a["mode"] == ("minor" if minor else "major")
    assert a["key"] == a["chords"][0]


def test_transpositions():
    assert classify(TRIADS / 3).argmax(1).tolist() == list(range(24))


def test_groups(tmp_path):
    a = fixture(tmp_path / "a.wav", 120, 0, False)
    b = fixture(tmp_path / "b.wav", 150, 9, True)
    r = request(
        [
            dict(file=x, weight=65, role=y)
            for x, y in [(a, "drums"), (b, "form"), (b, "harmony"), (a, "pad")]
        ]
    )
    p = r["audio32"]
    assert p["bpm"] == 120 and p["key"] == "Am" and not p["global_mix"]
    np.testing.assert_allclose(r["energy"], descriptor(b)[1], atol=1e-6)
    assert set(p["targets"]) == {"drums", "pad"}
    data = {"tracks": [{}, {"role": "drums"}, {"role": "bass"}, {"role": "pad"}], "pinned": [3]}
    apply_tracks(data, p["targets"], 80)
    assert set(data["studio_mix"]) == {"1"}
    with pytest.raises(ValueError):
        validate(dict(p, degrees=[float("nan")] * 24))
    with pytest.raises(ValueError):
        validate(dict(p, bpm=900))
    with pytest.raises(ValueError):
        request([dict(file=a, role="bad", weight=1)])
