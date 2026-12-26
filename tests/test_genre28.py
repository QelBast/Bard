import json

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.genres import CATALOG, PROFILES, bass_line, form, load_adapter, rhythm


def test_forms_and_pulses():
    assert list(CATALOG)[:5] == ["deep-house", "techno", "trance", "dnb", "tech-house"]
    shapes = set()
    for key in PROFILES:
        rng = np.random.default_rng(28)
        for size in (16, 24, 64):
            sections, lengths = form(rng, size, key)
            assert sum(lengths) == size and min(lengths) >= 1 and sections.count("Drop") == 2
        lanes, gate = rhythm(key, "Drop", 0, 8, False, rng)
        shapes.add(tuple(sorted(lanes[4])))
        assert (24 in lanes[1]) == (key != "brazilian-phonk")
        for bar in range(8):
            lanes, gate = rhythm(key, "Drop", bar, 8, True, rng)
            for amount in (25, 100, 200):
                end = 0
                for offset, duration, pitch, _ in bass_line(
                    key, lanes[4], 39, gate, bar, True, amount
                ):
                    assert offset >= end and pitch % 12 == 3 and duration > 0
                    end = offset + duration
                    assert end <= 1920
    assert len(shapes) == len(PROFILES) == 9


def test_adapter_roundtrip(tmp_path):
    pytest.importorskip("torch")
    from trainer.genre import train

    track = Track("Bass", [Note(400, 560, 38, 92)])
    song = Project(480, [track])
    for name in ("a.mid", "duplicate.mid"):
        song.midi(tmp_path / name)
    out = tmp_path / "test.bardgenre"
    train(tmp_path, "dubstep", 32, "cpu", out)
    data = json.loads(out.read_text())
    assert data["files"] == 1
    weights = load_adapter(out, "dubstep")
    assert not any(weights[0])

    def run(strength):
        return rhythm("dubstep", "Drop", 0, 8, False, np.random.default_rng(5), weights, strength)[
            0
        ]

    assert 10 in run(100)[4] and 10 not in run(0)[4]
    with pytest.raises(ValueError):
        load_adapter(out, "brostep")
    data["left"][1][1] = float("nan")
    out.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_adapter(out, "dubstep")
