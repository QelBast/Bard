from copy import deepcopy
from pathlib import Path

import pytest

from bard.copilot import parse, propose
from bard.core import Note, Project, Track


@pytest.fixture
def song():
    meta = Track("Tempo", events=[dict(type="set_tempo", time=0, tempo=500000)], end=3840)
    notes = [Note(i * 120, i * 120 + 100, 60 + i % 6, 80) for i in range(16)]
    return Project(480, [meta, Track("Sketch", notes, end=3840, role="lead")])


@pytest.mark.parametrize(
    "command", ["не делай тише", "плотнее и реже", "громче и тише", "включи ревербератор"]
)
def test_reject_unclear(command):
    with pytest.raises(ValueError):
        parse(command)


@pytest.mark.parametrize(
    "command", ["Сделай жёстче", "Мягче", "оживи", "упрости и сделай тише", "свинг", "живее"]
)
def test_safe_edits(song, command):
    original = deepcopy(song)

    def run():
        return propose(song, 1, 20, 1800, command, 42)

    result = run()
    assert not result["neural"] and result == run() and song == original
    variants = result["variants"]
    assert len(variants) == 3
    for i, v in enumerate(variants):
        assert all(
            20 <= n["start"] < n["end"] <= 1800 and 1 <= n["velocity"] <= 127 for n in v["notes"]
        )
        assert all(v["notes"] != other["notes"] for other in variants[:i])


def test_bad_target(song):
    with pytest.raises(ValueError, match="бас"):
        propose(song, 1, 0, 1920, "сделай бас агрессивнее", 1)
    with pytest.raises(ValueError, match="целых нот"):
        propose(song, 1, 1920, 3840, "тише", 1)
    song.tracks[1].role = "drums"
    with pytest.raises(ValueError, match="ударных"):
        propose(song, 1, 0, 1920, "Развей тему", 1)


@pytest.mark.skipif(not Path("runs/mixed-v2.int8.onnx").exists(), reason="local CPU model required")
@pytest.mark.parametrize("counter", [False, True])
def test_neural(song, counter):
    if counter:
        song.tracks[1].notes.append(Note(0, 480, 72, 95))
    original = deepcopy(song)
    result = propose(
        song, 1, 0, 1920, "Добавь контрмелодию" if counter else "Развей тему перед дропом", 13
    )
    assert result["neural"] and result["counter"] == counter and original == song
    assert len(result["variants"]) == 3
    for v in result["variants"]:
        assert all(a["end"] <= b["start"] for a, b in zip(v["notes"], v["notes"][1:]))
