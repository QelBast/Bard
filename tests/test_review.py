from copy import deepcopy
from dataclasses import replace

import pytest

from bard.copilot import contextual
from bard.core import Note, Project, Track
from bard.score_review import review

BAR = 1920


@pytest.fixture
def project():
    return Project(
        480,
        [
            Track("Time", end=4 * BAR),
            Track("Chords", [Note(0, 4 * BAR, p, 80) for p in (48, 52, 55)], role="chords"),
            Track(
                "Lead", [Note(0, BAR, 67, 80, 3), Note(3 * BAR, 4 * BAR, 72, 80, 3)], role="lead"
            ),
            Track("Hats", [Note(0, BAR, 53, 100, 9)], role="drums"),
        ],
    )


def test_harmony_and_gaps(project):
    report = review(project)
    assert report["key"] == "C · мажор" and report["chords"] == ["C"] * 4
    assert not report["issues"]
    assert [(g["index"], g["first"], g["last"]) for g in report["gaps"]] == [(2, 2, 3), (3, 2, 4)]


@pytest.mark.parametrize(
    "pitch,overlap,expected", [(53, 239, 0), (53, 240, 1), (52, 479, 0), (52, 480, 1), (55, 960, 0)]
)
def test_overlaps_across_bars(project, pitch, overlap, expected):
    project.tracks[2].notes = [Note(BAR - 100, BAR - 100 + overlap, pitch, 80, 3)]
    issues = review(project)["issues"]
    assert len(issues) == expected
    if expected:
        assert (issues[0]["first"], issues[0]["last"]) == (1, 2)


def test_repair_only_conflicts(project):
    t = project.tracks[2]
    t.notes[0] = replace(t.notes[0], pitch=53)
    original = deepcopy(project)
    result = contextual(project, 2, 0, 4 * BAR, "Исправь конфликты", 1)
    assert original == project
    for v in result["parts"][0]["variants"]:
        t.notes = [Note(**n) for n in v["notes"]]
        assert not review(project)["issues"]
        assert t.notes[1] == original.tracks[2].notes[1]


def test_fill_protects_existing_and_tied_notes(project):
    t = project.tracks[2]
    t.notes[0] = replace(t.notes[0], end=BAR + 1)
    original = deepcopy(project)

    def proposals():
        return contextual(project, 2, 0, 4 * BAR, "Заполни паузы", 1)["parts"][0]["variants"]

    variants = proposals()
    assert project == original and variants == proposals() and len(variants) == 3
    for v in variants:
        assert v["notes"]
        for n in v["notes"]:
            assert 2 * BAR <= n["start"] < n["end"] <= 3 * BAR
            assert n["channel"] == 3 and n["pitch"] % 12 in (0, 4, 7)
    with pytest.raises(ValueError, match="пустой такт"):
        contextual(project, 2, 0, 3 * BAR - 1, "Заполни паузы", 1)


def test_empty_drums():
    s = Project(480, [Track("Time", end=4 * BAR), Track("Drums", role="drums")])
    assert review(s)["gaps"][0]["index"] == 1
    result = contextual(s, 1, 0, BAR, "Заполни пустые такты", 42)
    for v in result["parts"][0]["variants"]:
        assert all(n["channel"] == 9 and n["end"] <= BAR for n in v["notes"])


def test_empty_project(project):
    for track in project.tracks:
        track.notes.clear()
    with pytest.raises(ValueError, match="нужны ноты"):
        contextual(project, 2, 0, BAR, "Заполни паузу", 42)


def test_fill_preserves_humanized_attacks(project):
    project.tracks[2].notes = [Note(t, t + 80, 67, 80, 3) for t in (0, 719, 722, 1681)]
    variants = contextual(project, 2, BAR, 2 * BAR, "Заполни паузу", 123)["parts"][0]["variants"]
    for v in variants:
        assert all(n["end"] - n["start"] >= 45 for n in v["notes"])
    assert BAR + 719 in [n["start"] for n in variants[2]["notes"]]
