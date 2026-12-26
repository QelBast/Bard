from copy import deepcopy

import pytest

from bard.copilot import contextual
from bard.core import Note, Project, Track


@pytest.fixture
def project():
    meta = Track("Tempo", events=[dict(type="set_tempo", time=0, tempo=500000)], end=3840)

    def track(name, role, pitch, step):
        return Track(
            name, [Note(i, i + 100, pitch, 80) for i in range(0, 3840, step)], role=role, end=3840
        )

    return Project(
        480,
        [
            meta,
            track("Kick", "drums", 36, 480),
            track("Hats", "drums", 42, 240),
            track("Synth Bass", "bass", 40, 240),
            track("Lead", "lead", 65, 240),
        ],
    )


def run(song, q, prefs=None):
    before = deepcopy(song)
    parts = contextual(song, 4, 0, 1920, q, 14, prefs)["parts"]
    assert song == before
    assert len({tuple(v["name"] for v in part["variants"]) for part in parts}) == 1
    return {part["index"]: part for part in parts}


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("Пожалуйста, бас чуть плотнее, а мелодию на задний план", {3: ["dense"], 4: ["quiet"]}),
        ("Бас и барабаны помягче, но хэты не трогай", {1: ["soft"], 3: ["soft"]}),
        ("Дорожку 2 погромче, а дорожку 4 менее агрессивно", {2: ["loud"], 4: ["soft"]}),
        ("Весь микс тише кроме баса", {1: ["quiet"], 2: ["quiet"], 4: ["quiet"]}),
        (
            "Выдвини мелодию на первый план, а бас сделай более естественным",
            {4: ["loud"], 3: ["human"]},
        ),
        ("Приглуши бас и мелодию, бочку мощнее", {3: ["quiet"], 4: ["quiet"], 1: ["hard"]}),
    ],
)
def test_resolve(project, prompt, expected):
    assert {i: p["actions"] for i, p in run(project, prompt).items()} == expected


def test_context(project):
    parts = run(project, "Подстрой бас под бочку")
    assert set(parts) == {3}
    notes = parts[3]["variants"][1]["notes"]
    assert all(n["velocity"] > 80 if n["start"] % 480 == 0 else n["velocity"] < 80 for n in notes)


def test_memory(project):
    prefs = {"bass": {"actions": ["soft"], "amount": 0.5}}
    part = run(project, "Бас как я люблю", prefs)[3]
    assert part["variants"][1]["strength"] == 0.305 and "по памяти" in part["summary"]
    assert run(project, "Бас мощнее", prefs)[3]["actions"] == ["hard"]


@pytest.mark.parametrize(
    "prompt",
    [
        "Бас как обычно",
        "Бас тише и громче",
        "Дорожку 50 погромче",
        "Бас тише, на мелодию реверберацию",
        "Бас не трогай",
    ],
)
def test_unsafe_or_unknown(project, prompt):
    with pytest.raises(ValueError):
        run(project, prompt)


def test_ambiguous(project):
    project.tracks.append(deepcopy(project.tracks[-1]))
    with pytest.raises(ValueError, match="номером"):
        run(project, "Мелодию мягче")
    assert set(run(project, "Дорожку 5 мягче")) == {5}
