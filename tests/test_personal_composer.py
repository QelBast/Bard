import numpy as np
import pytest

from bard.director import plan_form
from bard.neural_critic import Listener
from bard.personal_composer import PersonalComposer, groove_bias, voice_bias


def model(scope="Full", reason="all", choice=1, strength=(100,) * 4):
    entry = dict(scope=scope, reason=reason, choice=choice, a=[0.9] * 8, b=[0.1] * 8)
    return PersonalComposer(Listener([], [entry]), strength)


def test_neutral():
    assert not model(choice=0).active
    assert not model(strength=(0,) * 4).active
    assert not PersonalComposer(Listener([]), [100] * 4).active
    with pytest.raises(ValueError):
        model(strength=[101] * 4)


def test_scope():
    p = model("Drop", "melody")
    assert not p.planning
    assert not any(p.section("Verse"))
    v = p.section("Drop")
    assert min(v[:2]) > 0 and not any(v[2:])
    assert voice_bias(v, 0, 6) > voice_bias(v, 0, 1)
    assert voice_bias(v, 1, 4) == 0


def test_rhythm_and_ensemble():
    v = model(strength=(0, 100, 100, 0)).section("Verse")
    assert groove_bias(v, "Verse", 1)[2] > groove_bias(v, "Verse", 2)[2]
    assert groove_bias(v, "Verse", 1)[0] > 0
    assert v[4] > 0 and voice_bias(v, 2, 2) > 0
    assert not v[0] and not v[6]


def test_form():
    templates = [
        [dict(name=name, bars=4) for name in names]
        for names in (["Verse", "Verse", "Drop", "Drop"], ["Verse", "Drop", "Verse", "Drop"])
    ]
    for choice, expected in ((1, 1), (-1, 0)):
        p = model(reason="form", choice=choice)
        assert plan_form(templates, "balanced", None, [], p)[1]["chosen"] == expected


def test_star_mapping():
    vector = np.zeros(24)
    vector[19:] = 1
    c = PersonalComposer(Listener([dict(vector=vector, stars=5)]), [70] * 4)
    assert c.active and c.planning
    assert all(0 < c.section("Chorus")[i] <= 0.7 for i in (0, 2, 8, 9, 6))
