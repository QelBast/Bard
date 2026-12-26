import pytest
import torch

from bard.composer import Composer
from bard.core import Note, Project, Track
from bard.dynamics import BAR, shape
from trainer.adapter import export
from trainer.auto_mix import fit


def test_arrangement_profiles_and_transitions():
    sections = [dict(name="Verse", first_bar=1, bars=8), dict(name="Drop", first_bar=9, bars=4)]
    notes = [Note(i * BAR, i * BAR + 240, 72, 80) for i in range(12)]
    song = Project(
        480,
        [
            Track("Arrangement", end=12 * BAR),
            Track("Lead", notes, role="lead"),
            Track("Counter", notes, role="counter"),
            Track("Bass", [Note(8 * BAR - 240, 8 * BAR - 20, 42, 80)], role="bass"),
        ],
    )
    curves = []
    for mode in ("climb", "dialogue", "waves"):
        out, arc = shape(song, sections, mode, 0.57)
        curves.append([b["energy"] for b in arc["bars"]])
        assert arc["peak_bar"] == 9 and arc["bars"][7]["transition"]
        assert out.tracks[1].notes == notes
        assert not out.tracks[3].notes and song.tracks[3].notes
        assert out.tracks[2].notes[0].start == 2 * BAR
    assert len(set(map(tuple, curves))) == 3


def test_auto_mix_cpu(tmp_path):
    base = tmp_path / "base.pt"
    w = Composer().state_dict()
    torch.save({"weights": w}, base)
    styles = []
    for i, value in enumerate([-2.0, 2.0]):
        w["heads.0.2.bias"][0] = value
        path = tmp_path / f"{i}.pt"
        torch.save({"weights": w}, tmp_path / "model.pt")
        export(base, tmp_path / "model.pt", path)
        styles.append(path)
    ref = tmp_path / "ref.mid"
    notes = [Note(240 * i, 240 * i + 120, 64 + i, 78) for i in range(6)]
    Project(480, [Track("Arrangement", end=BAR), Track("Lead", notes, role="lead", end=BAR)]).midi(
        ref
    )
    report = fit(ref, styles, 1.0, base)
    assert report["tested"] == 11 and report["after"] <= report["before"]
    assert sum(report["weights"]) == 100
    with pytest.raises(ValueError):
        fit(ref, styles, 0, base)
