import numpy as np
import pytest

from bard.core import Project, read_midi
from trainer import stem44 as st
from trainer.main import Job


def test_bass_needs_second_attack():
    x = np.zeros(st.RATE)
    notes = [(0, 1, 38, 92)]
    assert list(st.attacks(notes, x, [0.5])) == notes
    x[st.RATE // 2 :] = 0.6
    assert list(st.attacks(notes, x, [0.5])) == [(0, 0.5, 38, 92), (0.5, 1, 38, 92)]


def test_synchronized_export(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "audio", lambda p: np.ones(st.RATE * 4))
    monkeypatch.setattr(st, "energy", lambda p: 0.01 if p.stem == "vocals" else 0.4)
    monkeypatch.setattr(st, "percussion", lambda x, s: [(0.5, 0.55, 36, 90), (0.5, 0.55, 42, 85)])
    predictions = iter([[(0.5, 1, 38, 96)], [(0.51, 1, 38, 88), (0.5, 1, 72, 95)]])
    monkeypatch.setattr(st, "pitched", lambda x, t: next(predictions))
    project, details = st.assemble(tmp_path / "test.wav", tmp_path, 120)
    assert details["skipped"] == ["vocals"]
    assert [n.pitch for t in project.tracks for n in t.notes] == [36, 42, 38, 72]
    folder = tmp_path / "out"
    st.export(project, folder)
    assert Project.load(folder / "track.bard") == project
    assert {p.stem for p in folder.glob("*.mid")} == {"Kick", "Hi-Hat", "Bass", "Lead", "track"}
    for p in folder.glob("*.mid"):
        song = read_midi(p)
        assert song.tracks[0].events[0]["tempo"] == 500000
        assert {n.start for t in song.tracks for n in t.notes} == {480}
        assert len({t.end for t in song.tracks}) == 1
    with pytest.raises(FileExistsError):
        st.export(project, folder)


def test_silence_and_invalid_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "audio", lambda p: np.zeros(st.RATE * 4))
    monkeypatch.setattr(st, "energy", lambda p: 0)
    with pytest.raises(ValueError, match="нот"):
        st.assemble(tmp_path, tmp_path, 120)
    with pytest.raises(ValueError, match="BPM"):
        st.assemble(tmp_path, tmp_path, 300)
    with pytest.raises(ValueError, match="CUDA"):
        Job("stem44", "cpu", 1, tmp_path)
