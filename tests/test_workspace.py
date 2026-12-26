import pytest
import torch

from bard.cpu import threads
from bard.model_library import BASES, active, choose


def test_profiles(monkeypatch):
    for name, n in [("eco", 1), ("balanced", 2), ("unknown", 2)]:
        monkeypatch.setenv("BARD_CPU", name)
        assert threads() == n


def test_selection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    for slot, base in BASES.items():
        state = {"weights": {"x": torch.ones(2)}, "version": 2}
        torch.save(state, tmp_path / "runs" / f"{base}.pt")
        name = slot + "-" + "a" * 32 + ".pt"
        torch.save(state, tmp_path / name)
        choose(tmp_path, slot, name)
    assert len(active(tmp_path)) == 3
    choose(tmp_path, "composer", "default")
    assert set(active(tmp_path)) == {"groove", "arranger"}
    before = (tmp_path / "active.json").read_bytes()
    with pytest.raises(ValueError):
        choose(tmp_path, "composer", "../test.pt")
    f = "composer-" + "f" * 32 + ".pt"
    for value in [torch.ones(1), torch.full((2,), float("nan"))]:
        torch.save({"weights": {"x": value}, "version": 2}, tmp_path / f)
        with pytest.raises(ValueError):
            choose(tmp_path, "composer", f)
    assert (tmp_path / "active.json").read_bytes() == before
