import json

import pytest
import torch

from bard.composer import VERSION, Composer
from bard.core import Note, Project, Track
from bard.groove import Groove
from bard.session_player import session
from trainer.adapter import export
from trainer.library import publish


def test_blend_strength_and_failure(tmp_path):
    base = tmp_path / "base.pt"
    key = "heads.0.0.bias"
    weights = {key: torch.tensor([2.0])}
    torch.save(dict(weights=weights), base)
    folders = []
    for i in [1, 3]:
        folder = tmp_path / str(i)
        folders.append(folder)
        (folder / "preview-a").mkdir(parents=True)
        (folder / "preview-a/track.mid").touch()
        (folder / "job.json").write_text(json.dumps(dict(model="composer", status="ready")))
        model = folder / "composer.pt"
        torch.save(dict(weights={key: weights[key] + i}), model)
        export(base, model, folder / "composer.style.pt")
    a, b = folders
    lib = tmp_path / "models"
    name = publish(a, lib, 0.75, base, [(a, 60), (b, 40)])
    edited = torch.load(lib / name, weights_only=True)["weights"][key]
    torch.testing.assert_close(edited, torch.tensor([2 + 0.75 * (0.6 + 0.4 * 3)]))
    for mix in [[(a, 0), (b, 0)], [(a, 50), (a, 50)], [(a, -1), (b, 20)]]:
        with pytest.raises(ValueError):
            publish(a, lib, 0.75, base, mix)
        assert json.loads((lib / "active.json").read_text())["composer"] == name


def test_ensemble_shared_rhythm_and_anchor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    torch.save(
        dict(version=VERSION, weights=Composer().state_dict(), genres={"dnb": {}}),
        "runs/composer-v4.pt",
    )
    torch.save(dict(weights=Groove().state_dict()), "runs/groove-v1.pt")
    song = Project(
        480, [Track("Arrangement", end=7680), Track("Lead", [Note(0, 480, 72, 80)], role="lead")]
    )

    def generate():
        return session(song, 1, 0, 7680, 42, "dnb", tmp_path, ensemble=True)["parts"]

    with pytest.raises(ValueError):
        generate()
    song.tracks.extend(
        [Track("Bass", role="bass"), Track("Kick", role="drums"), Track("Counter", role="counter")]
    )
    parts = generate()
    assert [p["index"] for p in parts] == [4, 2, 3]
    assert all(not t.notes for t in song.tracks[2:])
    assert len(parts[0]["variants"]) == 3
    for bass, kick in zip(parts[1]["variants"], parts[2]["variants"], strict=True):
        beats = {n["start"] for n in kick["notes"] if n["start"] % 480 == 0}
        assert beats <= {n["start"] for n in bass["notes"]}
    song.tracks[2].notes = [Note(100, 2000, 44, 90)]
    with pytest.raises(ValueError):
        session(song, 1, 0, 1920, 42, "dnb", tmp_path, ensemble=True)
