import json

import pytest
import torch

from bard.composer import VERSION, Composer
from bard.core import Note, Project, Track
from bard.groove import Groove
from bard.session_player import session
from trainer.adapter import export, merge
from trainer.library import publish


def test_style_blend(tmp_path):
    base = tmp_path / "base.pt"
    folder = tmp_path / "train"
    folder.mkdir()
    weights = Composer().state_dict()
    state = dict(version=VERSION, weights=weights, genres={})
    torch.save(state, base)
    weights["heads.0.0.bias"].add_(0.25)
    full = folder / "composer.pt"
    torch.save(state, full)
    style = folder / "composer.style.pt"
    export(base, full, style)
    assert style.stat().st_size < full.stat().st_size
    (folder / "job.json").write_text(json.dumps(dict(model="composer", status="ready")))
    (folder / "preview-1").mkdir()
    (folder / "preview-1/track.mid").touch()
    library = tmp_path / "library"
    for amount in (0, 0.5, 1):
        model = publish(folder, library, amount, base)
        merged = torch.load(library / model, weights_only=True)["weights"]
        torch.testing.assert_close(
            merged["heads.0.0.bias"], weights["heads.0.0.bias"] - 0.25 * (1 - amount)
        )
        assert torch.equal(weights["gru.weight_ih_l0"], merged["gru.weight_ih_l0"])
    with pytest.raises(ValueError):
        merge(full, style, 1, tmp_path / "wrong.pt")


def test_session_parts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    torch.save(
        dict(version=VERSION, weights=Composer().state_dict(), genres={"dnb": {}}),
        "runs/composer-v4.pt",
    )
    torch.save(dict(weights=Groove().state_dict()), "runs/groove-v1.pt")
    song = Project(
        480,
        [
            Track("Arrangement", end=11520),
            Track("Lead", [Note(0, 4200, 72, 80)], role="lead"),
            Track("Empty", end=11520),
        ],
    )
    for role in ["lead", "bass", "counter", "inner", "pad", "chords", "arp", "drums", "kick"]:
        song.tracks[2] = Track(role, role="drums" if role == "kick" else role, end=11520)
        takes = session(song, 2, 1920, 11520, 16, "dnb", tmp_path)["parts"][0]["variants"]
        assert len(takes) == 3 and not song.tracks[2].notes
        for take in takes:
            assert take["notes"]
            for record in take["notes"]:
                n = Note(**record)
                assert 1920 <= n.start < n.end <= 11520
                if role == "kick":
                    assert n.pitch == 36 and n.channel == 9
    with pytest.raises(ValueError):
        session(song, 1, 1920, 11520, 16, "dnb", tmp_path)
    with pytest.raises(ValueError):
        session(song, 2, 120, 11520, 16, "dnb", tmp_path)
