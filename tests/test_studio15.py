import json
import shutil

import pytest
import torch

from bard.composer import VERSION, Composer
from bard.core import Note, Project, Track
from bard.live_phrase import captured
from trainer.adapt import adapt, corpus


def melody(file, step=1):
    notes = [Note(i * 240, i * 240 + 150, 60 + i * step, 90) for i in range(8)]
    Project(
        480, [Track("Arrangement", end=1920), Track("Lead", notes, end=1920, role="lead")]
    ).midi(file)


def test_corpus_split_and_mask(tmp_path):
    melody(tmp_path / "user.mid")
    shutil.copyfile(tmp_path / "user.mid", tmp_path / "duplicate.mid")
    (tmp_path / "bad.mid").write_bytes(b"invalid")
    sub = tmp_path / "sub"
    sub.mkdir()
    melody(sub / "second.MIDI", 2)
    train, val, report = corpus(tmp_path)
    assert len(train) == len(val) == 1
    assert len(report["skipped"]) == 2
    assert not (train[0][0] == val[0][0]).all()
    for _, mask in train + val:
        assert mask[:, 0].any() and not mask[:, 1:].any()


def test_single_midi_adaptation(tmp_path):
    melody(tmp_path / "user.mid")
    base = tmp_path / "base.pt"
    out = tmp_path / "composer.pt"
    weights = Composer().state_dict()
    torch.save(dict(version=VERSION, weights=weights, genres={}), base)
    adapt(tmp_path, base, out, 1, "cpu")
    report = json.loads(out.with_suffix(".json").read_text(encoding="utf8"))
    assert report["metric"] == "train_nll" and report["validation_windows"] == 0
    edited = torch.load(out, weights_only=True)["weights"]
    changed = [k for k in weights if not torch.equal(weights[k], edited[k])]
    assert changed and all(k.startswith("heads.0.") for k in changed)
    with pytest.raises(ValueError):
        adapt(tmp_path, base, base, 1, "cpu")


def test_capture_pickup_and_timing(tmp_path):
    file = tmp_path / "capture.txt"
    file.write_text("122\n2410 2730 65 92 1\n1944 2098 61 103 1\n")
    track = captured(file).tracks[1]
    assert track.end == 1920
    assert track.notes == [Note(24, 178, 61, 103, 1), Note(490, 810, 65, 92, 1)]
    for invalid in ["120\n", "0\n1 4 60 80 0\n", "120\n5 3 60 80 0\n"]:
        file.write_text(invalid)
        with pytest.raises(ValueError):
            captured(file)
