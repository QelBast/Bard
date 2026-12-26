import json
import struct

import numpy as np
import pytest

from bard.bridge import publish
from bard.core import Note, Project, Track
from bard.model_library import active
from bard.neural_critic import Listener
from bard.personal_composer import PersonalComposer
from trainer.library import curve, inspect
from trainer.library import publish as activate


def test_directions():
    p = PersonalComposer(Listener([]), [0] * 4, {"Full": [0.5] + [0] * 9, "Drop": [-1] + [0] * 9})
    assert p.active and not p.planning
    assert p.section("Drop")[0] == -1 and p.section("Verse")[0] == 0.5
    for value in ([1] * 9, [2] * 10, [np.nan] * 10):
        with pytest.raises(ValueError):
            PersonalComposer(Listener([]), [0] * 4, {"Full": value})


def test_snapshot(tmp_path):
    project = Project(480, [Track("Arrangement"), Track("Lead", notes=[Note(1, 122, 64, 85, 3)])])
    folder = publish(project, tmp_path, "a" * 32)
    assert (tmp_path / "current.txt").read_text() == folder.name
    for path in folder.glob("*.seq"):
        assert struct.unpack("<iiiiBBB", path.read_bytes()) == (1, 480, 1, 122, 64, 85, 3)
    assert len(list(folder.glob("*.mid"))) == 2


def test_dataset(tmp_path):
    path = tmp_path / "data.npz"
    good = np.zeros((4, 32, 4), dtype=np.int32)
    np.savez(path, train=good, validation=good, test=good)
    assert "4 / 4 / 4" in inspect("composer", path)
    np.savez(path, train=good + 99, validation=good, test=good)
    with pytest.raises(ValueError):
        inspect("composer", path)


def test_publication(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    library = tmp_path / "library"
    (job / "job.json").write_text(json.dumps(dict(model="composer", status="ready")))
    (job / "training.log").write_text("Epoch 1/2 val_nll=1.72\nEpoch 2/2 val_nll=1.53")
    assert curve(job) == [1.72, 1.53]
    (job / "composer.pt").write_bytes(b"test")
    with pytest.raises(ValueError):
        activate(job, library)
    (job / "preview-1").mkdir()
    (job / "preview-1" / "track.mid").touch()
    activate(job, library)
    assert active(library)["composer"].read_bytes() == b"test"
    (library / "active.json").write_text(json.dumps(dict(composer="../other.pt")))
    with pytest.raises(ValueError):
        active(library)
