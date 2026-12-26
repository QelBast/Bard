import json

import pytest
import torch

from bard.core import Note, Project, Track
from bard.model_library import active
from bard.portable import install, pack
from bard.producer import BAR, inspect, produce


def test_producer_preserves_theme_and_scope():
    meta = Track(
        "Arrangement", end=12 * BAR, events=[dict(type="marker", time=4 * BAR, text="Drop")]
    )
    line = [Note(i * 240, i * 240 + 180, 60 + i % 4, 82) for i in range(96)]
    song = Project(480, [meta, Track("Lead", line, role="lead"), Track("Bass", line, role="bass")])
    t = inspect(song)[0]
    assert (t["first"], t["last"], t["boundary"]) == (3, 6, 5)
    plans = produce(song, 2 * BAR, 6 * BAR, 5)["parts"]
    assert [p["index"] for p in plans] == [2]
    assert len(plans[0]["variants"]) == 3
    for v in plans[0]["variants"]:
        assert all(2 * BAR <= n["start"] < n["end"] <= 6 * BAR for n in v["notes"])
    assert all(n.velocity == 82 for n in line)
    meta.events = []
    assert inspect(song)[0]["boundary"] == 9
    with pytest.raises(ValueError):
        produce(song, 0, BAR, 10)


def test_portable_roundtrip_and_corruption(tmp_path):
    base = tmp_path / "base.pt"
    model = tmp_path / "composer.pt"
    style = tmp_path / "demo.bardstyle"
    lib = tmp_path / "library"
    lib.mkdir()
    groove = "groove-" + "a" * 32 + ".pt"
    (lib / "active.json").write_text(json.dumps({"groove": groove}))
    (lib / groove).touch()
    weights = {"gru": torch.zeros(10), "heads.0.weight": torch.zeros((4, 3))}
    state = dict(version=4, weights=weights)
    torch.save(state, base)
    weights["heads.0.weight"] += 0.3
    torch.save(state, model)
    pack(model, style, base)
    install(style, lib, base)
    before = active(lib)
    result = torch.load(before["composer"], weights_only=True)["weights"]
    for k, v in weights.items():
        assert torch.equal(result[k], v)
    with pytest.raises(ValueError):
        install(style, lib, model)
    style.write_bytes(style.read_bytes()[:-1])
    with pytest.raises(ValueError):
        install(style, lib, base)
    assert active(lib) == before
    install(None, lib, base)
    assert active(lib) == {"groove": lib / groove}


def test_export_rejects_changed_recurrent_weights(tmp_path):
    original = tmp_path / "original.pt"
    other = tmp_path / "other.pt"
    for i, file in enumerate([original, other]):
        torch.save(dict(version=4, weights={"gru": torch.tensor([i])}), file)
    with pytest.raises(ValueError):
        pack(other, tmp_path / "bad.bardstyle", original)
