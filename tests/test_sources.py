import json

from bard.dataset import build
from bard.sources import index
from checks.soundcraft import fixture


def test_sources(tmp_path):
    (tmp_path / "a.mid").write_bytes(fixture())
    (tmp_path / "info.csv").write_text("id,midi_filename,split\n1,a.mid,validation\n")
    manifest = tmp_path / "groove.json"
    index("groove", tmp_path, manifest, "research", True)
    report = build(manifest, tmp_path / "result", profile="research")
    assert report["counts"]["validation/track"] == 1
    assert index("openscore", tmp_path, tmp_path / "scores.json", "core") == 1
    (tmp_path / "PDMX.csv").write_text(
        "mxl,facet:all_valid,facet:no_license_conflict,license_conflict\na.mid,True,True,False\nb.mid,True,True,True\nc.mid,False,True,False\n"
    )
    dest = tmp_path / "pd.json"
    assert index("pdmx", tmp_path, dest, "core") == 1
    assert not json.loads(dest.read_text())[0]["approved"]
