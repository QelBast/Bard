"""Research-only four-part corpus from local music21. No remote corpus lookup."""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .dataset import build, digest, fingerprint
from .score import ET, _xml, read_score


def extract(args):
    p, title, out = args
    x = ET.fromstring(_xml(p))
    if (
        len(x.findall("part")) != 4
        or x.find(".//rights") is not None
        or x.find(".//source") is not None
    ):
        return None
    if any(
        (t.findtext("beats"), t.findtext("beat-type")) != ("4", "4") for t in x.findall(".//time")
    ):
        return None
    ends = []
    project = read_score(p, skip_grace=True, phrase_ends=ends)
    if not ends or any(not t.notes for t in project.tracks[1:]):
        return None
    top = project.tracks[1].notes
    signature = digest(
        str([(n.pitch - top[0].pitch, round(24 * n.start / project.ppq)) for n in top]).encode()
    )
    path = out / p.with_suffix(".bard").name
    project.save(path)
    return dict(
        path=path.name,
        original=p.name,
        title=title,
        original_sha256=digest(p.read_bytes()),
        license="music21 bundled encoding; local research only",
        profiles=["research"],
        approved=True,
        source="music21 Bach chorales",
        source_url="https://music21.org/music21docs/about/about.html",
        melody=signature,
        exact=fingerprint(project),
        phrase_ends=sorted(set(round(float(v) * 4) for v in ends)),
    )


def split(records):
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in records:
        title = re.sub(r"[^a-z0-9]", "", r["title"].casefold())
        r["group"] = "title:" + title
        for key in (r["melody"], r["exact"]):
            parent[find(key)] = find(r["group"])
    for r in records:
        r["work_id"] = "chorale/" + find(r.pop("group"))
        bucket = int(digest(r["work_id"].encode())[:8], 16) % 10
        r["split"] = ["validation", "test"][bucket] if bucket < 2 else "train"


def main():
    import music21
    from music21.corpus.chorales import ChoraleListRKBWV

    parser = argparse.ArgumentParser()
    parser.add_argument("quartets", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    catalog = ChoraleListRKBWV().byBWV
    root = Path(music21.__file__).parent / "corpus" / "bach"
    items = [
        (p, catalog[p.stem[3:]]["title"], a.out)
        for p in sorted(root.glob("bwv*.mxl"))
        if p.stem[3:] in catalog
    ]
    a.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(extract, items) if r]
    split(rows)
    print("Chorales:", len(rows), flush=True)
    import os

    for r in json.loads((a.quartets / "manifest.json").read_text()):
        r["path"] = os.path.relpath(a.quartets / r["path"], a.out)
        rows.append(r)
    manifest = a.out / "manifest.json"
    manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    print(build(manifest, a.out / "dataset", profile="research")["counts"])


if __name__ == "__main__":
    main()
