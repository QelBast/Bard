"""Read only published metadata. No sound files or MIDI are requested or saved."""

import ast
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

MTG = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/cafd8e20c265ed84f1e61f1c875327971f43a62f/data/"
URLS = {
    "jamendo": MTG + "autotagging_genre.tsv",
    "raw": MTG + "raw.tsv",
    "giantsteps": "https://raw.githubusercontent.com/GiantSteps/giantsteps-key-dataset/6bcd492c825ac9b8597bc650a5f6fd18b6c43d2b/sources.xlsx",
    "fsld": "https://zenodo.org/records/3967852/files/annotations.zip",
    "phonk": "https://huggingface.co/datasets/TakeWhatsYours/Phonk_music/resolve/6486abfa34a4846bf1b617b702933418173161ca/Phonk_with_Genre.csv",
}
TARGETS = ["dubstep", "brostep", "brazilian-phonk", "riddim", "melodic-dubstep"]


def norm(tag):
    return re.sub(r"[^a-z0-9]", "", tag.lower())


def stats(rows):
    result = {}
    for target in TARGETS:
        selected = [row for row in rows if norm(target) in row[2]]
        result[target] = dict(
            rows=len(selected),
            ids=len({r[0] for r in selected}),
            artists=len({r[1] for r in selected if r[1]}),
        )
    return dict(
        total=len(rows),
        unique=len({r[0] for r in rows}),
        exact=result,
        related=Counter(
            t
            for _, _, tags in rows
            for t in tags
            if re.search("phonk|brostep|riddim|dubstep|bailefunk|brazilianfunk|funkcarioca", t)
        ),
    )


def analyze(name):
    with urlopen(URLS[name], timeout=40) as stream:
        blob = stream.read(16 * 1024 * 1024)
    assert len(blob) < 16 * 1024 * 1024
    rows = []
    extra = {}
    if name in ("jamendo", "raw"):
        for line in blob.decode("utf8").splitlines()[1:]:
            fields = line.split("\t")
            rows.append(
                (
                    fields[0],
                    fields[1],
                    {norm(t[8:]) for t in fields[5:] if t.startswith("genre---")},
                )
            )
        dub = [artist for _, artist, tags in rows if "dubstep" in tags]
        extra["dubstep_top10_rows"] = sum(n for _, n in Counter(dub).most_common(10))
    elif name == "giantsteps":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            strings = ["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
            for line in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row"):
                cells = {}
                for c in line.findall("{*}c"):
                    v = c.findtext("{*}v")
                    if v is not None:
                        cells[c.get("r")[0]] = strings[int(v)] if c.get("t") == "s" else v
                if cells.get("E") and cells["E"] != "SUBGENRE":
                    rows.append((line.get("r"), None, {norm(cells["E"])}))
            extra["subgenres"] = Counter(t for _, _, tags in rows for t in tags)
    elif name == "fsld":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for key in z.namelist():
                if not re.fullmatch(r"annotations/[^/]+/sound-\d+.json", key):
                    continue
                item = json.loads(z.read(key))
                if item.get("discard") or item.get("save_for_later"):
                    continue
                rows.append((Path(key).stem, None, {norm(x) for x in item.get("genres", []) or []}))
        extra["top_labels"] = dict(Counter(t for _, _, tags in rows for t in tags).most_common(15))
    else:
        bad = 0
        tempos = []
        for line in csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))):
            try:
                genres = ast.literal_eval(line["genre"])
                if not isinstance(genres, list):
                    raise ValueError
            except (ValueError, SyntaxError):
                bad += 1
                genres = []
            if "phonkbrasileiro" in {norm(t) for t in genres}:
                tempos.append(float(line["bpm"]))
            rows.append(
                ((line["artist"], line["track"]), line["artist"], {norm(t) for t in genres})
            )
        extra["invalid_genres"] = bad
        selected = [r for r in rows if "phonkbrasileiro" in r[2]]
        extra["phonk_br"] = {
            "rows": len(selected),
            "artist_track": len({r[0] for r in selected}),
            "artist_strings": len({r[1] for r in selected}),
            "tags": Counter(tag for _, _, tags in selected for tag in tags),
            "bpm_sorted": sorted(tempos),
        }
    return name, dict(
        url=URLS[name], sha256=hashlib.sha256(blob).hexdigest(), **stats(rows), **extra
    )


def local():
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf8"))

    rave = read("data/sections/segments.json")
    return dict(
        sections=Counter(r["genre"] for r in rave),
        composer=Counter(r["source"] for r in read("data/composer-v4/manifest.json")),
        arrangement=Counter(r["split"] for r in read("runs/arrangement-v2-final.json")["files"]),
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        results = dict(pool.map(analyze, URLS))
    results["local"] = local()
    Path(sys.argv[1]).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for key, r in results.items():
        if key != "local":
            print(
                key,
                r["total"],
                r["unique"],
                str(r["related"])[:500],
                r.get("invalid_genres"),
                r.get("subgenres", ""),
            )
