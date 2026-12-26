"""Index locally supplied collections. No score downloads."""

import argparse
import csv
import json
from pathlib import Path

from .dataset import PROFILES, SPLITS


def collection(source, root):
    if source == "openscore":
        files = sorted(
            p
            for p in root.rglob("*")
            if p.suffix.lower() in {".mxl", ".musicxml", ".mid", ".midi"} and p.is_file()
        )
        if not files:
            raise ValueError("Export OpenScore .mscx to .mxl or MIDI first")
        for p in files:
            yield p, str(p.relative_to(root).with_suffix("")), "CC0-1.0", {}
        return
    path = root / ("info.csv" if source == "groove" else "PDMX.csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if source == "groove":
                split = {"valid": "validation", "val": "validation"}.get(r["split"], r["split"])
                if split not in SPLITS:
                    raise ValueError(f"Unknown Groove split: {split}")
                yield (
                    root / r["midi_filename"],
                    r["id"],
                    "CC-BY-4.0",
                    dict(
                        split=split,
                        style=r.get("style"),
                        drummer=r.get("drummer"),
                        attribution="Groove MIDI Dataset, Google LLC, https://magenta.tensorflow.org/datasets/groove",
                    ),
                )
            else:

                def flag(name):
                    return r.get(name, "").strip().lower() in {"true", "1"}

                if not flag("facet:all_valid") or not flag("facet:no_license_conflict"):
                    continue
                if "license_conflict" in r and r["license_conflict"].strip().lower() not in {
                    "false",
                    "0",
                }:
                    continue
                score = r.get("mxl") or r.get("mxl_output") or r.get("mid") or r.get("mid_output")
                if not score:
                    raise ValueError("Missing PDMX score path")
                yield (
                    root / score,
                    r.get("best_path") or score,
                    r.get("license") or "PDMX public domain label",
                    {},
                )


def index(source, root, out, profile, approved=False):
    root = Path(root).resolve(strict=True)
    records = []
    for p, work, license_name, extra in collection(source, root):
        path = p.resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or not work.strip():
            raise ValueError(f"Invalid source item: {p}")
        records.append(
            dict(
                path=path.as_posix(),
                source=source,
                work_id=f"{source}:{work}",
                license=license_name,
                approved=approved,
                profiles=[profile],
                **extra,
            )
        )
    if not records:
        raise ValueError("No eligible records. Check CSV version and filters.")
    with Path(out).open("x", encoding="utf8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["openscore", "pdmx", "groove"])
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument(
        "--approved",
        action="store_true",
        help="All selected works have been reviewed for this profile",
    )
    print(index(**vars(parser.parse_args())))
