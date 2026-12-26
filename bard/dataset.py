"""Manifest -> auditable, streaming JSONL splits. Files are never downloaded."""

import contextlib
import json
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .core import read
from .tokens import GRID, ROLES, VOCAB, encode, example

SPLITS = ("train", "validation", "test")
PROFILES = ("core", "personal", "research")
TASKS = ("track", "span", "multi", "continue", "compose", "rhythm")


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(project):
    # Whole project, invariant to PPQ, track order and global pitched transposition.
    notes = [n for t in project.tracks for n in t.notes]
    if not notes:
        raise ValueError("No notes")
    low = min((n.pitch for n in notes if n.channel != 9), default=0)
    rows = sorted(
        (
            Fraction(n.start, project.ppq),
            Fraction(n.end, project.ppq),
            n.channel == 9,
            n.pitch if n.channel == 9 else n.pitch - low,
        )
        for n in notes
    )
    return digest(repr(rows).encode())


def windows(project, width, rng):
    bars = project.bars()
    tracks = [i for i, t in enumerate(project.tracks) if t.notes]
    by_bar = defaultdict(list)
    for event in encode(project, bars):
        by_bar[event.bar].append(event)
    held = []
    for first in range(0, len(bars) - 1, width):
        last = min(len(bars) - 1, first + width)
        indices = range(first, last)
        events = [e for b in indices for e in by_bar[b]]
        events = held + events
        held = [e for e in events if e.decode(bars, project.ppq).end > bars[last]]
        if not any(e.bar >= first for e in events):
            continue
        target = rng.choice(tracks)
        start = rng.randrange(first, last)
        span = range(start, min(start + rng.randint(1, 4), last))

        def mask(bs, ts):
            return {(b, t) for b in bs for t in ts}

        tasks = {
            "track": mask(indices, [target]),
            "span": mask(span, [target]),
            "compose": mask(indices, tracks),
            "rhythm": mask(indices, [target]),
        }
        if last - first >= 2:
            tasks["continue"] = mask(range(first + (last - first) // 2, last), tracks)
        if len(tracks) >= 3:
            tasks["multi"] = mask(indices, rng.sample(tracks, 2))
        for task, hidden in tasks.items():
            x, y = example(project, bars, events, first, last, hidden, task == "rhythm")
            yield dict(task=task, start_bar=first, bars=last - first, context=x, target=y)


def build(manifest, out, profile="core", width=4, seed=1, budget=2048):
    manifest, out = Path(manifest), Path(out)
    if profile not in PROFILES or not 1 <= width <= 16 or budget < 1:
        raise ValueError("Invalid pipeline settings")
    items = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list):
        raise ValueError("Expected JSON array")

    audit = []
    groups = {}
    owners = {}
    seen = set()
    # Validate group assignments before emitting any windows.
    for entry in items:
        record = dict(entry)
        audit.append(record)
        if (
            entry.get("approved") is not True
            or not isinstance(entry.get("profiles"), list)
            or profile not in entry["profiles"]
        ):
            record["status"] = "not_approved"
            continue
        for field in ("path", "work_id", "source", "license"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"Missing {field}")
        work = entry["work_id"]
        if "split" in entry:
            if (
                entry["split"] not in SPLITS
                or groups.setdefault(work, entry["split"]) != entry["split"]
            ):
                raise ValueError(f"Conflicting split: {work}")
        record["status"] = "pending"

    # Reserve official evaluation items before removing cross-source duplicates.
    def priority(record):
        split = groups.get(record.get("work_id"))
        return {"test": 0, "validation": 1}.get(split, 2)

    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()

    with contextlib.ExitStack() as stack:
        streams = {
            s: stack.enter_context((out / f"{s}.jsonl").open("w", encoding="utf8")) for s in SPLITS
        }
        for record in sorted(audit, key=priority):
            if record["status"] != "pending":
                continue
            work = record["work_id"]
            bucket = int(digest(f"{seed}:{work}".encode())[:8], 16) % 100
            split = groups.setdefault(
                work, "train" if bucket < 90 else "validation" if bucket < 95 else "test"
            )
            record["split"] = split
            path = manifest.parent / record["path"]
            try:
                record["sha256"] = digest(path.read_bytes())
                p = read(path)
                if record["source"] == "groove":
                    from dataclasses import replace

                    for track in p.tracks:
                        if track.notes:
                            track.role = "drums"
                            track.notes = [replace(note, channel=9) for note in track.notes]
                for index, role in record.get("roles", {}).items():
                    if role not in ROLES or not 0 <= int(index) < len(p.tracks):
                        raise ValueError("Invalid track role")
                    p.tracks[int(index)].role = role
                key = fingerprint(p)
                record.update(
                    fingerprint=key,
                    notes=sum(len(t.notes) for t in p.tracks),
                    tracks=sum(bool(t.notes) for t in p.tracks),
                    ppq=p.ppq,
                )
                if key in seen:
                    record["status"] = "duplicate"
                    record["duplicate_of"] = owners[key]
                    continue
                rng = random.Random(f"{seed}:{work}")
                # Stage per file so a malformed last window cannot leave partial data.

                local = Counter()
                skipped = 0
                with tempfile.TemporaryFile(mode="w+", encoding="utf8") as tmp:
                    for sample in windows(p, width, rng):
                        if len(sample["context"]) + len(sample["target"]) > budget:
                            skipped += 1
                            continue
                        local[sample["task"]] += 1
                        tmp.write(
                            json.dumps(dict(work_id=work, **sample), separators=(",", ":")) + "\n"
                        )
                    record["over_budget"] = skipped
                    if not local:
                        raise ValueError("No windows within budget")
                    tmp.seek(0)

                    shutil.copyfileobj(tmp, streams[split])
                counts.update({f"{split}/{k}": v for k, v in local.items()})
                seen.add(key)
                owners[key] = work
                record.update(status="accepted", examples=sum(local.values()))
            except OSError as exc:
                if not isinstance(exc, FileNotFoundError):
                    raise
                record.update(status="rejected", reason=str(exc))
            except Exception as exc:
                record.update(status="rejected", reason=f"{type(exc).__name__}: {exc}")
    report = dict(
        version=1,
        grid=GRID,
        vocab=VOCAB,
        roles=ROLES,
        seed=seed,
        profile=profile,
        width=width,
        budget=budget,
        counts=dict(counts),
        files=audit,
    )
    (out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return report


def batches(path, size=8):
    """Yield padded numpy int64 context/target with True for valid rows."""
    from itertools import islice

    import numpy as np

    if size < 1:
        raise ValueError("Invalid batch size")
    with Path(path).open(encoding="utf8") as f:
        while samples := list(islice(map(json.loads, f), size)):
            batch = {}
            for k in ("context", "target"):
                data = np.zeros(
                    (len(samples), max(len(s[k]) for s in samples), len(VOCAB)), dtype=np.int64
                )
                for i, s in enumerate(samples):
                    data[i, : len(s[k])] = s[k]
                batch[k] = data
                batch[k + "_valid"] = data[:, :, 0] != 0
            yield batch
