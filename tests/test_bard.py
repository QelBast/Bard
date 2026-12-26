import json
from zipfile import ZipFile

import mido
import pytest

from bard.core import Note, Project, Track, read
from bard.dataset import batches, build
from bard.tokens import MASK, NOTE, ONSET, VOCAB, encode, example
from checks.soundcraft import fixture


def sample(ppq=480):
    return Project(
        ppq,
        [
            Track(
                "Темп",
                events=[
                    dict(type="set_tempo", time=0, tempo=600000),
                    dict(type="time_signature", time=4 * ppq, numerator=3, denominator=4),
                ],
            ),
            Track(
                "A",
                [Note(0, ppq, 40, 80), Note(4 * ppq - max(1, ppq // 480), 5 * ppq, 47, 62)],
                [dict(type="control_change", time=2, control=64, value=127, channel=0)],
            ),
            Track(
                "B",
                [Note(0, 2 * ppq, 60, 71, 1), Note(4 * ppq, 6 * ppq, 64, 70, 1)],
                [dict(type="program_change", time=0, channel=1, program=33)],
            ),
            Track("Drums", [Note(3 * ppq, 4 * ppq, 36, 100, 9)]),
        ],
    )


def test_midi(tmp_path):
    mid = tmp_path / "test.mid"
    mid.write_bytes(fixture())
    p = read(mid)
    p.midi(mid)
    assert read(mid) == p
    sample().midi(mid)
    p = read(mid)
    assert p.bars() == [0, 1920, 3360]
    assert p.tracks[0].name == "Темп"
    assert p.tracks[1].events[0]["control"] == 64
    path = tmp_path / "a.bard"
    p.save(path)
    assert read(path) == p
    read(path).midi(mid)
    assert read(mid) == p


def test_type_zero(tmp_path):
    mid = mido.MidiFile(type=0)
    tr = mid.add_track()
    for ch in (0, 1):
        tr.append(mido.Message("note_on", channel=ch, note=61, velocity=40))
    for ch in (0, 1):
        tr.append(mido.Message("note_on", channel=ch, note=61, velocity=0, time=100))
    path = tmp_path / "zero.mid"
    mid.save(path)
    assert [n.end for t in read(path).tracks for n in t.notes] == [100, 200]
    tr.pop()
    mid.save(path)
    with pytest.raises(ValueError, match="Unclosed"):
        read(path)


@pytest.mark.parametrize("ppq", [96, 100, 480, 960])
def test_tokens(ppq):
    p = sample(ppq)
    bars = p.bars()
    events = list(encode(p, bars))
    assert [e.decode(bars, ppq) for e in events] == [n for t in p.tracks for n in t.notes]
    assert events[1].bar == 0 and events[1].position == 96
    assert events[-1].instrument == 128
    assert events[2].instrument == 33
    hidden = {(0, 1)}
    x, y = example(p, bars, events, 0, 2, hidden)
    assert sum(r[0] == MASK for r in x) == 1
    assert not any(r[0] == ONSET for r in x)
    assert sum(r[0] == NOTE for r in y) == 2
    p.tracks[1].notes = [Note(11, 25, 45, 120)]
    changed = list(encode(p, bars))
    x2, y2 = example(p, bars, changed, 0, 2, hidden)
    assert x == x2 and y != y2
    assert any(r[0] == ONSET for r in example(p, bars, changed, 0, 2, hidden, True)[0])


XML = """<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Test</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>3</divisions>
<time><beats>2</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><tie type="start"/></note>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration><tie type="stop"/></note>
</measure></part></score-partwise>"""


@pytest.mark.parametrize("ext", ["musicxml", "mxl"])
def test_xml(tmp_path, ext):
    path = tmp_path / ("test." + ext)
    if ext == "mxl":
        with ZipFile(path, "w") as z:
            z.writestr(
                "META-INF/container.xml",
                '<container><rootfiles><rootfile full-path="s.xml"/></rootfiles></container>',
            )
            z.writestr("s.xml", XML)
    else:
        path.write_text(XML)
    p = read(path)
    assert p.bars() == [0, 960]
    (n,) = p.tracks[1].notes
    assert n.end == 960 and n.pitch == 60
    p.midi(tmp_path / "test.mid")
    assert read(tmp_path / "test.mid").bars() == p.bars()


def test_pipeline(tmp_path):
    p = sample()
    p.midi(tmp_path / "a.mid")
    entry = dict(
        path="a.mid",
        source="test",
        work_id="one",
        approved=True,
        profiles=["core"],
        license="fixture",
        split="train",
    )
    entries = [entry, entry, dict(entry, approved=False), dict(entry, path="none.mid")]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    out = tmp_path / "run"
    report = build(manifest, out)
    assert [r["status"] for r in report["files"]] == [
        "accepted",
        "duplicate",
        "not_approved",
        "rejected",
    ]
    assert len(report["counts"]) == 6
    batch = next(batches(out / "train.jsonl"))
    assert batch["target"].shape[0] == 6 and batch["context"].shape[2] == len(VOCAB)
    assert batch["target_valid"].all(axis=1).any()
    assert not (out / "test.jsonl").read_text()
    build(manifest, tmp_path / "again")
    assert (out / "train.jsonl").read_bytes() == (tmp_path / "again/train.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        build(manifest, out)
    manifest.write_text(json.dumps([entry, dict(entry, split="test")]))
    with pytest.raises(ValueError, match="Conflicting"):
        build(manifest, tmp_path / "bad")


def test_notation_export(tmp_path):
    from bard.score import write_score

    src = tmp_path / "a.xml"
    src.write_text(XML)
    path = tmp_path / "b.musicxml"
    write_score(read(src), path)
    assert read(path).tracks[1].notes[0].pitch == 60


def test_carry_and_roles(tmp_path):
    from bard.tokens import CARRY, FIELDS, ROLES

    p = sample()
    p.tracks[2].role = "bass"
    p.save(tmp_path / "demo.bard")
    manifest = tmp_path / "manifest.json"
    entry = dict(
        path="demo.bard",
        source="test",
        license="original",
        approved=True,
        profiles=["core"],
        work_id="one",
        split="train",
    )
    manifest.write_text(json.dumps([entry]))
    build(manifest, tmp_path / "out", width=1)
    examples = [
        json.loads(line) for line in (tmp_path / "out/train.jsonl").read_text().splitlines()
    ]
    ex = next(s for s in examples if s["start_bar"] == 1 and s["task"] == "compose")
    assert any(r[0] == CARRY for r in ex["context"])
    assert any(r[FIELDS.index("role")] == ROLES.index("bass") + 1 for r in ex["context"])


def test_transposed_duplicate(tmp_path):
    sample().midi(tmp_path / "train.mid")
    p = sample(960)
    from dataclasses import replace

    for t in p.tracks:
        t.notes = [replace(n, pitch=n.pitch + 1) if n.channel != 9 else n for n in t.notes]
    p.midi(tmp_path / "eval.mid")
    entry = dict(
        path="train.mid",
        source="fixture",
        license="original",
        approved=True,
        profiles=["core"],
        work_id="train",
        split="train",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([entry, dict(entry, path="eval.mid", work_id="eval", split="test")])
    )
    report = build(manifest, tmp_path / "out")
    assert report["files"][0]["status"] == "duplicate"
    assert not (tmp_path / "out/train.jsonl").read_bytes()


def test_decode_tensor():
    from bard.tokens import decode_notes

    p = sample()
    bars = p.bars()
    events = list(encode(p, bars))
    _, y = example(p, bars, events, 0, 2, {(0, 1), (1, 2)})
    assert decode_notes(y, bars, 0, 480) == [(1, n) for n in p.tracks[1].notes] + [
        (2, p.tracks[2].notes[1])
    ]


def test_budget(tmp_path):
    sample().midi(tmp_path / "a.mid")
    entry = dict(
        path="a.mid",
        source="test",
        work_id="one",
        approved=True,
        profiles=["core"],
        license="fixture",
        split="train",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([entry]))
    r = build(manifest, tmp_path / "run", budget=2)
    assert r["files"][0]["over_budget"] == 6
    assert not r["counts"]


def test_small_residual_keeps_bar():
    from bard.tokens import decode_notes

    p = Project(960, [Track("a", [Note(3839, 4000, 50, 60)])])
    bars = p.bars()
    _, y = example(p, bars, list(encode(p, bars)), 0, 2, {(0, 0)})
    assert decode_notes(y, bars, 0, 960)[0][1].start < 3840
