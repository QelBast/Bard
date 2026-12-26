import numpy as np
import pytest

from bard.core import read
from bard.tokens import VOCAB

torch = pytest.importorskip("torch")
from bard.groove import SECTIONS, STYLES, Groove, exercises  # noqa: E402
from bard.modern import build, structure  # noqa: E402
from bard.planner import Planner  # noqa: E402


class Stub:
    def reset(self):
        pass

    def push(self, _):
        return {"pitch": np.zeros(VOCAB["pitch"])}


def test_form_budget():
    for n in range(16, 65):
        sections = structure(np.random.default_rng(n), n)
        assert sum(s["bars"] for s in sections) == n * 4
        assert set(s["name"] for s in sections) == set(SECTIONS)
        assert all(s["bars"] % 4 == 0 and s["bars"] > 0 for s in sections)


def test_groove_sequence():
    torch.set_num_threads(2)
    style, section, step, y = exercises(5, 91)
    model = Groove().eval()
    x = torch.roll(y, 1, dims=1)
    x[:, 0] = 0
    with torch.inference_mode():
        whole, _ = model(style, section, step, x)
        state = None
        for i in range(64):
            logits, state = model(*(t[:, i : i + 1] for t in [style, section, step, x]), state)
            torch.testing.assert_close(logits, whole[:, i : i + 1])
    assert whole.shape == (5, 64, 8)


@pytest.mark.parametrize("style", STYLES)
def test_modern(tmp_path, style):
    torch.manual_seed(10)
    torch.set_num_threads(2)
    args = (Planner().eval(), Groove().eval(), Stub(), style, 64, 120, 2, 14)
    project, report = build(*args)
    assert project == build(*args)[0]
    assert len(project.tracks) == 10
    assert len(project.bars()) == 65
    for track in project.tracks[1:]:
        assert track.notes
        ends = {}
        for note in track.notes:
            assert (note.channel == 9) == (track.role == "drums")
            assert note.start >= ends.get(note.pitch, 0) and note.end <= 64 * 1920
            ends[note.pitch] = note.end
    for s in report["sections"]:
        if s["name"] == "Breakdown":
            assert s["notes"]["Kick"] == s["notes"]["Synth Bass"] == 0
        if s["name"] == "Drop":
            assert s["notes"]["Kick"] and s["notes"]["Synth Bass"]
    path = tmp_path / "test.mid"
    project.midi(path)
    result = read(path)
    assert [t.notes for t in project.tracks] == [t.notes for t in result.tracks]
    assert sum(e["type"] == "marker" for e in result.tracks[0].events) == len(report["sections"])


def test_learned_form():
    from bard.sections import SectionNet, batch, normalize, predictions

    torch.manual_seed(19)
    torch.set_num_threads(2)
    net = SectionNet().eval()
    seq = normalize(
        [("intro", 4), ("verse", 8), ("verse2", 4), ("pre-chorus", 4), ("chorus", 8), ("end", 1)]
    )
    assert seq == [(0, 1), (1, 3), (3, 1), (2, 2)]
    x = batch([(1, seq), (0, seq[:2])])
    a, b = predictions(net, x)
    assert len(a[0]) == len(b[0]) == 6
    x[0, 2, 3:] = 0
    torch.testing.assert_close(a[0], predictions(net, x)[0][0])
    for n in range(16, 65):
        sections = structure(np.random.default_rng(n), n, net)
        assert sum(s["bars"] for s in sections) == 4 * n
        assert set(s["name"] for s in sections) == set(SECTIONS)
        assert sections[0]["name"] == "Intro" and sections[-1]["name"] == "Outro"


def test_harmony_and_return():
    from bard.phrases import movement, pitches, voice_lead
    from bard.sections import SectionNet

    torch.manual_seed(21)
    torch.set_num_threads(2)
    project, report = build(
        Planner().eval(), Groove().eval(), Stub(), "house", 96, 122, 4, 17, SectionNet().eval()
    )
    for t in project.tracks[5:]:
        for n in t.notes:
            assert n.pitch % 12 in report["chart"][n.start // 1920]
    for name in report["hooks"]:

        def phrase(s):
            start = (s["first_bar"] - 1) * 1920
            return [
                (n.start - start, n.pitch)
                for n in project.tracks[8].notes
                if start <= n.start < start + 7680
            ]

        a, b = [phrase(s) for s in report["sections"] if s["name"] == name][:2]
        assert [x for x in a if x[0] < 3840] == [x for x in b if x[0] < 3840]
        assert a != b

    def distance(voicings):
        return sum(movement(x, y) for x, y in zip(voicings, voicings[1:]))

    old, new = [], []
    for i in range(12):
        chart = [[(p + i) % 12 for p in c] for c in report["chart"]]
        old.append(distance([pitches(c, 55, 77)[:3] for c in chart]))
        new.append(distance(voice_lead(chart)))
    assert sum(new) < sum(old)


def test_memory_retrieval_and_causality():
    from bard.arrangement import Arrangement, windows

    torch.manual_seed(25)
    x = torch.zeros((192, 3), dtype=torch.long)
    x[64:128, 1] = 1
    x[128:160, 1] = 1
    train = windows(x)
    assert torch.equal(train[-1, :64], x[64:128])
    x[160:, 2] = 3
    assert torch.equal(train[-1, :64], windows(x)[-1, :64])
    net = Arrangement().eval()
    original = net(train)
    modified = net(windows(x))
    for a, b in zip(original, modified):
        torch.testing.assert_close(a[:, :33], b[:, :33])


def test_arranger_midi(tmp_path):
    from bard.arrangement import SCHEMA, Arrangement

    torch.manual_seed(15)
    torch.set_num_threads(2)
    args = (Planner().eval(), Groove().eval(), Stub(), "house", 64, 125, 9, 41)
    net = Arrangement().eval()
    project, report = build(*args, arranger=net)
    assert report["arranger"] == SCHEMA
    assert project == build(*args, arranger=net)[0]
    changed = 0
    for s in report["sections"]:
        for ph in s["phrases"]:
            if ph["mode"] != "neural_response":
                continue

            def fragment(bar, offset):
                start = (bar - 1 + offset) * 1920
                return [
                    (n.start - start, n.pitch)
                    for n in project.tracks[8].notes
                    if start <= n.start < start + 3840
                ]

            assert fragment(ph["first_bar"], 0) == fragment(ph["source_bar"], 0)
            changed += fragment(ph["first_bar"], 2) != fragment(ph["source_bar"], 2)
    assert changed
    for track in project.tracks[5:]:
        ends = {}
        for n in track.notes:
            assert n.pitch % 12 in report["chart"][n.start // 1920]
            assert ends.get(n.pitch, 0) <= n.start
            ends[n.pitch] = n.end
    path = tmp_path / "arranged.mid"
    project.midi(path)
    assert [t.notes for t in read(path).tracks] == [t.notes for t in project.tracks]


def test_accent_profile():
    from bard.groove import rhythm
    from bard.modern import accent_bias

    torch.set_num_threads(2)
    torch.manual_seed(10)
    model = Groove().eval()

    def draw(bias):
        return rhythm(model, "breaks", "Drop", np.random.default_rng(17), bias=bias)

    assert draw(None) == draw(accent_bias({"bands": [[0.5] * 16] * 3}))
    bias = accent_bias({"bands": [[1, 0] * 8] * 3})
    assert draw(None) != draw(bias)
    with pytest.raises(ValueError):
        accent_bias({"bands": [[1] * 12] * 3})


def test_v3_selection_and_damage(tmp_path):
    from copy import deepcopy
    from dataclasses import replace

    from bard.arrangement import Arrangement
    from bard.critic import score, select
    from bard.motif import MotifNet
    from bard.planner import TRIADS
    from bard.tonality import SCALES, palette, passing

    torch.manual_seed(77)
    torch.set_num_threads(2)
    for mode, scale in SCALES.items():
        assert all(set(TRIADS[c]) <= set(scale) for c in palette(mode))
    assert passing([(0, 60, 4), (4, 64, 3)], SCALES["major"])[1] == (2, 62, 2)
    planner, groove, net, motif = (
        Planner().eval(),
        Groove().eval(),
        Arrangement().eval(),
        MotifNet().eval(),
    )

    def generate(seed):
        return build(
            planner,
            groove,
            Stub(),
            "breaks",
            64,
            140,
            2,
            seed,
            arranger=net,
            scale_mode="major",
            motif=motif,
        )

    project, report = select(generate, 11, 2)
    original = score(project, report)
    assert original["total"] == max(x["total"] for x in report["critic"]["candidates"])
    assert original == score(generate(report["critic"]["selected_seed"])[0], report)
    assert any(len(chord) == 4 for chord in report["chart"])
    assert report["chart"][0] == [2, 6, 9]
    path = tmp_path / "v3.mid"
    project.midi(path)
    assert [t.notes for t in read(path).tracks] == [t.notes for t in project.tracks]
    for name, metric in [("Kick", "bass_kick"), ("Lead", "motifs"), ("Synth Bass", "harmony")]:
        damaged = deepcopy(project)
        track = next(t for t in damaged.tracks if t.name == name)
        track.notes = (
            [replace(n, pitch=n.pitch + 1) for n in track.notes] if name == "Synth Bass" else []
        )
        result = score(damaged, report)
        assert result["components"][metric] < original["components"][metric]
        assert result["total"] < original["total"]


def test_motif_masks_original():
    from bard.motif import MotifNet

    theme = torch.randint(6, (3, 64))
    logits = MotifNet()(theme, theme[:, :32])
    assert logits.shape == (3, 32, 6)
    assert (logits.argmax(-1) != theme[:, 32:]).all()


@pytest.mark.parametrize("amount,swing", [(0, 50), (0.65, 55), (1, 66)])
def test_performance(tmp_path, amount, swing):
    from copy import deepcopy

    from bard.critic import score
    from bard.design import design
    from bard.performance import humanize
    from bard.soundcraft import LEVELS, SYNTHS

    torch.set_num_threads(2)
    torch.manual_seed(32)
    source, r = build(Planner().eval(), Groove().eval(), Stub(), "breaks", 64, 140, 2, 47)
    project = deepcopy(source)
    duplicate = deepcopy(source)
    for version in (project, duplicate):
        humanize(version, r["sections"], 47, amount, swing)
    assert project == duplicate
    assert (source == project) == (amount == 0)
    assert score(project, dict(r, performance={"amount": amount})) == score(source, r)
    locked = {n.start for n in source.tracks[1].notes} & {n.start for n in source.tracks[5].notes}
    assert len(
        {n.start for n in project.tracks[1].notes} & {n.start for n in project.tracks[5].notes}
    ) >= len(locked)
    for a, b in zip(source.tracks, project.tracks, strict=True):
        assert sorted((n.start // 1920, n.pitch) for n in a.notes) == sorted(
            (n.start // 1920, n.pitch) for n in b.notes
        )
        ends = {}
        for n in b.notes:
            assert n.start // 1920 == (n.end - 1) // 1920
            assert ends.get(n.pitch, 0) <= n.start
            ends[n.pitch] = n.end
    for s in r["sections"]:
        if s["name"] == "Build":
            end = (s["first_bar"] - 1 + s["bars"]) * 1920
            assert all(
                n.end <= end - 480 or n.start >= end for t in project.tracks for n in t.notes
            )
    path = tmp_path / "expressive.mid"
    project.midi(path)
    assert [t.notes for t in project.tracks] == [t.notes for t in read(path).tracks]
    r["settings"] = dict(style="breaks", bpm=140)
    sound = design(project, r, "auto", SYNTHS, LEVELS)
    assert sound["palette"] == "bright"
    fx = sound["tracks"]["Arpeggio"]["fx"][0]
    assert fx["params"]["time"] == round(45000 / 140, 2)
    assert len(fx["mix_beats"]) == 2 * len(r["sections"])
    assert (
        design(project, r, "dark", SYNTHS, LEVELS)["tracks"]["Lead"]["params"]["cutoff"]
        < sound["tracks"]["Lead"]["params"]["cutoff"]
    )
