"""Context-aware takes for Studio tracks, without mutating the score."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .core import Note
from .groove import LANES, Groove, rhythm
from .intent import key
from .live_phrase import BAR, harmonize
from .model_library import active
from .phrases import voice_lead
from .polyphony import Ensemble


def session(song, index, start, end, seed, genre, library, ensemble=False, **_):
    if (
        song.ppq != 480
        or not 0 < index < len(song.tracks)
        or not 0 <= start < end <= song.tracks[0].end
        or start % BAR
        or end % BAR
        or end - start > 32 * BAR
    ):
        raise ValueError("Выберите от 1 до 32 полных тактов 4/4.")
    t = song.tracks[index]
    targets = {key(t): index}
    if ensemble:
        if t.role == "drums" or not any(n.start < end and n.end > start for n in t.notes):
            raise ValueError("Выберите звучащую мелодию как основу ансамбля.")
        targets = {}
        for i, tr in enumerate(song.tracks[1:], 1):
            role = key(tr)
            if i != index and role in ("bass", "counter", "kick", "drums", "arp", "pad", "chords"):
                targets.setdefault(role, i)
        order = [
            "counter",
            "bass",
            "kick" if "kick" in targets else "drums",
            "arp",
            "chords",
            "pad",
        ]
        targets = {k: targets[k] for k in order if k in targets}
        targets = dict(list(targets.items())[:3])
        if len(targets) < 2:
            raise ValueError(
                "Нужны ещё две партии ансамбля. Откройте многодорожечный проект Bard."
            )
    for i in targets.values():
        if any(n.start < start < n.end or n.start < end < n.end for n in song.tracks[i].notes):
            raise ValueError(
                f"Расширьте границы. Нота партии {song.tracks[i].name} пересекает край фрагмента."
            )

    def local(track):
        return [
            replace(n, start=max(0, n.start - start), end=min(n.end, end) - start)
            for n in track.notes
            if n.start < end and n.end > start
        ]

    context = [
        tr
        for i, tr in enumerate(song.tracks[1:], 1)
        if i not in targets.values() and tr.role != "drums"
    ]
    notes = sorted(n for tr in context for n in local(tr)) or sorted(local(t))
    if not notes and t.role != "drums":
        raise ValueError("Для гармонии нужны ноты в выбранных тактах.")
    guide = sorted(n for tr in context if tr.role == "lead" for n in local(tr)) or notes
    if ensemble:
        guide = sorted(local(t))
    count = (end - start) // BAR
    chart = harmonize(notes, count)
    keys = voice_lead(chart)
    slots = active(Path(library))
    from .cpu import threads
    torch.set_num_threads(threads())
    net = Ensemble.load(slots.get("composer", Path("runs/composer-v4.pt")), genre)
    groove = Groove().eval()
    groove.load_state_dict(
        torch.load(
            slots.get("groove", Path("runs/groove-v1.pt")), map_location="cpu", weights_only=True
        )["weights"]
    )
    shared = {}
    parts = []
    for i in targets.values():
        track = song.tracks[i]
        result = _takes(
            track,
            i,
            start,
            end,
            seed,
            genre,
            guide,
            count,
            chart,
            keys,
            net,
            groove,
            shared,
            ensemble,
        )
        parts.extend(result["parts"])
    return dict(parts=parts)


def _takes(
    t, index, start, end, seed, genre, guide, count, chart, keys, net, groove, shared, ensemble
):
    role = key(t)
    drums = [s.lower() for s in LANES[:4]]
    if role not in drums + ["drums", "bass", "arp", "pad", "chords", "counter", "inner", "lead"]:
        role = "lead"
    ch = (
        t.notes[0].channel
        if t.notes
        else next((e["channel"] for e in t.events if "channel" in e), 9 if t.role == "drums" else 0)
    )

    variants = []
    for j, (title, section) in enumerate(
        [("Сдержанно", "Verse"), ("В движении", "Chorus"), ("С напором", "Drop")]
    ):
        rng = np.random.default_rng(seed + j)
        take = []

        def add(at, pitch, length):
            velocity = 65 + j * 13 + int(rng.integers(-5, 6)) + 9 * (at % 480 == 0)
            take.append(Note(start + at, min(end, start + at + length), int(pitch), velocity, ch))

        for b in range(0, count, 4):
            block = chart[b : b + 4]
            block += [block[-1]] * (4 - len(block))
            offset = b * BAR
            if role in ("lead", "inner", "counter"):
                hints = [
                    ((n.start - offset) // 120, max(2, n.pitch), 1)
                    for n in guide
                    if offset <= n.start < offset + 4 * BAR
                ]
                voices, _ = net.phrase(
                    rng,
                    hints,
                    block,
                    None,
                    "Chorus" if role == "inner" else section,
                    None,
                    lock_lead=role != "lead",
                )
                voice = voices[{"lead": 0, "counter": 1, "inner": 2}[role]]
                for pos, p, length in voice:
                    if offset + pos * 120 < count * BAR:
                        add(offset + pos * 120, p, length * 120 - 22)
                if not any(n.start >= start + offset for n in take):
                    add(offset, keys[b][1], 420)
                continue
            if (j, b) not in shared:
                shared[j, b] = rhythm(
                    groove,
                    net.style,
                    section,
                    np.random.default_rng(seed + j + 101 * b),
                    temperature=0.85 + 0.15 * j,
                    bias=net.bias,
                )
            hits = shared[j, b]
            for pos, row in enumerate(hits[: (count - b) * 16]):
                bar = b + pos // 16
                at = offset + pos * 120
                if role in drums + ["drums"]:
                    for i, p in enumerate((36, 38, 42, 45)):
                        if (role == "drums" or role == drums[i]) and (
                            row[i] or pos % 16 == (0, 4, 2, 10)[i]
                        ):
                            add(at, p, 84)
                elif role == "bass" and (
                    row[4] or pos % 16 == 0 or (ensemble and row[0] and pos % 4 == 0)
                ):
                    add(at, 36 + chart[bar][0], 108)
                elif role == "arp" and (row[5] or pos % 8 == 0):
                    add(at, keys[bar][(pos // 2 + j) % 3] + 12, 100)
                elif role in ("pad", "chords") and (pos % 16 == 0 or role == "chords" and row[6]):
                    voicing = sorted(p + (12 if k < j else 0) for k, p in enumerate(keys[bar]))
                    pulse = (
                        next((step for step in range(8, 16) if hits[pos + step][6]), 16)
                        if role == "pad"
                        else 1
                    )
                    for k, pitch in enumerate(voicing):
                        delay = k * 12 if role == "pad" else 0
                        add(at + delay, pitch, pulse * 120 - 10 - delay)
                        if role == "pad" and pulse < 16:
                            add(at + pulse * 120, pitch, (16 - pulse) * 120 - 30)
        variants.append(
            dict(name=title, strength=(j + 1) / 3, notes=[asdict(n) for n in sorted(take)])
        )
    return dict(
        parts=[
            dict(
                index=index,
                key=role,
                actions=["session", "ensemble"] if ensemble else ["session"],
                counter=False,
                neural=True,
                summary={
                    "bass": "Поддерживает акценты бочки",
                    "counter": "Отвечает основной мелодии",
                    "kick": "Задаёт пульс басу",
                    "drums": "Задаёт ритм ансамбля",
                }.get(role, "Следует общей гармонии")
                if ensemble
                else f"{genre}  ·  {count} такт.  ·  Замена только в выбранной партии",
                variants=variants,
            )
        ]
    )
