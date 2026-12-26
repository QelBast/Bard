"""Shared Studio/Trainer catalog and the 48-position rhythm engine."""

import json
import math
from pathlib import Path

CATALOG = {
    g["id"]: g
    for g in json.loads(Path(__file__).with_name("genres.json").read_text(encoding="utf8"))
}
PROFILES = {k: g for k, g in CATALOG.items() if g.get("status") == "rules"}
SECTIONS = dict(I="Intro", V="Verse", C="Chorus", B="Build", D="Drop", X="Breakdown", O="Outro")
GRID = 48
TICK = 1920 // GRID
SCHEMA = "bard.genre.rhythm/1"
LANES = ["kick", "snare", "hats", "perc", "bass"]


def form(rng, blocks, key):
    codes = PROFILES[key]["sections"]
    lengths = [1] * len(codes)
    weights = [3 if c == "D" else 2 if c in "VC" else 1 for c in codes]
    for _ in range(blocks - len(codes)):
        score = [w / (n + 0.5) * rng.uniform(0.7, 1.3) for n, w in zip(lengths, weights)]
        lengths[score.index(max(score))] += 1
    return [SECTIONS[c] for c in codes], lengths


def load_adapter(path, key):
    if path.stat().st_size > 65536:
        raise ValueError("Слишком большой файл адаптера")
    data = json.loads(path.read_text(encoding="utf8"))
    if (
        key not in PROFILES
        or data.get("schema") != SCHEMA
        or data.get("genre") != key
        or data.get("lanes") != LANES
        or data.get("grid") != GRID
    ):
        raise ValueError("Адаптер не соответствует жанру или сетке")

    def matrix(name, rows, cols):
        m = data.get(name)
        if (
            not isinstance(m, list)
            or len(m) != rows
            or any(
                not isinstance(r, list)
                or len(r) != cols
                or any(
                    type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 20 for x in r
                )
                for r in m
            )
        ):
            raise ValueError("Повреждены веса адаптера")
        return m

    a, b = matrix("left", 5, 4), matrix("right", 4, 48)
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


# Kick, percussion, bass onsets and maximum gate in 1/48 bars.
PATTERNS = {
    "dark-trap": ([0, 21], [33], [0, 21], 36),
    "hard-trap": ([0, 9, 18, 33], [15, 39], [0, 9, 33], 10),
    "trap-metal": ([0, 3, 15, 18, 30, 36], [9, 27, 45], [0, 3, 15, 30], 5),
    "trap_808": ([0, 15, 21, 33], [9, 42], [0, 15, 33], 26),
    "sub_response": ([0, 30], [15, 39], [0, 30], 27),
    "call_response": ([0, 18, 33], [9, 27, 42], [0, 8, 16, 27, 33, 39], 6),
    "percussive_sub": ([0, 9, 21, 30, 39], [3, 12, 18, 27, 36, 42], [0, 9, 21, 30, 39], 7),
    "cyclic_gate": ([0, 30], [18, 42], [0, 6, 15, 30, 36], 4),
    "harmonic_support": ([0, 21, 36], [15, 33], [0, 21, 36], 21),
}


def rhythm(
    key, name, b, count, returning, rng, weights=None, strength=75, player=None, next_name=None
):
    profile = PROFILES[key]
    mode = profile["bass"]
    k, p, low, gate = PATTERNS[mode]
    phonk = profile["family"] == "brazilian-phonk"
    lanes = [set(k), {12, 33} if phonk else {24}, set(range(0, 48, 6)), set(p), set(low)]
    kick, snare, hats, perc, bass = lanes
    if name == "Drop":
        if mode == "call_response" and b % 2:
            lanes[4] = bass = {0, 6, 12, 24, 32, 40}
        if returning or b % 4 == 3:
            bass.discard(low[-1])
            bass.add(42 if mode != "cyclic_gate" else 39)
            perc.add(40)
        if b % 4 == 3:
            hats.update([36, 40, 44])
    else:
        kick.discard(k[-1])
        if name == "Verse":
            bass.intersection_update(low[::2])
        if name == "Build":
            snare.update(range(0, 48, 6 if b < count - 2 else 3))
    if mode == "trap_808":
        if name in ("Verse", "Chorus", "Drop"):
            phase = (b + 2 * int(returning)) % 4
            hits = ((0, 15, 21, 33), (0, 18, 30, 39), (0, 9, 21, 33, 42), (0, 15, 27, 36, 45))[
                phase
            ]
            lanes[0] = set(hits if name == "Drop" else hits[:-1])
            lanes[4] = {j for j in lanes[0] if j != (21, 30, 9, 27)[phase]}
            if b % 2 or name == "Drop":
                j = (18, 36, 6, 42)[phase]
                hats.update((j + 2, j + 4))
            if phase == 3:
                hats.update((30, 32, 34, 38, 40))
                snare.add(45)
        else:
            kick.clear()
            snare.clear()
    if player:
        generated = (
            player.compose(name, b, count, returning, next_name)
            if hasattr(player, "compose")
            else player.bar(name, b, returning)
        )
        if name in ("Verse", "Chorus", "Drop"):
            lanes = generated
            kick, snare, hats, perc, bass = lanes
            if player.kit is not None:
                if 40 in player.kit and b % 2:
                    snare.add(18 if b % 4 == 1 else 39)
                if 37 in player.kit and b % 2 == 0:
                    perc.add(15)
                if 46 not in player.kit and 37 not in player.kit and b % 4 != 3:
                    perc.clear()
        elif name != "Build":
            kick.clear()
            snare.clear()
    if name in ("Intro", "Outro", "Breakdown"):
        hats.intersection_update([6, 18, 30, 42])
        perc.clear()
        if name == "Breakdown":
            snare.clear()
    else:
        if rng.random() < profile["controls"]["percussion_sync"]:
            perc.add(int(rng.choice([9, 16, 27, 44])))
        if weights and strength:
            for lane, row in zip(lanes, weights):
                candidates = [
                    j for j in range(48) if j not in lane and all(abs(j - i) >= 3 for i in lane)
                ]
                if not candidates:
                    continue
                j = max(candidates, key=row.__getitem__)
                if row[j] > 0.2 and rng.random() < strength / 100 * min(1, row[j] / 2):
                    removable = [i for i in lane if i not in (0, 24) and row[i] < 0]
                    if removable:
                        lane.remove(min(removable, key=row.__getitem__))
                    lane.add(j)
    if name not in ("Verse", "Chorus", "Drop"):
        bass.clear()
    if hasattr(player, "remember"):
        player.remember(lanes, player.lines[-1] if bass else [], update=True)
    return lanes, gate


def bass_line(key, positions, root, gate, bar, returning, amount=100):
    mode = PROFILES[key]["bass"]
    steps = sorted(positions)
    for i, (j, end) in enumerate(zip(steps, steps[1:] + [48])):
        reply = mode == "call_response" and ((j >= 24) != bool(bar % 2))
        accent = mode == "cyclic_gate" and returning and i == 2
        octave = (
            (mode == "trap_808" and j >= 39)
            or reply
            or accent
            or (mode == "percussive_sub" and bar % 4 == 3 and i == 2)
        )
        length = min((end - j) * TICK - 12, round(gate * TICK * amount / 100) - 12)
        yield j * TICK, length, root + 12 * octave, 115 if i == 0 else 106 if octave else 94
