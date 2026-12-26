"""Pick a four-bar opening and pass its one-bar call between voices."""

from statistics import mean

import numpy as np

from .neural_critic import predict
from .phrases import pitches


def grade(trio, memory):
    # The critic sees the decoded voices, including ornaments. Evaluate the
    # transferable call separately, on Composer's pre-ornament eighth grid.
    frame = np.zeros((64, 10))
    for voice, line in enumerate(trio):
        for pos, pitch, length in line:
            frame[pos, (0, 6, 7)[voice]] = pitch + 1
            velocity = (88, 74, 65)[voice] + (4 if voice and pos % 4 == 0 else 0)
            if voice == 0:
                frame[pos, 1:3] = (velocity, length * 120 - 16)
            frame[pos, 8] += 1
            frame[pos, 9] += (velocity / 100) ** 2
    neural, _ = predict(frame.reshape(4, 16, 10))
    call = [(i, p) for i, p in enumerate(memory[:8]) if p > 1]
    notes = [p for _, p in call]
    intervals = [abs(a - b) for a, b in zip(notes, notes[1:])]
    steps = mean([float(1 <= d <= 7) for d in intervals] or [0])
    span = max(notes, default=0) - min(notes, default=0)
    contour = 0.55 * steps + 0.45 * max(0, 1 - abs(span - 6) / 7)
    slots = [i for i, _ in call]
    rests = any(p == 0 for p in memory[:8])
    rhythm = (
        0.55 * max(0, 1 - abs(len(notes) - 4.5) / 4.5)
        + 0.25 * any(i % 2 for i in slots)
        + 0.2 * rests
    )
    answer = {i for i, p in enumerate(memory[16:24]) if p > 1}
    echo = len(answer.intersection(slots)) / max(1, len(answer.union(slots)))
    connection = max(0, 1 - abs(echo - 0.6) / 0.6)
    score = (
        0.32 * neural["expression"]
        + 0.12 * neural["interaction"]
        + 0.24 * contour
        + 0.2 * rhythm
        + 0.12 * connection
    )
    if len(set(notes)) < 2 or len(notes) < 3:
        score *= 0.5
    return dict(
        total=round(score, 5),
        expression=neural["expression"],
        interaction=neural["interaction"],
        rhythm=round(rhythm, 5),
        contour=round(contour, 5),
        connection=round(connection, 5),
        notes=[list(n) for n in trio[0]],
    )


def transfer(call, chord, low, high, invert=False):
    """Find a chord-tone path preserving attack times and signed intervals."""
    attacks = [(i, p) for i, p in enumerate(call) if p > 1]
    if not attacks:
        return [0] * len(call)
    options = pitches(chord, low, high)
    center = (low + high) / 2
    axis = mean(p for _, p in attacks)
    sign = -1 if invert else 1
    paths = {None: (0, [])}
    prev = None
    for _, p in attacks:

        def cost(q, last):
            target = center + sign * (p - axis)
            if last is None:
                return abs(q - target)
            delta = (p - prev) * sign
            return (
                abs(q - target) * 0.45
                + abs(q - last - delta)
                + 2.5 * ((q - last) * delta <= 0 and delta != 0)
            )

        paths = {
            q: min((v + cost(q, last), path + [q]) for last, (v, path) in paths.items())
            for q in options
        }
        prev = p
    result = list(call)
    for (i, _), p in zip(attacks, min(paths.values())[1], strict=True):
        result[i] = p
    return result


class HookComposer:
    def __init__(self, seed, count, relay, learner=None, manual=None):
        self.learner = learner
        self.manual = manual
        self.seed = seed
        self.count = count
        self.relay = relay
        self.report = None

    def choose(self, rng, decode, bar):
        # Candidate 1 consumes exactly the old RNG stream. Additional draws
        # cannot advance the arrangement RNG or change an earlier candidate.
        if self.manual:
            trio, memory = decode(rng, guide=self.manual, lock_lead=True)
            trio[0] = self.manual
            options = [(trio, memory)]
        else:
            options = [decode(rng)]
        for i in range(1, self.count):
            options.append(
                decode(np.random.default_rng([self.seed & 0xFFFFFFFF, bar, i, 220]), hook_variant=i)
            )
        scores = [grade(*option) for option in options]
        if self.learner:
            self.learner.apply(scores)
        winner = 0 if self.manual else max(range(len(options)), key=lambda k: scores[k]["total"])
        self.call = tuple(options[winner][1][:8])
        if self.manual and sum(p > 1 for p in self.call) < 2:
            cells = options[winner][1]
            self.call = tuple(
                max(
                    (cells[i : i + 8] for i in range(0, 32, 8)),
                    key=lambda line: sum(p > 1 for p in line),
                )
            )
        self.report = dict(bar=bar, winner=winner + 1, candidates=scores, transfers=[])
        self.report.update(
            manual=bool(self.manual), examples=self.learner.count if self.learner else 0
        )
        return options[winner]

    def response(self, name, bar, chords, returning):
        if not self.relay or not self.report or sum(p > 1 for p in self.call) < 2:
            return None
        inner = name == "Drop"
        voice, offset, low, high = (2, 2, 49, 59) if inner else (1, 1, 60, 69)
        inverted = returning and name != "Verse"
        line = transfer(self.call, chords[offset], low, high, inverted)
        self.report["transfers"].append(
            dict(
                bar=bar + offset,
                section=name,
                role="inner" if inner else "counter",
                inverted=inverted,
                tokens=line,
            )
        )
        return voice, offset * 8, line
