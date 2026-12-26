"""Song-scoped recall during Composer decoding. One token per eighth note."""

from dataclasses import dataclass

import torch

from .arrangement import contour
from .phrases import pitches


def codes(tokens):
    # MotifNet operates on sixteenths and only observes attacks.
    result = [0] * (2 * len(tokens))
    prev = None
    for i, p in enumerate(tokens):
        if p > 1:
            result[2 * i] = contour(0 if prev is None else p - prev)
            prev = p
    return result


def adapt(tokens, chords, verse):
    """Keep the rhythm, minimizing pitch displacement and changes of contour."""
    result = []
    last = original = None
    for i, p in enumerate(tokens):
        if verse and 8 <= i < 16:
            p = 0
        if p == 1 and (i % 8 == 0 or not result[-1]):
            p = 0
        if p > 1:
            options = pitches(chords[i // 8], 70, 85)
            target = p if last is None else last + p - original
            q = min(options, key=lambda x: (abs(x - p) + 0.55 * abs(x - target), abs(x - 77)))
            last, original = q, p
            p = q
        result.append(p)
    return result


@dataclass
class Recall:
    source: int
    mode: str
    tokens: list
    length: int
    strength: float
    motif: object
    distribution: object = None

    def respond(self, call):
        if self.motif is not None:
            # MotifNet masks the original contour. Use its conditional
            # probabilities as bonuses, never as a ban on repeating a note.
            logits = self.motif(torch.tensor([codes(self.tokens)]), torch.tensor([codes(call)]))
            self.distribution = logits[0, ::2].softmax(-1).tolist()

    def bias(self, i, prev, p):
        source = self.tokens[i]
        same = source == p or (source > 1 and p > 1 and abs(source - p) <= 2)
        value = self.strength * same * (1.4 if source > 1 else 0.45)
        if self.distribution is not None:
            direction = contour(p - prev) if p > 1 else 0
            value += 1.65 * (1.2 - self.strength * 0.55) * self.distribution[i - 16][direction]
        return value


class MusicalMemory:
    def __init__(self, strength, motif):
        self.strength = strength
        self.motif = motif
        self.themes = {}
        self.events = []

    def retrieve(self, name, bar, offset, chords, final):
        if not self.themes:
            return None
        first = next(iter(self.themes))
        # Reprise the opening in the last melodic block. Otherwise let each
        # section keep a distinct second half and its own recurring motif.
        key = first if final and self.strength >= 50 else name if name in self.themes else first
        source, tokens = self.themes[key]
        if final:
            mode = "reprise"
            length = 8 + round(self.strength * 0.16)
        elif name != key:
            mode = "bridge"
            length = round(self.strength * 0.12)
        elif offset == 0:
            mode = "return"
            length = 8 + round(self.strength * 0.12)
        else:
            mode = "variation"
            length = round(self.strength * (0.08 if offset % 8 else 0.15))
        # A verse contains a deliberate rest in bar two. Leave other sections
        # room to answer instead of copying that empty bar.
        if key == "Verse" and name != "Verse":
            length = min(8, length)
            tokens = list(tokens)
            tokens[8:16] = self.themes.get(name, (None, [0] * 32))[1][8:16]
        return Recall(
            source,
            mode,
            adapt(tokens, chords, name == "Verse"),
            length,
            self.strength / 100,
            self.motif,
        )

    def remember(self, name, bar, tokens, plan):
        self.themes.setdefault(name, (bar, tuple(tokens)))
        self.events.append(
            dict(
                section=name,
                bar=bar,
                source=plan.source if plan else bar,
                mode=plan.mode if plan else "statement",
                locked_steps=plan.length if plan else 0,
                neural=bool(plan and plan.distribution is not None),
            )
        )
