"""Constrained joint decoding of a theme, its countermelody and its inner voice."""

import numpy as np
import torch

from .composer import GENRES, VERSION, Composer
from .composer_data import SOURCES, WIDTH, ZERO
from .genres import PROFILES
from .personal_composer import voice_bias
from .phrases import pitches
from .tonality import passing

EXTRA = [("Countermelody", 5, 73, "counter"), ("Inner Voice", 6, 48, "inner")]
RANGES = ((70, 85), (60, 69), (49, 59))


class Ensemble:
    def __init__(self, net, genre, stats):
        self.net = net
        self.genre = genre
        self.stats = stats
        _, self.style, self.scale, source, bias, self.activity = GENRES[genre]
        self.source = torch.tensor([[SOURCES.index(source)]])
        self.bias = torch.tensor(bias).repeat(16, 1)

    @classmethod
    def load(cls, path, genre):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != VERSION:
            raise ValueError("Wrong Composer checkpoint")
        model = Composer().eval()
        model.load_state_dict(state["weights"])
        if genre in PROFILES:
            return cls(
                model, genre, dict(profile=genre, bpm=PROFILES[genre]["default_bpm"], count=0)
            )
        return cls(model, genre, state["genres"][genre])

    @torch.inference_mode()
    def phrase(
        self,
        rng,
        guide,
        chords,
        scale,
        section,
        theme,
        personal=None,
        preferences=None,
        lock_lead=False,
        plan=None,
        relay=None,
        hook_variant=0,
    ):
        expr = personal.expression if personal else None
        # Each position samples lead first, then two responses conditional on it.
        recall = expr.recall if expr else 16
        if preferences:
            recall = max(4, min(28, recall + round(12 * preferences[9])))
        parts = [[], [], []]
        state = None
        prev = torch.full((1, 1, 3), WIDTH)
        last = [76, 65, 55]
        active = [False] * 3
        call = []
        if plan:
            recall = max(0, min(24, plan.length + round((recall - 16) * plan.strength * 0.5)))
            plan.length = recall
            theme = plan.tokens
        for i in range(32):
            if plan and i == 16:
                plan.respond(call)
            b, slot = divmod(i, 8)
            h, state = self.net.step(prev, self.source, torch.tensor([[slot]]), state)
            tokens = []
            suggested = next((p for pos, p, _ in guide if pos // 2 == i), None)
            sounding = []
            for v, (low, high) in enumerate(RANGES):
                if slot == 0:
                    active[v] = False
                scores = self.net.predict(h, v, torch.tensor([[tokens]], dtype=torch.long))[
                    0, 0
                ].numpy()
                options = pitches(chords[b], low, high)
                # A call is replayed at the beginning of a returning section.
                forced = theme is not None and i < recall and v == 0
                if relay and v == relay[0] and relay[1] <= i < relay[1] + 8:
                    pitch = relay[2][i - relay[1]]
                elif lock_lead and v == 0:
                    pitch = suggested or 0
                elif forced:
                    pitch = theme[i]
                elif (section == "Verse" and v == 2) or (section == "Verse" and b == 1 and v == 0):
                    pitch = 0
                else:
                    choices = []
                    weights = []
                    anchor = (v == 0 and slot == 0) or (v == 1 and i == 10) or (v == 2 and i == 16)
                    # Holds cannot cross harmonic boundaries. Redistribute some
                    # of their mass to fresh attacks instead of favoring silence.
                    restart = slot == 0 or not active[v]
                    # Alternate syncopated, straight and delayed answers in
                    # the first bar. Composer still chooses the pitches.
                    hook_attack = False
                    if hook_variant and v == 0 and b == 0:
                        patterns = (
                            (0, 3, 4, 6),
                            (0, 2, 5, 7),
                            (0, 2, 4, 5),
                            (0, 1, 4, 6),
                            (0, 3, 5),
                            (0, 2, 3, 6),
                            (0, 2, 4, 7),
                        )
                        hook_attack = slot in patterns[hook_variant - 1]
                        anchor = anchor or hook_attack
                    if not anchor:
                        choices.append(0)
                        weights.append(scores[0] - (1.1 if restart else 0.35))
                        if active[v]:
                            choices.append(1)
                            weights.append(scores[1] - (1.55 if v == 0 and suggested else 0.55))
                    for p in options:
                        d = p - last[v]
                        value = scores[ZERO + max(-12, min(12, d))]
                        value += (
                            self.activity * (0.5 if v == 0 else 1) - 0.11 * abs(d) - 0.8 * (d == 0)
                        )
                        value -= 0.9 * any(q % 12 == p % 12 for q in sounding)
                        if v == 0 and suggested:
                            value += 1.2 - 0.15 * abs(p - suggested)
                        if v == 1 and tokens[0] in (0, 1):
                            value += 0.65
                        if v == 2:
                            value -= 0.1
                        if restart or (v == 0 and slot in (2, 4, 6)):
                            value += 0.7
                        if v == 2 and tokens[1] == 1:
                            value += 0.5
                        if hook_variant and v == 0 and b == 0:
                            if not hook_attack:
                                value -= 1.25
                            if slot and d == 0:
                                value -= 1.25
                        if preferences:
                            value += voice_bias(preferences, v, d)
                        if expr:
                            value += expr.voice(v, b, p, v > 0 and tokens[0] > 1, anchor)
                        if personal and v == 0:
                            value += personal.attacks[slot]
                            if parts[0]:
                                value += personal.interval(d)
                                if d == 0:
                                    value += personal.repeat_adjustment(parts[0])
                        choices.append(p)
                        weights.append(value)
                    if plan and v == 0:
                        weights = [
                            w + plan.bias(i, last[0], p)
                            for w, p in zip(weights, choices, strict=True)
                        ]
                    prob = np.exp(np.asarray(weights, dtype=float) - max(weights))
                    pitch = int(rng.choice(choices, p=prob / prob.sum()))
                if v == 0:
                    call.append(pitch)
                if pitch == 1:
                    pos, p, length = parts[v][-1]
                    parts[v][-1] = (pos, p, length + 2)
                    token = 1
                elif pitch:
                    parts[v].append((i * 2, pitch, 2))
                    token = ZERO + max(-12, min(12, pitch - last[v]))
                    last[v] = pitch
                else:
                    token = 0
                active[v] = bool(pitch)
                if active[v]:
                    sounding.append(last[v])
                tokens.append(token)
            prev = torch.tensor([[tokens]])
        memory = [0] * 32
        for pos, p, length in parts[0]:
            memory[pos // 2] = p
            for j in range(1, length // 2):
                memory[pos // 2 + j] = 1
        if scale:
            for v in (0, 1):
                parts[v] = passing(parts[v], scale)
        return parts, memory
