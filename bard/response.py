"""Reharmonize the network's contour and render its joint accompaniment."""

import torch

from .arrangement import contour
from .phrases import pitches


def reference(pattern, theme):
    melody = {pos: p for pos, p, _ in theme}
    result = []
    last = None
    for i, hits in enumerate(pattern):
        code = 0
        if i in melody:
            code = contour(0 if last is None else melody[i] - last)
            last = melody[i]
        result.append(6 * (int(hits[4]) + 2 * int(hits[5])) + code)
    return result


@torch.inference_mode()
def answer(net, rng, pattern, theme, memory, chords, drop=False, motif=None, preferences=None):
    # First half is the known call. Roll out only the response.
    pattern = [list(row) for row in pattern]
    notes = [note for note in theme if note[0] < 32]
    positions = torch.arange(64).view(1, 64) % 16
    noise = torch.tensor(
        [[int(row[0] or row[1] or (drop and i % 16 == 0)) for i, row in enumerate(pattern)]]
    )
    ref = torch.tensor([memory])
    prev = torch.tensor([[0] + memory[:32]])
    _, _, state = net.step(positions[:, :32], noise[:, :32], prev[:, :32], ref[:, :32])
    alternatives = None
    if motif is not None:
        theme_codes = ref % 6
        alternatives = motif(theme_codes, theme_codes[:, :32])
    last = notes[-1][1]
    token = prev[:, 32:]

    def sample(logits):
        weights = (logits[0, 0].double() / 1.12).softmax(0).numpy()
        return int(rng.choice(len(weights), p=weights))

    for i in range(32, 64):
        slot = slice(i, i + 1)
        logits, h, state = net.step(positions[:, slot], noise[:, slot], token, ref[:, slot], state)
        if preferences:
            # Joint tokens are bass + 2 * arpeggio, conditioned on this kick.
            kick = pattern[i][0] or (drop and i % 16 == 0)
            bass = 1.2 * preferences[8] + preferences[4] * (2.6 if kick else -1.1)
            arp = preferences[3] * (1.35 if i % 2 else -0.45)
            logits = logits + logits.new_tensor([0.0, bass, arp, bass + arp])
        joint = sample(logits)
        pattern[i][4:6] = [bool(joint & 1), bool(joint & 2)]
        scores = net.response(h, torch.tensor([[joint]]))
        direction = sample(scores)
        if alternatives is not None and direction != memory[i] % 6:
            direction = sample(0.65 * scores + 0.35 * alternatives[:, i - 32 : i - 31])
        token = torch.tensor([[joint * 6 + direction]])
        if direction:
            target = last + (0, -7, -3, 0, 3, 7)[direction]
            choices = pitches(chords[i // 16], 63, 86)
            last = min(choices, key=lambda n: abs(n - target) + 0.12 * abs(n - 74))
            notes.append((i, last, 4))
    for j, (pos, pitch, length) in enumerate(notes):
        stop = notes[j + 1][0] if j + 1 < len(notes) else 64
        notes[j] = (pos, pitch, min(length, stop - pos, 16 - pos % 16))
    return pattern, notes
