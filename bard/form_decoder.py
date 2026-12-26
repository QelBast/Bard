"""Constrained pop/EDM form, using both source heads of the section model."""

import torch

from .sections import SECTIONS, START

# A chorus and a drop both act as a release. Translate the shared history
# into labels that occurred in each corpus before querying the next step.
ALIASES = ({"Verse": "Breakdown", "Chorus": "Drop"}, {"Drop": "Chorus"})


@torch.inference_mode()
def decode(net, rng, blocks, genre_stats=None):
    state = None
    prev = torch.full((2, 1), START)
    size = torch.zeros_like(prev)
    source = torch.arange(2)[:, None]
    order = []
    desired = []

    def append(*options):
        nonlocal state, prev, size
        logits, h, state = net.step(source, prev, size, state)
        probs = logits[:, 0].softmax(-1).mean(0)
        weights = probs[[SECTIONS.index(s) for s in options]].sqrt().double().numpy()
        name = options[int(rng.choice(len(options), p=weights / weights.sum()))]
        prev = torch.tensor([[SECTIONS.index(mapping.get(name, name))] for mapping in ALIASES])
        lengths = net.lengths(h, prev)[:, 0].softmax(-1)
        distribution = (
            lengths[0]
            if name == "Drop"
            else lengths[1]
            if name in ("Verse", "Chorus")
            else lengths.mean(0)
        )
        weights = distribution.double().numpy()
        if genre_stats:
            observed = genre_stats["lengths"][SECTIONS.index(ALIASES[0].get(name, name))]
            if sum(observed):
                weights = 0.45 * weights + 0.55 * torch.tensor(
                    observed, dtype=torch.float64
                ).numpy() / sum(observed)
        n = int(rng.choice(len(weights), p=weights / weights.sum())) + 1
        size = torch.full_like(prev, n)
        order.append(name)
        desired.append(n)
        return name

    append("Intro")
    for cycle in range(2):
        if cycle:
            append("Breakdown")
        append("Verse")
        first = append("Build", "Chorus")
        if first == "Chorus":
            append("Build")
            append("Drop")
        else:
            release = append("Chorus", "Drop")
            append("Drop" if release == "Chorus" else "Chorus")
        if blocks >= 32 and order[-1] == "Chorus":
            append("Build")
            append("Drop")
    append("Outro")
    # Project sampled lengths onto the user's budget while preserving both hooks.
    lengths = [2 if s in ("Drop", "Chorus") else 1 for s in order]
    while sum(lengths) < blocks:
        i = max(range(len(order)), key=lambda i: desired[i] / (lengths[i] + 0.5))
        lengths[i] += 1
    return order, lengths
