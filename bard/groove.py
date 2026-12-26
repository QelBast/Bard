"""Section-conditioned onset model. Training data are original procedural exercises."""

import argparse
from pathlib import Path

import torch
from torch import nn

STYLES = ("house", "breaks")
SECTIONS = ("Intro", "Verse", "Chorus", "Build", "Drop", "Breakdown", "Outro")
LANES = ("Kick", "Snare", "Hats", "Percussion", "Bass", "Arp", "Stabs", "Lead")
ENERGY = (0.35, 0.58, 0.83, 0.72, 1.0, 0.18, 0.31)


class Groove(nn.Module):
    def __init__(self):
        super().__init__()
        self.style = nn.Embedding(2, 6)
        self.section = nn.Embedding(7, 10)
        self.slot = nn.Embedding(16, 12)
        self.bar = nn.Embedding(4, 4)
        self.gru = nn.GRU(40, 64, batch_first=True)
        self.head = nn.Linear(64, len(LANES))

    def forward(self, style, section, step, previous, state=None):
        x = torch.cat(
            (
                self.style(style),
                self.section(section),
                self.slot(step % 16),
                self.bar(step // 16),
                previous,
            ),
            -1,
        )
        x, state = self.gru(x, state)
        return self.head(x), state


def exercises(n, seed):
    """Generate four-bar examples with shared accents, contrasting metres of activity and fills."""
    rng = torch.Generator().manual_seed(seed)
    style = torch.randint(2, (n, 1), generator=rng)
    section = torch.randint(7, (n, 1), generator=rng)
    step = torch.arange(64).expand(n, -1)
    s = step % 16

    def coin(p):
        return torch.rand(n, 64, generator=rng) < p

    energy = torch.tensor(ENERGY)[section]
    house = style == 0
    drop = section == 4
    build = section == 3
    quiet = section == 5
    fill = (step >= 60) & ~quiet
    accent = s % 4 == 0
    off = s % 4 == 2
    swing = (s == 3) | (s == 11) | (s == 14)
    broken = (s == 0) | ((s == 6) & coin(0.8)) | ((s == 10) & coin(0.66)) | (swing & coin(0.22))
    kick = torch.where(house, accent | (swing & coin(0.05)), broken)
    kick &= ~quiet & (~build | (step < 48)) & (coin(energy + 0.28) | drop | (s == 0))
    snare = (
        (((s == 4) | (s == 12)) & coin(energy + 0.23)) | (fill & coin(0.4)) | (swing & coin(0.055))
    )
    snare = (
        torch.where(build, (s % 4 == 0) | ((step >= 32) & (s % 2 == 0)) | (step >= 56), snare)
        & ~quiet
    )
    hats = (off | ((s % 2 == 0) & coin(energy * 0.7)) | coin(0.22 * energy)) & coin(energy + 0.15)
    perc = (swing | fill) & coin(0.5 * energy)
    bass = torch.where(house, off | coin(0.09 * energy), kick | (off & coin(0.32)))
    bass &= coin(energy + 0.18) & ~quiet & ~build
    arp = ((s % 2 == 0) | coin(0.53 * energy)) & coin(0.84 * energy + 0.06)
    stabs = ((s == 0) | (s == 6) | (s == 12) | ((s == 10) & coin(0.4))) & coin(0.85 * energy)
    lead = ((s % 2 == 0) | swing) & coin(torch.where((section == 2) | drop, 0.55, 0.19))
    y = torch.stack([kick, snare, hats, perc, bass, arp, stabs, lead], -1).float()
    return style.expand_as(step), section.expand_as(step), step, y


def train(path, epochs, device):
    if path.exists() or epochs < 1:
        raise ValueError("Provide a new path and positive epoch count")
    torch.manual_seed(127)
    torch.set_num_threads(3)
    model = Groove().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    data = [v.to(device) for v in exercises(4096, 127)]
    val = [v.to(device) for v in exercises(512, 711)]

    def loss(batch):
        style, section, step, y = batch
        prefix = torch.cat((torch.zeros_like(y[:, :1]), y[:, :-1]), 1)
        logits, _ = model(style, section, step, prefix)
        return nn.functional.binary_cross_entropy_with_logits(logits, y)

    for epoch in range(epochs):
        for idx in torch.randperm(len(data[0]), device=device).split(128):
            opt.zero_grad(set_to_none=True)
            value = loss([x[idx] for x in data])
            value.backward()
            opt.step()
        with torch.no_grad():
            print(f"Epoch {epoch + 1}/{epochs}  val_nll={loss(val).item():.5f}", flush=True)
    with torch.no_grad():
        freq = data[-1].mean((0, 1))
        report = dict(
            epochs=epochs,
            examples=4096,
            validation=loss(val).item(),
            baseline=nn.functional.binary_cross_entropy(freq.expand_as(val[-1]), val[-1]).item(),
        )
    print(report)
    with path.open("xb") as f:
        torch.save(
            dict(
                weights=model.cpu().state_dict(),
                report=report,
                lanes=LANES,
                styles=STYLES,
                sections=SECTIONS,
            ),
            f,
        )


@torch.inference_mode()
def rhythm(model, style, section, rng, temperature=1.0, bias=None, preferences=None):
    state = None
    prev = torch.zeros(1, 1, len(LANES))
    pattern = []
    for i in range(64):
        logits, state = model(
            torch.tensor([[STYLES.index(style)]]),
            torch.tensor([[SECTIONS.index(section)]]),
            torch.tensor([[i]]),
            prev,
            state,
        )
        scores = logits[0, 0]
        if bias is not None:
            scores = scores + bias[i % 16]
        if preferences:
            from .personal_composer import groove_bias

            scores = scores + scores.new_tensor(groove_bias(preferences, section, i))
        p = torch.sigmoid(scores / temperature).numpy()
        draws = rng.random(len(LANES))
        hit = draws < p
        if preferences and preferences[4]:
            # Bass onsets depend on the kick drawn for this very step.
            kick = hit[0] or (section == "Drop" and i % 16 == 0)
            shift = preferences[4] * (2.6 if kick else -1.1)
            hit[4] = draws[4] < torch.sigmoid(scores[4] / temperature + shift).item()
        prev = torch.tensor(hit, dtype=torch.float32).view(1, 1, -1)
        pattern.append(hit.tolist())
    return pattern


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    train(a.path, a.epochs, a.device)
