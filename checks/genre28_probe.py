"""Design spike only. No writes to checkpoints, Trainer or Studio."""

import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path.cwd()))
from bard.composer import GENRES
from bard.groove import LANES, STYLES, Groove, rhythm

catalog = json.loads(Path("docs/genre28-catalog.json").read_text(encoding="utf8"))


def words(text):
    return " " + " ".join(re.findall(r"[a-zа-я0-9]+", text.casefold().replace("ё", "е"))) + " "


def resolve(text):
    query = words(text)
    # Keep specific labels over their own substrings, not over independent requests.
    spans = [
        (m.start(), m.end(), profile["id"])
        for profile in catalog["profiles"]
        for alias in profile["aliases"]
        for m in re.finditer(r"(?<= )" + re.escape(words(alias).strip()) + r"(?= )", query)
    ]
    hits = {
        genre
        for a, b, genre in spans
        if not any(c <= a and d >= b and d - c > b - a for c, d, _ in spans)
    }
    if re.search(r" (?:techno|техно|trance|транс|house|хаус|dnb|днб) ", query):
        return "clarify"
    ambiguous = any(
        words(alias) in query
        for profile in catalog["profiles"]
        for alias in profile.get("needs_context", [])
    )
    if ambiguous and "riddim-dubstep" not in hits:
        return "clarify"
    return hits.pop() if len(hits) == 1 else "clarify"


def validate():
    assert list(GENRES) == catalog["legacy_order"]
    assert len({p["id"] for p in catalog["profiles"]}) == 5
    for profile in catalog["profiles"]:
        assert profile["status"] == "design"
        for alias in profile["aliases"]:
            assert resolve(alias) == profile["id"], alias
        assert all(0 <= x <= 1 for x in profile["controls"].values())
    cases = {
        "мелодичный дабстеп, 145 BPM": "melodic-dubstep",
        "Бразильский ФОНК!": "brazilian-phonk",
        "Melodic-Dubstep": "melodic-dubstep",
        "riddim": "clarify",
        "фонк": "clarify",
        "dub": "clarify",
        "бростеп и бразильский фонк": "clarify",
        "dubstepper": "clarify",
        "dubstep и Brazilian Phonk": "clarify",
        "Trance + Brostep": "clarify",
        "melodic dubstep и dubstep": "clarify",
        "baile funk": "clarify",
        "бро-степ": "brostep",
        "riddim dubstep": "riddim-dubstep",
        "дабстеп": "dubstep",
    }
    for text, genre in cases.items():
        assert resolve(text) == genre, text
    return len(cases) + sum(len(p["aliases"]) for p in catalog["profiles"])


class Residual(nn.Module):
    def __init__(self, base, down, up):
        super().__init__()
        self.base = base
        self.down = down
        self.up = up

    def forward(self, x):
        return self.base(x) + (x @ self.down.T) @ self.up.T


@torch.inference_mode()
def probe():
    torch.set_num_threads(1)
    torch.manual_seed(28)
    state = torch.load("runs/groove-v1.pt", map_location="cpu", weights_only=True)
    assert tuple(state["lanes"]) == LANES and tuple(state["styles"]) == STYLES
    models = [Groove().eval() for _ in range(3)]
    for m in models:
        m.load_state_dict(state["weights"])
    rank = 4
    down = torch.randn(rank, 64) * 0.05
    up = torch.randn(8, rank) * 0.05
    models[1].head = Residual(models[1].head, down, up)
    models[2].head.weight.add_(up @ down)
    inputs = torch.randn(1024, 64)
    diff = float((models[1].head(inputs) - models[2].head(inputs)).abs().max())
    assert diff < 1e-5

    def trial(idx, seed):
        rng = np.random.default_rng(seed)
        start = time.perf_counter()
        output = [rhythm(models[idx], "breaks", "Drop", rng) for _ in range(16)]
        return 1000 * (time.perf_counter() - start), output

    times = [[], [], []]
    for i in range(10):
        outputs = {}
        for j in range(3):
            idx = (j + i) % 3
            elapsed, outputs[idx] = trial(idx, i)
            if i:
                times[idx].append(elapsed)
        assert outputs[1] == outputs[2]
    return dict(
        route_checks=validate(),
        threads=1,
        torch=str(torch.__version__),
        seed=28,
        rank=rank,
        parameters=down.numel() + up.numel(),
        max_error=diff,
        four_bar_calls_per_trial=16,
        median_ms=dict(
            zip(("base", "separate", "merged"), map(statistics.median, times), strict=True)
        ),
        raw_ms=times,
    )


if __name__ == "__main__":
    result = probe()
    print(result["median_ms"], result["route_checks"], result["max_error"])
    Path("docs/genre28-probe.json").write_text(json.dumps(result, indent=2) + "\n")
