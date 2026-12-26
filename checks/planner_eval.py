"""Report next-beat test NLL and free-running phrase statistics. Does not emit music."""

import argparse
import json
from pathlib import Path

import torch

from bard.compose import plan
from bard.core import Project
from bard.generate import Sampler
from bard.planner import NAMES, Planner, batch, extract, losses


def main(root, checkpoint):
    torch.set_num_threads(2)
    model = Planner()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"])
    model.eval()
    records = json.loads((root / "dataset/report.json").read_text(encoding="utf8"))["files"]
    seqs = {
        s: [
            extract(Project.load(root / r["path"]), r["phrase_ends"])
            for r in records
            if r["status"] == "accepted" and r["split"] == s and "phrase_ends" in r
        ]
        for s in ("train", "test")
    }
    x, y = batch(seqs["test"], "cpu")
    _, train = batch(seqs["train"], "cpu")
    with torch.inference_mode():
        pred = model(x)[0]
        nll = losses(pred, y)
        prior = []
        for i, z in enumerate(pred):
            ids = train[:, :, i]
            counts = ids[ids >= 0].bincount(minlength=z.shape[-1]).float() + 1
            prior.append(counts.log().expand_as(z))
        baseline = losses(prior, y)
    plans = [plan(model, Sampler(i, 1, 8, 0.92), 32, 1) for i in range(100)]
    lengths = []
    for seq in plans:
        first = 0
        for i, beat in enumerate(seq):
            if beat[-1]:
                lengths.append(i + 1 - first)
                first = i + 1
    print(
        json.dumps(
            dict(
                test_pieces=len(seqs["test"]),
                test_nll=dict(zip(NAMES, nll.tolist())),
                unigram_nll=dict(zip(NAMES, baseline.tolist())),
                plans=len(plans),
                short=sum(n < 4 for n in lengths),
                complete_phrases=len(lengths),
                model_stops=sum(s[-1][-1] == 2 for s in plans),
                min_beats=min(map(len, plans)),
                max_beats=max(map(len, plans)),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    main(**vars(parser.parse_args()))
