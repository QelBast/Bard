"""One gradient step over a prepared Bard batch. Run using a Python with torch."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


def main(path):
    torch.manual_seed(1)
    torch.set_num_threads(2)
    with np.load(path, allow_pickle=False) as data:
        x, y, valid, active = [
            torch.from_numpy(data[k])
            for k in ("context", "target", "context_valid", "target_valid")
        ]
    vocab = json.loads(path.with_name("report.json").read_text(encoding="utf8"))["vocab"]
    width = 32
    embeddings = nn.ModuleList(nn.Embedding(n, width, padding_idx=0) for n in vocab.values())
    encoder = nn.TransformerEncoderLayer(width, 4, 64, batch_first=True, dropout=0)
    # Only test the kind head, shifted by one with an explicit start vector.
    head = nn.Linear(width, vocab["kind"])
    optimizer = torch.optim.AdamW(
        [*embeddings.parameters(), *encoder.parameters(), *head.parameters()]
    )

    def embed(rows):
        return sum(table(rows[:, :, i]) for i, table in enumerate(embeddings))

    prefix = embed(x)
    start = torch.ones(len(x), 1, width)
    inputs = torch.cat((prefix, start, embed(y[:, :-1])), dim=1)
    mask = torch.ones(inputs.shape[1], inputs.shape[1], dtype=torch.bool).triu(1)
    outputs = encoder(
        inputs, src_mask=mask, src_key_padding_mask=~torch.cat((valid, active), dim=1)
    )
    loss = nn.functional.cross_entropy(head(outputs[:, x.shape[1] :])[active], y[:, :, 0][active])
    before = head.weight.detach().clone()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and not torch.equal(before, head.weight)
    print(
        f"CPU step OK: {len(x)} examples, {int(active.sum())} target positions, kind loss {loss.item():.4f}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
