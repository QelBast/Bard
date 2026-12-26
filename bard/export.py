"""Export a fixed-capacity next-event graph, validate it against full causal PyTorch."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .model import OUTPUTS, BardSmall, Config, Step
from .tokens import BAR, FIELDS, MASK, VOCAB, row


@torch.inference_mode()
def export(checkpoint, path, capacity):
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if list(data["vocab"].items()) != list(VOCAB.items()):
        raise ValueError("Incompatible schema")
    m = BardSmall(Config(**data["config"]))
    m.load_state_dict(data["weights"])
    graph = Step(m, capacity).eval()
    cache = graph.empty().numpy()
    inputs = (
        torch.zeros(1, 1, len(FIELDS), dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.from_numpy(cache),
    )
    torch.onnx.export(
        graph,
        inputs,
        str(path),
        input_names=["event", "position", "cache"],
        output_names=["logits", "delta"],
        dynamo=False,
        opset_version=17,
        external_data=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    rows = np.array(
        ([row(BAR), row(MASK, track=1), [0] * len(FIELDS)] * 16)[:capacity], dtype=np.int32
    )
    expected = m(torch.tensor(rows[None], dtype=torch.long))[0].numpy()
    times = []
    actual = []
    for i, event in enumerate(rows):
        start = time.perf_counter()
        logits, delta = session.run(
            None, dict(event=event[None, None], position=np.array([i], np.int32), cache=cache)
        )
        cache[:, :, :, :, i : i + 1, :] = delta
        times.append((time.perf_counter() - start) * 1000)
        actual.append(logits[0, 0])
    np.testing.assert_allclose(expected, actual, atol=1e-4, rtol=1e-4)
    report = dict(
        capacity=capacity,
        bytes=path.stat().st_size,
        cache_bytes=cache.nbytes,
        vocab=VOCAB,
        outputs=OUTPUTS,
        profile=data["profile"],
        steps=data["steps"],
        max_abs_error=float(np.max(np.abs(expected - actual))),
        cpu_median_ms=float(np.median(times[1:] or times)),
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--capacity", type=int, default=512)
    export(**vars(parser.parse_args()))
