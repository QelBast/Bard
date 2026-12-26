"""Compare dynamic INT8 with the exported FP32 graph on the same input events."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from .tokens import BAR, FIELDS, MASK, NOTE, row


def check(source):
    meta = json.loads(source.with_suffix(".json").read_text())
    dest = source.with_suffix(".int8.onnx")
    if dest.exists() or dest.with_suffix(".json").exists():
        raise FileExistsError(dest)
    quantize_dynamic(
        source, dest, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8
    )
    n = min(96, meta["capacity"])
    events = (
        [
            row(BAR),
            row(MASK, track=1),
            [0] * len(FIELDS),
            row(NOTE, track=1, pitch=49, velocity=78, duration=13, position=1),
        ]
        * 24
    )[:n]

    def run(path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        cache = np.zeros(session.get_inputs()[2].shape, dtype=np.float32)
        times = []
        outputs = []
        for i, event in enumerate(events):
            inputs = dict(
                event=np.array([[event]], np.int32), position=np.array([i], np.int32), cache=cache
            )
            start = time.perf_counter()
            out, delta = session.run(None, inputs)
            cache[:, :, :, :, i : i + 1, :] = delta
            times.append((time.perf_counter() - start) * 1000)
            outputs.append(out)
        return np.array(outputs), float(np.median(times[4:] or times))

    reference, fp_ms = run(source)
    result, int_ms = run(dest)
    if not np.isfinite(result).all():
        raise ValueError("Invalid INT8 result")
    meta.update(
        bytes=dest.stat().st_size,
        fp32_bytes=source.stat().st_size,
        cpu_median_ms=int_ms,
        fp32_median_ms=fp_ms,
        positions=n,
        max_abs_error=float(np.abs(result - reference).max()),
        mean_abs_error=float(np.abs(result - reference).mean()),
    )
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    check(parser.parse_args().source)
