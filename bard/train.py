import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .model import BardSmall, objective, pack
from .tokens import VOCAB


def samples(path, size, seed, start_epoch=0):
    with path.open(encoding="utf8") as stream:
        offsets = []
        while True:
            offset = stream.tell()
            if not stream.readline():
                break
            offsets.append(offset)
        if not offsets:
            raise ValueError(f"Empty {path}")
        epoch = start_epoch
        original = offsets
        while True:
            offsets = original.copy()
            random.Random(seed + epoch).shuffle(offsets)
            epoch += 1
            for start in range(0, len(offsets), size):
                batch = []
                for offset in offsets[start : start + size]:
                    stream.seek(offset)
                    batch.append(json.loads(stream.readline()))
                yield batch


@torch.inference_mode()
def validate(model, path, device):
    # Evaluate one window at a time so scores do not depend on batch padding.
    from collections import defaultdict

    totals = defaultdict(float)
    counts = defaultdict(int)
    model.eval()
    with path.open(encoding="utf8") as stream:
        for line in stream:
            s = json.loads(line)
            x, y = pack([s], device, model.config.length)
            totals[s["task"]] += objective(model(x), y).item()
            counts[s["task"]] += 1
    return {task: totals[task] / counts[task] for task in counts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int)
    duration.add_argument("--epochs", type=int)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--resume", type=Path)
    init.add_argument("--init", type=Path, help="Warm start on a new dataset with fresh optimizer")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.epochs is None and args.steps is None:
        args.steps = 10
    if (
        min(args.epochs if args.epochs is not None else args.steps, args.batch) < 1
        or args.output.exists()
    ):
        parser.error("Positive duration/batch and a new output path required")
    if args.bf16 and (
        args.device != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        parser.error("BF16 requires a compatible CUDA device")
    if args.resume and args.epochs is None:
        parser.error("Use --epochs with --resume (total target epochs)")
    report = json.loads((args.dataset / "report.json").read_text(encoding="utf8"))
    if list(report["vocab"].items()) != list(VOCAB.items()):
        raise ValueError("Incompatible token schema")
    checksum = hashlib.sha256()
    for name in ("report.json", "train.jsonl", "validation.jsonl"):
        with (args.dataset / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
    with (args.dataset / "train.jsonl").open("rb") as stream:
        n = sum(1 for _ in stream)
    per_epoch = math.ceil(n / args.batch)
    if not n:
        raise ValueError("No training data")
    steps = args.steps or args.epochs * per_epoch
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = BardSmall().to(args.device)
    if args.init:
        base = torch.load(args.init, weights_only=True, map_location="cpu")
        if base["profile"] != report["profile"] or list(base["vocab"].items()) != list(
            VOCAB.items()
        ):
            parser.error("Incompatible source profile or vocabulary")
        model.load_state_dict(base["weights"])
        del base
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    settings = dict(
        dataset_sha256=checksum.hexdigest(),
        batch=args.batch,
        seed=args.seed,
        bf16=args.bf16,
        device=args.device,
    )
    start = 0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        if state["settings"] != settings or state["steps"] % per_epoch or state["steps"] >= steps:
            raise ValueError("Incompatible dataset, options or epoch boundary")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["steps"]
        del state
    batches = samples(args.dataset / "train.jsonl", args.batch, args.seed, start // per_epoch)
    print(
        args.device,
        sum(p.numel() for p in model.parameters()),
        n,
        "examples",
        steps,
        "steps",
        flush=True,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    latest = args.output.with_suffix(".resume.pt")
    if latest.exists() or latest == args.output:
        parser.error("Reserved resume path already exists")
    begin = time.monotonic()
    for i in range(start, steps):
        model.train()
        x, y = pack(next(batches), args.device, model.config.length)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = objective(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if i == start or (i + 1) % 100 == 0 or i == steps - 1:
            print(i + 1, round(loss.item(), 5), round(time.monotonic() - begin, 2), "s", flush=True)
        if (i + 1) % per_epoch == 0 or i + 1 == steps:
            payload = dict(
                config=asdict(model.config),
                weights=model.state_dict(),
                vocab=VOCAB,
                steps=i + 1,
                seed=args.seed,
                profile=report["profile"],
                settings=settings,
            )
            if args.epochs:
                tmp = latest.with_suffix(".tmp")
                with tmp.open("xb") as f:
                    torch.save(
                        dict(
                            **payload,
                            optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
                        ),
                        f,
                    )
                tmp.replace(latest)
            validation = validate(model, args.dataset / "validation.jsonl", args.device)
            print("Validation by task:", validation or "no held-out samples", flush=True)
            if args.device == "cuda":
                print(
                    "Peak allocated MiB",
                    round(torch.cuda.max_memory_allocated() / 2**20),
                    flush=True,
                )
    with args.output.open("xb") as f:
        torch.save(dict(**payload, validation=validation), f)


if __name__ == "__main__":
    main()
