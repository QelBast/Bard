from argparse import ArgumentParser
from pathlib import Path

from .core import read
from .dataset import PROFILES, batches, build


def main():
    parser = ArgumentParser(prog="python -m bard")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert")
    c.add_argument("source")
    c.add_argument("output", type=Path)
    b = sub.add_parser("prepare")
    b.add_argument("manifest")
    b.add_argument("out")
    b.add_argument("--profile", choices=PROFILES, default="core")
    b.add_argument("--width", type=int, default=4)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--budget", type=int, default=2048)
    s = sub.add_parser("batch")
    s.add_argument("path")
    s.add_argument("--npz", action="store_true")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare":
        report = build(**args)
        print(report["counts"])
        if not report["counts"]:
            parser.error("No usable examples. See report.json")
    elif command == "batch":
        export = args.pop("npz")
        batch = next(batches(**args), None)
        if batch is None:
            parser.error("Empty split")
        if export:
            import numpy as np

            with Path(args["path"]).with_suffix(".npz").open("xb") as f:
                np.savez_compressed(f, **batch)
        print({k: v.shape for k, v in batch.items()})
    else:
        path = args["output"]
        if path.exists():
            parser.error("Output already exists")
        p = read(args["source"])
        if path.suffix.lower() == ".bard":
            p.save(path)
        elif path.suffix.lower() in {".mid", ".midi"}:
            p.midi(path)
        elif path.suffix.lower() in {".musicxml", ".xml"}:
            from .score import write_score

            write_score(p, path)
        else:
            parser.error("Use .bard, .mid or .musicxml")


if __name__ == "__main__":
    main()
