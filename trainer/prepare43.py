"""Fetch only pinned metadata and public-domain grids, never the song archives."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

FILES = {
    "labels.tar.gz": (
        "https://zenodo.org/records/15734094/files/hh_trp_json.tar.gz?download=1",
        "d6b175e0676b122e5c52b89436d0dcedb2a85115a9825ef80de6209c91f9a369",
    ),
    "grooves.json": (
        "https://huggingface.co/datasets/Janady07/groovesteps-drum-patterns/resolve/main/drum_patterns.json",
        "635d3ad3c251ec0baa3fcc71374c785c219bc6e00cc1b85ac78e8f026bb9da0c",
    ),
}


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url, timeout=60) as response:
                data = response.read(2_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Проверьте источник {name}: контрольная сумма не совпадает")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print(name, len(data))


if __name__ == "__main__":
    prepare(Path("data/43"))
