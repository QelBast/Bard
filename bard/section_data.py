"""Fetch pinned functional annotations for bard.sections."""

import hashlib
import struct
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

HARMONIX = (
    "https://codeload.github.com/urinieto/harmonixset/zip/64abeb509429e73d74559fb98e621dac866efea1"
)
RAVEFORM = (
    "https://huggingface.co/datasets/taejunkim/raveform/resolve/"
    "f0fbae800603608c7d7a4f860524888313f92395/raveform.zip?download=true"
)


def download(name, digest, url, byte_range=None):
    path = Path("data/sections") / name
    if path.exists():
        data = path.read_bytes()
    else:
        request = Request(url, headers={"Range": byte_range} if byte_range else {})
        with urlopen(request, timeout=90) as response:
            if byte_range and response.status != 206:
                raise ValueError("Raveform requires byte-range support")
            data = response.read(600000 if byte_range else 18000000)
        if byte_range:
            # Only the local ZIP entry for structures/segments.json.
            size, extra = struct.unpack_from("<HH", data, 26)
            if data[30 : 30 + size] != b"raveform/structures/segments.json":
                raise ValueError("Unexpected archive entry")
            data = zlib.decompress(data[30 + size + extra :], -15)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected content in {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        path.write_bytes(data)
    print(path, "OK")


if __name__ == "__main__":
    download(
        "harmonix.zip", "80125bc3d747d2bf594c137c3c4cf084ec4be8093f765c44a5e8b73de4a3af71", HARMONIX
    )
    download(
        "segments.json",
        "ab7d0b2d0dd74c645794ca9c085f30b5de42202bdc544069b035e05d97237708",
        RAVEFORM,
        "bytes=5142283-5734830",
    )
