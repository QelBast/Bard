"""Get only the MIDI entries of phoenix1291's CC0 Music Pack 1."""

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

SIZES = [
    17362636,
    34926006,
    41426309,
    38174458,
    33332801,
    23608045,
    77028191,
    84059257,
    30475048,
    83173547,
]


def fetch(index):
    size = SIZES[index - 1]
    url = f"https://opengameart.org/sites/default/files/Music_Pack1_Track_{index}.zip"

    def part(start, end):
        req = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urlopen(req, timeout=40) as r:
            if r.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}":
                raise ValueError((index, r.headers.get("Content-Range")))
            return r.read()

    buf = io.BytesIO()
    buf.seek(size - 4096)
    buf.write(part(size - 4096, size))
    folder = Path("data/arrangement/pack") / str(index)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(buf) as z:
        for entry in z.infolist():
            if entry.filename.lower().endswith((".mid", ".midi")):
                pos = entry.header_offset
                buf.seek(pos)
                buf.write(part(pos, min(size, pos + entry.compress_size + 512)))
                data = z.read(entry)
                assert data.startswith(b"MThd")
                (folder / Path(entry.filename).name).write_bytes(data)
                print(index, entry.filename, len(data), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, range(1, 11)))
