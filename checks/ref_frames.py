from pathlib import Path

import av
from PIL import Image

files = sorted(Path("data/refs").glob("*.mp4"))
out = Path("runs/refs")
out.mkdir(parents=True, exist_ok=True)
sheet = Image.new("RGB", (900, 150 * len(files)))
for i, f in enumerate(files):
    with av.open(str(f)) as c:
        v = c.streams.video[0]
        print(
            f.name,
            round(c.duration / 1e6, 2),
            v.codec_context.width,
            v.codec_context.height,
            [
                (a.name, a.codec_context.sample_rate, a.codec_context.channels)
                for a in c.streams.audio
            ],
        )
        for j, frac in enumerate((0.08, 0.48, 0.88)):
            c.seek(int(c.duration * frac))
            frame = next(c.decode(video=0)).to_image()
            if j == 1:
                frame.save(out / (f.stem + ".png"))
            frame.thumbnail((298, 148))
            sheet.paste(frame, (300 * j, i * 150))
sheet.save(out / "overview.jpg")
