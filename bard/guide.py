"""Lock the arrangement and read harmonic anchors from the unmodified parts."""

from collections import Counter

from .groove import SECTIONS


def extract(song, target, bars):
    bar = song.ppq * 4
    starts = [(e["time"] // bar, e["text"]) for e in song.tracks[0].events if e["type"] == "marker"]
    sections = []
    if not starts or starts[0][0] or song.tracks[0].end != bar * bars:
        raise ValueError("Для замены партии нужен проект Bard с разметкой секций.")
    for (first, name), end in zip(starts, [x for x, _ in starts[1:]] + [bars]):
        if name not in SECTIONS or end <= first or (end - first) % 4:
            raise ValueError("Проверьте названия и длину секций Bard.")
        sections.append(dict(name=name, first_bar=first + 1, bars=end - first))

    votes = [Counter() for _ in range(bars)]
    bass = [Counter() for _ in range(bars)]
    for track in song.tracks[1:]:
        if track.name == target or track.role == "drums":
            continue
        weight = {"pad": 8, "chords": 5, "arp": 3, "bass": 4}.get(track.role, 1)
        for n in track.notes:
            i = min(bars - 1, (n.start + 32) // bar)
            votes[i][n.pitch % 12] += weight * min(480, n.end - n.start)
            if track.role == "bass":
                bass[i][n.pitch % 12] += n.end - n.start

    guide = []
    for counts, roots in zip(votes, bass):
        root = (roots or counts).most_common(1)
        if not root:
            guide.append(None)
            continue
        base = root[0][0]
        # Prefer a complete triad to a passing tone or an inversion.
        choices = [
            [r, (r + third) % 12, (r + fifth) % 12]
            for r in ([base] if roots else counts)
            for third, fifth in [(4, 7), (3, 7), (3, 6), (5, 7)]
        ]
        best = max(choices, key=lambda chord: sum(counts[p] for p in chord))
        guide.append(best if sum(p in counts for p in best) >= 2 else None)
    return sections, guide
