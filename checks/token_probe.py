"""Count positions for explicit MIDI schemas, not library-specific benchmarks.
Only timing, track and multiplicity are needed. No musical content or dependencies.
"""
from collections import Counter
from fractions import Fraction

BARS, TRACKS = 16, 5
GRID = 24  # positions per quarter


def timing(tick, ppq, grid):
    slot = round(Fraction(tick * grid, ppq))
    return slot, tick - round(Fraction(slot * ppq, grid))


def restore(slot, residual, ppq, grid):
    return round(Fraction(slot * ppq, grid)) + residual


def measure(events):
    # Each key is (bar, position, track); value is number of simultaneous notes.
    notes = sum(events.values())
    onsets = len({(bar, pos) for bar, pos, track in events})
    groups = len(events)
    return {
        "notes": notes,
        "onsets": onsets,
        "remi_like": BARS + onsets + 4 * notes,
        "group_track": BARS + onsets + groups + 3 * notes,
        "compound": BARS + notes,
        "grid_track": BARS * 4 * GRID * TRACKS,
    }


def fixture(stride, multiplicities):
    assert len(multiplicities) == TRACKS
    return Counter({(bar, pos, track): count
                    for bar in range(BARS)
                    for pos in range(0, 4 * GRID, stride)
                    for track, count in enumerate(multiplicities) if count})


if __name__ == "__main__":
    for label, stride, counts in [
        ("sparse", 24, (1, 0, 0, 0, 1)),
        ("aligned", 12, (1, 1, 1, 1, 1)),
        ("poly", 12, (1, 1, 3, 1, 2)),
        ("dense", 6, (1, 1, 3, 1, 2)),
    ]:
        print(label, measure(fixture(stride, counts)))
    for grid in (4, 12, 24, 48):
        for ppq in (96, 100, 480, 960):
            for tick in range(4 * ppq + 1):
                slot, delta = timing(tick, ppq, grid)
                assert restore(slot, delta, ppq, grid) == tick
        errors = [abs(timing(t, 480, grid)[1]) for t in range(480)]
        print(grid, "slots/quarter; max error ms at 120 bpm:",
              round(max(errors) * 500 / 480, 3), "residual roundtrip OK")
    assert timing(1919, 480, GRID) == (96, -1)  # boundary owned by original bar
