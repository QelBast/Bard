"""Limit CPU parallelism for Studio inference without changing model weights."""

import os


def threads(default=2):
    return {"eco": 1, "balanced": 2, "fast": min(4, os.cpu_count() or 1)}.get(
        os.environ.get("BARD_CPU"), default
    )
