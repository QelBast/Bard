"""Local per-user model slots shared by Trainer, Studio and Bridge."""

import json
import re
from pathlib import Path

SLOTS = {"composer": "composer", "groove": "groove", "arrangement": "arranger"}


def active(folder: Path):
    file = folder / "active.json"
    if not file.is_file():
        return {}
    items = json.loads(file.read_text(encoding="utf8"))
    result = {}
    for key, name in items.items():
        if key not in SLOTS or not re.fullmatch(key + r"-[0-9a-f]{32}\.pt", name):
            raise ValueError("Некорректная запись в библиотеке моделей.")
        path = folder / name
        if not path.is_file() or path.resolve().parent != folder.resolve():
            raise ValueError(f"Модель {key} недоступна. Восстановите стандартные веса в Trainer.")
        result[SLOTS[key]] = path
    return result


BASES = {"composer": "composer-v4", "groove": "groove-v1", "arrangement": "arrangement-v2-final"}


def choose(folder, slot, name):
    from uuid import uuid4

    if slot not in BASES:
        raise ValueError("Неизвестная модель.")
    if name != "default":
        path = folder / name
        if (
            not re.fullmatch(slot + r"-[0-9a-f]{32}\.pt", name)
            or path.resolve().parent != folder.resolve()
        ):
            raise ValueError("Выберите установленную модель.")
        import torch

        torch.set_num_threads(1)

        def load(file):
            return torch.load(file, map_location="cpu", weights_only=True)

        src = load(path)
        ref = load(Path("runs") / (BASES[slot] + ".pt"))
        w = src["weights"]
        if (
            any(src.get(k) != v for k, v in ref.items() if k not in ("report", "weights"))
            or w.keys() != ref["weights"].keys()
            or any(
                w[k].shape != v.shape or w[k].dtype != v.dtype or not torch.isfinite(w[k]).all()
                for k, v in ref["weights"].items()
            )
        ):
            raise ValueError("Модель несовместима с установленной версией Bard.")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "active.json"
    items = json.loads(target.read_text(encoding="utf8")) if target.exists() else {}
    if name == "default":
        items.pop(slot, None)
    else:
        items[slot] = name
    tmp = folder / (uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(items), encoding="utf8")
    tmp.replace(target)


if __name__ == "__main__":
    import sys

    choose(Path(sys.argv[1]), *sys.argv[2:])
