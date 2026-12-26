"""Capture Trainer's export control with isolated demonstration data."""

import os
import shutil
import sys
import time
from pathlib import Path
from tkinter import Tk, filedialog, ttk

from capture_trainer import ROOT, button, children, history
from PIL import ImageGrab


def capture(first, second, library):
    runs = ROOT / "runs/Export19-check"
    for name in [first, second]:
        folder = ROOT / "runs/training" / name
        target = runs / name
        target.mkdir(exist_ok=True, parents=True)
        for file in ["job.json", "training.log"]:
            shutil.copy2(folder / file, target / file)
    os.environ["LOCALAPPDATA"] = str(library.resolve())
    root = Tk()
    root.geometry("+6500+6500")
    root.update()
    history(root, runs)
    dlg = root.winfo_children()[0]
    dlg.geometry("+100+100")
    dlg.attributes("-topmost", True)
    table = next(w for w in children(dlg) if isinstance(w, ttk.Treeview))
    table.selection_set(first)
    root.update()
    dest = runs / "Bard19-demo.bardstyle"
    filedialog.asksaveasfilename = lambda **_: str(dest)
    button(dlg, "Экспорт подключённого стиля · .bardstyle").invoke()
    for _ in range(20):
        root.update()
        time.sleep(0.04)
    x, y = dlg.winfo_rootx(), dlg.winfo_rooty()
    ImageGrab.grab((x, y, x + dlg.winfo_width(), y + dlg.winfo_height())).save(
        ROOT / "docs/screens/Export.png"
    )
    root.destroy()
    assert dest.read_bytes() == (ROOT / "runs/Bard19-demo.bardstyle").read_bytes()


if __name__ == "__main__":
    capture(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
