"""Exercise the actual Tk mixer with two local, preselected test runs."""

import sys
import time
from pathlib import Path
from tkinter import Tk, Toplevel, filedialog, ttk

from PIL import ImageGrab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainer.library import history  # noqa: E402


def children(w):
    for ch in w.winfo_children():
        yield ch
        yield from children(ch)


def button(w, text):
    return next(c for c in children(w) if isinstance(c, ttk.Button) and c.cget("text") == text)


def capture(reference, a, b):
    root = Tk()
    root.geometry("+6500+6500")
    root.update()
    history(root, ROOT / "runs/training")
    dlg = root.winfo_children()[0]
    dlg.geometry("+6500+6500")
    root.update()
    table = next(w for w in children(dlg) if isinstance(w, ttk.Treeview))
    table.selection_set(a, b)
    button(dlg, "Смешать").invoke()
    win = next(w for w in children(dlg) if isinstance(w, Toplevel))
    win.transient("")
    win.deiconify()
    win.geometry("+100+100")
    win.attributes("-topmost", True)
    filedialog.askopenfilename = lambda **_: str(reference.resolve())
    pick = button(win, "Автоподбор по MIDI")
    pick.invoke()
    deadline = time.monotonic() + 45
    while pick.instate(["disabled"]) and time.monotonic() < deadline:
        root.update()
        time.sleep(0.03)
    root.update()
    win.lift()
    for _ in range(20):
        root.update()
        time.sleep(0.04)
    root.update()
    x, y = win.winfo_rootx(), win.winfo_rooty()
    print(x, y, win.winfo_viewable(), win.state(), win.winfo_geometry(), win.attributes("-alpha"))
    img = ImageGrab.grab((x, y, x + win.winfo_width(), y + win.winfo_height()))
    print(img.getextrema())
    img.save(ROOT / "docs/screens/Trainer.png")
    root.destroy()


if __name__ == "__main__":
    capture(Path(sys.argv[1]), *sys.argv[2:])
