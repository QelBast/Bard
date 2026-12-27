"""Inspection, learning curves and local publication for Bard Trainer."""

import json
import os
import re
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np


def inspect(model, path):
    if model == "composer":
        with np.load(path, allow_pickle=False) as data:
            counts = []
            for key in ("train", "validation", "test"):
                a = data[key]
                if (
                    a.ndim != 3
                    or a.shape[1:] != (32, 4)
                    or not len(a)
                    or not np.issubdtype(a.dtype, np.integer)
                    or a.min() < 0
                    or a[:, :, :3].max() >= 27
                    or a[:, :, 3].max() >= 4
                ):
                    raise ValueError("Нужны целочисленные окна Composer 32 × 4.")
                counts.append(len(a))
        return "Окна обучения / проверки / теста   " + " / ".join(map(str, counts))
    if model == "arrangement":
        entries = json.loads(path.read_text(encoding="utf8"))
        seen = {}
        for row in entries:
            if not Path(row["path"]).is_file() or not row.get("roles"):
                raise ValueError("Проверьте пути и роли в манифесте.")
            if seen.setdefault(row["work"], row["split"]) != row["split"]:
                raise ValueError("Произведение попало в разные выборки.")
        if set(seen.values()) != {"train", "val", "test"}:
            raise ValueError("Нужны train, val и test.")
        return f"Файлов {len(entries)}   ·   Произведений {len(seen)}"
    raise ValueError("Groove создаёт синтетические упражнения самостоятельно.")


def curve(folder):
    log = folder / "training.log"
    if not log.exists():
        return []
    return [
        float(x)
        for x in re.findall(
            r"(?:(?:train|val)_nll|val_loss)=(\d+\.\d+)",
            log.read_text(encoding="utf8", errors="replace"),
        )
    ]


def publish(folder, library, amount=1.0, base=None, mix=None):
    info = json.loads((folder / "job.json").read_text())
    model = info["model"]
    if model in ("reference31", "stems33"):
        raise ValueError("Откройте profile.bardref в окне «Аудиореференсы» Studio.")
    if model == "expression39":
        raise ValueError(
            "В Studio откройте «Звук» → «Исполнение» → «Профиль лида» и выберите profile.bardexpr."
        )
    if model == "drop36":
        raise ValueError("В Studio выберите «Звук» → «Модель дропа» и откройте profile.barddrop.")
    if model == "producer":
        raise ValueError("Откройте profile.bardproducer в окне анализа звучания Studio.")
    if model == "dataset45":
        raise ValueError("Выберите папку corpus в режиме обучения Trap.")
    if model in ("stem44", "refine45"):
        raise ValueError("Откройте projects → track.bard в Studio.")
    if model == "transcribe43":
        raise ValueError("Откройте папку midi в результатах запуска.")
    if model == "groove51":
        raise ValueError("В Studio откройте «Звук» → «Грув» → «Профиль грува».")
    if model == "punch50":
        raise ValueError("В Studio выберите Trap и откройте «Звук» → «Развитие» → «Профиль баса».")
    if model == "evolution49":
        raise ValueError(
            "В Studio выберите Trap и откройте «Звук» → «Профиль фраз» → model.bardevo."
        )
    if model == "harmony56":
        raise ValueError("В Studio выберите «Звук» → «Гармония» → «Профиль MIDI».")
    if model == "realism55":
        raise ValueError("В Studio выберите «Звук» → «Ритм и игра» → «Открыть банк».")
    if model == "lab54":
        raise ValueError("В Studio выберите «Звук» → «Лаборатория» → «Загрузить профиль».")
    if model == "designer53":
        raise ValueError("В Studio откройте «Звук» → «Инструменты» → «Профиль Trainer».")
    if model == "timbre52":
        raise ValueError("В Studio откройте «Звук» → «Тембры» → «Профиль тембров».")
    if model == "sample48":
        raise ValueError("В Studio откройте «Звук» → «Профиль ударных» и выберите kit.bardsamples.")
    if model in ("trap42", "transfer43", "genre46", "melody47"):
        raise ValueError(
            "В Studio выберите жанр Trap, откройте «Звук» → «Сеть Trap…» и выберите model.bardtrap."
        )
    if model == "genre":
        raise ValueError(
            "В Studio выберите «Звук» → «Загрузить адаптер» и откройте файл .bardgenre из папки запуска."
        )
    if (
        model not in ("composer", "groove", "arrangement")
        or info["status"] != "ready"
        or not any(folder.glob("preview-*/track.mid"))
    ):
        raise ValueError("Выберите готовый запуск с пробным MIDI.")
    library.mkdir(parents=True, exist_ok=True)
    file = library / "active.json"
    current = json.loads(file.read_text()) if file.exists() else {}
    name = model + "-" + uuid4().hex + ".pt"
    adapter = folder / "composer.style.pt"
    if mix is not None or model == "composer" and adapter.exists():
        if __package__:
            from .adapter import blend
        else:
            from adapter import blend
        styles = mix if mix is not None else [(folder, 1)]
        if (
            model != "composer"
            or folder not in [f for f, _ in styles]
            or len({f.resolve() for f, _ in styles}) != len(styles)
        ):
            raise ValueError("Выберите разные адаптеры Composer.")
        for f, _ in styles:
            job = json.loads((f / "job.json").read_text())
            if (
                job.get("status") != "ready"
                or job.get("model") != "composer"
                or not (f / "composer.style.pt").is_file()
                or not any(f.glob("preview-*/track.mid"))
            ):
                raise ValueError(f"{f.name} — нужен готовый адаптер с пробным MIDI.")
        blend(
            base or Path(__file__).resolve().parents[1] / "runs/composer-v4.pt",
            [(f / "composer.style.pt", w) for f, w in styles],
            amount,
            library / name,
        )
        (library / name).with_suffix(".json").write_text(
            json.dumps(dict(strength=amount, styles={f.name: w for f, w in styles}), indent=2)
        )
    else:
        shutil.copyfile(folder / (model + ".pt"), library / name)
    current[model] = name
    tmp = library / (name + ".tmp")
    tmp.write_text(json.dumps(current))
    tmp.replace(file)
    return name


def draw(canvas, items):
    canvas.delete("all")
    groups = [(name, curve(folder)) for name, folder in items]
    values = [v for _, seq in groups for v in seq]
    if not values:
        canvas.create_text(
            15, 30, anchor="w", text="Выберите до двух запусков с журналами эпох", fill="white"
        )
        return
    lo, hi = min(values), max(values)
    for i, (name, seq) in enumerate(groups):
        if not seq:
            continue
        color = ("#7de5d4", "#ffb377")[i]
        canvas.create_text(
            15,
            14 + i * 20,
            anchor="w",
            fill=color,
            text=f"{name}    ·    минимум {min(seq):.5f}   ·   эпоха {seq.index(min(seq)) + 1}",
        )
        points = [
            (
                62
                + min(590, canvas.winfo_width() - 96)
                * j
                / max(1, max(len(s) for _, s in groups) - 1),
                153 - 90 * (v - lo) / max(hi - lo, 0.000001),
            )
            for j, v in enumerate(seq)
        ]
        if len(points) > 1:
            canvas.create_line(*points, fill=color, width=2)
        for x, y in points:
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="")
    for y, v in ((63, hi), (153, lo)):
        canvas.create_text(6, y, anchor="w", text=f"{v:.4f}", fill="#bdcacf")


def history(root, runs):
    import tkinter as tk
    from tkinter import messagebox, ttk

    library = Path(os.environ["LOCALAPPDATA"]) / "Bard Studio" / "models-v1"
    dlg = tk.Toplevel(root)
    dlg.title("Bard Trainer · Эксперименты")
    dlg.geometry("930x615")
    dlg.configure(bg="#101417")
    table = ttk.Treeview(
        dlg, columns=("model", "state", "data", "epochs", "best"), height=8, show="headings"
    )
    for k, title, w in zip(
        table["columns"],
        ["Модель", "Статус", "Корпус", "Эпохи", "Мин. ошибка"],
        [140, 100, 205, 70, 105],
        strict=True,
    ):
        table.heading(k, text=title)
        table.column(k, width=w)
    table.pack(fill="both", expand=True, padx=14, pady=10)
    records = {}
    for p in sorted(runs.glob("*/job.json"), reverse=True):
        try:
            row = json.loads(p.read_text(encoding="utf8"))
            seq = curve(p.parent)
            data = row.get("dataset") or ""
            table.insert(
                "",
                "end",
                iid=p.parent.name,
                values=(
                    row.get("genre", row["model"]),
                    row["status"],
                    Path(data).name or "Стандартный",
                    row["epochs"],
                    f"{min(seq):.5f}" if seq else "—",
                ),
            )
            records[p.parent.name] = row
        except (OSError, ValueError, KeyError):
            continue
    canvas = tk.Canvas(dlg, height=176, bg="#1a2125", highlightthickness=0)
    canvas.pack(fill="x", padx=14)
    info = tk.StringVar(value="Ctrl + щелчок для сравнения двух запусков одной модели и корпуса")
    tk.Label(dlg, textvariable=info, bg="#101417", fg="white").pack(pady=6)

    def selected(*_):
        ids = table.selection()
        if len(ids) > 2 or len({(records[k]["model"], records[k].get("dataset")) for k in ids}) > 1:
            info.set(
                "Для сравнения нужен один корпус. Для смеси выберите 2–4 адаптера и нажмите «Смешать»."
            )
            draw(canvas, [])
            return
        info.set("  ·  ".join(ids))
        draw(canvas, [(k, runs / k) for k in ids])

    table.bind("<<TreeviewSelect>>", selected)
    canvas.bind("<Configure>", selected)

    def activate(reset=False):
        try:
            if reset:
                if messagebox.askyesno(
                    "Модели", "Вернуть все стандартные модели Studio?", parent=dlg
                ):
                    (library / "active.json").unlink(missing_ok=True)
                    info.set("Стандартные модели восстановлены")
            else:
                if len(table.selection()) != 1:
                    raise ValueError("Выберите один запуск.")
                folder = runs / table.selection()[0]
                use_style = (folder / "composer.style.pt").is_file()
                amount = int(strength.get()) if use_style else 100
                label = f"Сила стиля {amount}%." if use_style else ""
                if messagebox.askyesno(
                    "Модели",
                    f"Использовать {folder.name} для новых проектов Studio и Bridge? {label}",
                    parent=dlg,
                ):
                    publish(folder, library, amount / 100)
                    info.set("Подключено   ·   " + folder.name + "  " + label)
        except Exception as e:
            messagebox.showerror("Модели", str(e), parent=dlg)

    def mixer():
        folders = [runs / k for k in table.selection()]
        if not 2 <= len(folders) <= 4 or not all(
            (f / "composer.style.pt").is_file() for f in folders
        ):
            messagebox.showinfo(
                "Стили",
                "С Ctrl выберите от двух до четырёх запусков со своими MIDI и адаптерами Composer.",
                parent=dlg,
            )
            return
        win = tk.Toplevel(dlg)
        win.title("Смешивание стилей")
        win.transient(dlg)
        win.grab_set()
        ttk.Label(
            win, text=f"Сила смеси {strength.get()}%   ·   Доли пересчитываются автоматически"
        ).pack(padx=16, pady=12)
        values = [tk.IntVar(value=50) for _ in folders]
        labels = [tk.StringVar() for _ in folders]

        def refresh(*_):
            total = sum(v.get() for v in values)
            for v, percent in zip(values, labels, strict=True):
                percent.set(f"{v.get() / total:.1%}" if total else "0%")

        for f, v, percent in zip(folders, values, labels, strict=True):
            row = ttk.Frame(win)
            row.pack(fill="x", padx=16, pady=6)
            ttk.Label(
                row, text=Path(records[f.name].get("dataset") or "").name + "   ·   " + f.name
            ).pack(anchor="w")
            tk.Scale(
                row, from_=0, to=100, orient="horizontal", length=350, variable=v, command=refresh
            ).pack(side="left")
            ttk.Label(row, textvariable=percent, width=8).pack(side="right")
        refresh()

        def apply_mix():
            try:
                mix = [(f, v.get()) for f, v in zip(folders, values, strict=True)]
                publish(folders[0], library, int(strength.get()) / 100, mix=mix)
                info.set(
                    "Подключена смесь   ·   " + " / ".join(percent.get() for percent in labels)
                )
                win.destroy()
            except Exception as exc:
                messagebox.showerror("Стили", str(exc), parent=win)

        note = tk.StringVar(value="Для автоподбора выберите свой MIDI с желаемым стилем.")
        ttk.Label(win, textvariable=note, wraplength=425).pack(padx=14, pady=6)

        def auto():
            import subprocess
            import sys
            from tkinter import filedialog

            file = filedialog.askopenfilename(
                parent=win, title="Эталон для смеси", filetypes=[("MIDI", "*.mid *.midi")]
            )
            if not file:
                return
            args = [
                sys.executable,
                "-m",
                "trainer.auto_mix",
                file,
                str(int(strength.get()) / 100),
                *[str((f / "composer.style.pt").resolve()) for f in folders],
            ]
            proc = subprocess.Popen(
                args,
                cwd=Path(__file__).resolve().parents[1],
                stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            pick.configure(state="disabled")
            commit.configure(state="disabled")
            note.set("Сравниваю смеси на CPU…")

            def close_search(e):
                if e.widget is win and proc.poll() is None:
                    proc.terminate()

            win.bind("<Destroy>", close_search, add="+")

            def poll():
                if proc.poll() is None:
                    win.after(100, poll)
                    return
                pick.configure(state="normal")
                commit.configure(state="normal")
                try:
                    result = json.loads(proc.communicate()[0])
                    if "error" in result:
                        raise ValueError(result["error"])
                    for v, x in zip(values, result["weights"], strict=True):
                        v.set(x)
                    refresh()
                    note.set(
                        f"Смесей {result['tested']}   ·   Ошибка на MIDI {result['before']:.4f} → {result['after']:.4f}. Проверьте доли."
                    )
                except Exception as e:
                    note.set("Не удалось подобрать смесь. " + str(e))

            poll()

        actions = ttk.Frame(win)
        actions.pack(pady=14, padx=14)
        pick = ttk.Button(actions, text="Автоподбор по MIDI", command=auto)
        pick.pack(side="left")
        commit = ttk.Button(actions, text="Подключить смесь к Studio", command=apply_mix)
        commit.pack(side="left", padx=8)

    def export_style():
        import sys
        from tkinter import filedialog

        try:
            root_dir = Path(__file__).resolve().parents[1]
            if str(root_dir) not in sys.path:
                sys.path.insert(0, str(root_dir))
            from bard.model_library import active
            from bard.portable import pack

            model = active(library).get("composer")
            if not model:
                raise ValueError("Сначала подключите адаптер Composer или смесь.")
            path = filedialog.asksaveasfilename(
                parent=dlg,
                title="Экспорт подключённого Composer",
                defaultextension=".bardstyle",
                filetypes=[("Bard Style", "*.bardstyle")],
            )
            if path:
                if Path(path).suffix.lower() != ".bardstyle":
                    raise ValueError("Укажите расширение .bardstyle")
                pack(model, Path(path), root_dir / "runs/composer-v4.pt")
                info.set("Готово   ·   " + Path(path).name)
        except Exception as e:
            messagebox.showerror("Экспорт стиля", str(e), parent=dlg)

    ttk.Button(dlg, text="Экспорт подключённого стиля · .bardstyle", command=export_style).pack()
    bar = ttk.Frame(dlg)
    bar.pack(pady=8)
    ttk.Label(bar, text="Сила адаптера, %").pack(side="left")
    strength = ttk.Combobox(bar, values=[0, 25, 50, 75, 100], width=5, state="readonly")
    strength.current(4)
    strength.pack(side="left", padx=8)
    ttk.Button(
        bar,
        text="Открыть запуск",
        command=lambda: os.startfile(runs / table.selection()[0]) if table.selection() else None,
    ).pack(side="left")
    ttk.Button(bar, text="Смешать", command=mixer).pack(side="left")
    ttk.Button(bar, text="Подключить к Studio", command=activate).pack(side="left")
    ttk.Button(bar, text="Вернуть стандартные", command=lambda: activate(True)).pack(side="left")
