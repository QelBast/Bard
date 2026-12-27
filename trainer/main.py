"""Desktop training console. Run from the Bard source checkout."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

if __package__:
    from .library import draw, history, inspect
else:
    from library import draw, history, inspect

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "training"
GENRES = {
    g["id"]: g["label"]
    for g in json.loads((ROOT / "bard/genres.json").read_text(encoding="utf8"))
    if g.get("status") == "rules"
}
TRAP_KEYS = ("trap", "dark-trap", "hard-trap", "trap-metal")
MODELS = {
    "composer": "Composer v4 · полифония",
    "expression39": "Артикуляция · лид MIDI и .bard",
    "drop36": "Дропы · проекты .bard",
    "stems33": "Разделение партий · CUDA",
    "reference31": "Референсы · BPM, аккорды и партии",
    "producer": "Director · WAV и секции .bard",
    "refine45": "Стемы в MIDI · улучшить · CUDA",
    "dataset45": "Собрать корпус Trap · MIDI",
    "stem44": "Стемы в MIDI · CUDA",
    "transcribe43": "Аудио в MIDI · папка",
    "transfer43": "Trap · дообучить ритм и ударные",
    "groove51": "Грув · исполнение ударных",
    "punch50": "Бас 808 · длительность нот",
    "evolution49": "Развитие аранжировки · Trap",
    "harmony56": "Ритм и гармония · MIDI",
    "realism55": "Исполнение · мультисемплы",
    "lab54": "Лаборатория · ноты WAV",
    "designer53": "Инструменты · пресеты",
    "timbre52": "Нейросинтез · волновые таблицы",
    "sample48": "Семплы · подбор ударных",
    "melody47": "Melody & Sound · 16 тактов",
    "genre46": "Genre Composer · 4 такта",
    "trap42": "Trap · обучение с нуля",
    "genre": "Жанровый адаптер · бас и ритм",
    "arrangement": "Arrangement v2 · партии",
    "groove": "Groove · ритм",
}


class Job:
    def __init__(
        self,
        model,
        device,
        epochs,
        dataset=None,
        genre=None,
        cache_mib=4096,
        cache_days=30,
        keep_stems=False,
        bpm=0,
        sensitivity=50,
    ):
        if model not in MODELS or device not in ("cpu", "cuda") or not 1 <= epochs <= 500:
            raise ValueError("Проверьте модель, устройство и число эпох (1–500).")
        if model in ("stems33", "stem44", "refine45") and device != "cuda":
            raise ValueError("Для разделения партий выберите CUDA.")
        if model in ("transcribe43", "dataset45"):
            device = "cpu"
        env = ".venv-cuda" if device == "cuda" else ".venv"
        self.exe = ROOT / env / "Scripts" / "python.exe"
        if not self.exe.is_file():
            raise FileNotFoundError(self.exe)
        self.model = model
        self.folder = RUNS / (time.strftime("%Y%m%d-%H%M%S") + "-" + model + "-" + uuid4().hex[:6])
        self.weights = self.folder / (model + ".pt")
        self.args = [str(self.exe), "-u", "-m", "bard." + model]
        if model != "groove":
            self.args += ["--out"]
        self.args += [str(self.weights), "--device", device, "--epochs", str(epochs)]
        self.state = dict(model=model, device=device, epochs=epochs)
        if model in ("sample48", "timbre52", "designer53", "lab54", "realism55", "harmony56"):
            if genre and genre not in TRAP_KEYS:
                raise ValueError("Выберите жанр Trap")
            self.weights = self.folder / (
                "model.bardharmony"
                if model == "harmony56"
                else "model.bardplay"
                if model == "realism55"
                else "model.bardlab"
                if model == "lab54"
                else "model.barddesigner"
                if model == "designer53"
                else "model.bardtimbre"
                if model == "timbre52"
                else "kit.bardsamples"
            )
            self.args = [
                str(self.exe),
                "-u",
                "-m",
                "trainer." + model,
                "--out",
                str(self.weights),
                "--device",
                device,
                "--epochs",
                str(epochs),
            ]
            self.state.update(genre=genre or "dark-trap")
            if model == "harmony56":
                self.args += ["--genre", self.state["genre"]]
            if dataset:
                if not Path(dataset).is_dir():
                    raise ValueError("Укажите папку жанров")
                self.args += ["--dataset", str(Path(dataset).resolve())]
                self.state.update(dataset=str(Path(dataset).resolve()))
        elif model in ("stem44", "refine45"):
            if not dataset or not Path(dataset).exists():
                raise ValueError("Выберите аудиофайл или папку")
            if not 1 <= cache_mib <= 1048576 or not 1 <= cache_days <= 3650:
                raise ValueError("Проверьте лимиты кэша")
            if (bpm and not 40 <= bpm <= 240) or not 0 <= sensitivity <= 100:
                raise ValueError("BPM 40–240 или 0, чувствительность 0–100")
            source = str(Path(dataset).resolve())
            self.weights = self.folder / "stems.json"
            self.args = [
                str(self.exe),
                "-u",
                "-m",
                "trainer.stem44",
                "--dataset",
                source,
                "--out",
                str(self.weights),
                "--bpm",
                str(bpm),
                "--sensitivity",
                str(sensitivity),
                "--cache-mib",
                str(cache_mib),
                "--cache-days",
                str(cache_days),
            ]
            if keep_stems:
                self.args.append("--keep-stems")
            self.state.update(
                dataset=source,
                bpm=bpm,
                sensitivity=sensitivity,
                cache_mib=cache_mib,
                cache_days=cache_days,
                keep_stems=keep_stems,
            )
            if model == "refine45":
                self.args.append("--refine")
        elif model == "dataset45":
            if not dataset or not Path(dataset).is_dir():
                raise ValueError("Выберите папку с жанрами")
            self.weights = self.folder / "dataset.json"
            self.args = [
                str(self.exe),
                "-u",
                "-m",
                "trainer.dataset45",
                "--dataset",
                str(Path(dataset).resolve()),
                "--out",
                str(self.weights),
            ]
            self.state.update(dataset=str(Path(dataset).resolve()))
        elif model == "transcribe43":
            if not dataset or not Path(dataset).is_dir():
                raise ValueError("Выберите папку с аудиофайлами")
            self.weights = self.folder / "transcription.json"
            self.args = [
                str(self.exe),
                "-u",
                "-m",
                "trainer.transcribe43",
                "--dataset",
                str(Path(dataset).resolve()),
                "--out",
                str(self.weights),
            ]
            self.state.update(dataset=str(Path(dataset).resolve()))
        elif model in ("reference31", "stems33", "producer"):
            if not dataset or not Path(dataset).is_dir():
                raise ValueError("Выберите папку с WAV.")
            self.weights = self.folder / (
                "profile.bardref" if model in ("reference31", "stems33") else "profile.bardproducer"
            )
            if model == "stems33":
                if not 1 <= cache_mib <= 1048576 or not 1 <= cache_days <= 3650:
                    raise ValueError("Размер кэша 1–1048576 МиБ, срок хранения 1–3650 дней")
                self.args.extend(["--cache-mib", str(cache_mib), "--cache-days", str(cache_days)])
                if keep_stems:
                    self.args.append("--keep-stems")
                self.state.update(cache_mib=cache_mib, cache_days=cache_days, keep_stems=keep_stems)
            self.args[3] = "trainer." + model
            self.args[5] = str(self.weights)
            self.args += ["--dataset", str(Path(dataset).resolve())]
            self.state.update(dataset=str(Path(dataset).resolve()))
        elif model in ("expression39", "drop36"):
            if not dataset or not Path(dataset).is_dir():
                raise ValueError("Выберите папку с проектами .bard")
            self.weights = self.folder / (
                "profile.bardexpr" if model == "expression39" else "profile.barddrop"
            )
            self.args[3] = "trainer." + model
            self.args[5] = str(self.weights)
            self.args += ["--dataset", str(Path(dataset).resolve())]
            self.state.update(dataset=str(Path(dataset).resolve()), genre="brostep")
        elif model in (
            "trap42",
            "transfer43",
            "genre46",
            "melody47",
            "evolution49",
            "punch50",
            "groove51",
        ):
            if model == "transfer43" and not all(
                (ROOT / "data/43" / f).is_file() for f in ("labels.tar.gz", "grooves.json")
            ):
                raise ValueError("Подготовьте данные командой python -m trainer.prepare43")
            if not dataset or not Path(dataset).is_dir():
                raise ValueError("Выберите папку с четырьмя поджанрами Trap")
            self.weights = self.folder / (
                "model.bardgroove"
                if model == "groove51"
                else "model.bardpunch"
                if model == "punch50"
                else "model.bardevo"
                if model == "evolution49"
                else "model.bardtrap"
            )
            self.args[3] = "trainer." + model
            self.args[5] = str(self.weights)
            self.args += ["--dataset", str(Path(dataset).resolve())]
            if model == "melody47":
                self.args[3] = "trainer.genre46"
                self.args.append("--melody")
            if (
                model in ("genre46", "melody47", "evolution49", "punch50", "groove51")
                and genre is not None
                and genre not in TRAP_KEYS
            ):
                raise ValueError("Выберите один из четырёх жанров Trap")
            self.state.update(
                dataset=str(Path(dataset).resolve()),
                genre=genre
                if model in ("genre46", "melody47", "evolution49", "punch50", "groove51") and genre
                else "dark-trap",
            )
        elif model == "genre":
            if genre not in GENRES or not dataset or not Path(dataset).is_dir():
                raise ValueError("Выберите жанр и папку «Свои MIDI».")
            self.weights = self.folder / (genre + ".bardgenre")
            self.args[3] = "trainer.genre"
            self.args[5] = str(self.weights)
            self.args += ["--genre", genre, "--midi", str(Path(dataset).resolve())]
            self.state.update(genre=genre, dataset=str(Path(dataset).resolve()))
        elif model == "composer" and dataset and Path(dataset).is_dir():
            self.args[3] = "trainer.adapt"
            self.args += ["--midi", str(Path(dataset).resolve())]
            self.state.update(dataset=str(Path(dataset).resolve()), mode="fine-tune")
        elif dataset:
            dataset = Path(dataset).resolve()
            inspect(model, dataset)
            self.args += ["--dataset" if model == "composer" else "--manifest", str(dataset)]
            self.state["dataset"] = str(dataset)
        self.proc = None

    def save(self, status):
        self.state["status"] = status
        (self.folder / "job.json").write_text(json.dumps(self.state, indent=2), encoding="utf8")

    def launch(self, cmd, log):
        with (self.folder / log).open("wb") as f:
            return subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "PYTHONUTF8": "1"},
            )

    def start(self):
        self.folder.mkdir(parents=True)
        self.save("training")
        try:
            self.proc = self.launch(self.args, "training.log")
        except OSError:
            self.save("failed")
            raise

    def finish(self):
        if self.proc.poll() is None:
            return False
        if self.state["status"] == "training":
            self.save("ready" if self.proc.returncode == 0 and self.weights.is_file() else "failed")
        return True

    def cancel(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
            if self.state["status"] == "training":
                self.save("cancelled")

    def preview(self):
        if self.model in ("transcribe43", "stem44", "refine45", "dataset45"):
            raise ValueError("MIDI уже записаны рядом с отчётом")
        if self.state["status"] != "ready" or self.proc.poll() is None:
            raise ValueError("Дождитесь завершения обучения.")
        folder = self.folder / ("preview-" + uuid4().hex[:6])
        cmd = [
            str(ROOT / ".venv/Scripts/python.exe"),
            "-u",
            "-m",
            "bard.modern",
            str(folder),
            "--genre",
            self.state.get("genre", "dnb"),
            "--bars",
            "64",
            "--seed",
            "31",
            "--arranger",
            str(self.weights) if self.model == "arrangement" else "runs/arrangement-v2-final.pt",
        ]
        if self.model == "groove51":
            cmd += ["--groove-profile", str(self.weights)]
        elif self.model == "punch50":
            cmd += ["--punch-profile", str(self.weights)]
        elif self.model == "evolution49":
            cmd += ["--evolution-profile", str(self.weights)]
        elif self.model == "harmony56":
            cmd += ["--harmony-profile", str(self.weights), "--sound", "auto"]
        elif self.model == "realism55":
            cmd += ["--realism-profile", str(self.weights), "--sound", "auto"]
        elif self.model == "lab54":
            cmd += ["--lab-profile", str(self.weights), "--sound", "auto"]
        elif self.model == "designer53":
            cmd += ["--designer-profile", str(self.weights)]
        elif self.model == "timbre52":
            cmd += ["--timbre-profile", str(self.weights)]
        elif self.model == "sample48":
            cmd += ["--sample-model", str(self.weights)]
        elif self.model == "expression39":
            cmd += ["--expression-profile", str(self.weights)]
        elif self.model == "drop36":
            cmd += ["--drop-profile", str(self.weights), "--drop-mode", "dialog"]
        elif self.model in ("reference31", "stems33"):
            cmd += ["--reference31", str(self.weights), "--ref-harmony"]
            detected = json.loads(self.weights.read_text(encoding="utf8")).get("audio32", {})
            if "bpm" in detected:
                cmd += ["--bpm", str(detected["bpm"])]
            if "tonic" in detected:
                cmd += ["--tonic", str(detected["tonic"]), "--scale", detected["mode"]]
        elif self.model in (
            "trap42",
            "transfer43",
            "genre46",
            "melody47",
            "evolution49",
            "punch50",
            "groove51",
        ):
            cmd += ["--trap-model", str(self.weights)]
        elif self.model == "genre":
            cmd += ["--genre-adapter", str(self.weights)]
        elif self.model != "arrangement":
            cmd += ["--" + self.model, str(self.weights)]
        self.proc = self.launch(cmd, "preview.log")
        return folder


def desktop():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Bard Trainer · F1 — справка")

    def help_pdf(*_):
        try:
            os.startfile(ROOT / "output/pdf/Bard-Trainer-RU.pdf")
        except OSError:
            messagebox.showinfo("Справка", "Запустите pwsh -File docs/build.ps1 из папки проекта.")

    root.bind_all("<F1>", help_pdf)
    root.geometry("900x690")
    root.minsize(730, 595)
    bg = "#101417"
    mint = "#78e4cd"
    root.configure(bg=bg)
    root.option_add("*Font", "{Segoe UI} 11")
    outer = tk.Frame(root, bg=bg, padx=22, pady=20)
    outer.pack(fill="both", expand=True)

    def label(text, size, color):
        tk.Label(outer, text=text, bg=bg, fg=color, font=("Segoe UI", size, "bold")).pack(
            anchor="w"
        )

    label("Bard Trainer", 20, mint)
    label("Обучение на локальном корпусе   ·   Рабочие веса сохраняются", 10, "#b9c7ce")
    row = tk.Frame(outer, bg=bg)
    row.pack(fill="x", pady=16)
    model = ttk.Combobox(row, values=list(MODELS.values()), state="readonly", width=31)
    model.current(0)
    model.pack(side="left")
    device = ttk.Combobox(row, values=["CPU", "CUDA"], state="readonly", width=8)
    device.current(0)
    device.pack(side="left", padx=12)
    tk.Label(row, text="Эпохи", bg=bg, fg="white").pack(side="left")
    epochs = ttk.Spinbox(row, from_=1, to=500, width=6)
    epochs.set(32)
    epochs.pack(side="left", padx=8)
    genre = ttk.Combobox(row, values=list(GENRES.values()), state="readonly", width=19)
    genre.current(0)
    data = tk.StringVar(value="")
    desc = tk.StringVar(value="Стандартный корпус проекта")
    controls = ttk.Frame(outer)
    controls.pack(fill="x", pady=4)

    settings = RUNS / "cache-settings.json"
    try:
        prefs = json.loads(settings.read_text(encoding="utf8"))
        size = int(prefs["size"])
        age = int(prefs["days"])
        if not 1 <= size <= 1048576 or not 1 <= age <= 3650:
            raise ValueError
    except (OSError, TypeError, KeyError, ValueError, OverflowError):
        size, age = 4096, 30
    cache = ttk.Frame(outer)
    ttk.Label(cache, text="Кэш, МиБ").pack(side="left")
    cache_size = ttk.Spinbox(cache, from_=1, to=1048576, width=7)
    cache_size.set(size)
    cache_size.pack(side="left", padx=6)
    ttk.Label(cache, text="Хранить, дней").pack(side="left")
    cache_days = ttk.Spinbox(cache, from_=1, to=3650, width=5)
    cache_days.set(age)
    cache_days.pack(side="left", padx=6)
    keep = tk.BooleanVar(value=False)
    ttk.Checkbutton(cache, text="Сохранить WAV вне кэша", variable=keep).pack(side="left", padx=8)

    stem_controls = ttk.Frame(outer)

    def pick_track():
        path = filedialog.askopenfilename(
            title="Одна запись для разделения",
            filetypes=[("Аудио", "*.wav *.mp3 *.flac *.aif *.aiff")],
        )
        if path:
            data.set(path)
            desc.set(Path(path).name[:30])

    ttk.Button(stem_controls, text="Один файл…", command=pick_track).pack(side="left")
    ttk.Label(stem_controls, text="BPM (0 — авто)").pack(side="left", padx=6)
    bpm44 = ttk.Entry(stem_controls, width=5)
    bpm44.insert(0, "0")
    bpm44.pack(side="left")
    ttk.Label(stem_controls, text="Чувствительность, %").pack(side="left", padx=6)
    sensitivity44 = ttk.Spinbox(stem_controls, from_=0, to=100, width=5)
    sensitivity44.set(50)
    sensitivity44.pack(side="left")

    def reset_data(*_):
        stem_controls.pack_forget()
        cache.pack_forget()
        data.set("")
        transcribing = list(MODELS)[model.current()] in (
            "transcribe43",
            "stem44",
            "refine45",
            "dataset45",
        )
        device.config(state="disabled" if transcribing else "readonly")
        epochs.config(state="disabled" if transcribing else "normal")
        start.config(text="Распознать" if transcribing else "Обучить")
        genre.pack_forget()
        genre.config(values=list(GENRES.values()))
        genre.current(0)
        if list(MODELS)[model.current()] in ("stems33", "stem44", "refine45"):
            cache.pack(fill="x", before=graph, pady=4)
            device.current(1)
            desc.set("4 партии · 40 МиБ/мин")
            if list(MODELS)[model.current()] in ("stem44", "refine45"):
                stem_controls.pack(fill="x", before=graph, pady=4)
                desc.set("Выберите папку или файл")
        elif list(MODELS)[model.current()] in ("reference31", "stems33", "producer"):
            desc.set(
                "WAV · lead / pad / stab / bass / drums"
                if list(MODELS)[model.current()] == "reference31"
                else "WAV + .bard или папки Verse, Drop…"
            )
        elif list(MODELS)[model.current()] == "expression39":
            desc.set("Соло лида · MIDI или .bard")
            epochs.set(64)
        elif list(MODELS)[model.current()] == "drop36":
            desc.set("Проекты .bard с маркерами Drop")
            epochs.set(64)
        elif list(MODELS)[model.current()] == "transcribe43":
            device.current(0)
            desc.set("Папка WAV / MP3 / FLAC")
        elif list(MODELS)[model.current()] == "dataset45":
            device.current(0)
            start.config(text="Собрать")
            desc.set("Проверенные MIDI · папки жанров")
        elif list(MODELS)[model.current()] == "transfer43":
            desc.set("4 папки MIDI + data/43")
            epochs.set(40)
        elif list(MODELS)[model.current()] in (
            "genre46",
            "melody47",
            "evolution49",
            "punch50",
            "groove51",
            "sample48",
            "timbre52",
            "harmony56",
            "realism55",
            "lab54",
            "designer53",
        ):
            genre.config(values=[GENRES[k] for k in TRAP_KEYS])
            genre.current(1)
            genre.pack(side="left")
            samples = list(MODELS)[model.current()] == "sample48"
            desc.set("Банк Bard + свои WAV" if samples else "4 жанра · выбор для пробы")
            timbre = list(MODELS)[model.current()] == "timbre52"
            if timbre:
                desc.set("Встроенные волны + свои WAV")
            designer = list(MODELS)[model.current()] == "designer53"
            if designer:
                desc.set("Банк Bard + свои .bardvoice")
            lab = list(MODELS)[model.current()] == "lab54"
            if lab:
                desc.set("Ноты WAV · keys/60.wav")
            realism = list(MODELS)[model.current()] == "realism55"
            if list(MODELS)[model.current()] == "harmony56":
                desc.set("MIDI 4/4 · мелодия и аккорды")
                epochs.set(60)
                return
            if realism:
                desc.set("WAV · guitar/60_90_1.wav")
            epochs.set(
                60 if realism or designer or lab else 80 if timbre else 70 if samples else 40
            )
        elif list(MODELS)[model.current()] == "trap42":
            desc.set("4 папки MIDI · Trap")
            epochs.set(65)
        elif list(MODELS)[model.current()] == "genre":
            genre.pack(side="left")
            desc.set("MIDI и .bard · 4/4")
        else:
            desc.set("Стандартный корпус проекта")

    def choose():
        key = list(MODELS)[model.current()]
        if key in (
            "trap42",
            "sample48",
            "timbre52",
            "harmony56",
            "realism55",
            "lab54",
            "designer53",
            "genre46",
            "melody47",
            "evolution49",
            "punch50",
            "groove51",
            "transcribe43",
            "stem44",
            "refine45",
            "dataset45",
            "transfer43",
            "expression39",
            "drop36",
            "genre",
            "producer",
            "reference31",
            "stems33",
        ):
            return choose_midi()
        if key == "groove":
            desc.set("Groove создаёт упражнения автоматически")
            return
        path = filedialog.askopenfilename(
            filetypes=[("Composer", "*.npz")] if key == "composer" else [("Arrangement", "*.json")]
        )
        if not path:
            return
        try:
            label = inspect(key, Path(path))
            data.set(path)
            desc.set(label)
        except Exception as e:
            messagebox.showerror("Корпус", str(e))

    def choose_midi():
        if list(MODELS)[model.current()] == "harmony56":
            folder = filedialog.askdirectory(title="Ритм и гармония · MIDI 4/4")
            if folder:
                data.set(folder)
                desc.set("MIDI · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] == "realism55":
            folder = filedialog.askdirectory(
                title="Мультисемплы · keys, guitar, bell, strings, flute"
            )
            if folder:
                data.set(folder)
                desc.set("Семплы · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] == "lab54":
            folder = filedialog.askdirectory(title="Ноты WAV · keys, guitar, bell, strings, flute")
            if folder:
                data.set(folder)
                desc.set("Ноты · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] == "designer53":
            folder = filedialog.askdirectory(title="Пресеты инструментов · .bardvoice")
            if folder:
                data.set(folder)
                desc.set("Пресеты · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] == "timbre52":
            folder = filedialog.askdirectory(
                title="Один период WAV · папки lead, arp, chords, pad, counter"
            )
            if folder:
                data.set(folder)
                desc.set("Волны · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] == "sample48":
            folder = filedialog.askdirectory(
                title="WAV до 2 секунд · жанр / kick, snare, hat или perc"
            )
            if folder:
                data.set(folder)
                desc.set("Семплы · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] == "dataset45":
            folder = filedialog.askdirectory(
                title="Проверенные MIDI или .bard в папках trap, dark-trap, hard-trap, trap-metal"
            )
            if folder:
                data.set(folder)
                desc.set("Корпус · " + Path(folder).name[:20])
            return
        if list(MODELS)[model.current()] in ("transcribe43", "stem44", "refine45", "dataset45"):
            folder = filedialog.askdirectory(title="Исходные записи для транскрипции")
            if folder:
                data.set(folder)
                desc.set("Аудио · " + Path(folder).name[:20])
            return
        if list(MODELS)[model.current()] in (
            "trap42",
            "transfer43",
            "genre46",
            "melody47",
            "evolution49",
            "punch50",
            "groove51",
        ):
            folder = filedialog.askdirectory(
                title="Четыре папки Trap · MIDI 4/4 с бочкой, хэтом и малым"
                if list(MODELS)[model.current()] == "groove51"
                else "Папки trap, dark-trap, hard-trap, trap-metal · MIDI 4/4 (ударные, Bass, Lead)"
            )
            if folder:
                data.set(folder)
                desc.set("Trap · " + Path(folder).name[:18])
            return
        if list(MODELS)[model.current()] in ("expression39", "drop36"):
            expr = list(MODELS)[model.current()] == "expression39"
            folder = filedialog.askdirectory(
                title="Свои одноголосные лиды MIDI или .bard"
                if expr
                else "Свои проекты .bard с секциями Drop"
            )
            if folder:
                data.set(folder)
                desc.set(("Лиды · " if expr else "Дропы · ") + Path(folder).name[:18])
                epochs.set(64)
            return
        if list(MODELS)[model.current()] in ("reference31", "stems33", "producer"):
            folder = filedialog.askdirectory(
                title="Свои WAV PCM16 с правом использования для обучения"
            )
            if folder:
                data.set(folder)
                desc.set("WAV · " + Path(folder).name[:18])
                epochs.set(32)
            return
        folder = filedialog.askdirectory(
            title="Папка со своими MIDI или проектами .bard для жанрового адаптера"
        )
        if not folder:
            return
        if list(MODELS)[model.current()] != "genre":
            model.current(0)
        data.set(folder)
        desc.set("Адаптер · " + Path(folder).name[:20])
        epochs.set(32 if list(MODELS)[model.current()] == "genre" else 5)

    model.bind("<<ComboboxSelected>>", reset_data)
    ttk.Button(controls, text="MIDI / WAV", command=choose_midi).pack(side="left")
    ttk.Button(controls, text="Выбрать корпус", command=choose).pack(side="left")
    ttk.Button(controls, text="Стандартный", command=reset_data).pack(side="left")
    ttk.Label(controls, textvariable=desc).pack(side="left", padx=6)
    ttk.Button(controls, text="Эксперименты", command=lambda: history(root, RUNS)).pack(
        side="right"
    )
    graph = tk.Canvas(outer, height=175, bg="#1a2125", highlightthickness=0)
    graph.pack(fill="x", pady=8)
    graph.create_text(
        20,
        28,
        text="Ошибка по эпохам · для одного MIDI показана ошибка обучения",
        anchor="w",
        fill=mint,
    )
    state = tk.StringVar(value="Выберите модель и устройство")
    tk.Label(outer, textvariable=state, fg=mint, bg=bg).pack(anchor="w")
    log = tk.Text(
        outer,
        height=10,
        bg="#1a2125",
        fg="#deebed",
        relief="flat",
        padx=10,
        pady=10,
        wrap="word",
        font=("Consolas", 10),
    )
    log.pack(fill="both", expand=True, pady=10)
    buttons = tk.Frame(outer, bg=bg)
    buttons.pack(fill="x")
    job = None
    preview = None

    def refresh():
        if not job:
            return
        file = job.folder / ("preview.log" if preview else "training.log")
        if file.exists():
            log.delete("1.0", "end")
            log.insert("end", file.read_text(encoding="utf8", errors="replace")[-6000:])
            log.see("end")
        draw(graph, [(job.folder.name, job.folder)])
        if not job.finish():
            root.after(350, refresh)
            return
        if preview:
            state.set(
                "MIDI готов" if (preview / "track.mid").exists() else "Пробный запуск не завершён"
            )
        else:
            state.set(
                {
                    "ready": "Модель готова",
                    "cancelled": "Обучение остановлено",
                    "failed": "Ошибка обучения",
                }[job.state["status"]]
            )
        start.config(state="normal")
        stop.config(state="disabled")
        if job.model == "expression39" and job.state["status"] == "ready":
            state.set("Готово · Результаты → profile.bardexpr")
        if job.model == "producer" and job.state["status"] == "ready":
            state.set("Готово · profile.bardproducer → Production Director")
        if job.model in ("reference31", "stems33") and job.state["status"] == "ready":
            state.set("Готово · profile.bardref и profile.analysis.json")
        if job.model == "stems33" and job.state["status"] == "ready":
            state.set("Результаты → profile.html для прослушивания · profile.bardref для Studio")
        if job.model in ("stem44", "refine45") and job.state["status"] == "ready":
            rows = json.loads(job.weights.read_text(encoding="utf8"))
            state.set(
                f"Готово {sum('project' in r for r in rows)} из {len(rows)} · Результаты → projects → track.bard и track.mid"
            )
        if job.model == "dataset45" and job.state["status"] == "ready":
            report = json.loads(job.weights.read_text(encoding="utf8"))
            state.set(
                f"Принято {sum(report['counts'].values())} · "
                + (
                    "Можно обучать · corpus"
                    if report["ready"]
                    else "Проверьте dataset.json · мало примеров"
                )
            )
        if job.model == "harmony56" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Своих тактов {m['custom']} · MAE {m['mae']:.4f} · model.bardharmony"
            )
        if job.model == "realism55" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Семплов {m['custom']} · Ошибка отклика {m['mae']:.4f} · model.bardplay"
            )
        if job.model == "lab54" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Нот WAV {m['custom']} · Ошибка спектра {m['mae']:.4f} · model.bardlab"
            )
        if job.model == "designer53" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Свои пресеты {m['custom']} · Ошибка параметров {m['mae']:.4f} · model.barddesigner"
            )
        if job.model == "timbre52" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Свои волны {m['custom']} · Ошибка гармоник {m['mae']:.4f} · model.bardtimbre"
            )
        if job.model == "sample48" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Свои WAV · {m['custom']}    Роль · {m['role']:.1%}    Жанр · {m['genre']:.1%}    kit.bardsamples"
            )
        if job.model == "groove51" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Шагов {m['validation']} · Ошибка Брайера {m['brier']:.4f} · model.bardgroove"
            )
        if job.model == "punch50" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Проверено интервалов {m['validation']} · Ошибка длительности {m['mae']:.2%} · model.bardpunch"
            )
        if job.model == "evolution49" and job.state["status"] == "ready":
            m = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Эпоха {m['epoch']} · Контрастные пары {m['validation']} · Точность {m['accuracy']:.1%} · model.bardevo"
            )
        if job.model in ("genre46", "melody47") and job.state["status"] == "ready":
            metrics = json.loads(job.weights.read_bytes())["metrics"]
            state.set(
                f"Лучшая эпоха {metrics['epoch']} · F1 атак · "
                + "  ".join(f"{GENRES[k]} {v:.0%}" for k, v in metrics["onset_f1"].items())
            )
        if job.model == "transcribe43" and job.state["status"] == "ready":
            state.set("Готово · Результаты → midi и transcription.json")
        test.config(
            state="normal"
            if job.model not in ("producer", "transcribe43", "stem44", "refine45", "dataset45")
            and job.state["status"] == "ready"
            else "disabled"
        )

    def launch(sample=False):
        nonlocal job, preview
        try:
            if sample:
                if job.model in (
                    "genre46",
                    "melody47",
                    "evolution49",
                    "punch50",
                    "groove51",
                    "sample48",
                    "timbre52",
                    "harmony56",
                    "realism55",
                    "lab54",
                    "designer53",
                ) and list(MODELS)[model.current()] in (
                    "sample48",
                    "timbre52",
                    "harmony56",
                    "realism55",
                    "lab54",
                    "designer53",
                    "genre46",
                    "melody47",
                    "evolution49",
                    "punch50",
                    "groove51",
                ):
                    job.state["genre"] = TRAP_KEYS[genre.current()]
                preview = job.preview()
            else:
                new = Job(
                    list(MODELS)[model.current()],
                    device.get().lower(),
                    int(epochs.get()),
                    data.get(),
                    (
                        TRAP_KEYS
                        if list(MODELS)[model.current()]
                        in (
                            "genre46",
                            "melody47",
                            "evolution49",
                            "punch50",
                            "groove51",
                            "sample48",
                            "timbre52",
                            "harmony56",
                            "realism55",
                            "lab54",
                            "designer53",
                        )
                        else list(GENRES)
                    )[genre.current()],
                    int(cache_size.get())
                    if list(MODELS)[model.current()] in ("stems33", "stem44", "refine45")
                    else 4096,
                    int(cache_days.get())
                    if list(MODELS)[model.current()] in ("stems33", "stem44", "refine45")
                    else 30,
                    keep.get(),
                    int(bpm44.get() or 0)
                    if list(MODELS)[model.current()] in ("stem44", "refine45")
                    else 0,
                    int(sensitivity44.get())
                    if list(MODELS)[model.current()] in ("stem44", "refine45")
                    else 50,
                )
                if new.model in ("stems33", "stem44", "refine45"):
                    RUNS.mkdir(exist_ok=True, parents=True)
                    tmp = RUNS / (uuid4().hex + ".tmp")
                    tmp.write_text(
                        json.dumps(dict(size=int(cache_size.get()), days=int(cache_days.get()))),
                        encoding="utf8",
                    )
                    tmp.replace(settings)
                new.start()
                job = new
                preview = None
            start.config(state="disabled")
            stop.config(state="normal")
            test.config(state="disabled")
            state.set(
                (
                    "Пробная генерация"
                    if sample
                    else "Сбор корпуса"
                    if job.model == "dataset45"
                    else "Транскрипция"
                    if job.model in ("transcribe43", "stem44", "refine45", "dataset45")
                    else "Обучение"
                )
                + "   ·   "
                + job.folder.name
            )
            refresh()
        except Exception as e:
            messagebox.showerror("Bard Trainer", str(e))

    def close():
        if job and job.proc.poll() is None:
            if not messagebox.askyesno("Bard Trainer", "Прервать текущий запуск?"):
                return
            job.cancel()
        root.destroy()

    def open_folder():
        RUNS.mkdir(parents=True, exist_ok=True)
        os.startfile(job.folder if job else RUNS)

    def button(title, fn, disabled=False):
        b = ttk.Button(buttons, text=title, command=fn, state="disabled" if disabled else "normal")
        b.pack(side="left", padx=4)
        return b

    start = button("Обучить", launch)
    stop = button("Остановить", lambda: job.cancel(), True)
    test = button("Создать пробный MIDI", lambda: launch(True), True)
    button("Результаты", open_folder)
    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--genre", choices=GENRES)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--cache-mib", type=int, default=4096)
    parser.add_argument("--cache-days", type=int, default=30)
    parser.add_argument("--keep-stems", action="store_true")
    parser.add_argument("--bpm", type=int, default=0)
    parser.add_argument("--sensitivity", type=int, default=50)
    args = parser.parse_args()
    if args.model in ("transcribe43", "stem44", "refine45", "dataset45") and args.preview:
        parser.error("MIDI уже сохраняются в папку результата")
    if args.model == "producer" and args.preview:
        parser.error("Проверяйте профиль на проекте в Studio.")
    if args.model:
        job = Job(
            args.model,
            args.device,
            args.epochs,
            args.dataset,
            args.genre,
            args.cache_mib,
            args.cache_days,
            args.keep_stems,
            args.bpm,
            args.sensitivity,
        )
        job.start()
        print(job.folder, flush=True)
        job.proc.wait()
        job.finish()
        if job.state["status"] != "ready":
            sys.exit("Training failed. See training.log")
        if args.preview:
            output = job.preview()
            if job.proc.wait() or not (output / "track.mid").exists():
                sys.exit("See preview.log")
            print(output)
    else:
        desktop()
