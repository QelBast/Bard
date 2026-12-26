"""Stage a relocatable CPU runtime from the active Windows venv."""

import shutil
import sys
import zipfile
from pathlib import Path

dest = Path("runs/StudioPayload46")
runtime = dest / "runtime"
base = Path(sys.base_prefix)


def tree(source, target):
    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "test",
            "tests",
            "idlelib",
            "tkinter",
            "site-packages",
            "ensurepip",
        ),
    )


runtime.mkdir(parents=True, exist_ok=True)
for file in [
    "python.exe",
    "python3.dll",
    "python314.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "LICENSE.txt",
]:
    shutil.copy2(base / file, runtime)
for folder in ["Lib", "DLLs"]:
    tree(base / folder, runtime / folder)
(runtime / "python314._pth").write_text(".\nLib\nDLLs\nLib/site-packages\n..\nimport site\n")
packages = runtime / "Lib/site-packages"
packages.mkdir(exist_ok=True)
for dep in (
    "mido packaging numpy numpy.libs onnxruntime torch torchgen functorch sympy mpmath "
    "filelock networkx jinja2 markupsafe fsspec typing_extensions flatbuffers google"
).split():
    for src in (Path(sys.prefix) / "Lib/site-packages").glob(dep + "*"):
        if src.is_dir():
            tree(src, packages / src.name)
        else:
            shutil.copy2(src, packages)
tree(Path("runs/audio-libs"), packages)
for model in "planner-v2.pt groove-v1.pt sections-v1.pt arrangement-v2-final.pt motif-v1.pt composer-v4.pt mixed-v2.int8.onnx mixed-v2.int8.json".split():
    (dest / "runs").mkdir(exist_ok=True)
    shutil.copy2(Path("runs") / model, dest / "runs")
tree(Path("bard"), dest / "bard")

editor = Path("runs/BardStudio")
if not (editor / "BardStudio.exe").is_file():
    raise FileNotFoundError("Publish studio into runs/BardStudio before bundling")
with zipfile.ZipFile(
    "runs/StudioPayload46.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
) as archive:
    for folder in [dest, editor]:
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pdb":
                archive.write(path, path.relative_to(folder))
