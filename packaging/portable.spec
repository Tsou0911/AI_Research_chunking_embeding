# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
TESSERACT_HOME = Path(os.environ["PORTABLE_TESSERACT_HOME"]).resolve()
if not (TESSERACT_HOME / "tesseract.exe").is_file():
    raise FileNotFoundError(f"Staged Tesseract executable not found: {TESSERACT_HOME}")

datas = [
    (str(ROOT / "app.py"), "."),
    (str(ROOT / "prompts"), "prompts"),
    (str(ROOT / ".streamlit"), ".streamlit"),
    (str(ROOT / "LICENSE"), "."),
]
binaries = []
hiddenimports = collect_submodules("src")

for package in ("streamlit", "sentence_transformers", "pypdfium2"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

hiddenimports += collect_submodules("transformers.models.auto")
hiddenimports += collect_submodules("transformers.models.bert")

for path in TESSERACT_HOME.rglob("*"):
    if path.is_file():
        destination = Path("tesseract") / path.relative_to(TESSERACT_HOME).parent
        datas.append((str(path), destination.as_posix()))

analysis = Analysis(
    [str(ROOT / "portable_launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "reportlab"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(analysis.pure)
executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="AIResearchKnowledgeAssistant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="AIResearchKnowledgeAssistant",
)
