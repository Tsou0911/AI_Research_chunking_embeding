"""Build a self-contained Windows ZIP for the desktop application."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

APP_NAME = "AIResearchKnowledgeAssistant"
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def stage_tesseract(source: Path, destination: Path) -> None:
    executable = source / "tesseract.exe"
    tessdata = source / "tessdata"
    if not executable.is_file():
        raise FileNotFoundError(f"Missing Tesseract executable: {executable}")
    missing = [
        f"{language}.traineddata"
        for language in ("eng", "vie")
        if not (tessdata / f"{language}.traineddata").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing Tesseract language data: {', '.join(missing)}")

    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(executable, destination / executable.name)
    for library in source.glob("*.dll"):
        shutil.copy2(library, destination / library.name)
    staged_data = destination / "tessdata"
    staged_data.mkdir(exist_ok=True)
    for language in ("eng", "vie"):
        shutil.copy2(tessdata / f"{language}.traineddata", staged_data / f"{language}.traineddata")
    configs = tessdata / "configs"
    if configs.is_dir():
        shutil.copytree(configs, staged_data / "configs", dirs_exist_ok=True)
    for notice in source.glob("LICENSE*"):
        if notice.is_file():
            shutil.copy2(notice, destination / notice.name)


def _tesseract_home(configured: str | None) -> Path:
    value = configured or os.getenv("PORTABLE_TESSERACT_HOME")
    if value:
        return Path(value).expanduser().resolve()
    return Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR"


def validate_app_folder(app_folder: Path) -> None:
    if (app_folder / "data").exists():
        raise ValueError("The application package must not contain the project data directory.")
    secrets = [
        path for path in app_folder.rglob("*")
        if path.is_file()
        and (
            path.name == ".env"
            or path.name.startswith(".env.")
            or path.parts[-2:] == (".streamlit", "secrets.toml")
        )
    ]
    if secrets:
        raise ValueError(f"The application package contains a secrets file: {secrets[0].relative_to(app_folder)}")


def build_portable(version: str, tesseract_home: Path) -> Path:
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError("version may contain only letters, numbers, dots, underscores, and hyphens")
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise RuntimeError("The portable release must be built with 64-bit Python on Windows.")

    root = Path(__file__).resolve().parent.parent
    build_root = root / "build"
    output_root = root / "dist"
    build_root.mkdir(exist_ok=True)
    output_root.mkdir(exist_ok=True)
    archive_path = output_root / f"{APP_NAME}-{version}-win-x64.zip"

    with tempfile.TemporaryDirectory(prefix="portable-", dir=build_root) as temporary:
        staging = Path(temporary)
        tesseract_stage = staging / "tesseract"
        stage_tesseract(tesseract_home, tesseract_stage)
        output = staging / "output"
        environment = os.environ.copy()
        environment["PORTABLE_TESSERACT_HOME"] = str(tesseract_stage)
        spec_path = root / "packaging" / "portable.spec"
        subprocess.run(
            [
                sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
                "--distpath", str(output), "--workpath", str(staging / "work"),
                str(spec_path),
            ],
            cwd=root,
            env=environment,
            check=True,
        )
        app_folder = output / APP_NAME
        if not app_folder.is_dir():
            raise FileNotFoundError(f"PyInstaller did not create the expected folder: {app_folder}")
        validate_app_folder(app_folder)
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(app_folder.rglob("*")):
                if path.is_file():
                    archive.write(path, Path(APP_NAME) / path.relative_to(app_folder))
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version, for example 1.0.0")
    parser.add_argument("--tesseract-home", help="Tesseract installation root with eng/vie language data")
    arguments = parser.parse_args()
    archive = build_portable(arguments.version, _tesseract_home(arguments.tesseract_home))
    print(f"Created {archive}")


if __name__ == "__main__":
    main()
