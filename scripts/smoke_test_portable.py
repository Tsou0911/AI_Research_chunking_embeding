"""Run startup and bundled-OCR checks against a Windows portable ZIP."""
from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.build_portable import APP_NAME


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return int(server_socket.getsockname()[1])


def _check_tesseract(app_folder: Path) -> None:
    executable = app_folder / "_internal" / "tesseract" / "tesseract.exe"
    tessdata = executable.parent / "tessdata"
    if not executable.is_file():
        raise FileNotFoundError(f"Bundled Tesseract executable is missing: {executable}")
    environment = os.environ.copy()
    environment["TESSDATA_PREFIX"] = str(tessdata)
    result = subprocess.run(
        [str(executable), "--list-langs"],
        capture_output=True,
        text=True,
        timeout=30,
        env=environment,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Bundled Tesseract failed: {result.stderr.strip()}")
    languages = {line.strip() for line in result.stdout.splitlines()[1:] if line.strip()}
    if not {"eng", "vie"}.issubset(languages):
        raise RuntimeError(f"Bundled Tesseract is missing eng/vie language data: {sorted(languages)}")
    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf"
    image = Image.new("RGB", (1100, 180), "white")
    ImageDraw.Draw(image).text((30, 45), "RESEARCH DOCUMENT", fill="black", font=ImageFont.truetype(font_path, 72))
    with tempfile.TemporaryDirectory(prefix="ocr-smoke-") as temporary:
        image_path = Path(temporary) / "sample.png"
        image.save(image_path)
        result = subprocess.run(
            [str(executable), str(image_path), "stdout", "--psm", "7", "-l", "vie+eng"],
            capture_output=True,
            text=True,
            timeout=30,
            env=environment,
            check=False,
        )
    if result.returncode or "RESEARCH" not in result.stdout.upper():
        raise RuntimeError(f"Bundled Tesseract OCR failed: {result.stderr.strip()} {result.stdout.strip()}")


def smoke_test(archive_path: Path, timeout: float = 120) -> None:
    if os.name != "nt":
        raise RuntimeError("The portable smoke test must run on Windows.")
    with tempfile.TemporaryDirectory(prefix="portable-smoke-") as temporary:
        root = Path(temporary)
        extraction = root / "app"
        extraction.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            resolved_root = extraction.resolve()
            for member in archive.infolist():
                target = (extraction / member.filename).resolve()
                if target != resolved_root and resolved_root not in target.parents:
                    raise ValueError(f"Archive contains an unsafe path: {member.filename}")
            archive.extractall(extraction)

        app_folder = extraction / APP_NAME
        executable = app_folder / f"{APP_NAME}.exe"
        if not executable.is_file():
            raise FileNotFoundError(f"Portable launcher is missing: {executable}")
        _check_tesseract(app_folder)

        port = _free_port()
        environment = os.environ.copy()
        environment["LOCALAPPDATA"] = str(root / "local-app-data")
        log_path = root / "launcher.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [str(executable), "--serve", "--port", str(port)],
                cwd=app_folder,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                deadline = time.monotonic() + timeout
                health_url = f"http://127.0.0.1:{port}/_stcore/health"
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f"Portable app exited with code {process.returncode}.")
                    try:
                        with urllib.request.urlopen(health_url, timeout=1) as response:
                            if response.status == 200:
                                return
                    except (OSError, urllib.error.URLError):
                        time.sleep(0.25)
                raise TimeoutError(f"Portable app did not become healthy within {timeout:g} seconds.")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                runtime_log = Path(environment["LOCALAPPDATA"]) / APP_NAME / "launcher.log"
                if runtime_log.is_file():
                    print(runtime_log.read_text(encoding="utf-8", errors="replace"))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the portable ZIP")
    arguments = parser.parse_args()
    smoke_test(arguments.archive.resolve())
    print(f"Portable smoke test passed: {arguments.archive}")


if __name__ == "__main__":
    main()
