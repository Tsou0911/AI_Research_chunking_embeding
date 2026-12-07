"""Windows launcher for the frozen Streamlit application."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Sequence


def streamlit_arguments(app_path: Path, port: int) -> list[str]:
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    return [
        "streamlit",
        "run",
        str(app_path),
        "--global.developmentMode=false",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]


def app_url(port: int) -> str:
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    return f"http://127.0.0.1:{port}"


def _app_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "app.py"
    return Path(__file__).resolve().parent / "app.py"


def _available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return int(server_socket.getsockname()[1])


def _run_streamlit(port: int) -> None:
    log_path = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "AIResearchKnowledgeAssistant" / "launcher.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        if sys.stdout is None:
            sys.stdout = log
        if sys.stderr is None:
            sys.stderr = log
        try:
            from src.config import configure_runtime_paths
            from streamlit.web import cli

            configure_runtime_paths()
            sys.argv = streamlit_arguments(_app_path(), port)
            cli.main()
        except Exception:
            traceback.print_exc(file=log)
            raise SystemExit(1) from None
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr


def _start_server(port: int) -> subprocess.Popen:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        [sys.executable, "--serve", "--port", str(port)],
        cwd=str(Path(sys.executable).resolve().parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )


def _wait_for_server(process: subprocess.Popen, port: int, timeout: float = 60) -> bool:
    deadline = time.monotonic() + timeout
    health_url = f"{app_url(port)}/_stcore/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=1) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            time.sleep(0.25)
    return False


def _stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _show_startup_error(message: str) -> None:
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("AI Research Knowledge Assistant", message, parent=root)
    root.destroy()


def _show_control_window(port: int, process: subprocess.Popen) -> None:
    import tkinter as tk

    url = app_url(port)
    root = tk.Tk()
    root.title("AI Research Knowledge Assistant")
    root.resizable(False, False)
    tk.Label(root, text="Ứng dụng đang chạy trên máy này:").pack(padx=18, pady=(16, 4))
    tk.Label(root, text=url).pack(padx=18, pady=4)
    tk.Button(root, text="Mở ứng dụng", command=lambda: webbrowser.open_new_tab(url)).pack(
        fill="x", padx=18, pady=4
    )

    def close_app() -> None:
        _stop_server(process)
        root.destroy()

    tk.Button(root, text="Thoát", command=close_app).pack(fill="x", padx=18, pady=(4, 16))
    root.protocol("WM_DELETE_WINDOW", close_app)
    root.mainloop()


def _launch() -> None:
    port = _available_port()
    process = _start_server(port)
    if not _wait_for_server(process, port):
        exit_code = process.poll()
        _stop_server(process)
        detail = f" Mã thoát: {exit_code}." if exit_code is not None else ""
        _show_startup_error(
            "Không khởi động được máy chủ ứng dụng cục bộ."
            + detail
            + "\nHãy thử mở lại ứng dụng; nếu lỗi còn tiếp diễn, gửi mã lỗi cho người quản lý dự án."
        )
        return

    webbrowser.open_new_tab(app_url(port))
    _show_control_window(port, process)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "--serve":
        if len(arguments) != 3 or arguments[1] != "--port":
            raise SystemExit("Internal server mode requires --port <port>.")
        try:
            port = int(arguments[2])
        except ValueError as exc:
            raise SystemExit("Internal server port must be an integer.") from exc
        _run_streamlit(port)
        return
    _launch()


if __name__ == "__main__":
    main()
