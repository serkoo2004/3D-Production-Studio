"""Native Desktop App Launcher for 3D Üretim Stüdyosu (no console window)."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STUDIO_URL = "http://127.0.0.1:7860"
LOG_PATH = PROJECT_ROOT / "studio_runtime.log"


def _current_code_stamp() -> int:
    """Return latest mtime across app/*.py and app/static/* to detect stale servers."""
    latest = 0
    for root in (PROJECT_ROOT / "app", PROJECT_ROOT / "app" / "static"):
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    try:
                        latest = max(latest, int(p.stat().st_mtime))
                    except OSError:
                        pass
    return latest


def _fetch_server_health(url: str = STUDIO_URL, timeout: float = 1.5) -> dict | None:
    """Query /api/health on a running server; returns None if old or unreachable."""
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=timeout) as resp:
            if 200 <= resp.status < 400:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    return None


def _stop_existing_server(port: int = 7860, known_pid: int | None = None) -> None:
    """Terminate an outdated background server listening on `port`."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    if known_pid and known_pid > 0:
        subprocess.run(
            ["taskkill", "/F", "/PID", str(known_pid)],
            capture_output=True,
            creationflags=creationflags,
        )
    else:
        ps_cmd = (
            f"Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue | "
            "ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            creationflags=creationflags,
        )
    deadline = time.time() + 4.0
    while time.time() < deadline:
        if not _is_server_ready():
            break
        time.sleep(0.2)


def _show_error_box(title: str, message: str) -> None:
    """Display a native Windows error dialog when running headless via pythonw.exe."""
    try:
        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    except Exception:
        pass


def _is_server_ready(url: str = STUDIO_URL, timeout: float = 1.5) -> bool:
    """Check whether the local Gradio studio server is responding with HTTP 200."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except Exception:
        return False


def _find_app_browser() -> str | None:
    """Locate Microsoft Edge or Google Chrome for chromeless --app window mode."""
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Google"
        / "Chrome"
        / "Application"
        / "chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Google"
        / "Chrome"
        / "Application"
        / "chrome.exe",
        Path(os.environ.get("LocalAppData", ""))
        / "Google"
        / "Chrome"
        / "Application"
        / "chrome.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    for exe_name in ("msedge.exe", "chrome.exe"):
        found = shutil.which(exe_name)
        if found:
            return found
    return None


def _open_studio_window(url: str = STUDIO_URL) -> None:
    """Open the studio in a standalone desktop-style browser app window."""
    browser_exe = _find_app_browser()
    if browser_exe:
        subprocess.Popen(
            [browser_exe, f"--app={url}", "--window-size=1500,940"],
            cwd=str(PROJECT_ROOT),
        )
    else:
        webbrowser.open(url)


def main() -> None:
    """Start the studio server in background if needed (or restart if outdated) and open its app window."""
    os.environ["PYTHONUTF8"] = "1"
    os.environ["STUDIO_PORT"] = "7860"

    if _is_server_ready():
        health = _fetch_server_health()
        code_stamp = _current_code_stamp()
        if health is None or int(health.get("build_stamp", 0)) < code_stamp:
            known_pid = int(health.get("pid", 0)) if health else None
            _stop_existing_server(port=7860, known_pid=known_pid)

    if not _is_server_ready():
        pythonw_exe = PROJECT_ROOT / "venv" / "Scripts" / "pythonw.exe"
        py_exe = pythonw_exe if pythonw_exe.exists() else Path(sys.executable)

        env = os.environ.copy()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "DETACHED_PROCESS", 0x00000008
        )

        with LOG_PATH.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [str(py_exe), "-m", "app.web_server"],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )

        deadline = time.time() + 30.0
        while time.time() < deadline:
            if _is_server_ready():
                break
            if proc.poll() is not None:
                _show_error_box(
                    "3D Üretim Stüdyosu Başlatılamadı",
                    f"Sunucu beklenmedik şekilde kapandı (kod: {proc.returncode}).\n"
                    f"Detaylar için günlük dosyası:\n{LOG_PATH}",
                )
                return
            time.sleep(0.4)
        else:
            _show_error_box(
                "3D Üretim Stüdyosu Zaman Aşımı",
                f"Sunucu 30 saniye içinde yanıt vermedi.\n"
                f"Detaylar için günlük dosyası:\n{LOG_PATH}",
            )
            return

    _open_studio_window()


if __name__ == "__main__":
    main()
