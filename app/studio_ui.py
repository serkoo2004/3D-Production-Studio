"""Studio UI Entrypoint (launches the Local 3D Production Studio Web Server)."""

from __future__ import annotations

import os
import threading
import time
import webbrowser

from app.web_server import main as run_web_server


def main() -> None:
    """Launch the FastAPI Web Studio and open browser unless STUDIO_NO_BROWSER=1."""
    port = int(os.getenv("STUDIO_PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    if os.getenv("STUDIO_NO_BROWSER", "").strip() not in ("1", "true", "TRUE"):
        def _open() -> None:
            time.sleep(1.2)
            webbrowser.open(f"http://127.0.0.1:{port}")
        threading.Thread(target=_open, daemon=True).start()
    run_web_server()


if __name__ == "__main__":
    main()
