"""Capture real WebGL2 Three.js Studio PBR screenshots of all 4 scenes using local Chrome/Edge.

Starts an ephemeral local HTTP server serving `lab/`, opens `viewer/index.html?scene=<sid>`
in headless Chrome/Edge with WebGL2 enabled, and saves crisp screenshots under `outputs/`.
"""

from __future__ import annotations

import functools
import http.server
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional

LAB_ROOT = Path(__file__).resolve().parent.parent


def _find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge found on system.")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return


def capture_all_scenes(
    scenes: Optional[List[str]] = None,
    view: str = "photo",
    env: str = "bright",
    width: int = 1440,
    height: int = 860,
) -> List[Path]:
    browser = _find_browser()
    scenes = scenes or ["real_image_1", "real_image_2", "real_image_3", "real_image_4"]

    handler = functools.partial(_QuietHandler, directory=str(LAB_ROOT))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    saved: List[Path] = []
    try:
        for sid in scenes:
            out_png = LAB_ROOT / "outputs" / f"viewer_realtime_{sid}.png"
            url = f"http://127.0.0.1:{port}/viewer/index.html?scene={sid}&mode=colab_vlm_refined&view={view}&env={env}"
            cmd = [
                str(browser),
                "--headless=new",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--no-sandbox",
                f"--window-size={width},{height}",
                "--virtual-time-budget=9000",
                f"--screenshot={out_png}",
                url,
            ]
            print(f"Capturing {sid} -> {out_png.name} ...")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            if out_png.exists() and out_png.stat().st_size > 10000:
                print(f"  [OK] {out_png.name} ({out_png.stat().st_size // 1024} KB)")
                saved.append(out_png)
            else:
                print(f"  [Warn] Capture issue for {sid} (rc={proc.returncode}): {proc.stderr[:240]}")
    finally:
        httpd.shutdown()
        httpd.server_close()

    return saved


if __name__ == "__main__":
    capture_all_scenes()
