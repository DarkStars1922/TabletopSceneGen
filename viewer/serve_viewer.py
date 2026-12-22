"""One-command local HTTP server for the TabletopSceneGen 3D Digital Twin Viewer."""

from __future__ import annotations

import argparse
import functools
import http.server
import re
import webbrowser
from pathlib import Path


class ViewerHandler(http.server.SimpleHTTPRequestHandler):
    """Let the browser seek in MP4 files without downloading the entire film."""

    def send_head(self):
        self.remaining = None
        path = Path(self.translate_path(self.path))
        if path.suffix.lower() != ".mp4" or not path.is_file():
            return super().send_head()

        stat = path.stat()
        size = stat.st_size
        start, end = 0, size - 1
        # Browsers request one byte interval. Ignore unsupported range formats.
        request = self.headers.get("Range", "") if self.command == "GET" else ""
        span = re.fullmatch(r"bytes=([0-9]{0,19})-([0-9]{0,19})", request.strip())
        partial = span and any(span.groups())
        if partial:
            first, last = span.groups()
            start = int(first) if first else max(0, size - int(last))
            if first and last:
                end = min(int(last), size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None

        source = path.open("rb")
        source.seek(start)
        self.remaining = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self.remaining))
        self.send_header("Last-Modified", self.date_time_string(stat.st_mtime))
        self.end_headers()
        return source

    def copyfile(self, source, outputfile) -> None:
        if self.remaining is None:
            return super().copyfile(source, outputfile)
        try:
            while self.remaining:
                chunk = source.read(min(self.remaining, 128 * 1024))
                if not chunk:
                    break
                outputfile.write(chunk)
                self.remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Seeking or closing the player cancels the previous response.


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve TabletopSceneGen interactive 3D viewer.")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parent.parent
    handler = functools.partial(ViewerHandler, directory=str(lab_root))

    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/viewer/index.html"
        print(f"Serving TabletopSceneGen Viewer at: {url}")
        print(f"Workspace root: {lab_root}")
        print("Press Ctrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nViewer stopped.")


if __name__ == "__main__":
    main()
