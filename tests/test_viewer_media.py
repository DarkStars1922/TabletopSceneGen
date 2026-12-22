"""Exercise the same byte requests used when seeking a local MP4."""
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viewer.serve_viewer import ViewerHandler


class MediaRequests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = tempfile.TemporaryDirectory()
        cls.addClassCleanup(files.cleanup)
        cls.data = bytes(range(256)) * 1024
        Path(files.name, "movie.mp4").write_bytes(cls.data)
        Path(files.name, "index.html").write_bytes(b"home")
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(ViewerHandler, directory=files.name)
        )
        thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)
        thread.start()

    def request(self, interval=None, method="GET", path="/movie.mp4?edition=2"):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            headers = {"Range": interval} if interval else {}
            conn.request(method, path, headers=headers)
            response = conn.getresponse()
            return response.status, response.headers, response.read()
        finally:
            conn.close()

    def test_scrubbing(self):
        n = len(self.data)
        for header, start, end in [
            ("bytes=0-1", 0, 1),
            ("bytes=301-180042", 301, 180042),
            ("bytes=200000-", 200000, n - 1),
            ("bytes=262140-999999", n - 4, n - 1),
            ("bytes=-120", n - 120, n - 1),
        ]:
            with self.subTest(header=header):
                status, headers, payload = self.request(header)
                self.assertEqual(status, 206)
                self.assertEqual(headers["Accept-Ranges"], "bytes")
                self.assertEqual(headers["Content-Range"], f"bytes {start}-{end}/{n}")
                self.assertEqual(int(headers["Content-Length"]), end - start + 1)
                self.assertEqual(payload, self.data[start:end + 1])

    def test_unsatisfiable(self):
        status, headers, data = self.request("bytes=262144-")
        self.assertEqual((status, data), (416, b""))
        self.assertEqual(headers["Content-Range"], f"bytes */{len(self.data)}")

    def test_download_and_non_video(self):
        status, headers, data = self.request(method="HEAD")
        self.assertEqual((status, data), (200, b""))
        self.assertEqual(headers["Content-Type"], "video/mp4")
        self.assertEqual(int(headers["Content-Length"]), len(self.data))
        status, _, data = self.request()
        self.assertEqual((status, data), (200, self.data))
        status, _, data = self.request(path="/")
        self.assertEqual((status, data), (200, b"home"))


if __name__ == "__main__":
    unittest.main()
