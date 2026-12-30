"""Requests to a session, against a small stand-in that answers what each test wants."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("tornado")
from nooscompute.kaggle_kernel.connection import Connection


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        codes, asked = [], []

        def log_message(self, *_):
            pass

        def do_GET(self):
            Handler.asked.append(self.command)
            self.send_response(Handler.codes.pop(0))
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"[]")

        do_POST = do_GET

    s = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield Handler, Connection(f"http://127.0.0.1:{s.server_port}/?token=t", name="Kaggle")
    s.shutdown()
    s.server_close()


def test_asks_again_while_another_kernel_starts(server):
    handler, c = server
    handler.codes = [500, 500, 200]
    assert c.http("GET", "/api/kernels") == b"[]"
    handler.codes = [500] * 3
    with pytest.raises(ConnectionError, match="HTTP 500"):
        c.http("GET", "/api/kernels")


def test_never_repeats_what_changes_something(server):
    handler, c = server
    handler.codes = [500, 200]
    with pytest.raises(ConnectionError, match="HTTP 500"):
        c.http("POST", "/api/kernels", {})
    assert handler.asked == ["POST"]
