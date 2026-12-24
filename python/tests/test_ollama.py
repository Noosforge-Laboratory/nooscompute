"""noos-ollama against a real local Jupyter server standing in for Kaggle, and a small stand-in for Ollama itself."""
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("tornado")
from conftest import NEW_GROUP, interrupt, user_folder
from test_kaggle_kernel import SRC, Session, free_port


class FakeOllama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    cut = threading.Event()

    def log_message(self, *_):
        pass

    def piece(self, value):
        data = json.dumps(value).encode() + b"\n"
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def do_GET(self):
        known = {"/": {}, "/api/version": {"version": "9.9"}, "/api/ps": {"models": [{"name": "tiny", "size": 100, "size_vram": 100}]}}
        self.answer(known.get(self.path))

    do_HEAD = do_GET

    def answer(self, value):
        data = json.dumps(value or {"error": "not found"}).encode()
        self.send_response(200 if value is not None else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/generate":
            return self.answer({"done": True})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            if self.path == "/api/pull":
                for i in range(body.get("pieces", 0)):
                    self.piece({"status": "pulling", "completed": i})
                    time.sleep(.3)
                self.piece({"status": "success"})
            else:
                for i in range(body["pieces"]):
                    self.piece({"text": f"xin chào {i}"})
                    time.sleep(.3)
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            self.cut.set()


@pytest.fixture
def bridge(tmp_path):
    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    FakeOllama.cut.clear()
    os.environ["NOOS_OLLAMA_PORT"] = str(fake.server_port)
    session = Session(tmp_path / "server")
    del os.environ["NOOS_OLLAMA_PORT"]
    saved = tmp_path / ".config/nooscompute/kaggle-session"
    saved.parent.mkdir(parents=True)
    saved.write_text(session.url)
    port = free_port()
    process = subprocess.Popen([sys.executable, "-m", "nooscompute.kaggle_kernel.ollama", "tiny", "--port", str(port), "--allow-cpu"],
                               env={**os.environ, **user_folder(tmp_path), "PYTHONPATH": str(SRC)}, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **NEW_GROUP)
    seen = ""
    while "Ctrl+C" not in seen:
        line = process.stdout.readline()
        assert line, seen
        seen += line
    yield session, port, process, seen
    process.kill()
    session.stop()
    fake.shutdown()


def ask(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json", **(headers or {})})
    return c, c.getresponse()


def test_bridge(bridge):
    session, port, process, seen = bridge
    assert "100% of it on the GPUs" in seen and session.url not in seen

    assert ask(port, "HEAD", "/")[1].status == 200
    assert json.load(ask(port, "GET", "/api/version")[1]) == {"version": "9.9"}
    assert ask(port, "GET", "/api/nothing")[1].status == 404
    assert ask(port, "GET", "/elsewhere")[1].status == 404

    # The answer above arrives slightly before the session is free again.
    began = time.monotonic()
    while (status := json.load(ask(port, "GET", "/noos/status")[1]))["busy"] and time.monotonic() - began < 5:
        time.sleep(.05)
    assert status == {"model": "tiny", "busy": False}

    # Pieces arrive while the answer is still being written.
    _, r = ask(port, "POST", "/api/chat", {"pieces": 5})
    first, began = r.readline(), time.monotonic()
    rest = r.read().splitlines()
    assert json.loads(first)["text"] == "xin chào 0" and len(rest) == 4 and time.monotonic() - began > .6

    # Leaving early stops the model, and the next request works.
    c, r = ask(port, "POST", "/api/chat", {"pieces": 200})
    r.readline()
    r.close(), c.close()
    assert FakeOllama.cut.wait(15)
    assert ask(port, "GET", "/api/version")[1].status == 200

    # A download runs beside the chat.
    slow, pulling = ask(port, "POST", "/api/pull", {"model": "other", "pieces": 25})
    pulling.readline()
    began = time.monotonic()
    assert len(ask(port, "POST", "/api/chat", {"pieces": 2})[1].read().splitlines()) == 2 and time.monotonic() - began < 5
    assert json.loads(pulling.read().splitlines()[-1]) == {"status": "success"} and len(session.kernels()) == 2
    slow.close()

    # Web pages are refused.
    assert ask(port, "GET", "/api/version", headers={"Origin": "https://example.com"})[1].status == 403
    assert ask(port, "GET", "/api/version", headers={"Host": "example.com"})[1].status == 403

    interrupt(process)
    assert process.wait(30) == 0
    assert session.kernels() == []


def test_session_ends(bridge):
    session, port, process, _ = bridge
    session.stop()
    # The bridge gives up after two minutes without a connection; it must say so and not keep the port.
    assert process.wait(200) != 0
    assert "--new-session" in process.stdout.read()
