"""Saving, restoring and changing GPUs. Real Jupyter servers stand in for the services, a small server for the controller."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("torch")
import test_kaggle_kernel as base
from conftest import WINDOWS, user_folder
from test_kaggle_kernel import Notebook, Session


class Controller(BaseHTTPRequestHandler):
    active, urls, command, reports, save, renewed = {}, {}, None, [], {}, []

    def log_message(self, *_):
        pass

    def do_POST(self):
        c = Controller
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers["Authorization"] != "Bearer tok":
            return self.send_error(401)
        if self.path.startswith("/api/v1/kernels/"):
            c.reports.append(body)
            answer = {"active": c.active, "save": c.save, "command": c.command}
            c.command = None
        else:
            name = self.path.split("/")[4]
            answer = {"url": c.urls[name], "headers": {}, "query": {}}
            if name == "colab":  # Colab takes the token in headers, and it expires.
                url, token = c.urls[name]
                c.renewed.append(body["renew"])
                answer = {"url": url, "headers": {"Authorization": "token " + (token if body["renew"] else "old")}, "query": {"authuser": "0"}}
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_DELETE = lambda self: self.send_error(404)


def target(kind, key="1"):
    return {"id": kind, "kind": kind, "label": kind.title(), "key": key}


@pytest.fixture
def world(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Controller)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base.CONTROLLER["url"] = f"http://127.0.0.1:{server.server_port}"
    home, folder = tmp_path / "home", tmp_path / f"nb-{tmp_path.name}"
    (home / ".config/nooscompute").mkdir(parents=True), folder.mkdir()
    (home / ".config/nooscompute/token").write_text("tok")
    one, two = Session(tmp_path / "one"), Session(tmp_path / "two")
    Controller.active, Controller.urls = target("kaggle"), {"kaggle": one.url, "ssh": two.url, "local": two.url}
    Controller.save, Controller.reports, Controller.command = {"mode": "variables", "limit_mb": 50}, [], None
    book = Notebook(folder, home, one.url)
    yield book, one, two, home, folder
    book.stop(), one.stop(), two.stop(), server.shutdown()
    base.CONTROLLER["url"] = "http://127.0.0.1:9"
    shutil.rmtree(Path(tempfile.gettempdir(), "nooscompute-remote", folder.name), ignore_errors=True)


def saved(cells, timeout=30):
    for _ in range(timeout * 5):
        if Controller.reports and (Controller.reports[-1].get("saved") or {}).get("cells", 0) >= cells and not Controller.reports[-1]["busy"]:
            return Controller.reports[-1]["saved"]
        time.sleep(.2)
    raise AssertionError(f"not saved: {Controller.reports[-1]}")


SETUP = """
import torch, random
import torch.nn as nn
from torch import optim
DIM = 8
class Net(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, 16), nn.Dropout(0.5), nn.Linear(16, 1))
    def forward(self, x):
        return self.layers(x)
def step():
    x = torch.randn(32, DIM)
    loss = (model(x) - x.sum(1, keepdim=True)).square().mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return loss.item()
torch.manual_seed(1)
model = Net()
optimizer = optim.AdamW(model.parameters(), lr=1e-2)
"""


def test_training_continues_on_another_gpu(world):
    book, one, two, home, _ = world
    book.ok(SETUP)
    book.ok("first = [step() for _ in range(5)]")
    saved(2)
    # What an uninterrupted run would do next; not saved, because the session ends during this cell's turn.
    Controller.save = {"mode": "off", "limit_mb": 50}
    time.sleep(4)
    expected = book.ok("print([round(step(), 6) for _ in range(5)])")
    one.stop()

    Controller.active = target("ssh")
    text = book.ok("print([round(step(), 6) for _ in range(5)])", timeout=200)
    assert "Connected to Ssh" in text and "from after cell 2" in text, text
    assert text.strip().splitlines()[-1] == expected.strip().splitlines()[-1]
    # The optimizer still updates this model.
    assert "True" in book.ok("print(optimizer.param_groups[0]['params'][0] is next(model.parameters()), len(first) == 5)")
    files = list((home / ".local/share/nooscompute/sessions").glob("*/*"))
    assert files and (WINDOWS or all(f.stat().st_mode & 0o077 == 0 for f in files))


def test_moves_between_cells_when_asked(world):
    book, one, two, *_ , folder = world
    book.ok("import os\nx = {'a': [1, 2]}\npid = os.getpid()")
    saved(1)
    began = time.time()
    Controller.active = target("local")
    while two.kernels() == [] and time.time() - began < 30:
        time.sleep(.3)  # An idle notebook moves by itself.
    text = book.ok("print(x, pid != os.getpid(), os.getcwd())", timeout=90)
    assert "{'a': [1, 2]} True" in text and "Restored" in text, text
    assert str(folder) in text  # On this computer it works in the notebook's own folder.
    assert one.kernels() == []
    assert "Nothing to copy" in book.ok("%noos sync .")


def test_colab_token_is_renewed(world, tmp_path):
    book, one, *_ = world
    colab = Session(tmp_path / "colab", token="new")
    book.ok("x = 41")
    saved(1)
    Controller.urls["colab"], Controller.renewed = (colab.url, "new"), []
    Controller.active = target("colab")
    try:
        text = book.ok("print(x + 1)", timeout=90)
        assert len(colab.kernels()) == 1 and one.kernels() == []
    finally:
        colab.stop()
    assert "42" in text and "Connected to Colab" in text and True in Controller.renewed, text


def test_monitor_ends_with_the_controller(world):
    _, one, *_ , home, _ = world
    probe = "import json; print('NOOS_PROBE ' + json.dumps({'cpu_cores': 1}))"
    p = subprocess.Popen([sys.executable, "-m", "nooscompute.kaggle_kernel.monitor"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         env={**os.environ, **user_folder(home), "PYTHONPATH": str(Path(__file__).parents[1] / "src")})
    p.stdin.write(json.dumps({"url": one.url, "name": "Kaggle", "probe": probe, "every": 1}) + "\n"), p.stdin.flush()
    assert json.loads(p.stdout.readline())["sample"]["cpu_cores"] == 1
    assert len(one.kernels()) == 1
    p.stdin.close()  # What happens when the controller is killed.
    assert p.wait(15) == 0 and one.kernels() == []


def test_what_cannot_be_saved_is_named(world):
    book, *_ = world
    Controller.save = {"mode": "off", "limit_mb": 2}
    book.ok("import torch, threading\nbig = torch.zeros(3_000_000)\nlock = threading.Lock()\nf = lambda: 1\nsmall = torch.ones(3)\nsecret = 'x'")
    time.sleep(1)
    text = book.ok("%noos skip secret\n%noos save")
    assert "big (larger than the 2 MB limit)" in text and "lock (lock objects cannot be saved" in text and "f (its definition" in text, text
    assert "secret (you asked" in text
    text = book.ok("small = 0\n")
    text = book.ok("%noos restore\nprint(small.sum().item())")
    assert text.strip().endswith("3.0") and "Was not saved: big" in text, text


def test_a_new_kernel_offers_the_old_session_and_keeps_it(world):
    book, one, two, home, folder = world
    book.ok("value = 41")
    saved(1)
    book.stop()
    again = Notebook(folder, home, one.url)
    try:
        text = again.ok("other = 1")
        assert "Bring it back with: %noos restore" in text
        for i in range(4):
            again.ok(f"other = {i}")
        saved(5)
        records = list((home / ".local/share/nooscompute/sessions").glob("*/*.json"))
        assert len(records) == 3 and len({r.name.rsplit("-", 1)[0] for r in records}) == 2
    finally:
        again.stop()


def test_cells_only_and_save_button(world):
    book, one, *_ = world
    Controller.save = {"mode": "cells", "limit_mb": 50}
    book.ok("a = 1")
    time.sleep(4)
    s = saved(1)
    assert "bytes" not in s
    Controller.command = "save"
    for _ in range(50):
        if "bytes" in (Controller.reports[-1].get("saved") or {}):
            break
        time.sleep(.2)
    assert Controller.reports[-1]["saved"]["variables"] == 1
    assert not re.search(r"secret/proxy", json.dumps(Controller.reports))
