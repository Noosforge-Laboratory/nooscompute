"""The kernel against a real Jupyter server standing in for the Kaggle session."""
import http.cookiejar
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil
import pytest
from conftest import NEW_GROUP, WINDOWS, interrupt, kill_group, user_folder
from jupyter_client.manager import KernelManager

SRC = Path(__file__).parents[1] / "src"


CONTROLLER = {"url": "http://127.0.0.1:9"}  # Nothing answers there unless a test says otherwise.


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Session:
    """Like Kaggle's, the URL itself gives access: there is no token, so writes need an XSRF cookie."""

    def __init__(self, folder, port=None, token=""):
        self.port, self.token = port or free_port(), token
        self.url = f"http://127.0.0.1:{self.port}/k/secret/proxy"
        folder.mkdir(exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.process = subprocess.Popen(
            [sys.executable, "-m", "jupyter_server", "--no-browser", f"--port={self.port}", "--ServerApp.port_retries=0",
             f"--IdentityProvider.token={token}", "--ServerApp.password=", "--ServerApp.base_url=/k/secret/proxy", f"--ServerApp.root_dir={folder}"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **NEW_GROUP)
        for _ in range(120):
            try:
                self.kernels()
                return
            except OSError:
                time.sleep(.25)
        raise AssertionError("the test Jupyter server did not start")

    def kernels(self):
        for tries in range(5):
            try:
                return json.load(urllib.request.urlopen(f"{self.url}/api/kernels?token={self.token}"))
            except urllib.error.HTTPError as e:
                if e.code != 500 or tries == 4:  # Jupyter fails to list its kernels for a moment while one starts.
                    raise
                time.sleep(.2)

    def stop(self):
        if self.process.poll() is None:
            kill_group(self.process)
            self.process.wait()


class Network:
    """Passes connections on to the session and can cut them."""

    def __init__(self, port):
        self.target, self.up, self.open = port, True, []
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            a, _ = self.listener.accept()
            if not self.up:
                a.close()
                continue
            b = socket.create_connection(("127.0.0.1", self.target))
            self.open += [a, b]
            for x, y in ((a, b), (b, a)):
                threading.Thread(target=self._copy, args=(x, y), daemon=True).start()

    @staticmethod
    def _copy(x, y):
        try:
            while data := x.recv(65536):
                y.sendall(data)
        except OSError:
            pass
        for s in (x, y):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def cut(self):
        self.up = False
        for s in self.open:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.open = []


class Notebook:
    def __init__(self, folder, home, url):
        self.url, self.prompts = url, []
        self.manager = KernelManager()
        self.manager.kernel_spec.argv = [sys.executable, "-m", "nooscompute.kaggle_kernel", "-f", "{connection_file}"]
        self.manager.kernel_spec.interrupt_mode = "message"
        self.manager.start_kernel(cwd=folder, env={**os.environ, **user_folder(home), "PYTHONPATH": str(SRC), "NOOS_CONTROLLER": CONTROLLER["url"]})
        self.client = self.manager.client()
        self.client.start_channels()
        self.client.wait_for_ready(30)

    def stdin(self, m):
        self.prompts.append(m["content"])
        self.client.input(self.url if "URL" in m["content"]["prompt"] else "typed")

    def run(self, code, timeout=90):
        self.out = []
        self.reply = self.client.execute_interactive(code, timeout=timeout, output_hook=self.out.append, stdin_hook=self.stdin)["content"]
        return "".join(m["content"].get("text", "") for m in self.out if m["msg_type"] == "stream")

    def ok(self, code, **kw):
        text = self.run(code, **kw)
        assert self.reply["status"] == "ok", self.reply
        return text

    def fails(self, code):
        self.run(code)
        assert self.reply["status"] == "error"
        return self.reply["evalue"]

    def stop(self):
        if self.manager.has_kernel:
            self.client.stop_channels()
            self.manager.shutdown_kernel(now=False)


@pytest.fixture
def place(tmp_path):
    name = f"project-{tmp_path.name}-{os.getpid()}"
    folder, home = tmp_path / name, tmp_path / "home"
    folder.mkdir(), home.mkdir()
    session = Session(tmp_path / "server")
    book = Notebook(folder, home, session.url)
    there = Path(tempfile.gettempdir(), "nooscompute-remote", name)
    yield book, session, folder, home, there
    book.stop()
    session.stop()
    shutil.rmtree(there, ignore_errors=True)


def test_runs_code_remotely(place):
    book, session, folder, home, there = place
    text = book.ok("import os; print(os.getcwd()); x = 41")
    assert "Run > Kaggle Jupyter Server" in text and "NO GPU" in text and str(there) in text
    assert book.prompts[0]["password"] is True
    saved = home / ".config/nooscompute/kaggle-session"
    assert saved.read_text() == session.url and (WINDOWS or saved.stat().st_mode & 0o777 == 0o600)

    assert book.ok("print(x + 1)") == "42\n", "variables persist and nothing asks again"
    book.ok("x + 2")
    result = next(m["content"] for m in book.out if m["msg_type"] == "execute_result")
    assert result["data"]["text/plain"] == "43" and result["execution_count"] == book.reply["execution_count"]
    assert "typed" in book.ok("print(input('name? '))")
    assert "division" in book.fails("1/0")
    book.ok("from IPython.display import display, HTML; display(HTML('<b>hi</b>'))")
    assert any(m["msg_type"] == "display_data" and "<b>hi</b>" in m["content"]["data"]["text/html"] for m in book.out)
    assert "x" in book.client.complete("x", reply=True, timeout=30)["content"]["matches"]
    assert book.ok("print(sorted(k for k in globals() if k in ('m', 'source', 'noos')))") == "[]\n", "no helper names leak"
    assert "works like a password" in book.fails("%kaggle connect https://x.invalid/secret")
    assert "Unknown command" in book.fails("%kaggle nonsense")

    id = book.client.execute("import time\nprint('started', flush=True)\nfor _ in range(600): time.sleep(.1)")
    while book.client.get_iopub_msg(timeout=30)["msg_type"] != "stream":
        pass
    book.manager.interrupt_kernel()
    reply = book.client.get_shell_msg(timeout=20)
    assert reply["parent_header"]["msg_id"] == id and reply["content"]["ename"] == "KeyboardInterrupt"
    assert len(session.kernels()) == 1
    book.stop()
    assert session.kernels() == [], "closing the notebook frees the GPU"


def test_files_stay_in_step(place, tmp_path):
    book, session, folder, home, there = place
    (folder / "tool.py").write_text("VALUE = 1\n")
    (folder / ".env").write_text("KEY=1")
    (folder / "my_secret.txt").write_text("no")
    (folder / "data").mkdir()
    blob = os.urandom(5 << 20)
    (folder / "data/in.bin").write_bytes(blob)
    if not WINDOWS:  # Making links needs administrator rights there.
        (folder / "link").symlink_to("/etc/hostname")
    book.ok("print('nothing is sent unasked')")
    assert list(there.iterdir()) == []

    text = book.ok("%kaggle sync .\nimport tool, hashlib; print(tool.VALUE, hashlib.sha256(open('data/in.bin','rb').read()).hexdigest())")
    import hashlib
    assert "Sent 2 files" in text and f"1 {hashlib.sha256(blob).hexdigest()}" in text
    assert {p.name for p in there.iterdir()} == {"tool.py", "data", "__pycache__"}
    assert "Sent" not in book.ok("pass")

    (folder / "tool.py").write_text("VALUE = 22\n")
    assert "22" in book.ok("import importlib; importlib.reload(tool); print(tool.VALUE)")
    assert "out/r.txt" in book.ok("import os; os.makedirs('out'); open('out/r.txt','w').write('done'); None")
    assert (folder / "out/r.txt").read_text() == "done"

    # Work written before a failure is still saved, and a conflict never overwrites local work.
    book.fails("open('partial.txt','w').write('kept'); raise ValueError('x')")
    assert (folder / "partial.txt").read_text() == "kept"
    book.client.execute("open('both.txt','w').write('remote'); import time; time.sleep(3)")
    time.sleep(1)
    (folder / "both.txt").write_text("local")
    book.client.get_shell_msg(timeout=30)
    assert (folder / "both.txt").read_text() == "local" and (folder / "both.from-kaggle.txt").read_text() == "remote"

    assert "outside the notebook's folder" in book.fails("%kaggle sync ..")
    if WINDOWS:
        return
    book.ok("os.makedirs('../elsewhere', exist_ok=True); os.symlink('/etc/hostname', 'evil')")
    assert not (folder / "evil").exists()


def test_survives_a_lost_session(place, tmp_path):
    book, session, folder, home, there = place
    (folder / "a.txt").write_text("1")
    book.ok("%kaggle sync a.txt")
    session.stop()
    new = Session(tmp_path / "server2")
    try:
        book.url = new.url
        saved = home / ".config/nooscompute/kaggle-session"
        saved.write_text(new.url + "/api/wrong")
        text = book.ok("%kaggle connect\nprint(open('a.txt').read())")
        assert "Connected" in text and saved.read_text() == new.url
        assert "a.txt" in book.ok("%kaggle status")
    finally:
        new.stop()


def test_output_survives_a_network_drop(place):
    book, session, *_ = place
    net = Network(session.port)
    book.url = session.url.replace(str(session.port), str(net.port))
    book.ok("import time")
    timers = [threading.Timer(1.5, net.cut), threading.Timer(5, lambda: setattr(net, "up", True))]
    for t in timers:
        t.start()
    text = book.ok("for i in range(8):\n    print('tick', i, flush=True); time.sleep(1)\nkept = i")
    assert [l for l in text.splitlines()] == [f"tick {i}" for i in range(8)]
    assert book.ok("print(kept)") == "7\n"


def test_asks_again_when_the_session_has_ended(place, tmp_path):
    book, session, folder, home, _ = place
    book.ok("a = 1")
    time.sleep(3)  # Time for the automatic save.
    # The server is still there but the kernel is gone, as after an idle timeout.
    for k in session.kernels():
        urllib.request.urlopen(urllib.request.Request(f"{session.url}/api/kernels/{k['id']}", method="DELETE", headers=xsrf(session)))
    time.sleep(3)
    text = book.run("print('a' in globals())")
    assert "Restored 1 variables" in text and text.endswith("True\n"), (text, book.reply)

    assert "ran out of memory" in book.fails("import os; os._exit(1)")
    assert "Restored 1 variables" in book.ok("pass")


def xsrf(session):
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    try:
        opener.open(session.url + "/tree")
    except OSError:
        pass
    value = next(c.value for c in jar if c.name == "_xsrf")
    return {"Cookie": f"_xsrf={value}", "X-XSRFToken": value}


def test_trains_on_all_processes(place):
    book, session, folder, *_ = place
    shutil.copy(Path(__file__).parents[2] / "examples/train_gpt.py", folder)
    text = book.ok("%kaggle sync .\n%kaggle run --strategy pipeline --gpus 2 train_gpt.py --dim 64 --layers 2 --length 16 --steps 4 --save-every 2", timeout=180)
    assert "rank 1: cpu" in text and "step 4  loss" in text
    assert (folder / "model.pt").stat().st_size > 1000 and list((folder / "checkpoints").glob("step-*.pt"))
    (folder / "bad.py").write_text("raise ValueError('boom')")
    text = book.run("%kaggle run --gpus 1 bad.py")
    assert "boom" in text and "Training failed" in book.reply["evalue"]


def test_language_model(place, tmp_path):
    pytest.importorskip("transformers")
    build = """
import sys
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate([*alphabet, "<eos>"])}, merges=[]))
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
f = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>")
f.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
f.save_pretrained(sys.argv[1])
LlamaForCausalLM(LlamaConfig(vocab_size=257, hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)).save_pretrained(sys.argv[1])
"""
    model = tmp_path / "tiny"
    subprocess.run([sys.executable, "-c", build, model], check=True, capture_output=True)
    book, *_ = place
    assert "No language model is loaded" in book.fails("%%lm\nhello")
    assert "Loaded" in book.ok(f'%lm load "{model}"', timeout=180)
    book.ok("%%lm\nit's \"quoted\"\nand has two lines", timeout=180)
    assert book.ok("import noos; print([m['role'] for m in noos._LM.messages], noos._LM.messages[0]['content'])") \
        == "['user', 'assistant'] it's \"quoted\"\nand has two lines\n"
    assert book.ok("print(type(noos.ask('hi', max_new_tokens=5)).__name__, len(noos._LM.messages))") == "str 2\n"
    book.ok("%lm unload")


def test_quick_connect_prints_a_working_token(tmp_path):
    session = Session(tmp_path / "server")
    home, port = tmp_path / "home", free_port()
    (home / "nb").mkdir(parents=True)
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("JUPYTER", "XDG"))}, **user_folder(home), "PYTHONPATH": str(SRC)}
    command = [sys.executable, "-m", "nooscompute.kaggle_kernel.server", str(home / "nb"), f"--port={port}"]
    start = lambda: subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, **NEW_GROUP)
    first = start()
    try:
        first.stdin.write("https://127.0.0.1:1/wrong\n" + session.url + "\n")
        first.stdin.close()
        text = ""
        while "Press Ctrl+C" not in text:
            line = first.stdout.readline()
            assert line, text
            text += line
        assert "Could not reach Kaggle" in text and "NO GPU" in text and session.url not in text
        assert session.kernels() == [], "the check leaves nothing behind"
        token = text.split("Token:")[1].split()[0]
        get = lambda path, t: urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", headers={"Authorization": f"token {t}"}))
        specs = json.load(get("/api/kernelspecs", token))
        assert specs["default"] == "nooscompute-kaggle" and "nooscompute-kaggle" in specs["kernelspecs"]
        with pytest.raises(urllib.error.HTTPError):
            get("/api/kernelspecs", "wrong")
        assert token not in "\n".join(" ".join(p.info["cmdline"] or []) for p in psutil.process_iter(["cmdline"]))

        again = start()
        out, _ = again.communicate(timeout=60)
        assert again.returncode == 0 and "running already" in out and token in out and "Paste" not in out
    finally:
        interrupt(first)
        first.wait(20)
        session.stop()


def test_example_notebook(place):
    book, session, folder, *_ = place
    example = Path(__file__).parents[2] / "examples/kaggle_2gpu"
    shutil.copy(example / "train_ddp.py", folder)
    cells = [c["source"] for c in json.loads((example / "train_2gpu.ipynb").read_text())["cells"] if c["cell_type"] == "code"]
    # The same cells, with a smaller model: the test runs on the CPU.
    text = "".join(book.ok("".join(c).replace("--epochs 10 --width 4096", "--epochs 1 --width 64 --samples 6000"), timeout=180) for c in cells)
    assert "rank 0: cpu" in text and "rank 1: cpu" in text and "step 10  loss" in text
    assert "model.pt: " in text and (folder / "model.pt").stat().st_size > 1000
