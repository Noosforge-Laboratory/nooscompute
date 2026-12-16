"""Sent to the Kaggle session, where it becomes the module `noos_ollama`. Standard library only."""

import base64
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("NOOS_OLLAMA_PORT", "11434"))
URL = f"http://127.0.0.1:{PORT}"
TEMP = tempfile.gettempdir()
LOG, PID = os.path.join(TEMP, "noos-ollama.log"), os.path.join(TEMP, "noos-ollama.pid")
# Not in /kaggle/working, which is small and is saved with the notebook.
MODELS = os.path.join(TEMP, "noos-ollama-models")
JSON = {"Content-Type": "application/json"}
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def api(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with _open(urllib.request.Request(URL + path, data, JSON), timeout=timeout) as r:
        return json.load(r)


def running():
    try:
        return api("/api/version", timeout=5)["version"]
    except OSError:
        return None


def serve(context):
    if running():
        print("Ollama is already running there", running(), flush=True)
        return
    if not shutil.which("ollama"):
        print("Installing Ollama on Kaggle...", flush=True)
        script = os.path.join(TEMP, "ollama-install.sh")
        zstd = "" if shutil.which("zstd") else "apt-get update -qq; apt-get install -y -qq zstd; "
        done = subprocess.run(f"set -e; {zstd}curl -fsSL https://ollama.com/install.sh -o {script}; sh {script}",
                              shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if done.returncode:
            raise RuntimeError("Ollama could not be installed. Is Internet on in the Kaggle session?\n" + done.stdout[-1500:])
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{PORT}", "OLLAMA_MODELS": MODELS, "OLLAMA_KEEP_ALIVE": "-1",
           "OLLAMA_CONTEXT_LENGTH": str(context)}
    with open(LOG, "w") as log:
        child = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=log, start_new_session=True)
    with open(PID, "w") as f:
        f.write(str(child.pid))
    for _ in range(60):
        if running():
            print("Ollama", running(), "started on Kaggle", flush=True)
            return
        time.sleep(1)
    with open(LOG) as f:
        raise RuntimeError("Ollama did not start:\n" + f.read()[-1500:])


def load(model):
    shown = -10
    with _open(urllib.request.Request(URL + "/api/pull", json.dumps({"model": model}).encode(), JSON), timeout=900) as r:
        for line in r:
            e = json.loads(line)
            if e.get("error"):
                raise RuntimeError(f"Could not download {model}: {e['error']}")
            percent = 100 * e.get("completed", 0) // e["total"] if e.get("total", 0) > 50e6 else -1
            if percent >= shown + 10:
                shown = percent
                print(f"Downloading {model} to Kaggle: {percent}% of {e['total'] / 1e9:.1f} GB", flush=True)
    print("Loading the model...", flush=True)
    api("/api/generate", {"model": model})  # no prompt: only loads it
    for m in api("/api/ps")["models"]:
        print(f"{m['name']}: {m['size'] / 1e9:.1f} GB in memory, {100 * m['size_vram'] / max(1, m['size']):.0f}% of it on the GPUs", flush=True)


def stop():
    """Frees the GPUs. Only stops an Ollama that serve() started."""
    try:
        with open(PID) as f:
            os.killpg(int(f.read()), signal.SIGTERM)
        os.unlink(PID)
    except (OSError, ValueError):
        pass


def _say(**event):
    print(json.dumps(event), flush=True)


def forward(method, path, body, kind):
    """Passes one API request on, printing the answer piece by piece as JSON lines."""
    request = urllib.request.Request(URL + path, base64.b64decode(body) or None, {"Content-Type": kind}, method=method)
    try:
        try:
            r = _open(request, timeout=900)
        except urllib.error.HTTPError as e:
            r = e
        with r:
            _say(status=r.status, kind=r.headers.get("Content-Type", "application/json"))
            while data := r.read1(65536):
                _say(data=base64.b64encode(data).decode())
        _say(end=True)
    except KeyboardInterrupt:
        pass  # The caller went away; closing the connection makes Ollama stop too.
    except OSError as e:
        _say(error=f"Ollama on Kaggle did not answer ({type(e).__name__}).")
