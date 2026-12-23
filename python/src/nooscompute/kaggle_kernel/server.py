"""noos-jupyter: connects to Kaggle, starts Jupyter on this computer and prints its address and token."""

import argparse
import asyncio
import getpass
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .__main__ import HOW, _describe, install
from .connection import URL_FILE, Connection, Lost, break_interrupts, write_private

TOKEN_FILE = Path.home() / ".config/nooscompute/jupyter-token"


async def _gpus(url):
    """What the session really has, asked through a short-lived kernel."""
    c = Connection(url)
    await c.start()
    try:
        c.reader = asyncio.ensure_future(c.read(lambda m: None))
        await c.install()
        return await c.call("gpus")
    finally:
        c.close()
        try:
            await c.rest("DELETE", f"/api/kernels/{c.kernel}")
        except (Lost, ConnectionError):
            pass


def connect_kaggle(fresh, ask=True):
    """False if there is no session to use."""
    if URL_FILE.exists() and not fresh:
        try:
            print("Kaggle:", _describe(asyncio.run(_gpus(URL_FILE.read_text().strip()))))
            return True
        except (Lost, ConnectionError) as e:
            print(e)
    if not ask:
        return False
    print(HOW)
    # On Windows getpass only reads the keyboard and would wait forever when the input comes from a pipe.
    ask_hidden = input if os.name == "nt" and not sys.stdin.isatty() else getpass.getpass
    while True:
        try:
            url = ask_hidden("Kaggle URL (hidden; Enter to skip): ").strip()
        except EOFError:
            url = ""
        if not url:
            return False
        try:
            gpus = asyncio.run(_gpus(url))
        except (Lost, ConnectionError, ValueError) as e:
            print(e)
            continue
        write_private(URL_FILE, url)
        print("Kaggle:", _describe(gpus))
        return True


def _answers(address, token):
    """True: our server. False: another program. None: the port is free."""
    request = urllib.request.Request(address + "/api/status", headers={"Authorization": f"token {token}"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=5) as r:
            return r.status == 200
    except urllib.error.HTTPError:
        return False
    except urllib.error.URLError as e:
        return None if isinstance(e.reason, ConnectionRefusedError) else False
    except OSError:
        return False


def _end(child, address, token):
    if os.name == "nt":
        # terminate() would leave Jupyter no time to end its kernels.
        request = urllib.request.Request(address + "/api/shutdown", b"", {"Authorization": f"token {token}"})
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10).close()
            child.wait(30)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
    child.terminate()
    child.wait()


def main():
    break_interrupts()
    p = argparse.ArgumentParser(prog="noos-jupyter", description=__doc__)
    p.add_argument("folder", nargs="?", default=".", type=Path, help="where your notebooks are (default: this folder)")
    p.add_argument("--port", type=int, default=8890)
    p.add_argument("--new-session", action="store_true", help="enter a new Kaggle URL")
    p.add_argument("--no-input", action="store_true", help="do not ask for a Kaggle URL")
    p.add_argument("--new-token", action="store_true", help="replace the Jupyter token")
    a = p.parse_args()
    if not a.folder.is_dir():
        p.error(f"{a.folder} is not a folder")

    install()
    if not connect_kaggle(a.new_session, not a.no_input):
        print("Skipped. The first cell you run will ask for it.")
    if a.new_token or not TOKEN_FILE.exists():
        write_private(TOKEN_FILE, secrets.token_hex(24))
    token, address = TOKEN_FILE.read_text().strip(), f"http://127.0.0.1:{a.port}"

    child, state = None, _answers(address, token)
    if state is False:
        sys.exit(f"Port {a.port} is used by another program, or by a Jupyter with another token. Try: noos-jupyter --port {a.port + 1}")
    if state is None:
        # The token goes through the environment, since other users can read command lines.
        child = subprocess.Popen(
            [sys.executable, "-m", "jupyterlab", "--no-browser", "--ServerApp.ip=127.0.0.1", f"--ServerApp.port={a.port}",
             "--ServerApp.port_retries=0", f"--ServerApp.root_dir={a.folder.resolve()}", "--Application.log_level=WARN",
             "--MultiKernelManager.default_kernel_name=nooscompute-kaggle"],
            env={**os.environ, "JUPYTER_TOKEN": token},
            # Windows only: Ctrl+C reaches this program, which then ends Jupyter.
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        deadline = time.monotonic() + 60
        while not _answers(address, token):
            if child.poll() is not None or time.monotonic() > deadline:
                child.terminate()
                sys.exit("Jupyter did not start; see the messages above.")
            time.sleep(.3)
    print(f"""
Jupyter is running{"" if child else " already"}.
  Open in a browser:  {address}/lab?token={token}
  Server URL:         {address}
  Token:              {token}

Use the URL and token in VS Code (Select Kernel > Existing Jupyter Server) or another Jupyter client.
Only this computer can reach it. Anyone with the token can run programs as you, so do not share it.""", flush=True)
    if child:
        print("Press Ctrl+C to stop.", flush=True)
        try:
            while child.poll() is None:  # On Windows wait() would not notice Ctrl+C.
                time.sleep(.3)
            sys.exit(child.returncode)
        except KeyboardInterrupt:
            _end(child, address, token)


if __name__ == "__main__":
    main()
