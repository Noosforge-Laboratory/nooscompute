"""The local side: JupyterLab talks to this process, which passes code on to the chosen GPU session.

    python -m nooscompute.kaggle_kernel install
"""

import argparse
import asyncio
import hashlib
import json
import os
import shlex
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

import psutil
from ipykernel.kernelapp import IPKernelApp
from ipykernel.kernelbase import Kernel
from jupyter_core.paths import jupyter_data_dir

from . import controller
from .connection import URL_FILE, Connection, Lost, write_private
from .history import History
from .sync import Sync, _size

HOME = Path.home()
KERNELS = HOME / ".local/share/nooscompute/kaggle-kernels"
RELAYED = {"stream", "display_data", "update_display_data", "execute_result", "error", "clear_output", "comm_open", "comm_msg", "comm_close"}
HOW = """In your browser:
  1. Open a notebook on kaggle.com and choose Settings > Accelerator > GPU T4 x2.
  2. Start the session, then choose Run > Kaggle Jupyter Server.
  3. Copy the "VSCode Compatible URL" and paste it here. It works like a password, so do not put it in a cell."""
HELP = """%noos status                the session's GPUs, synced folders and last save
%noos save                  save the variables on this computer now
%noos restore               bring back the last save
%noos skip NAME...          do not save these variables
%noos sync PATH...          keep these files the same here and in the session ("." for the whole folder)
%noos pull PATH...          copy files of any size from the session to this computer
%kaggle connect             enter another Kaggle link
%noos run [--strategy ddp|fsdp|pipeline|hybrid] [--gpus N] [--precision no|fp16] SCRIPT [ARGS...]
%lm load MODEL              load a Hugging Face chat model on the GPUs (the session needs Internet on)
%%lm                        ask it: put the question in the lines below
%lm reset / %lm unload      forget the chat / free the GPU memory
noos.ask("...")             the answer as a string, after: import noos
Choose the GPU on the GPUs page of NoosCompute. %kaggle and %noos are the same."""


class UserError(Exception):
    pass


class KaggleKernel(Kernel):
    implementation = "nooscompute-kaggle"
    implementation_version = "0.1"
    banner = "Code runs on the GPU chosen in NoosCompute; the notebook stays on this computer. %noos help"
    language_info = {"name": "python", "mimetype": "text/x-python", "file_extension": ".py", "pygments_lexer": "ipython3",
                     "codemirror_mode": {"name": "ipython", "version": 3}}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.remote = self.sync = self.parent_message = None
        self.folder = Path.cwd()
        self.lock, self.beat, self.busy = asyncio.Lock(), None, False
        self.target, self.settings, self.status = None, controller.DEFAULTS, {}
        self.paths, self.cells, self.skip, self.notices = [], [], set(), []
        self.notebook = os.environ.get("JPY_SESSION_NAME") or str(self.folder)
        self.history = History(self.notebook)
        for kind in ("comm_open", "comm_msg", "comm_close"):
            self.shell_handlers[kind] = self._forward_comm

    @property
    def _supports_kernel_subshells(self):
        return False

    # Output

    def _publish(self, kind, content, metadata=None, buffers=None):
        self.session.send(self.iopub_socket, kind, content, metadata=metadata, buffers=buffers,
                          parent=self.parent_message, ident=self._topic(kind))

    def _say(self, text):
        if not self.busy:  # Jupyter drops output that arrives after a cell has ended.
            self.notices.append(text)
            return
        self._publish("stream", {"name": "stdout", "text": text + "\n"})

    def _relay(self, m):
        if m["msg_type"] in RELAYED:
            content = m["content"]
            if m["msg_type"] == "execute_result":
                content = {**content, "execution_count": self.execution_count}
            self._publish(m["msg_type"], content, m.get("metadata"), m.get("buffers"))

    def _answer_input(self, m):
        ask = self.getpass if m["content"].get("password") else self.raw_input
        self.remote.send("stdin", "input_reply", {"status": "ok", "value": ask(m["content"]["prompt"])}, parent=m["header"])

    def _on_message(self, m):
        self._answer_input(m) if m["channel"] == "stdin" else self._relay(m)

    # Connection

    async def _report(self):
        """Tells the controller how this notebook is doing and learns which GPU and settings were chosen."""
        body = {"notebook": self.notebook, "busy": self.busy, "target": self.target and self.target["id"],
                "connected": self._connected(), **self.status}
        answer = await asyncio.to_thread(controller.call, "POST", f"/kernels/{self.history.run}", body)
        if answer:
            self.settings = answer["save"]
        return answer or controller.without()

    async def _heartbeat(self):
        while True:
            await asyncio.sleep(3)
            try:
                answer = await self._report()
                if self.lock.locked() or not self.remote:
                    continue
                if answer["command"] == "save":
                    async with self.lock:
                        await self._save(manual=True)
                elif answer["active"]["key"] and self._moved(answer["active"]):
                    async with self.lock:
                        await self._ensure()
            except Exception as e:
                self.status["problem"] = str(e)

    def _moved(self, active):
        return self.target is not None and (active["id"], active["key"]) != (self.target["id"], self.target["key"])

    async def _ensure(self, fresh=False):
        active = (await self._report())["active"]
        moving = self._moved(active) and active["key"]
        if self._connected() and not fresh and not moving:
            try:
                await self.remote.check()
                return
            except Lost as e:
                self._say(str(e))
        if moving and self._connected() and self.settings["mode"] == "variables":
            try:
                await self._save()
            except (Lost, ConnectionError, RuntimeError) as e:
                self._say(f"Could not save before moving: {e}")
        again = self.target is not None
        await self._drop()
        problem = None
        if active["key"] and not (fresh and active["kind"] == "kaggle"):
            try:
                await self._open(active, await asyncio.to_thread(controller.connection, active["id"]))
                await self._after_open(again)
                return
            except (Lost, controller.Refused) as e:
                problem = str(e)
        if active["kind"] != "kaggle":
            raise UserError(f"{problem or active['label'] + ' is not connected.'}\nChoose another GPU on the GPUs page of NoosCompute, then run the cell again.")
        if not self.busy or not self._allow_stdin:
            raise UserError((problem + "\n" if problem else "") + "Connect Kaggle or choose another GPU in NoosCompute, then run the cell again.")
        self._say((problem + "\n\n" if problem else "") + HOW + "\nOr choose another GPU in NoosCompute, leave this empty and run the cell again.")
        url = self.getpass("Kaggle URL: ").strip()
        if not url:
            raise UserError("No URL was given.")
        await self._open({**active, "key": controller.kaggle_key(url)}, {"url": url, "headers": {}, "query": {}})
        write_private(URL_FILE, url)
        await self._after_open(again)

    async def _open(self, target, access):
        def renew():
            fresh = controller.connection(target["id"], True)
            return fresh["headers"], fresh["query"]

        c = Connection(access["url"], access["headers"], access["query"], renew if target["kind"] == "colab" else None, target["label"])
        await c.start()
        self.remote, self.target = c, target
        KERNELS.mkdir(parents=True, exist_ok=True)
        (KERNELS / c.kernel).write_text(f"{os.getpid()} {target['id']}")
        c.reader = asyncio.ensure_future(c.read(self._relay))
        await self._remove_leftovers()
        await c.install()
        await c.install("noos_state", "state.py")
        gpus = await c.call("_start", str(self.folder) if target["kind"] == "local" else self.folder.name)
        await self._send_package()
        self.sync = Sync(self.folder, c, self._say)
        # On this computer the files are already there.
        self.sync.paths = [] if target["kind"] == "local" else self.paths
        self._say(f"Connected to {target['label']}: {_describe(gpus, target['kind'] == 'kaggle')}")

    async def _after_open(self, again):
        if again:
            if not await self._restore(automatic=True):
                self._say("This is a new Python process: earlier variables and loaded models are gone.")
        elif found := self.history.newest():
            self._say(f"A session saved {_when(found[0]['at'])} exists. Bring it back with: %noos restore")

    # Saving and restoring

    async def _save(self, manual=False):
        if not self._connected():
            raise UserError("Nothing is connected, so there is nothing to save.")
        record = {"cells": self.cells, "target": self.target["label"]}
        if self.settings["mode"] != "variables" and not manual:
            self.history.keep(record)
            self.status = {"saved": {"at": self.history.last["at"], "cells": len(self.cells)}}
            return
        began, c, limit = time.monotonic(), self.remote, self.settings["limit_mb"] << 20
        blob = await c.call("_blob_path")
        meta = await c.call("save", blob, self.cells, limit, sorted(self.skip), module="noos_state")
        part = None
        if not self.history.unchanged(meta["sha256"]):
            part = self.history.temporary()
            part = part.rename(part.with_suffix(".bin.part"))
            await c.receive(meta["bytes"], part)
            digest = hashlib.sha256()
            with part.open("rb") as f:
                while block := f.read(1 << 20):
                    digest.update(block)
            if digest.hexdigest() != meta["sha256"]:
                part.unlink()
                raise ConnectionError("The saved data arrived damaged; the earlier save is kept.")
        before = {n for n, _ in (self.history.last or {}).get("skipped", [])}
        self.history.keep({**record, **meta}, part)
        seconds = time.monotonic() - began
        self.status = {"saved": {"at": self.history.last["at"], "cells": len(self.cells), "bytes": meta["bytes"], "variables": meta["count"],
                                 "seconds": seconds, "skipped": meta["skipped"]}}
        if manual or seconds > 5:
            self._say(f"Saved {meta['count']} variables on this computer ({_size(meta['bytes'])}, {seconds:.0f} s).")
        for name, why in meta["skipped"]:
            if manual or name not in before:
                self._say(f"Not saved: {name} ({why}).")

    async def _autosave(self):
        if self.settings["mode"] == "off":
            return
        async with self.lock:
            try:
                if self._connected():
                    await self._save()
            except (Lost, ConnectionError, RuntimeError, OSError) as e:
                self.status = {**self.status, "problem": f"Could not save: {e}"}
                self._say(f"Could not save the session: {e}")

    async def _restore(self, automatic=False):
        found = self.history.newest()
        if not found:
            if automatic:
                return False
            raise UserError("This notebook has no saved session.")
        record, data = found
        if data is None:
            self.cells = list(record["cells"])
            self._say(f"Only the cells were saved {_when(record['at'])}, not the variables. Run these {len(self.cells)} cells again to continue.")
            return True
        self._say(f"Restoring the session saved {_when(record['at'])} ({_size(record['bytes'])})...")
        try:
            await self.remote.upload(data)
            meta = {k: record[k] for k in ("sha256", "modules", "simple", "torch_file", "cuda")}
            done = await self.remote.call("restore", await self.remote.call("_blob_path"), record["cells"], meta, module="noos_state")
        except RuntimeError as e:
            here = await self.remote.call("_versions")
            text = (f"The variables could not be restored: {str(e).partition(': ')[2]}\n"
                    f"Saved with Python {record['python']}, torch {record['torch']}; this session has Python {here[0]}, torch {here[1]}. "
                    "The save is kept. Run your cells again from the top to continue here.")
            if not automatic:
                raise UserError(text) from None
            self._say(text)
            return True
        self.cells = list(record["cells"])
        self._say(f"Restored {done['count']} variables from after cell {len(self.cells)}.")
        for p in done["problems"]:
            self._say(f"Not restored: {p}")
        for name, why in record["skipped"]:
            self._say(f"Was not saved: {name} ({why}).")
        if done["moved_to_cpu"]:
            self._say("This session has no GPU, so GPU data is now in normal memory. Variables like device = 'cuda' need changing.")
        if pip := [l.strip() for c in self.cells for l in c.splitlines() if l.strip().startswith(("!pip", "%pip"))]:
            self._say("Packages are not part of a save. If something is missing, run again: " + "; ".join(dict.fromkeys(pip)))
        return True

    async def _remove_leftovers(self):
        """Kernels of crashed notebooks would keep their GPU memory."""
        for f in KERNELS.iterdir():
            pid, _, target = f.read_text().partition(" ")
            if target == self.target["id"] and not psutil.pid_exists(int(pid)):
                try:
                    await self.remote.rest("DELETE", f"/api/kernels/{f.name}")
                except (Lost, ConnectionError):
                    pass
                f.unlink(missing_ok=True)

    async def _send_package(self):
        source = Path(__file__).parents[1]
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder, "package.tar.gz")
            with tarfile.open(package, "w:gz") as tar:
                for f in source.glob("*.py"):
                    tar.add(f, f"nooscompute/{f.name}")
            await self.remote.upload(package)
        await self.remote.call("_unpack_package")

    async def _drop(self):
        if self.remote:
            c, self.remote = self.remote, None
            c.close()
            await asyncio.to_thread(self._delete, c)

    @staticmethod
    def _delete(c):
        try:
            c.http("DELETE", f"/api/kernels/{c.kernel}", timeout=10)
        except (Lost, ConnectionError):
            pass
        (KERNELS / c.kernel).unlink(missing_ok=True)

    # Commands

    async def _command(self, line):
        """Handles one %kaggle or %lm line. Returns code to run on Kaggle, if any."""
        words = _words(line)
        group, action, rest = words[0], (words[1:] or ["help"])[0], words[2:]
        if action == "help":
            self._say(HELP)
            return None
        if (group, action) == ("%kaggle", "connect"):
            if rest:
                raise UserError("Do not write the URL in the notebook: it works like a password. Run %kaggle connect alone and paste it when asked.")
            await self._ensure(fresh=True)
            return None
        await self._ensure()
        if group != "%lm" and action == "save" and not rest:
            await self._save(manual=True)
            return None
        if group != "%lm" and action == "restore" and not rest:
            await self._restore()
            return None
        if group != "%lm" and action == "skip":
            self.skip |= set(rest)
            self._say("Not saved from now on: " + (", ".join(sorted(self.skip)) or "nothing"))
            return None
        if group == "%lm":
            if action == "load" and len(rest) == 1:
                return f"__import__('noos').lm_load({rest[0]!r})"
            if action in ("reset", "unload") and not rest:
                return f"__import__('noos').lm_{action}()"
        elif action == "status":
            self._say(f"{self.target['label']}: {_describe(await self.remote.call('gpus'), self.target['kind'] == 'kaggle')}")
            self._say("Files: this session uses the notebook's own folder." if self.target["kind"] == "local"
                      else "Synced: " + (", ".join(self.sync.paths) or "nothing; use %noos sync PATH"))
            self._say("Saved: " + (_when(self.history.last["at"]) if self.history.last else "not yet") + f" (automatic: {self.settings['mode']})")
            return None
        elif action in ("sync", "pull") and self.target["kind"] == "local":
            self._say("Nothing to copy: this session uses the notebook's own folder.")
            return None
        elif action == "sync" and rest:
            for path in rest:
                self.sync.add(path)
            return None
        elif action == "pull" and rest:
            for path in rest:
                await self.sync.fetch(path)
            return None
        elif action == "run":
            p = argparse.ArgumentParser(prog="%noos run", exit_on_error=False, add_help=False)
            p.add_argument("--strategy", choices=["ddp", "fsdp", "pipeline", "hybrid"], default="ddp")
            p.add_argument("--gpus", type=int)
            p.add_argument("--stages", type=int)
            p.add_argument("--precision", choices=["no", "fp16", "bf16"])
            p.add_argument("script")
            p.add_argument("args", nargs=argparse.REMAINDER)
            try:
                a = p.parse_args(rest)
            except (argparse.ArgumentError, SystemExit) as e:
                raise UserError(f"{e}\n{HELP}") from None
            if not self.sync.paths and self.target["kind"] != "local":
                self.sync.add(a.script)
            return f"__import__('noos').train({a.script!r}, {a.args!r}, {a.strategy!r}, {a.gpus!r}, {a.stages!r}, {a.precision!r})"
        raise UserError(f"Unknown command: {line}\n{HELP}")

    async def do_execute(self, code, silent, store_history=True, user_expressions=None, allow_stdin=False, **_):
        self.parent_message = self.get_parent()
        self._allow_stdin = allow_stdin
        if self.beat is None:
            self.beat = asyncio.ensure_future(self._heartbeat())
        async with self.lock:
            self.busy = True
            self.status.pop("problem", None)
            notices, self.notices = self.notices, []
            for text in notices:
                self._say(text)
            ran = len(self.cells)
            try:
                return await self._execute(code, silent, store_history, user_expressions, allow_stdin)
            finally:
                self.busy = False
                if len(self.cells) > ran and not silent:
                    self.saving = asyncio.ensure_future(self._autosave())

    async def _execute(self, code, silent, store_history, user_expressions, allow_stdin):
        ok = {"status": "ok", "execution_count": self.execution_count, "payload": [], "user_expressions": {}}
        try:
            first, _, below = code.lstrip().partition("\n")
            if first.split()[:1] == ["%%lm"]:
                await self._ensure()
                return await self._run(f"__import__('noos')._chat({below.strip()!r})", silent, False, {}, allow_stdin)
            lines, reply = code.splitlines(), ok
            while lines and (not lines[0].strip() or lines[0].split()[0] in ("%kaggle", "%noos", "%lm")):
                line = lines.pop(0).strip()
                remote_code = await self._command(line) if line else None
                if remote_code or line.split()[1:2] == ["sync"]:
                    reply = await self._run(remote_code or "", silent, False, {}, allow_stdin)
                    if reply["status"] != "ok":
                        return reply
            rest = "\n".join(lines)
            if not rest.strip() and not user_expressions:
                return reply
            await self._ensure()
            reply = await self._run(rest, silent, store_history, user_expressions or {}, allow_stdin)
            if rest.strip() and store_history and not silent:
                self.cells.append(rest)
            return reply
        except Exception as e:
            known = isinstance(e, (UserError, controller.Refused, Lost, ConnectionError, ValueError))
            error = {"ename": "NoosCompute" if known else type(e).__name__, "evalue": str(e),
                     "traceback": [str(e) if known else f"{type(e).__name__}: {e}"]}
            if not silent:
                self._publish("error", error)
            return {"status": "error", "execution_count": self.execution_count, **error}

    async def _run(self, code, silent, store_history, user_expressions, allow_stdin):
        await self.sync.push()
        reply = {"status": "ok"}
        if code or user_expressions:
            reply = await self.remote.request("execute_request", {
                "code": code, "silent": silent, "store_history": store_history, "user_expressions": user_expressions,
                "allow_stdin": allow_stdin, "stop_on_error": True}, self._on_message)
        # After a failure too: checkpoints written before it are worth keeping.
        await self.sync.pull()
        return {"payload": [], "user_expressions": {}, **reply, "execution_count": self.execution_count}

    # Everything else is passed on, when connected

    def _connected(self):
        return self.remote is not None and self.remote.socket is not None

    async def do_complete(self, code, cursor_pos):
        if self._connected():
            return await self.remote.request("complete_request", {"code": code, "cursor_pos": cursor_pos})
        return await super().do_complete(code, cursor_pos)

    async def do_inspect(self, code, cursor_pos, detail_level=0, omit_sections=()):
        if self._connected():
            return await self.remote.request("inspect_request", {"code": code, "cursor_pos": cursor_pos, "detail_level": detail_level})
        return {"status": "ok", "found": False, "data": {}, "metadata": {}}

    async def comm_info_request(self, stream, ident, parent):
        content = {"status": "ok", "comms": {}}
        if self._connected():
            content = await self.remote.request("comm_info_request", parent["content"])
        self.session.send(stream, "comm_info_reply", content, parent, ident)

    async def _forward_comm(self, stream, ident, parent):
        if self._connected():
            self.remote.send("shell", parent["header"]["msg_type"], parent["content"], metadata=parent.get("metadata"))

    def _send_interrupt_children(self):
        # Called on the control thread, so it works while a cell runs.
        if self._connected():
            try:
                self.remote.http("POST", f"/api/kernels/{self.remote.kernel}/interrupt", {}, timeout=15)
            except (Lost, ConnectionError) as e:
                raise OSError(str(e)) from None

    async def do_shutdown(self, restart):
        await asyncio.to_thread(controller.call, "DELETE", f"/kernels/{self.history.run}")
        if self.remote:
            await asyncio.to_thread(self._delete, self.remote)
        return {"status": "ok", "restart": restart}


def _words(line):
    """Like shlex.split, but on Windows a backslash is part of a path."""
    words = shlex.shlex(line, posix=True)
    words.whitespace_split, words.commenters = True, ""
    if os.name == "nt":
        words.escape = ""
    return list(words)


def _describe(gpus, kaggle=True):
    if not gpus:
        return "NO GPU in this session" + (" (Settings > Accelerator > GPU T4 x2, then connect again)" if kaggle else "")
    return ", ".join(f"GPU {i} {name} ({int(used) / 1024:.1f} of {int(total) / 1024:.1f} GiB used)" for i, (name, used, total) in enumerate(gpus))


def _when(iso):
    return datetime.fromisoformat(iso).astimezone().strftime("%d %b %H:%M")


def install():
    """For this user, so that every Jupyter on the computer offers the kernel."""
    folder = Path(jupyter_data_dir(), "kernels/nooscompute-kaggle")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "nooscompute.kaggle_kernel", "-f", "{connection_file}"],
        "display_name": "NoosCompute GPU", "language": "python", "interrupt_mode": "message"}, indent=1))
    return folder


if __name__ == "__main__":
    if sys.argv[1:] == ["install"]:
        print(f"Installed in {install()}. Reload JupyterLab and choose the kernel \"NoosCompute GPU\".")
    else:
        IPKernelApp.launch_instance(kernel_class=KaggleKernel)
