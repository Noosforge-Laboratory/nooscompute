"""noos-ollama: the Ollama API on this computer, with the model on Kaggle's GPUs."""

import argparse
import asyncio
import base64
import json
import re
import signal
import sys
from urllib.parse import urlsplit

from tornado.httpserver import HTTPServer
from tornado.iostream import StreamClosedError
from tornado.netutil import bind_sockets
from tornado.web import Application, RequestHandler

from .connection import URL_FILE, Connection, Lost
from .server import connect_kaggle

MODEL = "qwen3.6:35b"
LOCAL = ("127.0.0.1", "localhost", "::1")


class Failed(Exception):
    pass


class Remote:
    def __init__(self, connection):
        self.c, self.turn, self.ended = connection, asyncio.Lock(), asyncio.get_running_loop().create_future()

    def lost(self, error):
        if not self.ended.done():
            self.ended.set_result(str(error))

    async def run(self, code, on_text):
        reply = await self.c.request("execute_request", {
            "code": code, "silent": True, "store_history": False, "user_expressions": {}, "allow_stdin": False, "stop_on_error": False},
            lambda m: on_text(m["content"]["text"]) if m["msg_type"] == "stream" and m["content"]["name"] == "stdout" else None)
        if reply["status"] != "ok":
            raise Failed(reply.get("evalue") or reply.get("ename") or "stopped")

    async def interrupt(self):
        try:
            await self.c.rest("POST", f"/api/kernels/{self.c.kernel}/interrupt", {}, timeout=15)
        except (Lost, ConnectionError):
            pass

    async def forward(self, method, path, body, kind):
        """Yields the events of noos_ollama.forward. Requests take turns: the Python on Kaggle does one thing at a time."""
        async with self.turn:
            events, rest = asyncio.Queue(), ""

            def on_text(text):
                nonlocal rest
                *lines, rest = (rest + text).split("\n")
                for line in lines:
                    events.put_nowait(json.loads(line))

            arguments = (method, path, base64.b64encode(body).decode(), kind)
            task = asyncio.ensure_future(self.run(f"__import__('noos_ollama').forward(*{arguments!r})", on_text))
            task.add_done_callback(lambda _: events.put_nowait(None))
            try:
                while event := await events.get():
                    yield event
                task.result()
            finally:
                if not task.done():
                    await self.interrupt()
                    await asyncio.wait([task])
                    task.exception()


class Local(RequestHandler):
    def prepare(self):
        # A web page must not be able to use the model, also not through a host name that points here.
        origin = self.request.headers.get("Origin")
        if urlsplit("//" + self.request.host).hostname not in LOCAL or (origin and urlsplit(origin).hostname not in LOCAL):
            self.set_status(403)
            self.finish({"error": "Only programs on this computer may use this address."})


class Status(Local):
    """Answered here, so it also works while the model is busy."""

    def initialize(self, remote, model):
        self.remote, self.model = remote, model

    def get(self):
        self.write({"model": self.model, "busy": self.remote.turn.locked()})


class Downloads:
    """A second Python on Kaggle, opened for the first download, so that the chat goes on meanwhile."""

    def __init__(self, url):
        self.url, self.opening, self.remote = url, asyncio.Lock(), None

    async def get(self):
        async with self.opening:
            if self.remote and (self.remote.ended.done() or self.remote.c.reader.done()):
                await self.close()
            if not self.remote:
                c = Connection(self.url)
                remote = self.remote = Remote(c)
                c.reader = asyncio.ensure_future(asyncio.sleep(0))
                try:
                    await c.start()
                    c.reader = asyncio.ensure_future(c.read(lambda m: None))
                    await c.install()
                    await c.install("noos_ollama", "ollama_remote.py")
                except BaseException:
                    await self.close()
                    raise
                return remote
            return self.remote

    async def close(self):
        if self.remote:
            c, self.remote = self.remote.c, None
            if c.kernel:
                try:
                    await c.rest("DELETE", f"/api/kernels/{c.kernel}", timeout=10)
                except (Lost, ConnectionError):
                    pass
            c.close()


class Api(Local):
    def initialize(self, remote, downloads):
        self.remote, self.downloads, self.gone = remote, downloads, asyncio.Event()

    def on_connection_close(self):
        self.gone.set()

    async def handle(self):
        if self.request.path == "/api/pull":
            try:
                self.remote = await self.downloads.get()
            except (Lost, ConnectionError, RuntimeError) as e:
                self.set_status(502)
                return self.finish({"error": str(e)})
        events = self.remote.forward(self.request.method, self.request.uri, self.request.body,
                                     self.request.headers.get("Content-Type", "application/json"))
        gone = asyncio.ensure_future(self.gone.wait())
        complete = False
        try:
            while True:
                following = asyncio.ensure_future(anext(events, None))
                await asyncio.wait([following, gone], return_when=asyncio.FIRST_COMPLETED)
                if not following.done():
                    following.cancel()
                    await asyncio.wait([following])
                    return
                event = following.result()
                if event is None:
                    break
                if "status" in event:
                    self.set_status(event["status"])
                    self.set_header("Content-Type", event["kind"])
                elif "data" in event:
                    self.write(base64.b64decode(event["data"]))
                    await self.flush()
                elif "error" in event:
                    raise Failed(event["error"])
                else:
                    complete = True
            if not complete:
                raise Failed("The answer was cut off.")
        except StreamClosedError:
            pass
        except (Lost, ConnectionError, Failed) as e:
            if isinstance(e, Lost):
                self.remote.lost(e)
            if self._headers_written:
                # Ending normally would make a partial answer look complete.
                self.request.connection.stream.close()
                return
            self.set_status(502)
            self.finish({"error": str(e)})
        finally:
            gone.cancel()
            await events.aclose()

    get = head = post = delete = handle


async def run(a):
    url = URL_FILE.read_text().strip()
    c = Connection(url)
    remote, downloads, stop = Remote(c), Downloads(url), asyncio.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(s, stop.set)
    sockets = bind_sockets(a.port, "127.0.0.1")  # First, so a busy port is found before a long download.
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await c.start()
        c.reader = asyncio.ensure_future(c.read(lambda m: None))
        c.reader.add_done_callback(lambda t: t.cancelled() or remote.lost("The connection to the Kaggle session ended."))
        await c.install()
        await c.install("noos_ollama", "ollama_remote.py")
        if not await c.call("gpus") and not a.allow_cpu:
            raise Failed("This session has no GPU. Choose Settings > Accelerator > GPU T4 x2 on Kaggle, then use --new-session.")

        async def prepare():
            for step in (f"serve({a.context!r})", *([] if a.serve_only else [f"load({a.model!r})"])):
                await remote.run(f"__import__('noos_ollama').{step}", lambda text: print(text, end="", flush=True))

        preparing = asyncio.ensure_future(prepare())
        await asyncio.wait([preparing, stopping], return_when=asyncio.FIRST_COMPLETED)
        if not preparing.done():
            await remote.interrupt()
            await asyncio.wait([preparing], timeout=20)
            return
        preparing.result()

        server = HTTPServer(Application([(r"/noos/status", Status, {"remote": remote, "model": None if a.serve_only else a.model}),
                                         (r"/|/(?:api|v1)/.*", Api, {"remote": remote, "downloads": downloads})], log_function=lambda h: None),
                            max_body_size=6 << 20, max_buffer_size=6 << 20)
        server.add_sockets(sockets)
        other = "" if a.port == 11434 else f"OLLAMA_HOST=127.0.0.1:{a.port} "
        print(f"""
Ollama is ready on this computer, with the model on Kaggle.
  Chat in another terminal:  {other}ollama run {a.model}
  Ollama API:                http://127.0.0.1:{a.port}
  OpenAI-compatible API:     http://127.0.0.1:{a.port}/v1  (any API key)

Prompts are sent to your Kaggle session. Keep this open; Ctrl+C stops it and frees the GPUs.
GPU hours are used until you also stop the session on kaggle.com.""", flush=True)
        await asyncio.wait([stopping, remote.ended], return_when=asyncio.FIRST_COMPLETED)
        server.stop()
        if remote.ended.done():
            raise Lost(f"{remote.ended.result()}\nStart a Kaggle session and run: noos-ollama --new-session")
    finally:
        stopping.cancel()
        await downloads.close()
        for s in sockets:
            s.close()
        if c.kernel:
            try:
                if c.socket:
                    if remote.turn.locked():
                        await remote.interrupt()
                    await asyncio.wait_for(remote.run("__import__('noos_ollama').stop()", lambda t: None), 20)
            except (Lost, ConnectionError, Failed, asyncio.TimeoutError):
                print("Could not stop Ollama on Kaggle; stop the session on kaggle.com.", file=sys.stderr)
            try:
                await c.rest("DELETE", f"/api/kernels/{c.kernel}", timeout=10)
            except (Lost, ConnectionError):
                pass
        c.close()


def main():
    p = argparse.ArgumentParser(prog="noos-ollama", description=__doc__)
    p.add_argument("model", nargs="?", default=MODEL, help=f"a model from ollama.com/library (default: {MODEL})")
    p.add_argument("--serve-only", action="store_true", help="start Ollama without loading a model")
    p.add_argument("--context", type=int, default=8192, help="context length in tokens; more uses more GPU memory")
    p.add_argument("--port", type=int, default=11434)
    p.add_argument("--new-session", action="store_true", help="enter a new Kaggle URL")
    p.add_argument("--no-input", action="store_true", help="do not ask for a Kaggle URL")
    p.add_argument("--allow-cpu", action="store_true", help="continue when the session has no GPU (very slow)")
    a = p.parse_args()
    if not re.fullmatch(r"[\w.:/-]+", a.model):
        p.error("that is not a model name")
    if not connect_kaggle(a.new_session, not a.no_input):
        sys.exit("A Kaggle session is needed to run the model.")
    try:
        asyncio.run(run(a))
    except OSError as e:
        sys.exit(str(e) if isinstance(e, ConnectionError) else f"Port {a.port} is in use ({e.strerror}). Is another Ollama running? Try --port {a.port + 1}")
    except (Lost, Failed, RuntimeError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
