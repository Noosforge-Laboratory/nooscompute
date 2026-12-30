"""Jupyter server client for the kernel: REST, the kernel WebSocket, and file transfer."""

import ast
import asyncio
import base64
import http.cookiejar
import json
import os
import signal
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from tornado.httpclient import HTTPRequest
from tornado.websocket import WebSocketClosedError, websocket_connect

URL_FILE = Path.home() / ".config/nooscompute/kaggle-session"
CHUNK = 2 << 20  # As base64 this stays well below Jupyter's 10 MB message limit.


class Lost(Exception):
    """The session can no longer be used; a new URL is needed."""


def write_private(path, text):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.unlink(missing_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(text)


def break_interrupts():
    """On Windows the controller can only send Ctrl+Break. It must clean up like Ctrl+C."""
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, lambda *_: signal.raise_signal(signal.SIGINT))


def stop_event():
    """Set when this program is asked to end."""
    stop, loop = asyncio.Event(), asyncio.get_running_loop()
    for s in (signal.SIGINT, signal.SIGTERM):
        if os.name == "nt":  # Event loops there have no signal handlers.
            signal.signal(s, lambda *_: loop.call_soon_threadsafe(stop.set))
        else:
            loop.add_signal_handler(s, stop.set)
    return stop


class Connection:
    def __init__(self, url, headers=None, query=None, renew=None, name="Kaggle"):
        """renew() returns fresh (headers, query) for services whose access tokens expire."""
        self.name, self.extra, self.query, self.renew = name, headers or {}, query or {}, renew
        parts = urllib.parse.urlsplit(url.strip())
        if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")):
            raise ValueError(f"This is not a {name} Jupyter Server URL; it must start with https://")
        self.token = urllib.parse.parse_qs(parts.query).get("token", [""])[0]
        path = parts.path.rstrip("/")
        for page in ("/tree", "/lab"):
            path = path.removesuffix(page)
        self.base = f"{parts.scheme}://{parts.netloc}{path}"
        self.cookies = http.cookiejar.CookieJar()
        self._open = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookies)).open
        self.session, self.kernel, self.socket, self.waiting = uuid.uuid4().hex, None, None, {}
        self.reader = None

    def _headers(self):
        headers = {**({"Authorization": f"token {self.token}"} if self.token else {}), **self.extra}
        xsrf = next((c.value for c in self.cookies if c.name == "_xsrf"), None)
        if xsrf:
            headers["X-XSRFToken"] = xsrf
        return headers

    def http(self, method, path, body=None, timeout=60, renewed=False, tries=3):
        data = None if body is None else json.dumps(body).encode()
        query = "?" + urllib.parse.urlencode(self.query) if self.query else ""
        request = urllib.request.Request(self.base + path + query, data, {**self._headers(), "Content-Type": "application/json"}, method=method)
        # Error texts leave out the URL, because it contains the access token.
        try:
            with self._open(request, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and self.renew and not renewed and (fresh := self.renew()):
                self.extra, self.query = fresh
                return self.http(method, path, body, timeout, True, tries)
            if e.code == 500 and method == "GET" and tries > 1:
                time.sleep(.3)  # Jupyter fails to list its kernels for a moment while another one starts.
                return self.http(method, path, body, timeout, renewed, tries - 1)
            if e.code in (401, 403, 404, 410):
                raise Lost(f"The {self.name} session refused the connection (HTTP {e.code}). It may have ended.") from None
            raise ConnectionError(f"{self.name} answered HTTP {e.code}.") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ConnectionError(f"Could not reach {self.name} ({type(e).__name__}).") from None

    async def rest(self, *args, **kw):
        return await asyncio.to_thread(self.http, *args, **kw)

    async def start(self):
        await self.rest("GET", "/api/kernels")
        try:
            await self.rest("GET", "/tree")  # Sets the _xsrf cookie that servers without a token demand.
        except (Lost, ConnectionError):
            pass
        self.kernel = json.loads(await self.rest("POST", "/api/kernels", {"name": "python3"}))["id"]
        await self._connect()

    async def _connect(self):
        # Reusing the session id makes the server replay what was sent while disconnected.
        url = "ws" + self.base[4:] + f"/api/kernels/{self.kernel}/channels?" + urllib.parse.urlencode({"session_id": self.session, **self.query})
        headers = {**self._headers(), "Cookie": "; ".join(f"{c.name}={c.value}" for c in self.cookies)}
        self.socket = await websocket_connect(HTTPRequest(url, headers=headers, connect_timeout=30, request_timeout=30),
                                              ping_interval=20, max_message_size=1 << 30)

    async def read(self, unclaimed):
        """Delivers messages to whoever waits for them, reconnecting when the network drops."""
        while True:
            message = await self.socket.read_message()
            if message is None:
                try:
                    await self._reconnect()
                except Exception as e:
                    self._end(e)
                    return
                continue
            m = _decode(message)
            if m["msg_type"] == "status" and m["content"]["execution_state"] in ("restarting", "dead"):
                self._end(Lost(f"Python on {self.name} stopped, often because it ran out of memory. Its variables are gone."))
                return
            queue = self.waiting.get(m.get("parent_header", {}).get("msg_id"))
            if queue:
                queue.put_nowait(m)
            elif m["channel"] == "iopub":
                unclaimed(m)

    def _end(self, error):
        for queue in self.waiting.values():
            queue.put_nowait(error)
        if self.socket:
            self.socket.close()
        self.socket = None

    async def check(self):
        """Raises Lost if the kernel is gone. Its socket can stay open and silent after that."""
        await self.rest("GET", f"/api/kernels/{self.kernel}", timeout=20)

    async def _reconnect(self):
        deadline = time.monotonic() + 120
        while True:
            try:
                state = json.loads(await self.rest("GET", f"/api/kernels/{self.kernel}"))["execution_state"]
                await self._connect()
                break
            except Lost:
                raise
            except Exception:
                if time.monotonic() > deadline:
                    raise Lost(f"The connection to {self.name} was lost for two minutes.") from None
                await asyncio.sleep(2)
        if state == "idle" and self.waiting:
            await asyncio.sleep(0)
            # A finished cell's remaining messages are replayed; if none come, they were dropped.
            for queue in list(self.waiting.values()):
                asyncio.get_running_loop().call_later(15, queue.put_nowait, Lost("The connection dropped and the rest of the output was lost."))

    def send(self, channel, kind, content, parent=None, metadata=None):
        if self.socket is None:
            raise Lost(f"The {self.name} session is not connected.")
        id = uuid.uuid4().hex
        message = json.dumps({
            "channel": channel, "content": content, "metadata": metadata or {}, "parent_header": parent or {}, "buffers": [],
            "header": {"msg_id": id, "msg_type": kind, "session": self.session, "username": "nooscompute", "version": "5.3",
                       "date": datetime.now(timezone.utc).isoformat()}})
        try:
            self.socket.write_message(message)
        except WebSocketClosedError:
            raise ConnectionError(f"The network connection to {self.name} dropped and is being restored. Run the cell again in a moment.") from None
        return id

    async def request(self, kind, content, on_message=None):
        """Sends a shell request and returns its reply, after all of its output was handled."""
        id = self.send("shell", kind, content)
        queue = self.waiting[id] = asyncio.Queue()
        reply, idle = None, False
        try:
            while reply is None or not idle:
                try:
                    m = await asyncio.wait_for(queue.get(), 30)
                except asyncio.TimeoutError:
                    try:
                        await self.check()
                    except ConnectionError:
                        pass  # A network problem; read() reconnects.
                    continue
                if isinstance(m, Exception):
                    raise m
                if m["channel"] == "shell":
                    reply = m["content"]
                elif m["msg_type"] == "status":
                    idle = m["content"]["execution_state"] == "idle"
                elif on_message:
                    on_message(m)
            return reply
        finally:
            del self.waiting[id]

    async def python(self, expression):
        reply = await self.request("execute_request", {"code": "", "silent": True, "store_history": False, "allow_stdin": False,
                                                       "stop_on_error": False, "user_expressions": {"r": expression}})
        r = reply.get("user_expressions", {}).get("r", {})
        if r.get("status") != "ok":
            raise RuntimeError(f"The helper on {self.name} failed: {r.get('ename', reply.get('ename'))}: {r.get('evalue', reply.get('evalue'))}")
        return ast.literal_eval(r["data"]["text/plain"])

    async def install(self, name="noos", file="remote.py"):
        source = base64.b64encode(Path(__file__).with_name(file).read_bytes()).decode()
        boot = "import sys,types,base64;m=types.ModuleType(name);sys.modules[name]=m;exec(base64.b64decode(source),m.__dict__)"
        await self.python(f"exec({boot!r}, {{'name': {name!r}, 'source': {source!r}}}) or ''")

    async def call(self, name, *args, module="noos"):
        return json.loads(await self.python(f"__import__('noos')._call({name!r}, {json.dumps(args)!r}, {module!r})"))

    async def upload(self, path, progress=None):
        size, sent = path.stat().st_size, 0
        with path.open("rb") as f:
            while sent == 0 or sent < size:
                data = f.read(CHUNK)
                await self.call("_put", base64.b64encode(data).decode(), sent == 0)
                sent += len(data) or 1
                if progress:
                    progress(min(sent, size), size)

    async def download(self, names, target, progress=None):
        await self.receive(await self.call("_pack", names), target, progress)

    async def receive(self, size, target, progress=None):
        done = 0
        with target.open("wb") as f:
            while done < size:
                data = base64.b64decode(await self.call("_read", done, CHUNK))
                f.write(data)
                done += len(data)
                if progress:
                    progress(done, size)

    def close(self):
        if self.reader:
            self.reader.cancel()
        if self.socket:
            self.socket.close()
            self.socket = None


def _decode(message):
    if isinstance(message, str):
        return json.loads(message)
    count = struct.unpack("!I", message[:4])[0]
    offsets = [*struct.unpack(f"!{count}I", message[4:4 * (count + 1)]), len(message)]
    m = json.loads(message[offsets[0]:offsets[1]])
    m["buffers"] = [message[a:b] for a, b in zip(offsets[1:], offsets[2:])]
    return m
