"""For the controller: reads a session's GPUs every few seconds through a separate kernel, so also while a cell runs.
One line of JSON on stdin, then one JSON line per reading on stdout. Stops when stdin closes, so it never outlives the controller."""

import asyncio
import json
import os
import sys
import threading
import time

from .connection import Connection, Lost, break_interrupts, stop_event


def show(**line):
    print(json.dumps(line), flush=True)


async def measure(c, probe):
    text, began = [], time.monotonic()
    await c.rest("GET", f"/api/kernels/{c.kernel}", timeout=20)
    latency = (time.monotonic() - began) * 1000
    reply = await c.request("execute_request", {"code": probe, "silent": True, "store_history": False, "user_expressions": {},
                                                "allow_stdin": False, "stop_on_error": False},
                            lambda m: text.append(m["content"]["text"]) if m["msg_type"] == "stream" else None)
    if reply["status"] != "ok":
        raise RuntimeError(reply.get("evalue") or "The probe failed.")
    line = next(l for l in "".join(text).splitlines() if l.startswith("NOOS_PROBE "))
    return {**json.loads(line[11:]), "latency_ms": latency}


async def run(request):
    c = Connection(request["url"], request.get("headers"), request.get("query"), name=request["name"])
    stop, loop = stop_event(), asyncio.get_running_loop()

    def until_stdin_closes():
        while os.read(0, 1024):
            pass
        loop.call_soon_threadsafe(stop.set)

    if not request.get("once"):
        # A thread, because event loops on Windows cannot watch a pipe.
        threading.Thread(target=until_stdin_closes, daemon=True).start()
    stopped = asyncio.ensure_future(stop.wait())
    try:
        await c.start()
        c.reader = asyncio.ensure_future(c.read(lambda m: None))
        while not stop.is_set():
            reading = asyncio.ensure_future(measure(c, request["probe"]))
            await asyncio.wait({reading, stopped}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
            if not reading.done():
                reading.cancel()
                if stop.is_set():
                    return
                raise asyncio.TimeoutError
            show(sample=reading.result())
            if request.get("once"):
                return
            await asyncio.wait({stopped}, timeout=request["every"])
    except (Lost, ConnectionError, RuntimeError, ValueError, StopIteration, asyncio.TimeoutError) as e:
        show(error=str(e) or f"{request['name']} did not answer.", lost=isinstance(e, Lost))
    finally:
        stopped.cancel()
        c.close()
        if c.kernel:
            try:
                await c.rest("DELETE", f"/api/kernels/{c.kernel}", timeout=10)
            except (Lost, ConnectionError):
                pass


if __name__ == "__main__":
    break_interrupts()
    asyncio.run(run(json.loads(sys.stdin.readline())))
