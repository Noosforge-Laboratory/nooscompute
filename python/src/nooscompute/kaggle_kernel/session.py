"""For the controller: one JSON request on stdin, one JSON answer on stdout. The URL never appears in the answer."""

import asyncio
import json
import sys

from .connection import URL_FILE, Lost, write_private
from .server import _gpus


def answer(request):
    url = request.get("url")
    try:
        new = url is not None
        if not new:
            if not URL_FILE.exists():
                return {"ok": False, "error": "No Kaggle session is saved."}
            url = URL_FILE.read_text().strip()
        gpus = asyncio.run(_gpus(url.strip()))
        if new:
            write_private(URL_FILE, url.strip())
        return {"ok": True, "gpus": [{"name": n, "used_mib": int(u), "total_mib": int(t)} for n, u, t in gpus]}
    except (Lost, ConnectionError, ValueError, RuntimeError) as e:
        return {"ok": False, "error": str(e)}


if __name__ == "__main__":
    print(json.dumps(answer(json.load(sys.stdin))))
