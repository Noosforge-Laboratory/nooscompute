"""Asks the NoosCompute controller on this computer which GPU was chosen. Works without it too, with Kaggle only."""

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .connection import URL_FILE

ADDRESS = os.environ.get("NOOS_CONTROLLER", "http://127.0.0.1:8765")
TOKEN = Path.home() / ".config/nooscompute/token"
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
DEFAULTS = {"mode": "variables", "limit_mb": 500}


class Refused(Exception):
    """The controller answered, with a problem the user can fix."""


def call(method, path, body=None, timeout=10):
    """None if the controller does not run, or is too old to know about this."""
    try:
        headers = {"Authorization": f"Bearer {TOKEN.read_text().strip()}", "Content-Type": "application/json"}
        data = None if body is None else json.dumps(body).encode()
        with _open(urllib.request.Request(ADDRESS + "/api/v1" + path, data, headers, method=method), timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 404):
            return None
        try:
            raise Refused(json.load(e)["error"]["message"]) from None
        except (ValueError, KeyError, TypeError):
            raise Refused(f"The controller answered HTTP {e.code}.") from None
    except (OSError, ValueError):
        return None


def kaggle_key(url):
    return hashlib.sha256(url.strip().encode()).hexdigest()[:12]


def without():
    saved = URL_FILE.read_text().strip() if URL_FILE.exists() else None
    return {"active": {"id": "kaggle", "kind": "kaggle", "label": "Kaggle", "key": saved and kaggle_key(saved)}, "save": DEFAULTS, "command": None}


def connection(target, renew=False):
    """{"url", "headers", "query"} of a target; raises Refused when it cannot be used now."""
    found = call("POST", f"/targets/{target}/connection", {"renew": renew}, timeout=120)
    if found is None:
        if target == "kaggle" and URL_FILE.exists():
            return {"url": URL_FILE.read_text().strip(), "headers": {}, "query": {}}
        raise Refused("The NoosCompute controller does not answer. Start it, or choose Kaggle.")
    return found
