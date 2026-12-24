"""One JSON request on stdin, one JSON response on stdout. "follow" streams raw log text instead."""

import contextlib
import io
import json
import os
import sys
from datetime import timezone


LOGIN = "Not signed in to Kaggle. Run: .venv-kaggle/" + ("Scripts" if os.name == "nt" else "bin") + "/kaggle auth login"


class BridgeError(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def connect():
    # Importing and authenticating can print help text and call exit().
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
    except SystemExit:
        raise BridgeError("auth_required", LOGIN) from None
    user = api.config_values.get(api.CONFIG_NAME_USER)
    if not user:
        raise BridgeError("auth_required", LOGIN)
    return api, user


def whoami(api, user, _):
    r = api.quota_view()
    gpu, refresh = r.gpu_quota, r.quota_refresh_time
    return {
        "user": user,
        "gpu_hours_used": gpu.time_used.total_seconds() / 3600 if gpu else None,
        "gpu_hours_total": gpu.total_time_allowed.total_seconds() / 3600 if gpu else None,
        "refresh_at": (refresh if refresh.tzinfo else refresh.replace(tzinfo=timezone.utc)).isoformat() if refresh else None,
    }


def push(api, user, req):
    """req["folder"] already holds main.py; metadata needs the user name, so it is written here."""
    ref = f"{user}/{req['slug']}"
    meta = {
        "id": ref, "title": req["slug"], "code_file": "main.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": req["internet"],
        "dataset_sources": req["datasets"], "kernel_sources": req["kernels"],
    }
    with open(f"{req['folder']}/kernel-metadata.json", "w") as f:
        json.dump(meta, f)
    r = api.kernels_push(req["folder"], req.get("timeout_seconds"), "NvidiaTeslaT4")
    if r.error:
        raise BridgeError("rejected", f"Kaggle refused the job: {r.error}")
    bad = [*(r.invalid_dataset_sources or []), *(r.invalid_kernel_sources or [])]
    return {"ref": ref, "url": r.url, "invalid_sources": bad}


def status(api, _, req):
    r = api.kernels_status(req["ref"])
    return {"status": r.status.name, "message": r.failure_message or None}


def output(api, _, req):
    files, _ = api.kernels_output(req["ref"], req["folder"], force=True)
    return {"files": len(files)}


def follow(api, _, req, out):
    for event in api.kernels_logs_stream(req["ref"]):
        data = event.get("data")
        if data is None:
            continue
        out.write(data if data.endswith("\n") else data + "\n")
        out.flush()


def main():
    out, sys.stdout = sys.stdout, sys.stderr
    req = json.load(sys.stdin)
    try:
        api, user = connect()
        if req["command"] == "follow":
            follow(api, user, req, out)
            return 0
        data = {"whoami": whoami, "push": push, "status": status, "output": output}[req["command"]](api, user, req)
        json.dump({"ok": True, "data": data}, out)
        return 0
    except BridgeError as e:
        kind, message = e.kind, str(e)
    except ValueError as e:  # The kaggle package reports usage problems this way.
        kind, message = "rejected", str(e)
    except Exception as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        kind, message = "network", f"Kaggle request failed ({type(e).__name__}{f', HTTP {code}' if code else ''})."
    if req["command"] != "follow":
        json.dump({"ok": False, "error": {"kind": kind, "message": message}}, out)
    return 1


if __name__ == "__main__":
    sys.exit(main())
