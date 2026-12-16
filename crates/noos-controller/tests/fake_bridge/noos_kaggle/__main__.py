"""Test-only stand-in for Kaggle: queued once, running once, then complete.
The log is replayed from its start on every follow, as the real service does."""
import json, os, pathlib, sys

req = json.load(sys.stdin)
home = pathlib.Path(os.environ["NOOS_FAKE_KAGGLE"])
cmd = req["command"]
metric = lambda s: "NOOS " + json.dumps({"type": "metric", "step": s, "loss": 1 / s}) + "\n"
if cmd == "follow":
    n = len(list(home.glob("follow-*"))) + 1
    (home / f"follow-{n}").touch()
    sys.stdout.write("hello\n" + metric(1) + (metric(2) + 'NOOS {"type":"exit","code":0,"reason":null}\n' if n > 1 else "NOOS {cut"))
    sys.exit()
if cmd == "push":
    code = pathlib.Path(req["folder"], "main.py").read_text()
    compile(code, "main.py", "exec")
    (home / "push.json").write_text(json.dumps({**req, "code": code}))
    data = {"ref": "me/" + req["slug"], "url": "https://www.kaggle.com/code/me/x", "invalid_sources": []}
elif cmd == "status":
    n = len(list(home.glob("status-*")))
    (home / f"status-{n}").touch()
    data = {"status": ["RUNNING", "COMPLETE"][min(n, 1)], "message": None}
elif cmd == "output":
    pathlib.Path(req["folder"], "model.pt").write_bytes(b"weights")
    data = {"files": 1}
json.dump({"ok": True, "data": data}, sys.stdout)
