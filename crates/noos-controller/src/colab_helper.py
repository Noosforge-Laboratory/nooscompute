def _noos_helper(req):
    import base64, hashlib, json, os, pathlib, shutil, signal
    root = pathlib.Path(req["root"]).expanduser()
    op = req["op"]
    out = {}

    def pid():
        try:
            return int((root / "pid").read_text())
        except (OSError, ValueError):
            return None

    if op == "poll":
        # Read the exit marker first: the log is complete once it exists.
        done = (root / "exit").read_text() if (root / "exit").exists() else None
        data = b""
        if (root / "log.txt").exists():
            with open(root / "log.txt", "rb") as f:
                f.seek(req["offset"])
                data = f.read(200_000)
        p = pid()
        out = {"data": base64.b64encode(data).decode(), "exit": None if done is None else int(done),
               "started": p is not None, "alive": p is not None and os.path.exists(f"/proc/{p}")}
    elif op == "kill":
        p = pid()
        if p and not (root / "exit").exists():
            try:
                os.killpg(p, signal.SIGTERM)
            except ProcessLookupError:
                pass
    elif op == "list":
        work = root / "work"
        out = [{"name": str(p.relative_to(work)), "bytes": p.stat().st_size, "inode": p.stat().st_ino}
               for p in sorted(work.rglob("*")) if p.is_file() and not p.is_symlink()]
    elif op == "digest":
        h = hashlib.sha256()
        with open(root / req["name"], "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        out = h.hexdigest()
    elif op == "cut":
        with open(root / req["name"], "rb") as f:
            f.seek(req["offset"])
            (root / "part").write_bytes(f.read(req["bytes"]))
    elif op == "read":
        with open(root / req["name"], "rb") as f:
            f.seek(req["offset"])
            out = base64.b64encode(f.read(req["bytes"])).decode()
    elif op == "mkdir":
        (root / "resume").mkdir(parents=True, exist_ok=True)
    elif op == "append":
        with open(root / req["name"], "r+b" if req["offset"] else "wb") as f:
            f.seek(req["offset"])  # Absolute, so a repeated part is harmless.
            f.write(base64.b64decode(req["data"]) if "data" in req else (root / "part").read_bytes())
    elif op == "clean":
        shutil.rmtree(root)
    print("NOOS_RESULT " + json.dumps(out))


import base64, json
_noos_helper(json.loads(base64.b64decode("@PAYLOAD@")))
