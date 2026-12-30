def _noos_start(job):
    import base64, os, pathlib, subprocess, sys
    root = pathlib.Path(job["root"]).expanduser()
    for name, data in job["files"].items():
        path = root / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))
    (root / "work").mkdir(exist_ok=True)
    env = {**os.environ, **job["env"], "PYTHONPATH": str(root / "src")}
    env.pop("MPLBACKEND", None)  # Colab's notebook-only plotting backend.
    if "NOOS_RESUME_DIR" in env:
        env["NOOS_RESUME_DIR"] = os.path.expanduser(env["NOOS_RESUME_DIR"])
    if job.get("detach"):  # Over SSH: this connection ends now, and the job goes on without it.
        if os.fork():
            print("NOOS_RESULT {}")
            return
        os.setsid()
        nothing = os.open(os.devnull, os.O_RDWR)
        for f in (0, 1, 2):
            os.dup2(nothing, f)
    # The log is a file, so losing the connection loses no output. Waiting here keeps a Colab
    # kernel honestly busy for as long as the job runs.
    with open(root / "log.txt", "wb") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "nooscompute.launch", f"--nproc={job['nproc']}", f"--device={job['device']}",
             str(root / "src" / job["script"]), *job["args"]],
            cwd=root / "work", env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (root / "pid").write_text(str(child.pid))
        code = child.wait()
    (root / "exit.part").write_text(str(code))
    (root / "exit.part").rename(root / "exit")


import base64, json
_noos_start(json.loads(base64.b64decode("@PAYLOAD@")))
