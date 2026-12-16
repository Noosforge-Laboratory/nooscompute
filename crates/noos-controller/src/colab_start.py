def _noos_start(job):
    import base64, os, pathlib, subprocess, sys
    root = pathlib.Path(job["root"])
    for name, data in job["files"].items():
        path = root / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))
    (root / "work").mkdir(exist_ok=True)
    env = {**os.environ, **job["env"], "PYTHONPATH": str(root / "src")}
    env.pop("MPLBACKEND", None)  # Colab's notebook-only plotting backend.
    # The log is a file, so losing the connection loses no output. Waiting here keeps this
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
