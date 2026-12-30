"""Runs a training script on the GPU machine and reports through its log.

Lines starting with "NOOS " are JSON events for the controller; the rest is user output.
Only the standard library is used, because this also runs inside Kaggle.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

FIELDS = ["index", "name", "memory.total", "memory.used", "utilization.gpu", "utilization.memory",
          "temperature.gpu", "power.draw"]


def emit(type, **data):
    # One write keeps the line whole when several processes share the log.
    sys.stdout.write("NOOS " + json.dumps({"type": type, "at": time.time(), **data}) + "\n")
    sys.stdout.flush()


def _num(value):
    try:
        return float(value)
    except ValueError:
        return None  # "[N/A]"


def read_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS), "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        v = [x.strip() for x in line.split(",")]
        gpus.append({"index": int(v[0]), "name": v[1], "memory_total_mib": _num(v[2]), "memory_used_mib": _num(v[3]),
                     "utilization_pct": _num(v[4]), "memory_utilization_pct": _num(v[5]),
                     "temperature_c": _num(v[6]), "power_w": _num(v[7])})
    return gpus


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nproc", type=int, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], required=True)
    p.add_argument("--sample-seconds", type=float, default=5)
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()

    gpus = read_gpus() if a.device == "cuda" else []
    emit("start", nproc=a.nproc, device=a.device, gpus=gpus)
    if a.device == "cuda" and len(gpus) < a.nproc:
        # Running fewer ranks than requested would misreport the job.
        emit("exit", code=3, reason=f"{a.nproc} GPUs requested but {len(gpus)} found")
        return 3

    env = {**os.environ, "NOOS_DEVICE": a.device, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}
    # Windows often cannot find the computer by its own name, which torchrun uses by default.
    local = ["--local_addr=127.0.0.1"] if os.name == "nt" else []
    if os.name == "nt":  # torchrun's own list has signals that Windows does not have.
        env.setdefault("TORCHELASTIC_SIGNALS_TO_HANDLE", "SIGTERM,SIGINT")
    # When a rank fails on Windows, PyTorch sends Ctrl+C to the others, and that reaches every program on the same console,
    # the caller of this one included. So the ranks get a hidden console, which needs the output handles passed on.
    own = {"creationflags": subprocess.CREATE_NO_WINDOW, "stdout": sys.stdout, "stderr": sys.stderr} if os.name == "nt" else {}
    child = subprocess.Popen(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.nproc}",
         "--max_restarts=0", *local, a.script, *a.args], env=env, **own)
    signal.signal(signal.SIGTERM, lambda *_: child.terminate())

    done = threading.Event()

    def sample():
        while not done.is_set():
            emit("gpu", gpus=read_gpus())
            done.wait(a.sample_seconds)

    if a.device == "cuda":
        threading.Thread(target=sample, daemon=True).start()
    # torchrun stops every rank as soon as one fails.
    try:
        code = child.wait()
    except KeyboardInterrupt:
        if os.name == "nt":  # Ctrl+C here does not reach the hidden console.
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True)
        raise
    done.set()
    emit("exit", code=code, reason=None if code == 0 else "a training process failed; all ranks were stopped")
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
