"""Sent to the Kaggle session, where it becomes the module `noos`. Standard library only,
except for the LM part, which needs transformers and accelerate (both in Kaggle's image)."""

import base64
import fnmatch
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile

SKIP = [".*", "__pycache__", "node_modules", "*.ipynb", "*.part", "*.pem", "*.key", "id_rsa*", "kaggle.json", "*credential*", "*secret*"]


def skipped(name):
    return any(fnmatch.fnmatch(name.lower(), p) for p in SKIP)


def scan(root, paths):
    """{relative path: [size, mtime_ns]} of the regular files under the given paths."""
    found = {}

    def add(full):
        s = os.lstat(full)
        found[os.path.relpath(full, root).replace(os.sep, "/")] = [s.st_size, s.st_mtime_ns]

    for path in paths:
        top = os.path.join(root, path)
        if os.path.isfile(top) and not os.path.islink(top):
            add(top)
        for folder, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if not skipped(d) and not os.path.exists(os.path.join(folder, d, "pyvenv.cfg"))]
            for f in files:
                full = os.path.join(folder, f)
                if not skipped(f) and os.path.isfile(full) and not os.path.islink(full):
                    add(full)
    return found


def pack(root, names, target):
    with tarfile.open(target, "w:gz", compresslevel=1) as tar:
        for n in names:
            tar.add(os.path.join(root, n), arcname=n, recursive=False)
    return os.path.getsize(target)


_root = None
_blob = os.path.join(tempfile.gettempdir(), f"noos-transfer-{os.getpid()}.tar.gz")


def _start(folder):
    """folder is a name, or a full path when the session runs on the notebook's own computer."""
    global _root
    base = next((b for b in ("/kaggle/working", "/content") if os.path.isdir(b)), os.path.join(tempfile.gettempdir(), "nooscompute-remote"))
    _root = os.path.join(base, folder)
    os.makedirs(_root, exist_ok=True)
    os.chdir(_root)
    return gpus()


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[v.strip() for v in line.split(",")] for line in out.strip().splitlines()]


def _put(data, first):
    with open(_blob, "wb" if first else "ab") as f:
        f.write(base64.b64decode(data))


def _unpack(names, root=None):
    with tarfile.open(_blob) as tar:
        tar.extractall(root or _root, filter="data")
    os.unlink(_blob)
    everything = scan(_root, names)
    return {n: everything[n] for n in names if n in everything}


def _unpack_package():
    _unpack([], os.path.join(tempfile.gettempdir(), "nooscompute-package"))


def _pack(names):
    return pack(_root, names, _blob)


def _read(offset, count):
    with open(_blob, "rb") as f:
        f.seek(offset)
        data = f.read(count)
        done = f.tell() >= os.path.getsize(_blob)
    if done:  # After closing it: Windows does not delete open files.
        os.unlink(_blob)
    return base64.b64encode(data).decode()


def _versions():
    torch = sys.modules.get("torch")
    return [sys.version.split()[0], str(torch.__version__) if torch else "not loaded"]


def _blob_path():
    return _blob


def _call(name, arguments, module="noos"):
    return json.dumps(getattr(sys.modules[module], name)(*json.loads(arguments)))


def train(script, args=(), strategy=None, processes=None, stages=None, precision=None):
    """Runs a nooscompute.train script on every GPU of this session."""
    count = processes or max(1, len(gpus()))
    strategy = strategy or "ddp"
    stages = stages or (2 if strategy == "hybrid" else count if strategy == "pipeline" else 1)
    device = "cuda" if gpus() else "cpu"
    env = {**os.environ, "NOOS_STRATEGY": strategy, "NOOS_PIPELINE_PARALLEL": str(stages),
           "NOOS_MIXED_PRECISION": precision or ("fp16" if device == "cuda" else "no"),
           "PYTHONPATH": os.path.join(tempfile.gettempdir(), "nooscompute-package")}
    if device == "cpu":
        print("This session has no GPU, so this runs on the CPU.")
    child = subprocess.Popen([sys.executable, "-m", "nooscompute.launch", f"--nproc={count}", f"--device={device}", script, *args],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                             start_new_session=True)
    try:
        for line in child.stdout:
            before, mark, event = line.rpartition("NOOS {")
            try:
                event = json.loads("{" + event) if mark else None
            except ValueError:
                event = None
            if event is None:
                print(line, end="", flush=True)
                continue
            if before:
                print(before, flush=True)
            if event["type"] == "metric":
                rate = event.get("samples_per_s")
                print(f"step {event['step']}  loss {event['loss']:.4f}" + (f"  {rate:,.1f} samples/s" if rate else ""), flush=True)
            elif event["type"] == "rank":
                print(f"rank {event['rank']}: {event['device']} {event['device_name']}", flush=True)
            elif event["type"] in ("checkpoint", "resume"):
                print(f"{event['type']} at step {event['step']}", flush=True)
            elif event["type"] == "exit" and event.get("reason"):
                print(event["reason"], flush=True)
        code = child.wait()
    finally:
        # Also on interrupt: no rank may keep holding a GPU.
        try:
            if os.name == "nt":
                if child.poll() is None:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True)
            else:
                os.killpg(child.pid, signal.SIGTERM)
            child.wait(20)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
    if code:
        raise RuntimeError(f"Training failed (exit code {code}).")


class _LM:
    model = tokenizer = name = None
    messages = []


def lm_load(name):
    lm_unload()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _LM.tokenizer = AutoTokenizer.from_pretrained(name)
    options = {"torch_dtype": torch.float16, "device_map": "auto"} if torch.cuda.is_available() else {}
    _LM.model = AutoModelForCausalLM.from_pretrained(name, **options).eval()
    _LM.name = name
    places = sorted({str(p.device) for p in _LM.model.parameters()})
    print(f"Loaded {name} on {', '.join(places)}.")


def lm_unload():
    import gc

    _LM.model = _LM.tokenizer = _LM.name = None
    _LM.messages = []
    gc.collect()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
        sys.modules["torch"].cuda.empty_cache()


def lm_reset():
    _LM.messages = []


def _generate(messages, max_new_tokens, stream):
    if _LM.model is None:
        raise RuntimeError("No language model is loaded. Run: %lm load Qwen/Qwen2.5-Coder-7B-Instruct")
    import torch
    from transformers import TextStreamer

    tokenizer, model = _LM.tokenizer, _LM.model
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
                             streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if stream else None)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def ask(prompt, system=None, max_new_tokens=1024):
    """Returns the loaded model's answer as a string, without using or changing the %%lm chat."""
    return _generate([*([{"role": "system", "content": system}] if system else []), {"role": "user", "content": prompt}], max_new_tokens, False)


def _chat(prompt, max_new_tokens=1024):
    asked = [*_LM.messages, {"role": "user", "content": prompt}]
    answer = _generate(asked, max_new_tokens, True)
    _LM.messages = [*asked, {"role": "assistant", "content": answer}]
