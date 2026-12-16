"""Sent to the session, where it becomes the module `noos_state`: saves and restores a notebook's variables.

Python versions differ between services and compiled functions do not survive that. So functions, classes and
imports are rebuilt from the source of the cells, and only data is pickled. All data goes into one file, because an
optimizer must keep pointing at its model's parameters."""

import ast
import base64
import hashlib
import importlib
import io
import os
import pickle
import platform
import random
import sys
import types

SIMPLE = (int, float, complex, bool, str, bytes, type(None))


class TooBig(Exception):
    pass


class _Sink:
    """Counts bytes, and keeps them if given a file."""

    def __init__(self, limit, file=None):
        self.limit, self.file, self.size = limit, file, 0

    def write(self, data):
        n = memoryview(data).nbytes
        self.size += n
        if self.size > self.limit:
            raise TooBig
        if self.file:
            self.file.write(data)
        return n

    def flush(self):
        if self.file:
            self.file.flush()


def _shell():
    from IPython import get_ipython
    return get_ipython()


def _dump(value, sink):
    torch = sys.modules.get("torch")
    if torch:
        torch.save(value, sink)
    else:
        pickle.dump(value, sink, protocol=4)


def _simple(value, depth=0):
    if type(value) in SIMPLE:
        return not isinstance(value, (str, bytes)) or len(value) < 10_000
    return depth < 3 and type(value) in (tuple, list) and len(value) < 100 and all(_simple(v, depth + 1) for v in value)


def _nodes(cells):
    """The imports and the last definition of each name, in order."""
    found = {}
    for n, code in enumerate(cells):
        try:
            tree = ast.parse(_shell().transform_cell(code))
        except (SyntaxError, ValueError):
            continue
        for i, node in enumerate(tree.body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                found[n, i] = node
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found.pop(node.name, None)
                found[node.name] = node
    return found


def _rng():
    states = {"python": random.getstate()}
    numpy, torch = sys.modules.get("numpy"), sys.modules.get("torch")
    if numpy and hasattr(numpy, "random"):
        states["numpy"] = numpy.random.get_state()
    if torch:
        states["torch"] = torch.get_rng_state()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _variables(ns):
    hidden = _shell().user_ns_hidden
    return {n: v for n, v in list(ns.items()) if not n.startswith("_") and n not in ("In", "Out")
            and not (n in hidden and hidden[n] is v)}


def save(path, cells, limit, skip=()):
    """Writes the data to path and returns everything else that a restore needs."""
    simple, data, modules, skipped, defined = {}, {}, {}, [], _nodes(cells)
    for name, value in _variables(_shell().user_ns).items():
        if name in skip:
            skipped.append([name, "you asked to skip it"])
        elif isinstance(value, types.ModuleType):
            modules[name] = value.__name__
        elif isinstance(value, (type, types.FunctionType)) and value.__module__ == "__main__":
            if name not in defined:
                skipped.append([name, "its definition is not a plain def or class in a cell"])
        elif _simple(value):
            simple[name] = value
        else:
            data[name] = value

    def attempt():
        """False if it is too large."""
        with open(path, "wb") as f:
            sink = _Sink(limit, f)
            try:
                _dump({"variables": data, "rng": _rng()}, sink)
            except Exception:
                if sink.size > limit:
                    return False
                raise
        return True

    try:
        complete = attempt()
    except Exception:
        complete = False
    if not complete:
        # Find out which ones are the problem. Sizes overlap when variables share memory, so this errs on keeping less.
        sizes = {}
        for name in list(data):
            sink = _Sink(limit)
            try:
                _dump(data[name], sink)
                sizes[name] = sink.size
            except Exception as e:
                # torch reports a stopped write as its own error, so the size decides.
                skipped.append([name, f"larger than the {limit >> 20} MB limit" if sink.size > limit else f"{type(data[name]).__name__} objects cannot be saved ({type(e).__name__})"])
                del data[name]
        while not attempt():
            if not sizes:
                raise TooBig("The limit is too small to save anything.")
            name = max(sizes, key=sizes.get)
            del data[name], sizes[name]
            skipped.append([name, f"the total is above the {limit >> 20} MB limit"])
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    torch = sys.modules.get("torch")
    return {
        "sha256": digest.hexdigest(), "bytes": os.path.getsize(path), "count": len(simple) + len(data), "skipped": skipped,
        "modules": modules, "simple": base64.b64encode(pickle.dumps(simple, protocol=4)).decode(), "torch_file": bool(torch),
        "python": platform.python_version(), "torch": str(torch.__version__) if torch else None,
        "cuda": bool(torch and torch.cuda.is_available()),
    }


def _define(nodes, ns):
    failed = {}
    for key, node in nodes.items():
        try:
            exec(compile(ast.Module([node], []), "<saved cell>", "exec"), ns)
        except Exception as e:
            failed[key] = (node, e)
    return failed


def _place(storage, location):
    """Puts GPU data on the same GPU here, on the first one if there are fewer, or in normal memory."""
    import torch
    if location.startswith("cuda") and torch.cuda.is_available():
        index = int(location.partition(":")[2] or 0)
        return storage.cuda(index if index < torch.cuda.device_count() else 0)
    return storage


def restore(path, cells, meta):
    with open(path, "rb") as f:
        content = f.read()
    os.unlink(path)
    if hashlib.sha256(content).hexdigest() != meta["sha256"]:
        raise ValueError("The saved file arrived damaged.")
    ns, problems = _shell().user_ns, []
    for name, module in meta["modules"].items():
        try:
            ns[name] = importlib.import_module(module)
        except Exception as e:
            problems.append(f"import {module}: {e}")
    simple = pickle.loads(base64.b64decode(meta["simple"]))
    ns.update(simple)  # First, because definitions can use them as default values.
    failed = _define(_nodes(cells), ns)
    if meta["torch_file"]:
        import torch
        saved = torch.load(io.BytesIO(content), map_location=_place, weights_only=False)
    else:
        saved = pickle.loads(content)
    ns.update(simple)  # Again: a definition may share a name with a later variable.
    ns.update(saved["variables"])
    for _, (node, _) in failed.items():
        for key, (node, e) in _define({0: node}, ns).items():
            problems.append(f"{getattr(node, 'name', 'import')}: {type(e).__name__}: {e}")
    rng = saved["rng"]
    random.setstate(rng["python"])
    if "numpy" in rng:
        import numpy
        numpy.random.set_state(rng["numpy"])
    if "torch" in rng:
        import torch
        torch.set_rng_state(rng["torch"].cpu())
        for i, s in enumerate(rng.get("cuda", [])[:torch.cuda.device_count() if torch.cuda.is_available() else 0]):
            torch.cuda.set_rng_state(s.cpu(), i)
    torch = sys.modules.get("torch")
    return {"count": len(simple) + len(saved["variables"]), "problems": problems,
            "moved_to_cpu": meta["cuda"] and not (torch and torch.cuda.is_available())}
