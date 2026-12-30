"""Standard-library client for the local NoosCompute controller."""

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TERMINAL = {"succeeded", "failed", "cancelled"}


class NoosError(RuntimeError):
    pass


class Compute:
    def __init__(self, url="http://127.0.0.1:8765", token=None):
        self._url = url.rstrip("/") + "/api/v1"
        path = Path.home() / ".config/nooscompute/token"
        self._token = token or os.environ.get("NOOS_TOKEN") or (path.read_text().strip() if path.exists() else "")
        # The controller is local, so a system HTTP proxy must not see the token.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def _request(self, method, path, body=None, raw=False):
        request = urllib.request.Request(
            self._url + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
        )
        try:
            response = self._open(request, timeout=300)
        except urllib.error.HTTPError as e:
            try:
                message = json.load(e)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = f"The controller answered HTTP {e.code}."
            raise NoosError(message) from None
        except urllib.error.URLError as e:
            raise NoosError(f"The NoosCompute controller is not reachable ({e.reason}). Is it running?") from None
        if raw:
            return response
        with response:
            return json.load(response)

    def connect(self):
        self.resources()
        return self

    def accounts(self):
        return self._request("GET", "/accounts")

    def runtimes(self):
        return self._request("GET", "/runtimes")

    def gpus(self):
        return self._request("GET", "/gpus")

    def resources(self):
        return self._request("GET", "/resources")

    def cluster(self):
        return self._request("GET", "/cluster")

    def sync(self):
        return self._request("POST", "/sync")

    def kaggle(self):
        """Signed-in Kaggle user and remaining weekly GPU quota."""
        return self._request("GET", "/providers/kaggle")

    def jobs(self):
        return [Job(self, j["id"]) for j in self._request("GET", "/jobs")]

    def compare(self, jobs, metric="loss"):
        """One dict per job: its arguments, and the last, lowest and highest value of a metric it logged.

        Values are None for a job that never logged the metric. Works with pandas.DataFrame(...).
        """
        rows = []
        for job in jobs:
            found = [(m[metric], m["step"]) for m in job.metrics() if isinstance(m.get(metric), (int, float))]
            low, high = (min(found), max(found)) if found else ((None, None), (None, None))
            spec = job.status()
            rows.append({"job": job.id, "name": spec["spec"]["name"], "args": " ".join(spec["spec"]["args"]), "state": spec["state"],
                         "last": found[-1][0] if found else None, "lowest": low[0], "lowest_step": low[1], "highest": high[0], "highest_step": high[1]})
        return rows

    def submit(self, script, strategy="ddp", data_parallel=None, pipeline_parallel=None, mixed_precision="no",
               provider="kaggle", files=(), args=(), datasets=(), resume_from=None, timeout_minutes=None, internet=False, name=None,
               machine=None, sweep=None):
        """Register a job; call start() on the result to run it.

        provider: "kaggle" (two T4 GPUs), "colab" (one GPU, on a connected runtime of the
            compute account), "ssh" (a rented machine from the GPUs page), "local_cpu" (for testing) or "selected" (what is chosen on the GPUs page).
        strategy: "ddp" copies the model to each GPU; "fsdp" splits every layer across them;
            "pipeline" gives each GPU some of the layers; "hybrid" trains several pipelines on
            different data and needs at least four GPUs.
        data_parallel: number of model copies (ddp, hybrid) or shards (fsdp).
        pipeline_parallel: number of GPUs the layers are spread over (pipeline, hybrid).
        files: extra local files the script needs, placed next to it.
        datasets: Kaggle datasets ("owner/name"), mounted under /kaggle/input.
        internet: let the Kaggle run reach the Internet, e.g. to download pretrained weights.
        sweep: used by sweep(), to find its runs again.
        machine: which rented machine (its name on the GPUs page), if there are several.
        resume_from: an earlier Job (or its id) whose latest valid checkpoint to continue from.
        """
        if provider == "selected":
            active = self._request("GET", "/targets")["active"]
            kind = active.split(":")[0]
            provider = {"local": "local_cpu"}.get(kind, kind)
            if kind == "ssh":
                machine = active
        if data_parallel is None:
            one = provider == "colab" or strategy == "pipeline" or (provider == "ssh" and strategy != "hybrid")
            data_parallel = 1 if one else 2
        if pipeline_parallel is None:
            pipeline_parallel = 2 if strategy in ("pipeline", "hybrid") else 1
        paths = [Path(script), *map(Path, files)]
        names = [p.name for p in paths]
        if len(set(names)) != len(names):
            raise ValueError("Two job files have the same name.")
        job = self._request("POST", "/jobs", {
            "name": name or Path(script).stem, "provider": provider, "strategy": strategy,
            "data_parallel": data_parallel, "pipeline_parallel": pipeline_parallel,
            "mixed_precision": mixed_precision, "script": names[0], "args": [str(a) for a in args],
            "files": {p.name: base64.b64encode(p.read_bytes()).decode() for p in paths},
            "datasets": list(datasets), "internet": internet, "timeout_minutes": timeout_minutes, "machine": machine, "sweep": sweep,
            "resume_from": resume_from.id if isinstance(resume_from, Job) else resume_from,
        })
        return Job(self, job["id"])

    def sweep(self, script, space, metric="loss", mode="min", runs=None, seed=0, name=None, args=(), **options):
        """Registers one job per combination of settings; call run() on the result.

            sweep = compute.sweep("train.py", {"lr": [1e-3, 3e-3], "width": [256, 1024]}, metric="val_loss")
            sweep.run()
            sweep.results(); sweep.best().download("model.pt")

        space: each setting is passed to the script as --name value; True passes only --name, False nothing.
        metric, mode: what ctx.log recorded, and whether "min" or "max" is best.
        runs: try only this many combinations, picked at random.
        Everything else goes to submit(), e.g. provider, strategy or files.
        """
        from .sweep import Sweep, arguments, grid

        name = name or f"{Path(script).stem}-{time.strftime('%m%d-%H%M%S')}"
        settings = grid(space, runs, seed)
        sweep = Sweep(self, name, [], metric, mode)
        if any(j["spec"].get("sweep") == name for j in self._request("GET", "/jobs")):
            raise NoosError(f"There is already a sweep called {name!r}. Continue it with open_sweep({name!r}).")
        for values in settings:
            label = " ".join([name, *(f"{k}={v}" for k, v in values.items())])
            sweep.jobs.append(self.submit(script, args=[*args, *arguments(values)], name=label, sweep=name, **options))
        return sweep

    def open_sweep(self, name, metric="loss", mode="min"):
        """An earlier sweep by its name, e.g. after restarting the notebook."""
        from .sweep import Sweep

        found = [Job(self, j["id"]) for j in self._request("GET", "/jobs") if j["spec"].get("sweep") == name]
        if not found:
            raise NoosError(f"No sweep is called {name!r}.")
        return Sweep(self, name, found[::-1], metric, mode)


class Job:
    def __init__(self, compute, id):
        self._compute, self.id = compute, id

    def __repr__(self):
        return f"<Job {self.id} {self.status()['state']}>"

    def _get(self, path=""):
        return self._compute._request("GET", f"/jobs/{self.id}{path}")

    def start(self):
        self._compute._request("POST", f"/jobs/{self.id}/start")
        return self

    def cancel(self):
        return self._compute._request("POST", f"/jobs/{self.id}/cancel")

    def status(self):
        return self._get()

    def metrics(self):
        """Training metrics logged by rank 0, oldest first."""
        return self._get("/events?type=metric")

    def gpu_usage(self):
        """GPU readings taken on the machine running the job, oldest first."""
        return self._get("/events?type=gpu")

    def logs(self, tail=200):
        return self._get(f"/logs?tail={tail}")["text"]

    def files(self):
        return self._get("/files")

    def wait(self, poll=5):
        while (status := self.status())["state"] not in TERMINAL:
            time.sleep(poll)
        if status["state"] != "succeeded":
            raise NoosError(f"Job {status['state']}: {status['error'] or 'see job.logs()'}")
        return status

    def download(self, name, to=None):
        target = Path(to or Path(name).name)
        part = target.with_name(target.name + ".part")
        path = f"/jobs/{self.id}/files/{urllib.parse.quote(name)}"
        with self._compute._request("GET", path, raw=True) as r, part.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        part.replace(target)
        return target
