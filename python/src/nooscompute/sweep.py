"""Train the same script with different settings and see which did best."""

import math
import random
import time

from .client import TERMINAL, NoosError

LARGEST = 200


def grid(space, runs=None, seed=0):
    """Every combination, or `runs` different ones picked at random (the same ones for the same seed)."""
    space = {k: list(v) for k, v in space.items()}
    if not space or not all(space.values()):
        raise ValueError("Give at least one setting, each with at least one value.")
    total = math.prod(map(len, space.values()))
    if runs is not None and runs < 1:
        raise ValueError("runs must be at least 1.")
    count = min(total, runs or total)
    if count > LARGEST:
        raise ValueError(f"That is {count} runs. Use runs=... to pick up to {LARGEST} at random.")
    picks = sorted(random.Random(seed).sample(range(total), count)) if count < total else range(total)
    found = []
    for n in picks:
        values = {}
        for key, options in reversed(space.items()):
            n, i = divmod(n, len(options))
            values[key] = options[i]
        found.append({k: values[k] for k in space})
    return found


def arguments(values):
    """{"lr": 0.1, "amp": True, "ema": False} -> ["--lr", "0.1", "--amp"]"""
    args = []
    for key, value in values.items():
        if value is True:
            args.append(f"--{key}")
        elif value is not False and value is not None:
            args += [f"--{key}", str(value)]
    return args


class Sweep:
    """Made by compute.sweep(...) or compute.open_sweep(...)."""

    def __init__(self, compute, name, jobs, metric, mode):
        if mode not in ("min", "max"):
            raise ValueError('mode is "min" or "max".')
        self._compute, self.name, self.jobs, self.metric, self.mode = compute, name, jobs, metric, mode

    def __repr__(self):
        states = [j.status()["state"] for j in self.jobs]
        return f"<Sweep {self.name}: {sum(s in TERMINAL for s in states)} of {len(states)} runs ended>"

    def run(self, at_once=1, poll=5):
        """Runs what has not run yet and returns when all have ended.

        This notebook or script has to stay open, because it starts the next run. After an interruption,
        call run() again: finished runs are kept, and one that is still going is waited for. A run that
        fails does not stop the others.
        """
        if at_once < 1:
            raise ValueError("at_once must be at least 1.")
        while True:
            states = {j: j.status()["state"] for j in self.jobs}
            going = sum(s not in TERMINAL and s != "created" for s in states.values())
            for job, state in states.items():
                if state != "created" or going >= at_once:
                    continue
                try:
                    job.start()
                except NoosError:
                    if not going:
                        raise  # Nothing of this sweep is in the way, so waiting would not help.
                    break
                going += 1
            if not going:
                return self.results()
            time.sleep(poll)

    def cancel(self):
        """Stops the runs that are going and drops the ones that have not started."""
        for job in self.jobs:
            if job.status()["state"] not in TERMINAL:
                job.cancel()

    def results(self):
        """One dict per run, the best first. `best` is the best value the run reached, at `best_step`."""
        which = "lowest" if self.mode == "min" else "highest"
        rows = [{"job": r["job"], "args": r["args"], "state": r["state"], "best": r[which], "best_step": r[f"{which}_step"], "last": r["last"]}
                for r in self._compute.compare(self.jobs, self.metric)]
        sign = 1 if self.mode == "min" else -1
        return sorted(rows, key=lambda r: (r["best"] is None, sign * (r["best"] or 0)))

    def best(self):
        """The job that reached the best value among those that succeeded."""
        for row in self.results():
            if row["state"] == "succeeded" and row["best"] is not None:
                return next(j for j in self.jobs if j.id == row["job"])
        raise NoosError(f"No run has succeeded and logged {self.metric!r} yet.")
