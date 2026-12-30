import pytest

from nooscompute import Compute, NoosError
from nooscompute.sweep import arguments, grid


def test_grid():
    assert grid({"a": [1, 2], "b": ["x", "y"]}) == [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}, {"a": 2, "b": "x"}, {"a": 2, "b": "y"}]
    big = {"a": range(1000), "b": range(1000)}
    some = grid(big, runs=20)
    assert some == grid(big, runs=20) != grid(big, runs=20, seed=1)
    assert len({tuple(s.values()) for s in some}) == 20
    for bad in ({}, {"a": []}, big):
        with pytest.raises(ValueError):
            grid(bad)


def test_arguments():
    assert arguments({"batch-size": 8, "amp": True, "ema": False, "clip": None}) == ["--batch-size", "8", "--amp"]


class Fake(Compute):
    """The controller's answers; a run ends the second time someone asks about it."""

    def __init__(self, fail=(), busy=False):
        self.made, self.most, self.fail, self.busy = {}, 0, fail, busy

    def _request(self, method, path, body=None, raw=False):
        if (method, path) == ("POST", "/jobs"):
            id = f"j{len(self.made)}"
            self.made[id] = {"id": id, "state": "created", "error": None, "asked": 0, "spec": {k: v for k, v in body.items() if k != "files"}}
            return self.made[id]
        if path == "/jobs":
            return list(reversed(self.made.values()))
        job = self.made[path.split("/")[2]]
        if path.endswith("/start"):
            if self.busy:
                raise NoosError("busy")
            job["state"] = "running"
            self.most = max(self.most, sum(j["state"] == "running" for j in self.made.values()))
        elif path.endswith("/cancel"):
            job["state"] = "cancelled"
        elif "events" in path:
            lr = float(job["spec"]["args"][-1])
            return [] if job["id"] in self.fail else [{"step": 1, "loss": lr + 1}, {"step": 2, "loss": lr}, {"step": 3, "loss": lr + .5}]
        elif job["state"] == "running":
            job["asked"] += 1
            if job["asked"] > 1:
                job["state"] = "failed" if job["id"] in self.fail else "succeeded"
        return dict(job)


@pytest.fixture
def script(tmp_path):
    (tmp_path / "t.py").write_text("")
    return tmp_path / "t.py"


def test_runs_everything_and_ranks_it(script):
    c = Fake(fail=("j1",))
    s = c.sweep(script, {"lr": [.3, .1, .2]}, args=["--epochs", 2], provider="local_cpu", name="s")
    assert c.made["j0"]["spec"]["args"] == ["--epochs", "2", "--lr", "0.3"] and c.made["j0"]["spec"]["name"] == "s lr=0.3"
    rows = s.run(at_once=2, poll=0)
    assert c.most == 2
    assert [(r["job"], r["best"], r["best_step"], r["state"]) for r in rows] == [("j2", .2, 2, "succeeded"), ("j0", .3, 2, "succeeded"), ("j1", None, None, "failed")]
    assert s.best().id == "j2"
    s.mode = "max"
    assert s.best().id == "j0"


def test_goes_on_after_an_interruption(script):
    c = Fake()
    s = c.sweep(script, {"lr": [1, 2]}, name="s")
    s.jobs[0].start()
    again = c.open_sweep("s")
    assert [j.id for j in again.jobs] == ["j0", "j1"]
    again.run(poll=0)
    assert c.most == 1 and all(j["state"] == "succeeded" for j in c.made.values())
    with pytest.raises(NoosError, match="No sweep"):
        c.open_sweep("other")
    with pytest.raises(NoosError, match="already"):
        c.sweep(script, {"lr": [1]}, name="s")


def test_a_refused_start_is_an_error_not_an_endless_wait(script):
    c = Fake(busy=True)
    s = c.sweep(script, {"lr": [1]})
    with pytest.raises(NoosError, match="busy"):
        s.run(poll=0)
    s.cancel()
    assert c.made["j0"]["state"] == "cancelled"
    with pytest.raises(NoosError, match="No run has succeeded"):
        s.best()
