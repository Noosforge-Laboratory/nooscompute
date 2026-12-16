"""Real multi-process runs over Gloo."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).parents[1] / "src"
EXAMPLE = Path(__file__).parents[2] / "examples/train_ddp.py"


def launch(cwd, script, *args, nproc=2, device="cpu", **env):
    r = subprocess.run([sys.executable, "-m", "nooscompute.launch", f"--nproc={nproc}", f"--device={device}", str(script), *map(str, args)],
                       cwd=cwd, env={**os.environ, "PYTHONPATH": str(SRC), **env}, capture_output=True, text=True, timeout=180)
    events = [json.loads(l[5:]) for l in r.stdout.splitlines() if l.startswith("NOOS ")]
    return r, events


def of(events, type):
    return [e for e in events if e["type"] == type]


SMALL = ("--samples", 2000, "--width", 32, "--batch-size", 50)


def test_ddp_trains_saves_and_resumes(tmp_path):
    r, ev = launch(tmp_path, EXAMPLE, "--epochs", 3, *SMALL)
    assert r.returncode == 0, r.stderr
    assert {e["rank"] for e in of(ev, "rank")} == {0, 1}
    m = of(ev, "metric")
    assert m[-1]["loss"] < m[0]["loss"] and m[-1]["samples_per_s"] > 0
    assert "0.weight" in torch.load(tmp_path / "model.pt", weights_only=True)
    saved = sorted((tmp_path / "checkpoints").glob("step-*.pt"))
    assert len(saved) == 2

    # A damaged newest checkpoint is skipped in favour of the older intact one.
    (tmp_path / "checkpoint.pt").unlink()
    with saved[-1].open("r+b") as f:
        f.seek(500)
        f.write(b"damaged")
    r, ev = launch(tmp_path, EXAMPLE, "--epochs", 4, *SMALL)
    assert r.returncode == 0, r.stderr
    assert of(ev, "resume")[0]["step"] == 40


def test_matches_single_process(tmp_path):
    """Two ranks with half the batch each give the same weights as one process."""
    script = tmp_path / "s.py"
    script.write_text("""
import torch
from nooscompute import train
ctx = train.init(); torch.manual_seed(0)
m = ctx.prepare(torch.nn.Linear(8, 1)); o = torch.optim.SGD(m.parameters(), lr=.1)
x = torch.randn(20, 16, 8); y = x.sum(-1, keepdim=True)
for i in range(20):
    ctx.backward_step(((m(x[i, ctx.rank::ctx.world]) - y[i, ctx.rank::ctx.world]) ** 2).mean(), m, o)
ctx.save_model(m, f"w{ctx.world}.pt"); ctx.finish()
""")
    for n in (1, 2):
        r, _ = launch(tmp_path, script, nproc=n)
        assert r.returncode == 0, r.stderr
    a, b = (torch.load(tmp_path / f"w{n}.pt", weights_only=True) for n in (1, 2))
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)


@pytest.mark.parametrize("body,message", [
    ("if ctx.rank == 1: raise SystemExit(7)\nimport time; time.sleep(120)", None),
    ("with torch.no_grad(): next(m.parameters()).add_(ctx.rank)\nctx.save_model(m)", "weights differ"),
])
def test_one_bad_rank_fails_the_whole_job(tmp_path, body, message):
    script = tmp_path / "s.py"
    script.write_text(f"import torch\nfrom nooscompute import train\nctx = train.init()\nm = ctx.prepare(torch.nn.Linear(2, 2))\n{body}\n")
    r, ev = launch(tmp_path, script)
    assert r.returncode != 0 and of(ev, "exit")[0]["code"] != 0
    assert not (tmp_path / "model.pt").exists()
    if message:
        assert message in r.stderr


def test_refuses_to_run_with_too_few_gpus(tmp_path):
    r, ev = launch(tmp_path, EXAMPLE, device="cuda", nproc=64)
    assert r.returncode == 3 and "64 GPUs requested" in of(ev, "exit")[0]["reason"]


def test_resume_without_checkpoint_is_an_error(tmp_path):
    (tmp_path / "old").mkdir()
    r, _ = launch(tmp_path, EXAMPLE, *SMALL, NOOS_RESUME_DIR=str(tmp_path / "old"))
    assert r.returncode != 0 and "no intact checkpoint" in r.stderr


SEQ = """
import os, torch
from nooscompute import train
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.blocks = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(3)); s.head = torch.nn.Linear(8, 1)
    def forward(s, x):
        for b in s.blocks: x = torch.tanh(b(x))
        return s.head(x)
ctx = train.init(); torch.manual_seed(ctx.rank if "SEED" in os.environ else 0)
m = ctx.prepare(M()); o = torch.optim.AdamW(m.parameters(), lr=.01)
g = torch.Generator().manual_seed(5); x = torch.randn(20, 16, 8, generator=g); y = x.sum(-1, keepdim=True)
start = ctx.load_checkpoint(m, o)
for i in range(start, int(os.environ["UNTIL"])):
    ctx.backward_step(((m(x[i, ctx.rank::ctx.world]) - y[i, ctx.rank::ctx.world]) ** 2).mean(), m, o, clip=1.0)
ctx.save_checkpoint(m, o, i + 1); ctx.save_model(m); ctx.finish()
"""


def test_fsdp_matches_ddp_and_they_share_checkpoints(tmp_path):
    out = {}
    plan = {"ddp": [("ddp", 20)], "fsdp": [("fsdp", 20)], "fsdp_then_ddp": [("fsdp", 10), ("ddp", 20)],
            "ddp_then_fsdp": [("ddp", 10), ("fsdp", 20)]}
    for name, runs in plan.items():
        cwd = tmp_path / name
        cwd.mkdir()
        (cwd / "s.py").write_text(SEQ)
        for strategy, until in runs:
            r, ev = launch(cwd, "s.py", NOOS_STRATEGY=strategy, UNTIL=str(until))
            assert r.returncode == 0, r.stderr
            if strategy == "fsdp":
                shards = of(ev, "shard")
                assert len(shards) == 2 and all(s["parameters_held"] < 0.6 * s["parameters_total"] for s in shards)
        assert bool(of(ev, "resume")) == (len(runs) == 2)
        out[name] = torch.load(cwd / "model.pt", weights_only=True)
    for name, w in out.items():
        assert w.keys() == out["ddp"].keys()
        assert all(torch.allclose(w[k], out["ddp"][k], atol=1e-5) for k in w), name


def test_fsdp_starts_from_rank_zero_weights(tmp_path):
    (tmp_path / "s.py").write_text(SEQ)
    results = []
    for env in ({}, {"SEED": "per-rank"}):
        r, _ = launch(tmp_path, "s.py", NOOS_STRATEGY="fsdp", UNTIL="1", **env)
        assert r.returncode == 0, r.stderr
        results.append(torch.load(tmp_path / "model.pt", weights_only=True))
        for f in (tmp_path / "checkpoints").iterdir():
            f.unlink()
    assert all(torch.equal(results[0][k], results[1][k]) for k in results[0])


@pytest.mark.parametrize("strategy,nproc,stages", [("ddp", 2, 1), ("fsdp", 2, 1), ("pipeline", 2, 2), ("hybrid", 4, 2)])
def test_gpt_example(tmp_path, strategy, nproc, stages):
    args = ("--dim", 64, "--layers", 2, "--length", 16, "--save-every", 3)
    for steps in (6, 9):
        r, ev = launch(tmp_path, EXAMPLE.with_name("train_gpt.py"), "--steps", steps, *args, nproc=nproc,
                       NOOS_STRATEGY=strategy, NOOS_PIPELINE_PARALLEL=str(stages))
        assert r.returncode == 0, r.stderr
        assert of(ev, "metric")[-1]["step"] == steps and (tmp_path / "model.pt").exists()
    assert of(ev, "resume")[0]["step"] == 6


ANY = """
import os, torch
from nooscompute import train
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.blocks = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh()) for _ in range(3))
        s.head = torch.nn.Linear(8, 1); s.head.register_buffer("scale", torch.ones(1))
    def forward(s, x):
        for b in s.blocks: x = b(x)
        return s.head(x)
ctx = train.init(); torch.manual_seed(ctx.rank)
m = M(); m = ctx.prepare(m, sequence=[*m.blocks, m.head])
decay = [p for p in m.parameters() if p.ndim > 1]; rest = [p for p in m.parameters() if p.ndim < 2]
o = torch.optim.AdamW([{"params": decay, "weight_decay": .1}, {"params": rest, "weight_decay": 0}], lr=.01)
g = torch.Generator().manual_seed(5); x = torch.randn(20, 16, 8, generator=g); y = x.sum(-1, keepdim=True)
if ctx.stage: x = x * 100; y = y * 0  # Only the first stage's data may be used.
start = ctx.load_checkpoint(m, o)
for i in range(start, int(os.environ["UNTIL"])):
    part = slice(ctx.data_rank, None, ctx.data_world)
    loss = ctx.train_step(m, o, x[i, part], y[i, part], torch.nn.functional.mse_loss, clip=.5)
    ctx.log(i + 1, loss, samples=16 // ctx.data_world)
ctx.save_checkpoint(m, o, i + 1); ctx.save_model(m); ctx.finish()
"""
LAYOUT = {"one": ("ddp", 1, 1), "ddp": ("ddp", 2, 1), "fsdp": ("fsdp", 2, 1), "pipeline": ("pipeline", 2, 2), "hybrid": ("hybrid", 4, 2)}


def test_pipeline_and_hybrid_match_one_process_and_share_checkpoints(tmp_path):
    out, losses = {}, {}
    for plan in ("one", "pipeline", "hybrid", "pipeline ddp", "ddp pipeline", "fsdp hybrid", "hybrid pipeline", "pipeline fsdp"):
        cwd = tmp_path / plan
        cwd.mkdir()
        (cwd / "s.py").write_text(ANY)
        runs = plan.split()
        for name, until in zip(runs, (20,) if len(runs) == 1 else (10, 20)):
            strategy, nproc, stages = LAYOUT[name]
            r, ev = launch(cwd, "s.py", nproc=nproc, NOOS_STRATEGY=strategy, NOOS_PIPELINE_PARALLEL=str(stages), UNTIL=str(until))
            assert r.returncode == 0, plan + r.stderr
            if stages > 1:
                held = {e["rank"]: e["parameters_held"] for e in of(ev, "shard")}
                assert held[0] + held[1] == of(ev, "shard")[0]["parameters_total"] and min(held.values()) > 0
        assert bool(of(ev, "resume")) == (len(runs) == 2)
        out[plan], losses[plan] = torch.load(cwd / "model.pt", weights_only=True), of(ev, "metric")[-1]["loss"]
    for plan, w in out.items():
        assert w.keys() == out["one"].keys(), plan
        assert all(torch.allclose(w[k], out["one"][k], atol=1e-5) for k in w), plan
        assert losses[plan] == pytest.approx(losses["one"], rel=1e-3), plan


@pytest.mark.parametrize("body,message", [
    ("m = ctx.prepare(M(), sequence=None)", "Pass prepare(model, sequence="),
    ("m = M(); ctx.prepare(m, sequence=[m.a])", "not in the sequence"),
    ("m = M(); m.b.weight = m.a.weight; ctx.prepare(m, sequence=[m.a, m.b])", "tied weights"),
    ("m = M(); m = ctx.prepare(m, sequence=[m.a, m.b]); m(torch.ones(2, 4))", "Use ctx.train_step"),
    ("step(5)", "cannot be cut"),
    ("step(4); step(8)", "same shape"),
])
def test_pipeline_mistakes_are_explained(tmp_path, body, message):
    (tmp_path / "s.py").write_text(f"""
import torch
from nooscompute import train
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.a = torch.nn.Linear(4, 4); s.b = torch.nn.Linear(4, 4)
ctx = train.init()
def step(n):
    global m, o
    if "m" not in globals():
        m = M(); m = ctx.prepare(m, sequence=[m.a, m.b]); o = torch.optim.SGD(m.parameters(), lr=.1)
    ctx.train_step(m, o, torch.ones(n, 4), torch.ones(n, 4), torch.nn.functional.mse_loss)
{body}
""")
    r, _ = launch(tmp_path, "s.py", NOOS_STRATEGY="pipeline", NOOS_PIPELINE_PARALLEL="2")
    assert r.returncode != 0 and message in r.stderr, r.stderr


def test_split_balances_and_skips_empty_stages():
    from nooscompute.pipeline import split
    assert split([17, *[50] * 24, 17], 2) == [0, 13, 26]
    assert split([100, 0, 1, 1], 3)[1:] != [1, 2, 4]
    with pytest.raises(ValueError):
        split([5, 0], 2)


@pytest.mark.parametrize("strategy,nproc", [("pipeline", 2), ("hybrid", 4)])
def test_overflow_in_one_stage_skips_the_step_everywhere(tmp_path, strategy, nproc):
    (tmp_path / "s.py").write_text("""
import torch
from nooscompute import train
ctx = train.init(); ctx.scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
m = ctx.prepare(torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)))
o = torch.optim.SGD(m.parameters(), lr=.1)
p = next(m.parameters())
go = lambda: ctx.train_step(m, o, torch.ones(4, 4), torch.zeros(4, 4), torch.nn.functional.mse_loss, clip=1.0)
before = p.detach().clone(); first = go()
assert not torch.equal(p, before) and ctx.scaler.get_scale() == 1024
hook = p.register_hook(lambda g: g * float("inf")) if ctx.rank == ctx.world - 1 else None
before = p.detach().clone(); go()
assert torch.equal(p, before) and ctx.scaler.get_scale() == 512, (ctx.rank, ctx.scaler.get_scale())
if hook: hook.remove()
assert go() < first and p.isfinite().all()
ctx.check_replicas(m); ctx.finish()
""")
    r, _ = launch(tmp_path, "s.py", nproc=nproc, NOOS_STRATEGY=strategy, NOOS_PIPELINE_PARALLEL="2")
    assert r.returncode == 0, r.stderr
