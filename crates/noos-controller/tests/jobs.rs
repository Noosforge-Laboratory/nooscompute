//! Jobs through the Python SDK: real two-process DDP on CPU, and the Kaggle lifecycle
//! against a test-only stand-in for Kaggle.
use noos_controller::{Cluster, Config, JobPaths, Jobs, Notifier, ServiceConfig, Services, Targets, router};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use std::path::PathBuf;

const SCRIPT: &str = r#"
import json, os, pathlib, sys, time
from nooscompute import Compute, NoosError
url, repo, tmp = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
c = Compute(url, token="tok").connect()

def stage(name):
    if os.name == "nt":
        print(f"sdk_runs_jobs: {name}", file=sys.stderr, flush=True)

def refused(text, **kw):
    try: c.submit(repo / "examples/train_ddp.py", **kw)
    except NoosError as e: assert text in str(e), e
    else: raise AssertionError("accepted: " + text)
refused("4 ranks requested but only 2", strategy="hybrid")
refused("at least 2", strategy="pipeline", pipeline_parallel=1)
refused("data_parallel=1", strategy="pipeline", data_parallel=2)
refused("pipeline_parallel=1", strategy="fsdp", pipeline_parallel=2)
refused("Unknown strategy", strategy="magic")
refused("one GPU", strategy="pipeline", provider="colab")
refused("4 ranks requested but only 2", data_parallel=4)
refused("bf16", mixed_precision="bf16")

# Real DDP.
stage("DDP")
small = ["--samples", 2000, "--width", 32, "--batch-size", 50]
a = c.submit(repo / "examples/train_ddp.py", provider="local_cpu", args=["--epochs", 2, *small]).start()
assert a.wait(poll=.5)["state"] == "succeeded"
try: a._get("/recovery")
except NoosError as e: assert "only for Colab" in str(e), e
else: raise AssertionError("offered Colab recovery for a CPU job")
m = a.metrics()
assert m and m[-1]["loss"] < m[0]["loss"]
assert {"model.pt", "checkpoint.pt"} <= {f["name"] for f in a.files()}
assert a.download("model.pt", tmp / "model.pt").stat().st_size > 1000
for bad in ("../src/train_ddp.py", "../log.txt"):
    try: a.download(bad, tmp / "x")
    except NoosError: pass
    else: raise AssertionError("escaped the job folder")
stage("DDP resume")
b = c.submit(repo / "examples/train_ddp.py", provider="local_cpu", args=["--epochs", 3, *small], resume_from=a).start()
b.wait(poll=.5)
assert b.metrics()[0]["step"] > m[-1]["step"], "must continue, not restart"

# The other strategies, each resuming the previous one's checkpoint.
gpt, old = ["--dim", 64, "--layers", 2, "--length", 16, "--save-every", 2], None
for n, (strategy, ranks) in enumerate([("fsdp", 2), ("pipeline", 2), ("hybrid", 4)], 1):
    stage(strategy)
    g = c.submit(repo / "examples/train_gpt.py", strategy=strategy, provider="local_cpu", args=["--steps", 2 * n, *gpt], resume_from=old).start()
    g.wait(poll=.5)
    assert [e["step"] for e in g.metrics()] == [2 * n - 1, 2 * n], strategy
    assert len(g._get("/events?type=shard")) == ranks
    old = g

# Failure and cancellation.
stage("rank failure")
(tmp / "bad.py").write_text("from nooscompute import train\nctx = train.init()\nif ctx.rank: raise ValueError('boom')\nimport time; time.sleep(60)")
f = c.submit(tmp / "bad.py", provider="local_cpu").start()
try: f.wait(poll=.5)
except NoosError as e: assert "all ranks were stopped" in str(e), e
else: raise AssertionError("a failed rank must fail the job")
assert "boom" in f.logs()
stage("waiting for slow job")
(tmp / "slow.py").write_text("import time; print('up'); time.sleep(300)")
s = c.submit(tmp / "slow.py", provider="local_cpu").start()
deadline = time.monotonic() + 120
while "up" not in s.logs():
    assert time.monotonic() < deadline and s.status()["state"] not in ("failed", "succeeded"), s.logs()
    time.sleep(.3)
stage("cancellation")
assert s.cancel()["state"] == "cancelled"

# A sweep. The runs are only printed, to keep this short.
stage("sweep")
(tmp / "try.py").write_text("import json, sys\nfor s in (1, 2): print('NOOS ' + json.dumps({'type': 'metric', 'step': s, 'loss': float(sys.argv[2]) / s}))")
w = c.sweep(tmp / "try.py", {"lr": [.4, .2]}, provider="local_cpu", data_parallel=1, name="small")
assert [round(r["best"], 3) for r in c.open_sweep("small").run(poll=.5)] == [.1, .2]
assert w.best().status()["spec"]["args"] == ["--lr", "0.2"]

# Kaggle lifecycle.
stage("Kaggle")
k = c.submit(repo / "examples/train_ddp.py", mixed_precision="fp16", datasets=["o/d"], timeout_minutes=5).start()
k.wait(poll=.5)
assert [e["step"] for e in k.metrics()] == [1, 2], "replayed log lines must not repeat"
assert k.download("model.pt", tmp / "k.pt").read_bytes() == b"weights"
push = json.loads(pathlib.Path(os.environ["NOOS_FAKE_KAGGLE"], "push.json").read_text())
assert push["datasets"] == ["o/d"] and push["timeout_seconds"] == 300 and push["internet"] is False

# Each end was told once; the cancelled job and the ones that never ran were not.
stage("notifications")
assert c._request("GET", "/notify")["channels"] == ["Webhook"]
ends = {j["id"]: j["state"] for j in c._request("GET", "/jobs") if j["state"] in ("succeeded", "failed")}
deadline = time.monotonic() + 20
while len(told := [json.loads(l) for l in (tmp / "told").read_text(encoding="utf-8").splitlines()]) < len(ends) and time.monotonic() < deadline: time.sleep(.2)
assert len(told) == len(ends) > 7 and {t["job"]: t["state"] for t in told} == ends, (told, ends)
assert f.id in ends and s.id not in ends
assert c._request("POST", "/notify/test", {}) == [{"channel": "Webhook", "error": None}]
print("SDK OK")
"#;

#[tokio::test(flavor = "multi_thread")]
async fn sdk_runs_jobs() {
    let repo = noos_controller::platform::canonical(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let python = noos_controller::platform::venv(&repo.join(".venv-ml"), "python");
    assert!(python.exists(), "run scripts/setup.sh first");
    let tmp = std::env::temp_dir().join(format!("noos-jobs-{}", uuid::Uuid::new_v4()));
    let fake = tmp.join("kaggle");
    std::fs::create_dir_all(&fake).unwrap();
    // SAFETY: set before this test starts any child process or reads the environment.
    unsafe { std::env::set_var("NOOS_FAKE_KAGGLE", &fake) };

    let store = Store::in_memory().await.unwrap();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fake_bridge");
    let cluster = Cluster::new(uuid::Uuid::new_v4(), store, Bridge::new(python.clone(), dir.clone()), Config::default()).await.unwrap();
    let paths = JobPaths { data: tmp.join("jobs"), package: repo.join("python/src"), python: python.clone(), colab_root: tmp.join("colab").display().to_string() };
    let jobs = Jobs::new(cluster.clone(), Kaggle(Bridge::kaggle(python.clone(), dir)), paths);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let told = tmp.join("told");
    std::fs::write(&told, "").unwrap();
    let hook = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let settings = serde_json::json!({"webhook": {"url": format!("http://{}/", hook.local_addr().unwrap())}});
    std::io::Write::write_all(&mut noos_controller::platform::private_file().create(true).open(tmp.join("notify.json")).unwrap(), settings.to_string().as_bytes()).unwrap();
    let app = axum::Router::new().route("/", axum::routing::post(async move |body: String| { // Other programs may look at an open port with GET.
        std::io::Write::write_all(&mut std::fs::OpenOptions::new().append(true).open(&told).unwrap(), format!("{body}\n").as_bytes()).unwrap();
    }));
    tokio::spawn(async move { axum::serve(hook, app).await.unwrap() });
    let _ = jobs.notify.set(Notifier::new(tmp.join("notify.json")).unwrap().into());
    let services = Services::new(ServiceConfig { python: "/nonexistent".into(), package: "/nonexistent".into(), home: "/nonexistent".into(), ollama_port: 1, jupyter_port: 1, port, registry: "http://127.0.0.1:1".into() });
    let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), "/nonexistent".into()).unwrap();
    tokio::spawn(async move { axum::serve(listener, router(cluster, jobs, services, targets, "tok", port, "/nonexistent".into())).await.unwrap() });

    // Stream failures and Windows progress even if the test process is interrupted.
    let out = tokio::process::Command::new(python).args(["-c", SCRIPT, &format!("http://127.0.0.1:{port}")])
        .arg(&repo).arg(&tmp).env("PYTHONPATH", repo.join("python/src"))
        .stdout(std::process::Stdio::piped()).spawn().unwrap().wait_with_output().await.unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && stdout.contains("SDK OK"), "SDK subprocess exited with {}\n{stdout}", out.status);
    std::fs::remove_dir_all(tmp).unwrap();
}
