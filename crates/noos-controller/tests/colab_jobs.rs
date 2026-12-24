//! Jobs on a "Colab" runtime: Google is faked (test only); Jupyter, kernels and training are real.
use noos_controller::{Cluster, Config, JobPaths, Jobs, ServiceConfig, Services, Targets, router};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use std::path::PathBuf;

const SCRIPT: &str = r#"
import json, os, pathlib, subprocess, sys, time, urllib.request
from nooscompute import Compute, NoosError
url, repo, tmp = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
state = pathlib.Path(os.environ["NOOS_FAKE_STATE"])
c = Compute(url, token="tok").connect()
servers = []

def runtime(name, port):
    s = subprocess.Popen([sys.executable, "-m", "jupyter_server", "--no-browser", f"--port={port}", "--IdentityProvider.token=secret",
                          "--ServerApp.root_dir=/", "--ServerApp.port_retries=0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    servers.append(s)
    for _ in range(120):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/api"); break
        except OSError: time.sleep(.25)
    google([{"endpoint": name, "accelerator": "NONE", "shape": "STANDARD",
             "proxy": {"url": f"http://127.0.0.1:{port}", "token": "secret", "expires_in": 3600}}])
    c.sync()
    until(lambda: any(r["endpoint"] == name and r["state"] == "connected" for r in c.runtimes()))

def google(assignments):
    old = json.loads(state.read_text()) if state.exists() else {"profiles": {}}
    state.write_text(json.dumps({**old, "signed_out": [], "assignments": {"alice": assignments}}))

def until(test):
    for _ in range(240):
        if test(): return
        time.sleep(.25)
    raise AssertionError("timed out")

def refused(text, f):
    try: f()
    except NoosError as e: assert text in str(e), e
    else: raise AssertionError("accepted: " + text)

def submit(script, *args, **kw):
    return c.submit(script, provider="colab", args=args, **kw)

example = repo / "examples/train_ddp.py"
small = ["--samples", 2000, "--width", 32, "--batch-size", 50]
try:
    google([])
    login = c._request("POST", "/accounts/login/start", {"own_account": True})
    c._request("POST", "/accounts/login/finish", {"login_id": login["login_id"], "code": "alice"})
    refused("one GPU", lambda: submit(example, data_parallel=2))
    refused("no connected runtime", lambda: submit(example).start())

    runtime("first", int(sys.argv[4]))
    refused("fp16", lambda: submit(example, mixed_precision="fp16").start())
    a = submit(example, "--epochs", 2, *small).start()
    a.wait(poll=.5)
    assert a.metrics()[-1]["step"] == 80
    assert {"model.pt", "checkpoint.pt"} <= {f["name"] for f in a.files()}
    assert not (tmp / "colab" / a.id).exists(), "collected files are removed from the runtime"

    # Output larger than one poll and one transfer part, with the final line unterminated.
    (tmp / "big.py").write_text("import os\nfor i in range(20000): print('line', i, 'x' * 20)\nopen('big.bin', 'wb').write(os.urandom(40 << 20))\nprint('last', end='')")
    b = submit(tmp / "big.py").start()
    refused("already running", lambda: submit(example).start())
    b.wait(poll=.5)
    lines = b.logs(30000).splitlines()
    assert len([l for l in lines if l.startswith("line ")]) == 20000 and lines[-1] == "last", lines[-3:]
    assert b._get("/events?type=exit")[0]["code"] == 0
    assert b.download("big.bin", tmp / "big.bin").stat().st_size == 40 << 20

    (tmp / "bad.py").write_text("raise ValueError('boom')")
    f = submit(tmp / "bad.py").start()
    refused("training process failed", lambda: f.wait(poll=.5))
    assert "boom" in f.logs()
    (tmp / "slow.py").write_text("import time; print('up'); time.sleep(300)")
    s = submit(tmp / "slow.py").start()
    until(lambda: "up" in s.logs())
    assert s.cancel()["state"] == "cancelled"
    until(lambda: not subprocess.run(["pgrep", "-f", f"{tmp}/colab/{s.id}/src"], capture_output=True).stdout)

    # Colab takes the runtime away mid-job; training continues on a new one.
    (tmp / "long.py").write_text(example.read_text().replace("    ctx.save_checkpoint(model, optimizer, step)\n", "    ctx.save_checkpoint(model, optimizer, step)\n    import time; time.sleep(3)\n"))
    until(lambda: not any(j.status()["state"] in ("running", "collecting") for j in c.jobs()))
    d = submit(tmp / "long.py", "--epochs", 50, *small).start()
    until(lambda: any(x["name"].startswith("checkpoints/") for x in d.files()))
    servers[0].kill()
    subprocess.run(["pkill", "-f", f"{tmp}/colab/{d.id}"])
    google([])
    refused("Colab ended the runtime", lambda: d.wait(poll=.5))
    assert "resume_from" in d.status()["error"]
    runtime("second", int(sys.argv[5]))
    e = submit(example, "--epochs", 3, *small, resume_from=d).start()
    e.wait(poll=.5)
    resumed = e._get("/events?type=resume")[0]["step"]
    assert resumed >= 40 and e.metrics()[0]["step"] > resumed
    print("COLAB OK")
finally:
    for s in servers: s.kill()
"#;

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(windows, ignore = "the stand-in runs what Colab runs, and Colab is always Linux")]
async fn colab_jobs_survive_losing_the_runtime() {
    let repo = noos_controller::platform::canonical(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let python = noos_controller::platform::venv(&repo.join(".venv-ml"), "python");
    let tmp = std::env::temp_dir().join(format!("noos-colab-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp).unwrap();
    // SAFETY: set before this test starts any child process or reads the environment.
    unsafe { std::env::set_var("NOOS_FAKE_STATE", tmp.join("state.json")) };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fake_bridge");
    let store = Store::in_memory().await.unwrap();
    let cluster = Cluster::new(uuid::Uuid::new_v4(), store, Bridge::new(python.clone(), dir.clone()), Config::default()).await.unwrap();
    tokio::spawn(cluster.clone().run_telemetry());
    let paths = JobPaths { data: tmp.join("jobs"), package: repo.join("python/src"), python: python.clone(), colab_root: tmp.join("colab").display().to_string() };
    let jobs = Jobs::new(cluster.clone(), Kaggle(Bridge::kaggle(python.clone(), dir)), paths);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let services = Services::new(ServiceConfig { python: "/nonexistent".into(), package: "/nonexistent".into(), home: "/nonexistent".into(), ollama_port: 1, jupyter_port: 1, port, registry: "http://127.0.0.1:1".into() });
    let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), "/nonexistent".into()).unwrap();
    tokio::spawn(async move { axum::serve(listener, router(cluster, jobs, services, targets, "tok", port, "/nonexistent".into())).await.unwrap() });

    let out = tokio::process::Command::new(python).args(["-c", SCRIPT, &format!("http://127.0.0.1:{port}")])
        .arg(&repo).arg(&tmp).args([free_port().to_string(), free_port().to_string()])
        .env("PYTHONPATH", repo.join("python/src")).output().await.unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("COLAB OK"),
        "{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(tmp).unwrap();
}
