//! Choosing where notebooks run. SSH uses a real sshd on this computer; Colab runtimes are rows in the store.
use noos_controller::{Cluster, Config, JobPaths, Jobs, ServiceConfig, Services, Targets, router};
#[cfg(unix)]
use base64::{Engine, prelude::BASE64_STANDARD};
use noos_core::{ProviderKind, RuntimeState};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use reqwest::{Client, Method, StatusCode};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, sync::Arc, time::Duration};
use uuid::Uuid;
#[cfg(unix)]
use std::{os::unix::fs::PermissionsExt, path::Path, process::Stdio};

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

struct World { http: Client, base: String, store: Store, targets: Arc<Targets>, home: PathBuf }

impl World {
    async fn new() -> Self {
        let root = noos_controller::platform::canonical(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        let home = std::env::temp_dir().join(format!("noos-{}", Uuid::new_v4()));
        fs::create_dir_all(home.join(".config/nooscompute")).unwrap();
        let (port, python) = (free_port(), noos_controller::platform::venv(&root.join(".venv-ml"), "python"));
        let (store, bridge) = (Store::in_memory().await.unwrap(), Bridge::new(python.clone(), "/nonexistent".into()));
        let cluster = Cluster::new(Uuid::new_v4(), store.clone(), bridge.clone(), Config::default()).await.unwrap();
        let paths = JobPaths { data: home.join("jobs"), package: root.join("python/src"), python: "/nonexistent".into(), colab_root: "/nonexistent".into() };
        let jobs = Jobs::new(cluster.clone(), Kaggle(bridge), paths);
        let services = Services::new(ServiceConfig {
            python: python.clone(), package: root.join("python/src"), home: home.clone(), ollama_port: 1, jupyter_port: 1, port, registry: "http://127.0.0.1:1".into() });
        let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), python).unwrap();
        tokio::spawn(targets.clone().run());
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.unwrap();
        let app = router(cluster, jobs, services, targets.clone(), "tok", port, "/nonexistent".into());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { http: Client::builder().no_proxy().build().unwrap(), base: format!("http://127.0.0.1:{port}/api/v1"), store, targets, home }
    }
    async fn call(&self, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
        let r = self.http.request(method, format!("{}{path}", self.base)).bearer_auth("tok").json(&body).send().await.unwrap();
        (r.status(), r.json().await.unwrap())
    }
    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) { self.call(Method::POST, path, body).await }
    async fn target(&self, id: &str) -> Value {
        let (_, v) = self.call(Method::GET, "/targets", Value::Null).await;
        v["targets"].as_array().unwrap().iter().find(|t| t["id"] == id).cloned().unwrap_or_else(|| panic!("{id} not in {v}"))
    }
}

#[tokio::test]
async fn one_colab_account_and_honest_states() {
    let w = World::new().await;
    let (mine, other) = (Uuid::new_v4(), Uuid::new_v4());
    w.store.add_account(mine, "mine", "a", None).await.unwrap();
    w.store.add_account(other, "other", "b", None).await.unwrap();
    let mut ids = vec![];
    for a in [mine, other] {
        let r = w.store.upsert_runtime(a, ProviderKind::Colab, "e", "T4", "STANDARD").await.unwrap();
        w.store.set_runtime_state(r.id, RuntimeState::Connected, None).await.unwrap();
        ids.push(format!("colab:{}", r.id));
    }
    assert_eq!(w.target(&ids[0]).await["selectable"], true);
    let second = w.target(&ids[1]).await;
    assert!(second["selectable"] == false && second["note"].as_str().unwrap().contains("compute account"), "{second}");
    // The rule holds for choosing and for asking for the link directly.
    assert_eq!(w.post("/targets/active", json!({"id": ids[1]})).await.0, StatusCode::CONFLICT);
    assert_eq!(w.post(&format!("/targets/{}/connection", ids[1]), json!({})).await.0, StatusCode::CONFLICT);
    assert_eq!(w.post("/targets/active", json!({"id": ids[0]})).await.0, StatusCode::OK);

    // Nothing is made up for what is not connected.
    let k = w.target("kaggle").await;
    assert!(k["state"] == "not connected" && k["gpus"] == json!([]) && k["cost"].is_null() && k["session_hours"].is_null() && k["selectable"] == false, "{k}");
    assert_eq!(w.post("/targets/active", json!({"id": "kaggle"})).await.0, StatusCode::CONFLICT);

    let (_, v) = w.post("/targets/save-settings", json!({"mode": "cells", "limit_mb": 2000})).await;
    assert_eq!(v["save"], json!({"mode": "cells", "limit_mb": 2000}));
    assert_eq!(w.post("/targets/save-settings", json!({"mode": "cells", "limit_mb": 9})).await.0, StatusCode::BAD_REQUEST);

    // The kernel learns the choice, the settings, and a requested save exactly once.
    let (_, v) = w.post("/kernels/k1", json!({"busy": false, "notebook": "a.ipynb"})).await;
    assert!(v["active"]["id"] == ids[0].as_str() && v["save"]["mode"] == "cells" && v["command"].is_null(), "{v}");
    assert_eq!(w.post("/kernels/k1/save", json!({})).await.0, StatusCode::OK);
    assert_eq!(w.post("/kernels/k1", json!({"busy": false})).await.1["command"], "save");
    assert!(w.post("/kernels/k1", json!({"busy": false})).await.1["command"].is_null());
    fs::remove_dir_all(&w.home).unwrap();
}

#[tokio::test]
async fn this_computer_is_watched_while_in_use() {
    let w = World::new().await;
    assert_eq!(w.post("/targets/active", json!({"id": "local"})).await.0, StatusCode::OK);
    let key = w.post("/kernels/k", json!({"busy": true})).await.1["active"]["key"].clone();
    let (_, access) = w.post("/targets/local/connection", json!({})).await;
    assert_eq!(w.http.get(access["url"].as_str().unwrap()).send().await.unwrap().status(), StatusCode::OK);
    assert_eq!(w.post("/kernels/k", json!({"busy": true})).await.1["active"]["key"], key, "connecting must not look like a change");
    for i in 0.. {
        let (_, samples) = w.call(Method::GET, "/targets/local/samples", Value::Null).await;
        if samples.as_array().unwrap().len() >= 2 { assert!(samples[0]["cpu_cores"].as_u64().unwrap() > 0); break }
        assert!(i < 120, "no readings");
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let t = w.target("local").await;
    assert!(t["live"] == true && t["session_hours"].is_number() && t["cost"].is_null(), "{t}");
    w.targets.stop_all().await;
    assert!(w.http.get(access["url"].as_str().unwrap()).send().await.is_err());
    tokio::time::sleep(Duration::from_millis(2500)).await; // Long enough for the watcher to have started another one.
    assert_eq!(w.call(Method::GET, "/targets", Value::Null).await.1["watching"], Value::Null, "nothing is watched after stopping");
    let (_, v) = w.post("/kernels/k", json!({"busy": false})).await;
    assert_ne!(v["active"]["key"], key, "a new server is a new session");
    fs::remove_dir_all(&w.home).unwrap();
}

#[cfg(unix)]
struct Sshd { _child: tokio::process::Child, port: u16, dir: PathBuf }

#[cfg(unix)]
fn keygen(path: &Path) {
    assert!(std::process::Command::new("ssh-keygen").args(["-q", "-t", "ed25519", "-N", "", "-f"]).arg(path).status().unwrap().success());
}

/// Runs as this user on 127.0.0.1 and accepts one key made for the test.
#[cfg(unix)]
async fn sshd(dir: &Path, port: u16, home: &Path) -> Sshd {
    let python = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.venv-ml/bin").canonicalize().unwrap();
    let config = format!("Port {port}\nListenAddress 127.0.0.1\nHostKey {0}/host\nAuthorizedKeysFile {0}/client.pub\nPidFile none\nUsePAM no\n\
        PasswordAuthentication no\nKbdInteractiveAuthentication no\nStrictModes no\nSetEnv HOME={1} PATH={2}:/usr/bin:/bin\n", dir.display(), home.display(), python.display());
    fs::write(dir.join("config"), config).unwrap();
    let child = tokio::process::Command::new("/usr/sbin/sshd").args(["-D", "-e", "-f"]).arg(dir.join("config"))
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true).spawn().unwrap();
    for _ in 0..80 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_ok() { break }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Sshd { _child: child, port, dir: dir.into() }
}

/// A machine at 127.0.0.1 that is already added, but not yet trusted.
#[cfg(unix)]
async fn rented(w: &World) -> (Sshd, String) {
    let dir = w.home.join("sshd");
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    keygen(&dir.join("host"));
    keygen(&dir.join("client"));
    let server = sshd(&dir, free_port(), &w.home).await;
    let (status, v) = w.post("/targets/ssh", json!({"label": "Rented", "host": "127.0.0.1", "user": std::env::var("USER").unwrap(), "port": server.port, "key": dir.join("client")})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let id = v["targets"].as_array().unwrap().iter().find(|t| t["kind"] == "ssh").unwrap()["id"].as_str().unwrap().to_owned();
    (server, id)
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn training_on_a_rented_machine() {
    if !Path::new("/usr/sbin/sshd").exists() { eprintln!("skipped: no sshd"); return }
    let w = World::new().await;
    let submit = async |script: &str, extra: Value| {
        let mut body = json!({"name": "t", "provider": "ssh", "strategy": "ddp", "data_parallel": 1, "pipeline_parallel": 1, "mixed_precision": "no", "script": "s.py",
            "files": {"s.py": BASE64_STANDARD.encode(script)}});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let (status, v) = w.post("/jobs", body).await;
        assert!(status.is_success(), "{v}");
        v["id"].as_str().unwrap().to_owned()
    };
    let start = async |id: &str| w.post(&format!("/jobs/{id}/start"), json!({})).await;
    let refused = async |text: &str, id: &str| {
        let (status, v) = start(id).await;
        assert!(status == StatusCode::CONFLICT && v.to_string().contains(text), "expected {text:?}: {v}");
    };
    let job = async |id: &str| w.call(Method::GET, &format!("/jobs/{id}"), Value::Null).await.1;
    let until = async |id: &str, state: &str| {
        for _ in 0..360 {
            let j = job(id).await;
            if j["state"] == state { return j }
            assert!(!["succeeded", "failed", "cancelled"].contains(&j["state"].as_str().unwrap()), "wanted {state}: {j}");
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        panic!("never {state}: {}", job(id).await)
    };
    let example = fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/train_ddp.py")).unwrap();
    let args = |epochs: &str| json!(["--epochs", epochs, "--samples", "2000", "--width", "32", "--batch-size", "50"]);

    let first = submit(&example, json!({"args": args("2"), "data_parallel": 2})).await;
    refused("Add a rented machine", &first).await;
    let (server, id) = rented(&w).await;
    refused("confirm its fingerprint", &first).await;
    w.post(&format!("/targets/{id}/trust"), json!({})).await;
    refused("fp16", &submit("", json!({"mixed_precision": "fp16"})).await).await;
    refused("Known: Rented", &submit("", json!({"machine": "Other"})).await).await;
    refused("ranks requested", &submit("", json!({"data_parallel": 5})).await).await;

    // Training, the files, and nothing left behind.
    let (status, v) = start(&first).await;
    assert!(status.is_success(), "{v}");
    until(&first, "succeeded").await;
    let (_, files) = w.call(Method::GET, &format!("/jobs/{first}/files"), Value::Null).await;
    assert!(files.to_string().contains("model.pt") && files.to_string().contains("checkpoints/step-"), "{files}");
    let (_, metrics) = w.call(Method::GET, &format!("/jobs/{first}/events?type=metric"), Value::Null).await;
    assert_eq!(metrics.as_array().unwrap().last().unwrap()["step"], 40);
    let there = |id: &str| w.home.join(".nooscompute/jobs").join(id);
    assert!(!there(&first).exists());

    // The connection goes away while a continued job runs. The job does not notice, and is followed again.
    let slow = example.replace("ctx.save_model(model)", "import time; time.sleep(12)\nctx.save_model(model)");
    let second = submit(&slow, json!({"args": args("3"), "data_parallel": 2, "resume_from": first, "machine": "Rented"})).await;
    assert!(start(&second).await.0.is_success());
    until(&second, "running").await;
    assert_eq!(w.call(Method::DELETE, &format!("/targets/{id}"), Value::Null).await.0, StatusCode::CONFLICT);
    refused("already running", &submit("", json!({})).await).await;
    let (port, dir) = (server.port, server.dir.clone());
    drop(server);
    for i in 0.. {
        if job(&second).await["error"].as_str().is_some_and(|e| e.contains("Cannot reach the machine")) { break }
        assert!(i < 120, "the lost connection was not noticed: {}", job(&second).await);
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let _server = sshd(&dir, port, &w.home).await;
    until(&second, "succeeded").await;
    let (_, resumed) = w.call(Method::GET, &format!("/jobs/{second}/events?type=resume"), Value::Null).await;
    assert_eq!(resumed[0]["step"], 40, "{resumed}");

    // Cancelling ends the processes there.
    let third = submit("import time; print('up', flush=True); time.sleep(300)", json!({})).await;
    assert!(start(&third).await.0.is_success());
    let log = async || w.call(Method::GET, &format!("/jobs/{third}/logs?tail=20"), Value::Null).await.1.to_string();
    for i in 0.. { if log().await.contains("up") { break } assert!(i < 120); tokio::time::sleep(Duration::from_millis(250)).await; }
    w.post(&format!("/jobs/{third}/cancel"), json!({})).await;
    for i in 0.. { if !there(&third).exists() { break } assert!(i < 160, "still there"); tokio::time::sleep(Duration::from_millis(250)).await; }
    assert_eq!(job(&third).await["state"], "cancelled");
    fs::remove_dir_all(&w.home).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn rented_machine_over_ssh() {
    if !Path::new("/usr/sbin/sshd").exists() { eprintln!("skipped: no sshd"); return }
    let w = World::new().await;
    let dir = w.home.join("sshd");
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    keygen(&dir.join("host"));
    keygen(&dir.join("client"));
    let server = sshd(&dir, free_port(), &w.home).await;
    let key = server.dir.join("client");
    let user = std::env::var("USER").unwrap();
    let new = |host: &str, price: f64| json!({"label": "Rented", "host": host, "user": user, "port": server.port, "key": key, "price": price, "budget": 5.0});

    assert_eq!(w.post("/targets/ssh", new("-oProxyCommand=x", 1.0)).await.0, StatusCode::BAD_REQUEST);
    assert_eq!(w.post("/targets/ssh", new("127.0.0.1", -1.0)).await.0, StatusCode::BAD_REQUEST);
    let (status, v) = w.post("/targets/ssh", new("127.0.0.1", 0.4)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let id = v["targets"].as_array().unwrap().iter().find(|t| t["kind"] == "ssh").unwrap()["id"].as_str().unwrap().to_owned();

    // Nothing is sent to the machine until its fingerprint is confirmed.
    let t = w.target(&id).await;
    assert!(t["state"] == "untrusted" && t["selectable"] == false && t["fingerprints"][0].as_str().unwrap().contains("SHA256:"), "{t}");
    assert_eq!(w.post(&format!("/targets/{id}/connection"), json!({})).await.0, StatusCode::CONFLICT);
    assert_eq!(w.post(&format!("/targets/{id}/check"), json!({})).await.0, StatusCode::CONFLICT);

    w.post(&format!("/targets/{id}/trust"), json!({})).await;
    let t = w.target(&id).await;
    assert!(t["state"] == "ready" && t["selectable"] == true, "{t}");

    // A server that ends while starting, e.g. because its port is taken, is noticed at once.
    let python = w.home.join(".nooscompute/env/bin/python");
    fs::create_dir_all(python.parent().unwrap()).unwrap();
    fs::write(&python, "#!/bin/sh\nexit 1\n").unwrap();
    fs::set_permissions(&python, fs::Permissions::from_mode(0o755)).unwrap();
    let began = std::time::Instant::now();
    let (status, v) = w.post(&format!("/targets/{id}/connection"), json!({})).await;
    assert!(!status.is_success() && began.elapsed() < Duration::from_secs(20), "{v} after {:?}", began.elapsed());
    fs::remove_file(python).unwrap();

    assert_eq!(w.post("/targets/active", json!({"id": id})).await.0, StatusCode::OK);
    let (status, access) = w.post(&format!("/targets/{id}/connection"), json!({})).await;
    assert_eq!(status, StatusCode::OK, "{access}");
    assert_eq!(w.http.get(access["url"].as_str().unwrap()).send().await.unwrap().status(), StatusCode::OK);
    for i in 0.. {
        let t = w.target(&id).await;
        if t["live"] == true { assert!(t["cost"].as_f64().unwrap() > 0.0, "{t}"); break }
        assert!(i < 120, "not watched: {t}");
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    // Closing the connection also ends the server on the machine.
    let there = || String::from_utf8(std::process::Command::new("pgrep").args(["-f", &format!("jupyter_server.*root_dir={}$", w.home.display())]).output().unwrap().stdout).unwrap();
    assert!(!there().is_empty());
    w.targets.stop_all().await;
    for _ in 0..60 { if there().is_empty() { break } tokio::time::sleep(Duration::from_millis(250)).await; }
    assert_eq!(there(), "");

    // Another machine at the same address is refused, and the key's path is not shown.
    let port = server.port;
    drop(server);
    tokio::time::sleep(Duration::from_millis(500)).await;
    fs::remove_file(dir.join("host")).unwrap();
    fs::remove_file(dir.join("host.pub")).unwrap();
    keygen(&dir.join("host"));
    let _other = sshd(&dir, port, &w.home).await;
    w.post(&format!("/targets/{id}/check"), json!({})).await;
    let t = w.target(&id).await;
    assert!(t["state"] == "lost" && t["note"].as_str().unwrap().contains("different fingerprint") && !t.to_string().contains("/client"), "{t}");
    let file = w.home.join(".config/nooscompute/targets.json");
    assert_eq!(fs::metadata(file).unwrap().permissions().mode() & 0o777, 0o600);
    let (_, v) = w.call(Method::DELETE, &format!("/targets/{id}"), Value::Null).await;
    assert_eq!(v["active"], "kaggle");
    fs::remove_dir_all(&w.home).unwrap();
}
