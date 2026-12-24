//! Account -> sync -> verified connection -> real telemetry, through the HTTP API.
//! Google is faked (test only); the Jupyter server and kernel are real.
use futures_util::StreamExt;
use noos_controller::{Cluster, Config, JobPaths, Jobs, ServiceConfig, Services, Targets, router};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use reqwest::{Client, Method, StatusCode};
use serde_json::{Value, json};
use std::{path::{Path, PathBuf}, process::Stdio, time::Duration};

struct Api { http: Client, base: String }

impl Api {
    async fn call(&self, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
        let r = self.http.request(method, format!("{}{path}", self.base)).bearer_auth("tok").json(&body).send().await.unwrap();
        (r.status(), r.json().await.unwrap())
    }
    async fn get(&self, path: &str) -> Value { self.call(Method::GET, path, Value::Null).await.1 }
    async fn login(&self, who: &str) -> (StatusCode, Value) {
        let (_, s) = self.call(Method::POST, "/accounts/login/start", json!({"label": "", "own_account": true})).await;
        self.call(Method::POST, "/accounts/login/finish", json!({"login_id": s["login_id"], "code": who})).await
    }
    async fn until(&self, what: &str, test: impl Fn(&Value, &Value) -> bool) {
        for _ in 0..120 {
            if test(&self.get("/accounts").await, &self.get("/runtimes").await) { return }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        panic!("timed out: {what}; runtimes: {}", self.get("/runtimes").await);
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn write_state(path: &Path, assignments: Value, signed_out: Value) {
    let old: Value = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!({"profiles": {}}));
    std::fs::write(path, json!({"profiles": old["profiles"], "assignments": assignments, "signed_out": signed_out}).to_string()).unwrap();
}

fn venv(program: &str) -> PathBuf {
    noos_controller::platform::venv(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.venv-ml"), program)
}

#[tokio::test]
async fn sync_connect_and_telemetry() {
    let jport = free_port();
    let jupyter = venv("jupyter-server");
    let mut server = tokio::process::Command::new(jupyter)
        .args(["--no-browser", &format!("--port={jport}"), "--IdentityProvider.token=secret", &format!("--ServerApp.root_dir={}", std::env::temp_dir().display())])
        .stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true).spawn().unwrap();
    let http = Client::new();
    for _ in 0..120 {
        if http.get(format!("http://127.0.0.1:{jport}/api")).send().await.is_ok() { break }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    let state = std::env::temp_dir().join(format!("noos-{}.json", uuid::Uuid::new_v4()));
    // SAFETY: set before any other thread in this test process reads the environment.
    unsafe { std::env::set_var("NOOS_FAKE_STATE", &state) };
    let live = json!({"endpoint": "good", "accelerator": "NONE", "shape": "STANDARD",
        "proxy": {"url": format!("http://127.0.0.1:{jport}"), "token": "secret", "expires_in": 3600}});
    let dead = json!({"endpoint": "dead", "accelerator": "T4", "shape": "STANDARD",
        "proxy": {"url": format!("http://127.0.0.1:{}", free_port()), "token": "secret", "expires_in": 3600}});
    write_state(&state, json!({"alice": [live, dead]}), json!(["bob"]));

    let port = free_port();
    let bridge = Bridge::new(venv("python"), PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fake_bridge"));
    let config = Config { poll_every: Duration::from_millis(500), ..Config::default() };
    let store = Store::in_memory().await.unwrap();
    let cluster = Cluster::new(uuid::Uuid::new_v4(), store, bridge.clone(), config).await.unwrap();
    let paths = JobPaths { data: "/nonexistent".into(), package: "/nonexistent".into(), python: "/nonexistent".into(), colab_root: "/nonexistent".into() };
    let jobs = Jobs::new(cluster.clone(), Kaggle(bridge), paths);
    tokio::spawn(cluster.clone().run_telemetry());
    let services = Services::new(ServiceConfig { python: "/nonexistent".into(), package: "/nonexistent".into(), home: "/nonexistent".into(), ollama_port: 1, jupyter_port: 1, port, registry: "http://127.0.0.1:1".into() });
    let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), "/nonexistent".into()).unwrap();
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.unwrap();
    tokio::spawn(async move { axum::serve(listener, router(cluster, jobs, services, targets, "tok", port, "/nonexistent".into())).await.unwrap() });
    let api = Api { http, base: format!("http://127.0.0.1:{port}/api/v1") };

    // Access control.
    let url = format!("{}/accounts", api.base);
    assert_eq!(api.http.get(&url).send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
    assert_eq!(api.http.get(&url).bearer_auth("tok").header("Origin", "http://evil.test").send().await.unwrap().status(), StatusCode::FORBIDDEN);
    assert_eq!(api.http.get(&url).bearer_auth("tok").header("Host", "evil.test").send().await.unwrap().status(), StatusCode::FORBIDDEN);

    // Accounts.
    let (code, _) = api.call(Method::POST, "/accounts/login/start", json!({"label": "x"})).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "ownership must be confirmed");
    assert_eq!(api.login("alice").await.0, StatusCode::OK);
    assert_eq!(api.login("bob").await.0, StatusCode::OK);
    assert_eq!(api.login("alice").await.0, StatusCode::CONFLICT, "duplicate account");

    // Sync, with live progress.
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://127.0.0.1:{port}/api/v1/events?token=tok")).await.unwrap();
    api.call(Method::POST, "/sync", Value::Null).await;
    let state_of = |runtimes: &Value, endpoint: &str| runtimes.as_array().unwrap().iter()
        .find(|r| r["endpoint"] == endpoint).map(|r| r["state"].as_str().unwrap().to_owned());
    api.until("good runtime connects, unreachable one does not", |_, r|
        state_of(r, "good").as_deref() == Some("connected") && state_of(r, "dead").as_deref() == Some("degraded")).await;
    api.until("bob needs sign-in", |a, _| a[1]["state"] == "auth_required").await;
    let mut steps = Vec::new();
    while !steps.contains(&"connected".to_string()) {
        let m = tokio::time::timeout(Duration::from_secs(10), ws.next()).await.unwrap().unwrap().unwrap();
        let v: Value = serde_json::from_str(m.to_text().unwrap()).unwrap();
        if v["type"] == "sync" { steps.push(v["step"].as_str().unwrap().to_owned()) }
    }
    assert!(steps.contains(&"discovered".to_string()));

    // Telemetry is real and keeps arriving; nothing is invented for the GPU-less host.
    let runtimes = api.get("/runtimes").await;
    let id = runtimes.as_array().unwrap().iter().find(|r| r["endpoint"] == "good").unwrap()["id"].as_str().unwrap().to_owned();
    tokio::time::sleep(Duration::from_secs(4)).await;
    let samples = api.get(&format!("/runtimes/{id}/samples")).await;
    assert!(samples.as_array().unwrap().len() >= 2);
    assert!(samples[0]["ram_total_mib"].as_f64().unwrap() > 100.0);
    let resources = api.get("/resources").await;
    assert_eq!(resources["connected_runtimes"], 1);
    let gpus = api.get("/gpus").await.as_array().unwrap().len();
    assert_eq!(resources["connected_gpus"], gpus);

    // Only one Colab account may provide compute while its runtimes are alive.
    let accounts = api.get("/accounts").await;
    let bob = accounts[1]["id"].as_str().unwrap();
    assert_eq!(api.call(Method::POST, &format!("/accounts/{bob}/compute"), Value::Null).await.0, StatusCode::CONFLICT);

    // Losing the server is noticed; a runtime Google stops listing expires.
    server.kill().await.unwrap();
    api.until("loss is detected", |_, r| state_of(r, "good").as_deref() == Some("degraded")).await;
    assert_eq!(api.get("/resources").await["connected_runtimes"], 0);
    write_state(&state, json!({}), json!([]));
    api.call(Method::POST, "/sync", Value::Null).await;
    api.until("runtimes expire", |_, r| state_of(r, "good").as_deref() == Some("expired") && state_of(r, "dead").as_deref() == Some("expired")).await;
    std::fs::remove_file(state).unwrap();
}
