//! Kaggle session -> Ollama and Jupyter on this computer -> chat, through the HTTP API.
//! A real Jupyter server stands in for Kaggle and a small HTTP server for the Ollama inside it.
use axum::{Json, Router, body::Body, routing::{get, post}};
use noos_controller::{Cluster, Config, JobPaths, Jobs, ServiceConfig, Services, Targets, router};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use reqwest::{Client, Method, StatusCode};
use serde_json::{Value, json};
use std::{path::PathBuf, process::Stdio, time::{Duration, Instant}};

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

struct Api { http: Client, base: String }

impl Api {
    async fn call(&self, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
        let r = self.http.request(method, format!("{}{path}", self.base)).bearer_auth("tok").json(&body).send().await.unwrap();
        (r.status(), r.json().await.unwrap())
    }
    async fn models(&self, f: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..200 {
            let v = self.call(Method::GET, "/chat/models", Value::Null).await.1;
            if f(&v) { return v }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("{}", self.call(Method::GET, "/chat/models", Value::Null).await.1);
    }
    async fn until(&self, service: &str, state: &str) -> Value {
        for _ in 0..240 {
            let v = self.call(Method::GET, "/services", Value::Null).await.1;
            if v[service]["state"] == state { return v[service].clone() }
            assert!(state == "failed" || v[service]["state"] != "failed", "{v}");
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        panic!("{service} is not {state}: {}", self.call(Method::GET, "/services", Value::Null).await.1);
    }
}

async fn fake_ollama() -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let have: &'static std::sync::Mutex<Vec<String>> = Box::leak(Box::new(std::sync::Mutex::new(vec!["tiny:latest".to_owned()])));
    let listed = have;
    let app = Router::new()
        .route("/api/version", get(async || Json(json!({"version": "9.9"}))))
        .route("/api/ps", get(async || Json(json!({"models": [{"name": "tiny", "size": 9, "size_vram": 9}]}))))
        .route("/api/tags", get(async move || Json(json!({"models": listed.lock().unwrap().iter().map(|n| json!({"name": n, "size": 9})).collect::<Vec<_>>()}))))
        .route("/api/delete", axum::routing::delete(async move |Json(b): Json<Value>| have.lock().unwrap().retain(|n| b["model"] != n.as_str())))
        .route("/api/pull", post(async move |Json(b): Json<Value>| {
            let name = b["model"].as_str().unwrap().to_owned();
            if name == "tiny:latest" { return Body::from("{\"status\":\"success\"}\n") }
            if name == "broken:1" { return Body::from("{\"error\":\"write: no space left on device\"}\n") }
            Body::from_stream(futures_util::stream::unfold(0u64, move |i| { let name = name.clone(); async move {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if i == 5 { have.lock().unwrap().push(name); return Some((Ok("{\"status\":\"success\"}\n".to_owned()), 6)) }
                (i < 5).then(|| (Ok::<_, std::io::Error>(format!("{{\"digest\":\"a\",\"total\":1000,\"completed\":{}}}\n", i * 250)), i + 1))
            }}))
        }))
        .route("/api/generate", post(async || Json(json!({"done": true}))))
        .route("/api/chat", post(async |Json(b): Json<Value>| if b.get("think").is_some() {
            Err((axum::http::StatusCode::BAD_REQUEST, Json(json!({"error": "\"tiny\" does not support thinking"}))))
        } else { Ok(Body::from_stream(futures_util::stream::unfold(0, async |i| {
            if i > 0 { tokio::time::sleep(Duration::from_millis(400)).await }
            (i < 4).then(|| (Ok::<_, std::io::Error>(format!("{{\"message\":{{\"content\":\"chào {i}\"}}}}\n")), i + 1))
        })))}));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    port
}

async fn fake_registry() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().route("/v2/library/{name}/manifests/{tag}", get(async |axum::extract::Path((name, _)): axum::extract::Path<(String, String)>| match name.as_str() {
        "missing" => Err(axum::http::StatusCode::NOT_FOUND),
        "huge" => Ok(Json(json!({"layers": [{"size": 614_000_000_000u64}]}))),
        _ => Ok(Json(json!({"layers": [{"size": 1000}]}))),
    }));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

#[tokio::test]
async fn session_ollama_chat_and_jupyter() {
    let root = noos_controller::platform::canonical(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let python = noos_controller::platform::venv(&root.join(".venv-ml"), "python");
    let home = std::env::temp_dir().join(format!("noos-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(home.join("notebooks")).unwrap();
    let (jport, oport) = (free_port(), fake_ollama().await);
    let mut kaggle = tokio::process::Command::new(&python)
        .args(["-m", "jupyter_server", "--no-browser", &format!("--port={jport}"), "--IdentityProvider.token=topsecret", &format!("--ServerApp.root_dir={}", std::env::temp_dir().display())])
        .env("NOOS_OLLAMA_PORT", oport.to_string()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true).spawn().unwrap();
    let http = Client::builder().no_proxy().build().unwrap();
    for _ in 0..120 {
        if http.get(format!("http://127.0.0.1:{jport}/api")).send().await.is_ok() { break }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    let port = free_port();
    let bridge = Bridge::new(python.clone(), "/nonexistent".into());
    let cluster = Cluster::new(uuid::Uuid::new_v4(), Store::in_memory().await.unwrap(), bridge.clone(), Config::default()).await.unwrap();
    let paths = JobPaths { data: "/nonexistent".into(), package: "/nonexistent".into(), python: "/nonexistent".into(), colab_root: "/nonexistent".into() };
    let jobs = Jobs::new(cluster.clone(), Kaggle(bridge), paths);
    let services = Services::new(ServiceConfig {
        python, package: root.join("python/src"), home: home.clone(), ollama_port: free_port(), jupyter_port: free_port(), port, registry: fake_registry().await });
    let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), "/nonexistent".into()).unwrap();
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.unwrap();
    let app = router(cluster, jobs, services.clone(), targets, "tok", port, "/nonexistent".into());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let api = Api { http, base: format!("http://127.0.0.1:{port}/api/v1") };

    // Nothing is connected, and nothing claims to be.
    assert_eq!(api.call(Method::GET, "/session", Value::Null).await.1, json!({"saved": false, "checked": null}));
    assert_eq!(api.call(Method::POST, "/services/ollama/start", json!({"model": "tiny"})).await.0, StatusCode::CONFLICT);
    assert_eq!(api.call(Method::POST, "/chat", json!({})).await.0, StatusCode::BAD_GATEWAY);

    // A bad link is refused and not kept; a good one is kept but never shown again.
    let (status, v) = api.call(Method::POST, "/session", json!({"url": format!("http://127.0.0.1:{jport}/?token=wrong")})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert!(!v.to_string().contains("wrong"), "{v}");
    let (status, v) = api.call(Method::POST, "/session", json!({"url": format!("http://127.0.0.1:{jport}/?token=topsecret")})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert!(v["saved"] == true && v["checked"]["gpus"].is_array() && !v.to_string().contains("topsecret"), "{v}");

    // Ollama: options cannot be smuggled in as a model name; no GPU is an error, not a silent CPU run.
    assert_eq!(api.call(Method::POST, "/services/ollama/start", json!({"model": "--allow-cpu"})).await.0, StatusCode::BAD_REQUEST);
    if v["checked"]["gpus"] == json!([]) {
        assert_eq!(api.call(Method::POST, "/services/ollama/start", json!({"model": "tiny"})).await.0, StatusCode::OK);
        let failed = api.until("ollama", "failed").await;
        assert!(failed["log"].to_string().contains("no GPU"), "{failed}");
    }
    assert_eq!(api.call(Method::POST, "/services/ollama/start", json!({"model": "tiny", "allow_cpu": true})).await.0, StatusCode::OK);
    let ready = api.until("ollama", "ready").await;
    assert!(ready["via_kaggle"] == true && ready["managed"] == true && ready["model"] == "tiny:latest", "{ready}");
    let list = api.models(|v| v["known"] == true).await;
    assert!(list["models"][0]["name"] == "tiny:latest" && list["suggested"][0]["uncensored"] == true, "{list}");

    // Adding a model: names are checked, one too large for the GPUs is refused, the rest downloads with progress.
    assert_eq!(api.call(Method::POST, "/chat/models", json!({"model": "--x"})).await.0, StatusCode::BAD_REQUEST);
    assert_eq!(api.call(Method::POST, "/chat/models", json!({"model": "missing"})).await.0, StatusCode::BAD_REQUEST);
    services.set_gpus_for_test(json!({"ok": true, "gpus": [{"name": "T4", "total_mib": 15360}, {"name": "T4", "total_mib": 15360}]}));
    let (status, v) = api.call(Method::POST, "/chat/models", json!({"model": "huge:1"})).await;
    assert!(status == StatusCode::BAD_REQUEST && v.to_string().contains("614 GB") && v.to_string().contains("32 GB"), "{v}");
    assert_eq!(api.call(Method::POST, "/chat/models", json!({"model": "new:1"})).await.0, StatusCode::OK);
    let v = api.models(|v| v["downloads"]["new:1"]["state"] == "downloading").await;
    assert_eq!(v["downloads"]["new:1"]["total"], 1000);
    api.models(|v| v["models"].to_string().contains("new:1") && v["downloads"] == json!({})).await;
    assert_eq!(api.call(Method::POST, "/chat/models/delete", json!({"model": "new:1"})).await.0, StatusCode::OK);
    assert!(!api.call(Method::GET, "/chat/models", Value::Null).await.1["models"].to_string().contains("new:1"));
    // What Ollama says about a failure is shown.
    api.call(Method::POST, "/chat/models", json!({"model": "broken:1"})).await;
    let v = api.models(|v| v["downloads"]["broken:1"]["state"] == "failed").await;
    assert!(v["downloads"]["broken:1"]["error"].as_str().unwrap().contains("disk is full"), "{v}");
    assert_eq!(api.call(Method::POST, "/chat/models/cancel", json!({"model": "broken:1"})).await.0, StatusCode::OK);

    // A model that cannot be told whether to reason still answers.
    let r = api.http.post(format!("{}/chat", api.base)).bearer_auth("tok").json(&json!({"model": "tiny", "messages": [], "think": false})).send().await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);

    // The answer arrives in pieces.
    let mut r = api.http.post(format!("{}/chat", api.base)).bearer_auth("tok").json(&json!({"model": "tiny", "messages": []})).send().await.unwrap();
    let mut text = String::from_utf8(r.chunk().await.unwrap().unwrap().to_vec()).unwrap();
    let began = Instant::now();
    while let Some(c) = r.chunk().await.unwrap() { text += std::str::from_utf8(&c).unwrap() }
    assert!(text.lines().count() == 4 && text.contains("chào 3") && began.elapsed() > Duration::from_millis(500), "{text}");

    // Jupyter: the link works, and its token stays out of the log.
    assert_eq!(api.call(Method::POST, "/services/jupyter/start", json!({"folder": "~/missing"})).await.0, StatusCode::BAD_REQUEST);
    assert_eq!(api.call(Method::POST, "/services/jupyter/start", json!({"folder": "~/notebooks"})).await.0, StatusCode::OK);
    let jupyter = api.until("jupyter", "ready").await;
    assert_eq!(api.http.get(jupyter["url"].as_str().unwrap()).send().await.unwrap().status(), StatusCode::OK);
    assert!(!jupyter["log"].to_string().contains("token="), "{jupyter}");

    services.stop_all().await;
    api.until("ollama", "stopped").await;
    api.until("jupyter", "stopped").await;

    // Ended sessions are reported as such.
    kaggle.kill().await.unwrap();
    let (_, v) = api.call(Method::POST, "/session/check", json!({})).await;
    assert!(v["checked"]["ok"] == false && v["checked"]["error"].is_string(), "{v}");
    assert_eq!(api.call(Method::DELETE, "/session", Value::Null).await.1["saved"], false);
    std::fs::remove_dir_all(home).unwrap();
}
