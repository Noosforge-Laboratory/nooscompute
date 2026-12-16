//! What runs on this computer but uses a Kaggle session: the Ollama API and JupyterLab.
//! The Kaggle URL works like a password. It only travels over stdin and is never returned or logged.
use crate::api::{ApiError, Reply, conflict};
use axum::{
    Json, Router,
    body::Body,
    extract::{Path, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::{HashMap, VecDeque}, path::PathBuf, process::Stdio, sync::{Arc, Mutex}, time::Duration};
use tokio::{io::{AsyncBufReadExt, AsyncWriteExt, BufReader}, process::Command, sync::watch};

pub struct ServiceConfig {
    pub python: PathBuf,
    pub package: PathBuf,
    pub home: PathBuf,
    pub ollama_port: u16,
    pub jupyter_port: u16,
    /// The controller's own port, for the notebook kernels.
    pub port: u16,
    /// Where the sizes of Ollama models are looked up.
    pub registry: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Kind { Ollama, Jupyter }

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Phase { Starting, Ready, Stopping, Stopped, Failed }

struct Child {
    pid: i32,
    phase: Phase,
    model: Option<String>,
    log: VecDeque<String>,
    exited: watch::Receiver<bool>,
}

pub struct Services {
    pub(crate) config: ServiceConfig,
    pub(crate) http: reqwest::Client,
    children: Mutex<HashMap<Kind, Child>>,
    /// The last answer from the Kaggle session itself.
    pub(crate) checked: Mutex<Option<Value>>,
    /// When the user last did something with the session here, so that it is watched only while in use.
    pub(crate) last_use: Mutex<chrono::DateTime<Utc>>,
    pub(crate) models: Mutex<crate::models::Models>,
}

type S = State<Arc<Services>>;

pub(crate) fn routes(services: Arc<Services>) -> Router {
    Router::new()
        .route("/session", get(session).post(connect).delete(forget))
        .route("/session/check", post(check))
        .route("/services", get(services_status))
        .route("/services/{kind}/start", post(start))
        .route("/services/{kind}/stop", post(stop))
        .route("/chat", post(chat))
        .with_state(services.clone())
        .merge(crate::models::routes(services))
}

impl Services {
    pub fn new(config: ServiceConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            http: reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(3)).build().expect("HTTP client"),
            children: Mutex::default(),
            checked: Mutex::default(),
            last_use: Mutex::default(),
            models: Mutex::default(),
        })
    }

    #[doc(hidden)]
    pub fn set_gpus_for_test(&self, checked: Value) {
        *self.checked.lock().unwrap() = Some(checked);
    }

    pub(crate) fn url_file(&self) -> PathBuf {
        self.config.home.join(".config/nooscompute/kaggle-session")
    }

    pub(crate) fn command(&self, module: &str) -> Command {
        let mut c = Command::new(&self.config.python);
        c.args(["-m", &format!("nooscompute.kaggle_kernel.{module}")])
            .env("PYTHONPATH", &self.config.package).env("HOME", &self.config.home).env("PYTHONUNBUFFERED", "1")
            .env("NOOS_CONTROLLER", format!("http://127.0.0.1:{}", self.config.port))
            .stdout(Stdio::piped()).process_group(0);
        c
    }

    pub(crate) async fn check_session(&self) -> anyhow::Result<()> {
        let answer = self.ask_session(json!({})).await?;
        *self.checked.lock().unwrap() = Some(answer);
        Ok(())
    }

    async fn ask_session(&self, request: Value) -> anyhow::Result<Value> {
        let mut child = self.command("session").stdin(Stdio::piped()).stderr(Stdio::null()).kill_on_drop(true).spawn()?;
        let mut stdin = child.stdin.take().expect("piped");
        stdin.write_all(request.to_string().as_bytes()).await?;
        drop(stdin);
        let mut answer = match tokio::time::timeout(Duration::from_secs(90), child.wait_with_output()).await {
            Ok(out) => serde_json::from_slice(&out?.stdout)
                .unwrap_or_else(|_| json!({"ok": false, "error": "The Kaggle helper failed. Run scripts/setup.sh again."})),
            Err(_) => json!({"ok": false, "error": "Kaggle did not answer within 90 seconds."}),
        };
        answer["at"] = json!(Utc::now());
        Ok(answer)
    }

    fn spawn(self: &Arc<Self>, kind: Kind, mut command: Command, model: Option<String>) -> Result<(), ApiError> {
        let mut children = self.children.lock().unwrap();
        if children.get(&kind).is_some_and(|c| !*c.exited.borrow()) {
            return Err(conflict("It is already running."));
        }
        let mut process = command.stdin(Stdio::null()).stderr(Stdio::piped()).spawn().map_err(anyhow::Error::from)?;
        let (done, exited) = watch::channel(false);
        children.insert(kind, Child { pid: process.id().unwrap_or(0) as i32, phase: Phase::Starting, model, log: VecDeque::new(), exited });
        drop(children);
        let (out, err) = (process.stdout.take().expect("piped"), process.stderr.take().expect("piped"));
        for mut lines in [Lines::Out(BufReader::new(out).lines()), Lines::Err(BufReader::new(err).lines())] {
            let me = self.clone();
            tokio::spawn(async move {
                while let Some(line) = lines.next().await {
                    me.line(kind, line);
                }
            });
        }
        let me = self.clone();
        tokio::spawn(async move {
            let ok = process.wait().await.is_ok_and(|s| s.success());
            if let Some(c) = me.children.lock().unwrap().get_mut(&kind) {
                c.phase = if ok || c.phase == Phase::Stopping { Phase::Stopped } else { Phase::Failed };
            }
            let _ = done.send(true);
        });
        Ok(())
    }

    fn line(&self, kind: Kind, line: String) {
        let mut children = self.children.lock().unwrap();
        let Some(c) = children.get_mut(&kind) else { return };
        if c.phase == Phase::Starting && (line.starts_with("Ollama is ready") || line.starts_with("Jupyter is running")) {
            c.phase = Phase::Ready;
        }
        // Jupyter prints links that contain its token.
        if line.trim().is_empty() || line.to_lowercase().contains("token") { return }
        c.log.push_back(line);
        if c.log.len() > 40 { c.log.pop_front(); }
    }

    /// False if this controller did not start it.
    async fn stop(&self, kind: Kind) -> bool {
        let (pid, mut exited) = {
            let mut children = self.children.lock().unwrap();
            match children.get_mut(&kind) {
                Some(c) if !*c.exited.borrow() => { c.phase = Phase::Stopping; (c.pid, c.exited.clone()) }
                _ => return false,
            }
        };
        // Like Ctrl+C: frees the GPUs on Kaggle before ending.
        signal("-INT", &pid.to_string()).await;
        if tokio::time::timeout(Duration::from_secs(45), exited.wait_for(|e| *e)).await.is_err() {
            signal("-KILL", &format!("-{pid}")).await;
        }
        true
    }

    pub async fn stop_all(&self) {
        tokio::join!(self.stop(Kind::Ollama), self.stop(Kind::Jupyter));
    }

    pub(crate) fn ollama(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.config.ollama_port)
    }

    /// Ollama started outside this controller: (through Kaggle, its model).
    pub(crate) async fn other_ollama(&self) -> Option<(bool, Option<String>)> {
        // Answered locally by noos-ollama, so watching the page does not keep a Kaggle session busy.
        let r = self.http.get(self.ollama("/noos/status")).timeout(Duration::from_secs(3)).send().await.ok()?;
        let bridge = r.headers().get(header::SERVER).is_some_and(|s| s.as_bytes().starts_with(b"TornadoServer"));
        let model = r.json::<Value>().await.ok().and_then(|v| Some(v["model"].as_str()?.to_owned()));
        Some((bridge, model))
    }

    /// The link, if our Jupyter (the one with our token) answers.
    pub(crate) async fn jupyter_link(&self) -> Option<String> {
        let token = tokio::fs::read_to_string(self.config.home.join(".config/nooscompute/jupyter-token")).await.ok()?;
        let (token, base) = (token.trim(), format!("http://127.0.0.1:{}", self.config.jupyter_port));
        let r = self.http.get(format!("{base}/api/status")).header("Authorization", format!("token {token}"))
            .timeout(Duration::from_secs(3)).send().await.ok()?;
        r.status().is_success().then(|| format!("{base}/lab?token={token}"))
    }

    /// None: not running, or not started here.
    pub(crate) fn phase(&self, kind: Kind) -> Option<Phase> {
        self.children.lock().unwrap().get(&kind).filter(|c| !*c.exited.borrow()).map(|c| c.phase)
    }

    pub(crate) fn last_line(&self, kind: Kind) -> Option<String> {
        self.children.lock().unwrap().get(&kind)?.log.back().cloned()
    }

    /// Without a model it only starts Ollama, which is quick; the chat adds models later.
    pub(crate) async fn launch_ollama(self: &Arc<Self>, model: Option<String>, context: Option<u32>, allow_cpu: bool) -> Result<(), ApiError> {
        if !self.url_file().exists() {
            return Err(conflict("Connect a Kaggle session first."));
        }
        if self.other_ollama().await.is_some() && self.phase(Kind::Ollama).is_none() {
            return Err(conflict("An Ollama started outside NoosCompute is already running. Use it, or stop it in its terminal first."));
        }
        let mut c = self.command("ollama");
        match &model { Some(name) => c.arg(name), None => c.arg("--serve-only") };
        c.args(["--no-input", "--context", &context.unwrap_or(8192).clamp(1024, 262_144).to_string(), "--port", &self.config.ollama_port.to_string()]);
        if allow_cpu { c.arg("--allow-cpu"); }
        self.spawn(Kind::Ollama, c, model)
    }

    fn managed(&self, kind: Kind) -> (Value, bool) {
        let children = self.children.lock().unwrap();
        match children.get(&kind) {
            Some(c) => (json!({"state": c.phase, "managed": !*c.exited.borrow(), "model": c.model, "log": c.log}), !*c.exited.borrow()),
            None => (json!({"state": Phase::Stopped, "managed": false, "model": null, "log": []}), false),
        }
    }
}

enum Lines {
    Out(tokio::io::Lines<BufReader<tokio::process::ChildStdout>>),
    Err(tokio::io::Lines<BufReader<tokio::process::ChildStderr>>),
}
impl Lines {
    async fn next(&mut self) -> Option<String> {
        match self { Self::Out(l) => l.next_line().await, Self::Err(l) => l.next_line().await }.ok().flatten()
    }
}

pub(crate) async fn signal(name: &str, target: &str) {
    let _ = Command::new("kill").args([name, "--", target]).stderr(Stdio::null()).status().await;
}

async fn session(State(s): S) -> Reply {
    let saved = s.url_file().exists();
    Ok(Json(json!({"saved": saved, "checked": if saved { s.checked.lock().unwrap().clone() } else { None }})))
}

#[derive(Deserialize)]
struct Connect { url: String }

async fn connect(State(s): S, Json(body): Json<Connect>) -> Reply {
    let before = tokio::fs::read_to_string(s.url_file()).await.unwrap_or_default();
    let answer = s.ask_session(json!({"url": body.url})).await?;
    if answer["ok"] != true {
        return Err(ApiError(StatusCode::BAD_GATEWAY, "kaggle", answer["error"].as_str().unwrap_or("Could not connect.").into()));
    }
    *s.checked.lock().unwrap() = Some(answer);
    if before.trim() != body.url.trim() {
        // Ollama belongs to the earlier session. The next chat starts it in this one.
        let s = s.clone();
        tokio::spawn(async move { s.stop(Kind::Ollama).await });
    }
    session(State(s)).await
}

async fn check(State(s): S) -> Reply {
    s.check_session().await?;
    session(State(s)).await
}

async fn forget(State(s): S) -> Reply {
    match tokio::fs::remove_file(s.url_file()).await {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(anyhow::Error::from(e).into()),
        _ => {}
    }
    *s.checked.lock().unwrap() = None;
    session(State(s)).await
}

async fn services_status(State(s): S) -> Reply {
    let (mut ollama, ours) = s.managed(Kind::Ollama);
    ollama["via_kaggle"] = json!(ours);
    if !ours && let Some((bridge, model)) = s.other_ollama().await {
        ollama = json!({"state": "ready", "managed": false, "model": model, "log": [], "via_kaggle": bridge});
    }
    ollama["url"] = json!(s.ollama(""));
    let (mut jupyter, ours) = s.managed(Kind::Jupyter);
    let link = s.jupyter_link().await;
    if !ours && link.is_some() {
        jupyter = json!({"state": "ready", "managed": false, "model": null, "log": []});
    }
    jupyter["url"] = json!(link);
    Ok(Json(json!({"ollama": ollama, "jupyter": jupyter})))
}

#[derive(Deserialize)]
struct Start {
    model: Option<String>,
    context: Option<u32>,
    folder: Option<String>,
    /// For tests: a session without a GPU.
    #[serde(default)]
    allow_cpu: bool,
}

pub(crate) fn invalid(message: &str) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, "invalid", message.into())
}

async fn start(State(s): S, Path(kind): Path<Kind>, Json(body): Json<Start>) -> Reply {
    match kind {
        Kind::Ollama => {
            let model = body.model.as_deref().map(crate::models::full_name).transpose()?;
            s.launch_ollama(model, body.context, body.allow_cpu).await?;
        }
        Kind::Jupyter => {
            let typed = body.folder.unwrap_or_default();
            let folder = match typed.trim() {
                "" | "~" => s.config.home.clone(),
                t => t.strip_prefix("~/").map(|rest| s.config.home.join(rest)).unwrap_or_else(|| PathBuf::from(t)),
            };
            if !folder.is_absolute() || !folder.is_dir() {
                return Err(invalid("That folder does not exist. Use a full path, or one that starts with ~/."));
            }
            if s.jupyter_link().await.is_some() {
                return Err(conflict("NoosCompute's Jupyter is already running."));
            }
            let mut c = s.command("server");
            c.arg(folder).args(["--no-input", "--port", &s.config.jupyter_port.to_string()]);
            s.spawn(kind, c, None)?;
        }
    }
    services_status(State(s)).await
}

async fn stop(State(s): S, Path(kind): Path<Kind>) -> Reply {
    if !s.stop(kind).await {
        return Err(conflict("NoosCompute did not start this, so it will not stop it. Stop it where you started it."));
    }
    services_status(State(s)).await
}

pub(crate) fn no_ollama(_: reqwest::Error) -> ApiError {
    ApiError(StatusCode::BAD_GATEWAY, "ollama", "Ollama does not answer. Start it on the Connect page.".into())
}

/// Passed on as it arrives. When the browser leaves, the request is dropped and the model stops.
async fn chat(State(s): S, Json(mut body): Json<Value>) -> Result<Response, ApiError> {
    *s.last_use.lock().unwrap() = Utc::now();
    let mut r = s.http.post(s.ollama("/api/chat")).json(&body).send().await.map_err(no_ollama)?;
    if !r.status().is_success() {
        let mut status = r.status();
        let mut problem = r.json::<Value>().await.ok().and_then(|v| Some(v["error"].as_str()?.to_owned()));
        // Some models cannot be told to reason or not to; they decide themselves.
        if problem.as_ref().is_some_and(|p| p.contains("support thinking")) && body.as_object_mut().is_some_and(|b| b.remove("think").is_some()) {
            r = s.http.post(s.ollama("/api/chat")).json(&body).send().await.map_err(no_ollama)?;
            status = r.status();
            if status.is_success() { return Ok(stream(r)) }
            problem = r.json::<Value>().await.ok().and_then(|v| Some(v["error"].as_str()?.to_owned()));
        }
        return Err(ApiError(StatusCode::BAD_GATEWAY, "ollama", problem.unwrap_or_else(|| format!("Ollama answered HTTP {status}."))));
    }
    Ok(stream(r))
}

fn stream(r: reqwest::Response) -> Response {
    ([(header::CONTENT_TYPE, "application/x-ndjson")], Body::from_stream(r.bytes_stream())).into_response()
}
