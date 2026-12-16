//! Language models for the chat: what is in the Kaggle session, what can be added, and downloads.
//! Adding a model starts Ollama when needed, so a chat needs no other step.
use crate::{Services, api::{ApiError, Reply, conflict, not_found}, services::{Kind, Phase, invalid, no_ollama}};
use axum::{Json, Router, extract::State, routing::{get, post}};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, HashMap}, sync::Arc, time::{Duration, Instant}};

/// (name, label, GB, uncensored). All fit on two T4 GPUs.
const SUGGESTED: [(&str, &str, f64, bool); 9] = [
    ("huihui_ai/deepseek-r1-abliterated:32b", "DeepSeek R1 32B", 19.9, true),
    ("huihui_ai/deepseek-r1-abliterated:14b", "DeepSeek R1 14B", 9.0, true),
    ("huihui_ai/qwen3.6-abliterated:35b", "Qwen 3.6 35B", 23.9, true),
    ("huihui_ai/gemma-4-abliterated:26b", "Gemma 4 26B", 18.0, true),
    ("qwen3.6:35b", "Qwen 3.6 35B", 22.6, false),
    ("deepseek-r1:32b", "DeepSeek R1 32B", 19.9, false),
    ("gemma4:26b", "Gemma 4 26B", 18.7, false),
    ("qwen3-coder:30b", "Qwen 3 Coder 30B", 18.6, false),
    ("qwen3:14b", "Qwen 3 14B", 9.3, false),
];

#[derive(Serialize)]
struct Download {
    state: &'static str,
    completed: u64,
    total: u64,
    error: Option<String>,
    #[serde(skip)]
    task: Option<tokio::task::AbortHandle>,
}

#[derive(Default)]
pub(crate) struct Models {
    /// None: not asked yet. Kept here because asking again and again would keep an unused session awake.
    installed: Option<Vec<Value>>,
    asking: bool,
    downloads: BTreeMap<String, Download>,
}

type S = State<Arc<Services>>;

pub(crate) fn routes(services: Arc<Services>) -> Router {
    Router::new()
        .route("/chat/models", get(list).post(add))
        .route("/chat/models/cancel", post(cancel))
        .route("/chat/models/delete", post(remove))
        .with_state(services)
}

#[derive(Deserialize)]
struct Model {
    model: String,
    /// For tests: a session without a GPU.
    #[serde(default)]
    allow_cpu: bool,
}

/// The way Ollama lists it, or an error if it could be anything but a model name.
pub(crate) fn full_name(text: &str) -> Result<String, ApiError> {
    let name = text.trim().trim_start_matches("ollama run ").trim();
    if name.is_empty() || name.starts_with('-') || name.contains("..") || !name.chars().all(|c| c.is_ascii_alphanumeric() || "._:/-".contains(c)) {
        return Err(invalid("That is not a model name."));
    }
    Ok(if name.rsplit('/').next().is_some_and(|n| n.contains(':')) { name.into() } else { format!("{name}:latest") })
}

impl Services {
    fn has(&self, model: &str) -> bool {
        self.models.lock().unwrap().installed.iter().flatten().any(|m| m["name"] == model)
    }

    async fn refresh_models(&self) -> Result<(), String> {
        let r = self.http.get(self.ollama("/api/tags")).timeout(Duration::from_secs(900)).send().await.map_err(|_| "Ollama does not answer.")?;
        let v: Value = r.json().await.map_err(|_| "Ollama does not answer.")?;
        let found = v["models"].as_array().ok_or("Ollama does not answer.")?;
        self.models.lock().unwrap().installed = Some(found.iter().map(|m| json!({"name": m["name"], "size": m["size"]})).collect());
        Ok(())
    }

    /// Bytes, from Ollama's public library. None: it cannot tell.
    async fn size(&self, model: &str) -> Result<Option<u64>, ApiError> {
        let (path, tag) = model.rsplit_once(':').expect("full name");
        let path = match path.matches('/').count() { 0 => format!("library/{path}"), 1 => path.to_owned(), _ => return Ok(None) };
        let Ok(r) = self.http.get(format!("{}/v2/{path}/manifests/{tag}", self.config.registry)).timeout(Duration::from_secs(10)).send().await else { return Ok(None) };
        if r.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(invalid(&format!("Ollama's library has no model called {model}.")));
        }
        let v = r.json::<Value>().await.unwrap_or_default();
        Ok(v["layers"].as_array().map(|l| l.iter().filter_map(|x| x["size"].as_u64()).sum()))
    }

    async fn download(self: &Arc<Self>, model: &str, allow_cpu: bool) -> Result<(), String> {
        let (began, mut launched) = (Instant::now(), false);
        loop {
            let phase = self.phase(Kind::Ollama);
            match phase {
                Some(Phase::Ready) => break,
                Some(Phase::Starting | Phase::Stopping) => {}
                _ if self.other_ollama().await.is_some() => break,
                _ if launched => return Err(self.last_line(Kind::Ollama).unwrap_or("Ollama stopped.".into())),
                _ => { self.launch_ollama(None, None, allow_cpu).await.map_err(|e| e.2)?; launched = true; }
            }
            if began.elapsed() > Duration::from_secs(900) { return Err("Ollama did not start within 15 minutes.".into()) }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        self.refresh_models().await?;
        if self.has(model) { return Ok(()) }
        let r = self.http.post(self.ollama("/api/pull")).json(&json!({"model": model})).send().await.map_err(|_| "Ollama does not answer.")?;
        let (mut stream, mut rest, mut layers, mut done) = (r.bytes_stream(), vec![], HashMap::new(), false);
        while let Some(piece) = stream.next().await {
            rest.extend_from_slice(&piece.map_err(|_| "The connection to Kaggle was lost during the download.")?);
            while let Some(end) = rest.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = rest.drain(..=end).collect();
                let Ok(e) = serde_json::from_slice::<Value>(&line) else { continue };
                if let Some(text) = e["error"].as_str() {
                    return Err(if text.contains("no space") { "The Kaggle session's disk is full. Delete a model, then try again.".into() } else { text.to_owned() });
                }
                done |= e["status"] == "success";
                if let (Some(digest), Some(total)) = (e["digest"].as_str(), e["total"].as_u64()) {
                    layers.insert(digest.to_owned(), (e["completed"].as_u64().unwrap_or(0), total));
                }
                if let Some(d) = self.models.lock().unwrap().downloads.get_mut(model) {
                    d.state = "downloading";
                    d.completed = layers.values().map(|l| l.0).sum();
                    d.total = d.total.max(layers.values().map(|l| l.1).sum());
                }
            }
        }
        if !done { return Err("The download was cut off. Try again; it continues where it stopped.".into()) }
        self.refresh_models().await
    }
}

async fn list(State(s): S) -> Reply {
    let ready = match s.phase(Kind::Ollama) { Some(Phase::Ready) => true, Some(Phase::Starting | Phase::Stopping) => false, _ => s.other_ollama().await.is_some() };
    let mut m = s.models.lock().unwrap();
    if !ready {
        m.installed = None;
    } else if m.installed.is_none() && !m.asking {
        m.asking = true;
        let s = s.clone();
        tokio::spawn(async move {
            let _ = s.refresh_models().await;
            s.models.lock().unwrap().asking = false;
        });
    }
    let suggested: Vec<Value> = SUGGESTED.iter().map(|(name, label, gb, uncensored)| json!({"name": name, "label": label, "gb": gb, "uncensored": uncensored})).collect();
    Ok(Json(json!({"known": m.installed.is_some(), "models": m.installed.clone().unwrap_or_default(), "downloads": m.downloads, "suggested": suggested})))
}

/// Answers at once; the download continues whether or not the page stays open.
async fn add(State(s): S, Json(body): Json<Model>) -> Reply {
    let model = full_name(&body.model)?;
    if s.has(&model) { return Ok(Json(json!({"model": model}))) }
    if !s.url_file().exists() && s.other_ollama().await.is_none() {
        return Err(conflict("Connect a Kaggle session first."));
    }
    let size = s.size(&model).await?;
    let memory = s.checked.lock().unwrap().as_ref().and_then(|c| c["gpus"].as_array()).map(|g| g.iter().filter_map(|g| g["total_mib"].as_f64()).sum::<f64>() * 1.048_576e6);
    if let (Some(size), Some(memory)) = (size, memory) && memory > 0.0 && size as f64 > memory {
        return Err(invalid(&format!("{model} is {:.0} GB, but the session's GPUs have {:.0} GB together. Choose a smaller one.", size as f64 / 1e9, memory / 1e9)));
    }
    let mut m = s.models.lock().unwrap();
    if !m.downloads.get(&model).is_some_and(|d| d.state != "failed") {
        m.downloads.insert(model.clone(), Download { state: "waiting", completed: 0, total: size.unwrap_or(0), error: None, task: None });
        let (me, name) = (s.clone(), model.clone());
        let task = tokio::spawn(async move {
            let result = me.download(&name, body.allow_cpu).await;
            let mut m = me.models.lock().unwrap();
            match (result, m.downloads.get_mut(&name)) {
                (Err(e), Some(d)) => (d.state, d.error) = ("failed", Some(e)),
                _ => { m.downloads.remove(&name); }
            }
        });
        if let Some(d) = m.downloads.get_mut(&model) { d.task = Some(task.abort_handle()); }
    }
    Ok(Json(json!({"model": model})))
}

async fn cancel(State(s): S, Json(body): Json<Model>) -> Reply {
    let d = s.models.lock().unwrap().downloads.remove(&full_name(&body.model)?).ok_or_else(|| not_found("Download"))?;
    if let Some(task) = d.task { task.abort(); }
    Ok(Json(json!({})))
}

async fn remove(State(s): S, Json(body): Json<Model>) -> Reply {
    let model = full_name(&body.model)?;
    let r = s.http.delete(s.ollama("/api/delete")).json(&json!({"model": model})).send().await.map_err(no_ollama)?;
    if !r.status().is_success() { return Err(not_found("Model")) }
    let _ = s.refresh_models().await;
    Ok(Json(json!({})))
}
