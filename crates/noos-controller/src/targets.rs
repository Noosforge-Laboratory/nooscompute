//! Every place a notebook can run: the Kaggle session, Colab runtimes, this computer and rented machines.
//! One is chosen at a time. Links and tokens are handed only to the notebook kernel and never logged.
use crate::{Cluster, Jobs, Services, api::{ApiError, Reply, conflict, not_found}, platform, services::invalid};
use axum::{Json, Router, extract::{Path, Query, State}, http::StatusCode, routing::{delete, get, post}};
use chrono::{DateTime, TimeDelta, Utc};
use noos_core::{Gpu, ProviderKind, RuntimeState, reminders::{KAGGLE_SESSION_HOURS, Usage, reminders}, scheduler::selectable};
use noos_providers::probe;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, io::Write, path::PathBuf, process::Stdio, sync::{Arc, Mutex}, time::{Duration, Instant}};
use tokio::{io::{AsyncBufReadExt, AsyncWriteExt, BufReader}, process::{Child, Command}};
use uuid::Uuid;

const WATCH_FOR: TimeDelta = TimeDelta::minutes(15);
const EVERY_SECONDS: u64 = 5;

#[derive(Clone, Serialize, Deserialize)]
struct Host {
    id: Uuid,
    label: String,
    host: String,
    user: String,
    port: u16,
    key: Option<String>,
    price: Option<f64>,
    budget: Option<f64>,
    /// The machine's public keys, as first seen. Used only after the user has confirmed the fingerprint.
    known_hosts: String,
    fingerprints: Vec<String>,
    trusted: bool,
}

#[derive(Clone, Serialize, Deserialize)]
struct Save { mode: String, limit_mb: u32 }

#[derive(Clone, Serialize, Deserialize)]
struct Settings { active: String, save: Save, hosts: Vec<Host> }

impl Default for Settings {
    fn default() -> Self {
        Self { active: "kaggle".into(), save: Save { mode: "variables".into(), limit_mb: 500 }, hosts: vec![] }
    }
}

/// A Jupyter server that this controller started: here, or on a rented machine through SSH.
struct Backend { child: Child, url: String }

struct Monitor { target: String, key: String, pid: u32 }

#[derive(Clone)]
struct Reading { at: DateTime<Utc>, key: String, sample: Value }

#[derive(Default)]
struct Live {
    /// Changes when a server is replaced, which tells kernels to connect again.
    keys: HashMap<String, String>,
    readings: HashMap<String, Reading>,
    problems: HashMap<String, (Instant, String, bool)>,
    hosts: HashMap<Uuid, Value>,
    kernels: HashMap<String, (Instant, Value)>,
    save_now: HashMap<String, ()>,
    monitor: Option<Monitor>,
    stopping: bool,
    quota: Option<Value>,
    here: Option<(Instant, Value)>,
    last_use: DateTime<Utc>,
}

pub struct Targets {
    cluster: Arc<Cluster>,
    jobs: Arc<Jobs>,
    services: Arc<Services>,
    python: PathBuf,
    file: PathBuf,
    settings: Mutex<Settings>,
    live: Mutex<Live>,
    backends: tokio::sync::Mutex<HashMap<String, Backend>>,
}

type T = State<Arc<Targets>>;

pub(crate) fn routes(targets: Arc<Targets>) -> Router {
    Router::new()
        .route("/targets", get(list))
        .route("/targets/active", post(choose))
        .route("/targets/save-settings", post(save_settings))
        .route("/targets/ssh", post(add_host))
        .route("/targets/{id}", delete(remove_host))
        .route("/targets/{id}/connection", post(connection))
        .route("/targets/{id}/samples", get(samples))
        .route("/targets/{id}/watch", post(watch))
        .route("/targets/{id}/trust", post(trust))
        .route("/targets/{id}/check", post(check_host))
        .route("/targets/{id}/install", post(install_host))
        .route("/targets/{id}/price", post(set_price))
        .route("/kernels", get(kernels))
        .route("/kernels/{run}", post(kernel_report).delete(kernel_ended))
        .route("/kernels/{run}/save", post(kernel_save))
        .route("/jupyters", get(jupyters))
        .with_state(targets)
}

fn problem(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_GATEWAY, "target", message.into())
}

fn write_private(path: &PathBuf, text: &str) -> anyhow::Result<()> {
    let part = path.with_extension("part");
    let _ = fs::remove_file(&part);
    platform::private_file().create_new(true).open(&part)?.write_all(text.as_bytes())?;
    Ok(fs::rename(part, path)?)
}

/// OpenSSH reads a backslash in an option as an escape.
fn slashes(path: &std::path::Path) -> String {
    let path = path.display().to_string();
    if cfg!(windows) { path.replace('\\', "/") } else { path }
}

fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

impl Targets {
    pub fn new(cluster: Arc<Cluster>, jobs: Arc<Jobs>, services: Arc<Services>, python: PathBuf) -> anyhow::Result<Arc<Self>> {
        let file = services.config.home.join(".config/nooscompute/targets.json");
        let settings = match fs::read_to_string(&file) {
            Ok(text) => serde_json::from_str(&text)?,
            Err(_) => Settings::default(),
        };
        let targets = Arc::new(Self {
            cluster, jobs, services, python, file, settings: Mutex::new(settings), live: Mutex::default(), backends: Default::default(),
        });
        let _ = targets.jobs.machines.set(Arc::downgrade(&targets));
        Ok(targets)
    }

    fn change<R>(&self, f: impl FnOnce(&mut Settings) -> R) -> anyhow::Result<R> {
        let mut settings = self.settings.lock().unwrap();
        let result = f(&mut settings);
        write_private(&self.file, &serde_json::to_string_pretty(&*settings)?)?;
        Ok(result)
    }

    fn host(&self, id: &str) -> Result<Host, ApiError> {
        let id = id.strip_prefix("ssh:").and_then(|i| i.parse::<Uuid>().ok());
        self.settings.lock().unwrap().hosts.iter().find(|h| Some(h.id) == id).cloned().ok_or_else(|| not_found("GPU session"))
    }

    fn touch(&self) {
        self.live.lock().unwrap().last_use = Utc::now();
    }

    /// Identifies one session of a target. None: it cannot be used now.
    async fn key(&self, id: &str) -> Option<String> {
        if id == "kaggle" {
            let url = tokio::fs::read_to_string(self.services.url_file()).await.ok()?;
            return Some(Sha256::digest(url.trim()).iter().take(6).map(|b| format!("{b:02x}")).collect());
        }
        if let Some(runtime) = id.strip_prefix("colab:") {
            let r = self.cluster.store.runtime(runtime.parse().ok()?).await.ok()??;
            let account = self.cluster.store.account(r.account_id).await.ok()??;
            return (r.state.is_live() && selectable(r.provider, account.is_compute).is_ok()).then(|| runtime.to_owned());
        }
        if id.starts_with("ssh:") && !self.host(id).ok()?.trusted { return None }
        let mut backends = self.backends.lock().await;
        let ended = backends.get_mut(id).is_some_and(|b| !matches!(b.child.try_wait(), Ok(None)));
        if ended { backends.remove(id); }
        let mut live = self.live.lock().unwrap();
        if ended { live.keys.remove(id); }
        Some(live.keys.entry(id.to_owned()).or_insert_with(|| Uuid::new_v4().simple().to_string()).clone())
    }

    // Rented machines

    fn ssh(&self, h: &Host) -> anyhow::Result<Command> {
        let known = self.file.with_file_name(format!("known-host-{}", h.id));
        write_private(&known, &h.known_hosts)?;
        let mut c = Command::new("ssh");
        c.args(["-p", &h.port.to_string(), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "GlobalKnownHostsFile=/dev/null",
                "-o", &format!("UserKnownHostsFile=\"{}\"", slashes(&known)), "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=4", "-o", "ExitOnForwardFailure=yes", "-o", "ForwardAgent=no"]);
        if let Some(key) = &h.key { c.args(["-i", key, "-o", "IdentitiesOnly=yes"]); }
        c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        platform::own_group(&mut c);
        Ok(c)
    }

    /// Runs a fixed POSIX shell script there, whatever the user's login shell is.
    async fn remote(&self, h: &Host, script: &str, input: &str, limit: u64) -> Result<String, ApiError> {
        let mut child = self.ssh(h)?.arg("--").arg(format!("{}@{}", h.user, h.host)).arg(format!("sh -c '{script}'"))
            .spawn().map_err(|_| problem("The ssh program could not be started."))?;
        let mut stdin = child.stdin.take().expect("piped");
        let input = input.to_owned();
        tokio::spawn(async move { let _ = stdin.write_all(input.as_bytes()).await; });
        let out = tokio::time::timeout(Duration::from_secs(limit), child.wait_with_output()).await
            .map_err(|_| problem(format!("{} did not answer in time.", h.label)))?.map_err(anyhow::Error::from)?;
        if !out.status.success() {
            return Err(problem(ssh_error(h, &String::from_utf8_lossy(&out.stderr))));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    async fn check(&self, h: &Host) -> Result<(), ApiError> {
        let code = format!("{}\nimport importlib.util as u, json, sys\nprint('NOOS_SETUP ' + json.dumps({{'python': sys.version.split()[0], \
            'missing': [m for m in ('jupyter_server', 'ipykernel') if not u.find_spec(m)], 'torch': bool(u.find_spec('torch'))}}))\n", probe::CODE);
        let out = self.remote(h, &format!("{PYTHON}; exec \"$P\" -"), &code, 60).await;
        let state = match &out {
            Ok(text) => {
                let host = probe::parse(text).map_err(|e| problem(e.to_string()))?;
                let setup: Value = text.lines().find_map(|l| l.strip_prefix("NOOS_SETUP ")).and_then(|l| serde_json::from_str(l).ok()).unwrap_or_default();
                json!({"at": Utc::now(), "host": host, "setup": setup})
            }
            Err(e) => json!({"at": Utc::now(), "error": e.2}),
        };
        self.live.lock().unwrap().hosts.insert(h.id, state);
        out.map(drop)
    }

    // For training jobs

    pub(crate) fn knows(&self, id: &str) -> bool {
        self.host(id).is_ok_and(|h| h.trusted)
    }

    pub(crate) fn gpus(&self, id: &str) -> Vec<Gpu> {
        let Ok(h) = self.host(id) else { return vec![] };
        self.live.lock().unwrap().hosts.get(&h.id).and_then(|v| serde_json::from_value(v["host"]["gpus"].clone()).ok()).unwrap_or_default()
    }

    /// Looks at the wanted machine, or at the only one there is. Returns its id, name and GPUs, or why it cannot be used.
    pub(crate) async fn ready_for_jobs(&self, wanted: Option<&str>) -> Result<(String, String, Vec<Gpu>), String> {
        let hosts: Vec<Host> = self.settings.lock().unwrap().hosts.iter().filter(|h| h.trusted).cloned().collect();
        if hosts.is_empty() { return Err("Add a rented machine on the GPUs page and confirm its fingerprint first.".into()) }
        let names = || hosts.iter().map(|h| h.label.as_str()).collect::<Vec<_>>().join(", ");
        let found: Vec<&Host> = hosts.iter().filter(|h| wanted.is_none_or(|w| w == h.label || w == format!("ssh:{}", h.id))).collect();
        let h = match (found.as_slice(), wanted) {
            ([one], _) => *one,
            ([], _) => return Err(format!("There is no rented machine with that name. Known: {}.", names())),
            (_, None) => return Err(format!("Say which machine with machine=\"...\". Known: {}.", names())),
            _ => return Err("Several rented machines have that name. Use the machine's id.".into()),
        };
        self.check(h).await.map_err(|e| e.2)?;
        let torch = self.live.lock().unwrap().hosts.get(&h.id).is_some_and(|v| v["setup"]["torch"] == true);
        if !torch { return Err(format!("PyTorch is missing on {}. Install it there first.", h.label)) }
        let id = format!("ssh:{}", h.id);
        let gpus = self.gpus(&id);
        Ok((id, h.label.clone(), gpus))
    }

    /// Runs a program with that machine's Python. It travels over standard input, so it does not show up in the process list.
    pub(crate) async fn python(&self, id: &str, code: &str, limit: u64) -> anyhow::Result<String> {
        let h = self.host(id).map_err(|e| anyhow::anyhow!(e.2))?;
        self.remote(&h, &format!("{PYTHON}; exec \"$P\" -"), code, limit).await.map_err(|e| anyhow::anyhow!(e.2))
    }

    // Servers

    async fn serve(&self, id: &str) -> Result<String, ApiError> {
        self.key(id).await.ok_or_else(|| conflict("Confirm this machine's fingerprint first."))?;
        let mut backends = self.backends.lock().await;
        if let Some(b) = backends.get(id) { return Ok(b.url.clone()) }
        // `stop_all` may have emptied the list while this waited; nothing would stop a server started now.
        if self.live.lock().unwrap().stopping { return Err(conflict("NoosCompute is stopping.")) }
        let (port, token) = (free_port().map_err(anyhow::Error::from)?, Uuid::new_v4().simple().to_string());
        let mut child = if id == "local" {
            platform::own_group(Command::new(&self.python)
                .args(["-m", "jupyter_server", "--no-browser", "--ServerApp.ip=127.0.0.1", &format!("--ServerApp.port={port}"), "--ServerApp.port_retries=0"])
                .arg(format!("--ServerApp.root_dir={}", self.services.config.home.display()))
                .env("JUPYTER_TOKEN", &token).env("PYTHONUTF8", "1").env(platform::HOME, &self.services.config.home)
                .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true))
                .spawn().map_err(|_| problem(format!("Python for local training is missing. Run {}.", platform::SETUP)))?
        } else {
            let h = self.host(id)?;
            // Below the ports that Linux gives to outgoing connections, so it is hardly ever taken.
            let there = 20_000 + (Uuid::new_v4().as_u128() % 12_000) as u16;
            // The server stops when the SSH connection, and with it standard input, ends; by force if it does not
            // listen. When the server ends by itself, so does the connection.
            let script = format!("read -r T; {PYTHON}; exec 3<&0; export JUPYTER_TOKEN=\"$T\"; \"$P\" -m jupyter_server --no-browser --ServerApp.ip=127.0.0.1 \
                --ServerApp.port={there} --ServerApp.port_retries=0 --ServerApp.allow_root=True --ServerApp.root_dir=\"$HOME\" >/dev/null 2>&1 3<&- & S=$!; \
                {{ cat <&3; kill $S; for i in 1 2 3 4 5 6 7 8 9 10; do sleep 1; kill -0 $S || exit; done; kill -9 $S; }} >/dev/null 2>&1 & exec 3<&-; wait $S");
            let mut child = self.ssh(&h)?.args(["-L", &format!("127.0.0.1:{port}:127.0.0.1:{there}"), "--"]).arg(format!("{}@{}", h.user, h.host))
                .arg(format!("sh -c '{script}'")).stdout(Stdio::null()).spawn().map_err(|_| problem("The ssh program could not be started."))?;
            child.stdin.as_mut().expect("piped").write_all(format!("{token}\n").as_bytes()).await.map_err(anyhow::Error::from)?;
            child
        };
        let base = format!("http://127.0.0.1:{port}");
        let began = Instant::now();
        loop {
            let r = self.services.http.get(format!("{base}/api/status")).header("Authorization", format!("token {token}")).timeout(Duration::from_secs(3)).send().await;
            if r.is_ok_and(|r| r.status().is_success()) { break }
            if !matches!(child.try_wait(), Ok(None)) || began.elapsed() > Duration::from_secs(60) {
                let mut text = String::new();
                if let Some(e) = &mut child.stderr && id != "local" {
                    let _ = tokio::time::timeout(Duration::from_secs(1), tokio::io::AsyncReadExt::read_to_string(e, &mut text)).await;
                }
                return Err(problem(match id.starts_with("ssh:") {
                    true => ssh_error(&self.host(id)?, &text),
                    false => "Jupyter did not start on this computer.".into(),
                }));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        if let Some(mut e) = child.stderr.take() {
            tokio::spawn(async move { let _ = tokio::io::copy(&mut e, &mut tokio::io::sink()).await; });
        }
        let url = format!("{base}/?token={token}");
        backends.insert(id.to_owned(), Backend { child, url: url.clone() });
        Ok(url)
    }

    pub async fn stop_all(&self) {
        let monitor = { let mut live = self.live.lock().unwrap(); live.stopping = true; live.monitor.take() };
        if let Some(m) = monitor { platform::terminate(m.pid).await; }
        let mut backends = self.backends.lock().await;
        for (id, mut b) in backends.drain() {
            self.live.lock().unwrap().keys.remove(&id);
            // Closing standard input ends the remote server; a local one is asked, so that its kernels end too.
            drop(b.child.stdin.take());
            if id == "local" { let _ = self.services.http.post(b.url.replacen("/?", "/api/shutdown?", 1)).timeout(Duration::from_secs(3)).send().await; }
            if tokio::time::timeout(Duration::from_secs(8), b.child.wait()).await.is_err() && let Some(pid) = b.child.id() { platform::kill_group(pid).await; }
        }
    }

    async fn access(&self, id: &str, renew: bool) -> Result<Value, ApiError> {
        if id == "kaggle" {
            let url = tokio::fs::read_to_string(self.services.url_file()).await.map_err(|_| conflict("Connect a Kaggle session first."))?;
            return Ok(json!({"url": url.trim(), "headers": {}, "query": {}}));
        }
        if let Some(runtime) = id.strip_prefix("colab:") {
            let missing = || conflict("This Colab runtime is not available.");
            let runtime = runtime.parse().map_err(|_| missing())?;
            let r = self.cluster.store.runtime(runtime).await?.ok_or_else(missing)?;
            let account = self.cluster.store.account(r.account_id).await?.ok_or_else(missing)?;
            selectable(r.provider, account.is_compute).map_err(|e| conflict(&e.to_string()))?;
            if renew || self.cluster.jupyter(runtime).is_none() { self.cluster.refresh(r.account_id).await; }
            let jupyter = self.cluster.jupyter(runtime).ok_or_else(missing)?;
            let (url, token) = jupyter.access();
            return Ok(json!({
                "url": url, "query": {"authuser": "0", "colab-runtime-proxy-token": token},
                "headers": {"Authorization": format!("token {token}"), "X-Colab-Runtime-Proxy-Token": token, "X-Colab-Client-Agent": "nooscompute"},
            }));
        }
        if id != "local" { self.host(id)?; }
        Ok(json!({"url": self.serve(id).await?, "headers": {}, "query": {}}))
    }

    // Watching

    /// Reads the chosen session's GPUs while it is in use. Colab runtimes have their own telemetry.
    pub async fn run(self: Arc<Self>) {
        if self.services.url_file().exists() {
            let services = self.services.clone();
            tokio::spawn(async move { let _ = services.check_session().await; });
        }
        let mut quota_at: Option<Instant> = None;
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if quota_at.is_none_or(|t| t.elapsed() > Duration::from_secs(300)) {
                quota_at = Some(Instant::now());
                let me = self.clone();
                tokio::spawn(async move {
                    if let Ok(q) = me.jobs.kaggle.whoami().await { me.live.lock().unwrap().quota = Some(json!(q)); }
                    let _ = me.cluster.store.prune_samples(Utc::now() - TimeDelta::days(7)).await;
                });
            }
            if let Err(e) = self.watch_active().await { tracing::warn!("watching failed: {}", e.2); }
        }
    }

    async fn watch_active(self: &Arc<Self>) -> Result<(), ApiError> {
        let id = self.settings.lock().unwrap().active.clone();
        let key = if id.starts_with("colab:") { None } else { self.key(&id).await };
        let started = matches!(id.as_str(), "kaggle") || self.backends.lock().await.contains_key(&id);
        let stop = {
            let mut live = self.live.lock().unwrap();
            live.kernels.retain(|_, (t, _)| t.elapsed() < Duration::from_secs(60));
            let used = live.last_use.max(*self.services.last_use.lock().unwrap());
            let recent = Utc::now() - used < WATCH_FOR || live.kernels.values().any(|(_, k)| k["busy"] == true);
            let failed = live.problems.get(&id).is_some_and(|(at, k, lost)| Some(k) == key.as_ref() && (*lost || at.elapsed() < Duration::from_secs(30)));
            let wanted = !live.stopping && started && key.is_some() && recent && !failed;
            match &live.monitor {
                Some(m) if wanted && m.target == id && Some(&m.key) == key.as_ref() => return Ok(()),
                None if !wanted => return Ok(()),
                Some(_) => live.monitor.take(),
                None => None,
            }
        };
        if let Some(m) = stop {
            platform::terminate(m.pid).await;
            return Ok(()); // The next round starts another one if needed.
        }
        let Some(key) = key else { return Ok(()) };
        let mut request = self.access(&id, false).await?;
        request["name"] = json!(self.label(&id));
        request["probe"] = json!(probe::CODE);
        request["every"] = json!(EVERY_SECONDS);
        let mut child = self.services.command("monitor").stdin(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(anyhow::Error::from)?;
        let mut stdin = child.stdin.take().expect("piped");
        stdin.write_all(format!("{request}\n").as_bytes()).await.map_err(anyhow::Error::from)?;
        let pid = child.id().unwrap_or(0);
        self.live.lock().unwrap().monitor = Some(Monitor { target: id.clone(), key: key.clone(), pid });
        let (me, mut lines) = (self.clone(), BufReader::new(child.stdout.take().expect("piped")).lines());
        tokio::spawn(async move {
            let _stdin = stdin; // It stops when this closes, also if the controller is killed.
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(mut v) = serde_json::from_str::<Value>(&line) else { continue };
                let at = Utc::now();
                if v["sample"].is_object() {
                    let mut sample = v["sample"].take();
                    sample["at"] = json!(at);
                    let _ = me.cluster.store.add_target_sample(&id, at, &sample).await;
                    let mut live = me.live.lock().unwrap();
                    live.problems.remove(&id);
                    live.readings.insert(id.clone(), Reading { at, key: key.clone(), sample });
                } else {
                    let mut live = me.live.lock().unwrap();
                    live.problems.insert(id.clone(), (Instant::now(), key.clone(), v["lost"] == true));
                }
            }
            let _ = child.wait().await;
            let mut live = me.live.lock().unwrap();
            if live.monitor.as_ref().is_some_and(|m| m.pid == pid) { live.monitor = None; }
        });
        Ok(())
    }

    fn label(&self, id: &str) -> String {
        match id {
            "kaggle" => "Kaggle".into(),
            "local" => "This computer".into(),
            _ => self.host(id).map(|h| h.label).unwrap_or_else(|_| "Colab".into()),
        }
    }

    async fn here(&self) -> Value {
        if let Some((at, v)) = &self.live.lock().unwrap().here && at.elapsed() < Duration::from_secs(60) { return v.clone() }
        // On Windows "python3" is often only a link to the Microsoft Store.
        let python = if cfg!(windows) { self.python.to_string_lossy() } else { "python3".into() };
        let host = output(&python, &["-c", probe::CODE]).await.and_then(|t| probe::parse(&t).ok());
        let others: Vec<String> = if cfg!(windows) {
            output("powershell", &["-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"]).await.unwrap_or_default().lines()
                .map(|l| l.trim().to_owned()).filter(|l| !l.is_empty() && !l.contains("NVIDIA")).collect()
        } else {
            output("lspci", &[]).await.unwrap_or_default().lines()
                .filter(|l| ["VGA", "3D controller", "Display controller"].iter().any(|k| l.contains(k)) && !l.contains("NVIDIA"))
                .filter_map(|l| l.split(": ").nth(1).map(|n| n.split(" (rev").next().unwrap_or(n).to_owned())).collect()
        };
        let v = json!({"host": host, "others": others});
        self.live.lock().unwrap().here = Some((Instant::now(), v.clone()));
        v
    }

    async fn all(&self) -> Result<Vec<Value>, ApiError> {
        let mut found = vec![];
        let here = self.here().await;
        let checked = self.services.checked.lock().unwrap().clone();
        let saved = self.services.url_file().exists();
        let quota = self.live.lock().unwrap().quota.clone();
        let lost = saved && checked.as_ref().is_some_and(|c| c["ok"] == false);
        let gpus = checked.as_ref().and_then(|c| c["gpus"].as_array()).map(|g| g.iter().enumerate().map(|(i, g)| {
            json!({"index": i, "name": g["name"], "memory_used_mib": g["used_mib"], "memory_total_mib": g["total_mib"]})
        }).collect::<Vec<_>>()).unwrap_or_default();
        found.push(json!({"id": "kaggle", "kind": "kaggle", "label": "Kaggle", "account": quota.as_ref().map(|q| q["user"].clone()),
            "state": if !saved { "not connected" } else if lost { "lost" } else if checked.is_some() { "ready" } else { "not checked" },
            "note": checked.as_ref().and_then(|c| c["error"].as_str()), "selectable": saved, "gpus": if saved { gpus } else { vec![] }}));

        let (accounts, latest) = (self.cluster.store.accounts().await?, self.cluster.store.latest_samples().await?);
        for r in self.cluster.store.runtimes().await?.iter().filter(|r| r.state.is_live()) {
            let Some(a) = accounts.iter().find(|a| a.id == r.account_id) else { continue };
            let rule = selectable(r.provider, a.is_compute);
            let sample = latest.iter().find(|s| s.runtime_id == r.id);
            found.push(json!({"id": format!("colab:{}", r.id), "kind": "colab", "label": format!("Colab {}", if r.accelerator == "NONE" { "CPU" } else { &r.accelerator }),
                "account": a.label, "state": match r.state { RuntimeState::Connected => "ready", RuntimeState::Degraded => "lost", s => s.as_str() },
                "note": rule.as_ref().err().map(|e| e.to_string()).or(r.error.clone()), "selectable": rule.is_ok() && r.state == RuntimeState::Connected,
                "gpus": sample.map(|s| json!(s.host.gpus)).unwrap_or(json!([{"index": 0, "name": r.accelerator}])),
                "sample": sample, "paid_units": a.paid_units}));
        }

        found.push(json!({"id": "local", "kind": "local", "label": "This computer", "account": null, "state": "ready", "selectable": self.python.exists(),
            "gpus": here["host"]["gpus"].as_array().cloned().unwrap_or_default(), "cpu_cores": here["host"]["cpu_cores"], "other_gpus": here["others"],
            "note": (!self.python.exists()).then(|| format!("Run {} to train on this computer.", platform::SETUP))}));

        let hosts = self.settings.lock().unwrap().hosts.clone();
        for h in hosts {
            let known = self.live.lock().unwrap().hosts.get(&h.id).cloned().unwrap_or_default();
            let missing = known["setup"]["missing"].as_array().is_some_and(|m| !m.is_empty());
            let state = if !h.trusted { "untrusted" } else if known["error"].is_string() { "lost" } else if known.is_null() { "not checked" } else if missing { "needs setup" } else { "ready" };
            found.push(json!({"id": format!("ssh:{}", h.id), "kind": "ssh", "label": h.label, "account": format!("{}@{}:{}", h.user, h.host, h.port), "state": state,
                "note": known["error"], "selectable": state == "ready", "gpus": known["host"]["gpus"].as_array().cloned().unwrap_or_default(),
                "fingerprints": (!h.trusted).then_some(h.fingerprints), "torch": known["setup"]["torch"], "price": h.price, "budget": h.budget}));
        }

        for t in &mut found {
            let id = t["id"].as_str().unwrap_or_default().to_owned();
            let key = if id.starts_with("colab:") { None } else { self.key(&id).await };
            let (reading, watched_lost) = {
                let live = self.live.lock().unwrap();
                (live.readings.get(&id).filter(|r| Some(&r.key) == key.as_ref()).cloned(),
                 live.problems.get(&id).is_some_and(|(_, k, lost)| *lost && Some(k) == key.as_ref()))
            };
            let (at, sample) = match reading {
                Some(r) => (Some(r.at), r.sample),
                None => (t["sample"]["at"].as_str().and_then(|s| s.parse().ok()), t["sample"].take()),
            };
            t.as_object_mut().expect("object").remove("sample");
            let age = at.map(|at| (Utc::now() - at).as_seconds_f64());
            if sample["gpus"].as_array().is_some_and(|g| !g.is_empty()) { t["gpus"] = sample["gpus"].clone(); }
            if watched_lost { t["state"] = json!("lost"); }
            let is_lost = t["state"] == "lost";
            let hours = sample["session_s"].as_f64().zip(age).map(|(s, a)| (s + a) / 3600.0);
            let left = quota.as_ref().and_then(|q| Some(q["gpu_hours_total"].as_f64()? - q["gpu_hours_used"].as_f64()?));
            let kind: ProviderKind = match t["kind"].as_str() { Some("kaggle") => ProviderKind::Kaggle, Some("colab") => ProviderKind::Colab, Some("ssh") => ProviderKind::Ssh, _ => ProviderKind::LocalCpu };
            let usage = Usage { session_hours: hours, quota_left_hours: left.filter(|_| saved && kind == ProviderKind::Kaggle),
                price_per_hour: t["price"].as_f64(), budget: t["budget"].as_f64(), lost: is_lost };
            t["sampled_at"] = json!(at);
            t["live"] = json!(age.is_some_and(|a| a < 25.0) && !is_lost);
            t["cpu_pct"] = sample["cpu_pct"].clone();
            t["session_hours"] = json!(hours);
            t["session_limit_hours"] = json!((kind == ProviderKind::Kaggle).then_some(KAGGLE_SESSION_HOURS));
            t["cost"] = json!(usage.cost());
            t["reminders"] = json!(reminders(kind, &usage));
        }
        Ok(found)
    }
}

async fn output(program: &str, args: &[&str]) -> Option<String> {
    let mut c = Command::new(program);
    c.args(args).stdin(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(10), c.output()).await.ok()?.ok()?;
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

const PYTHON: &str = "P=\"$HOME/.nooscompute/env/bin/python\"; [ -x \"$P\" ] || P=python3";

/// What ssh said, without the path of the user's key.
fn ssh_error(h: &Host, text: &str) -> String {
    let text = h.key.as_ref().map_or(text.to_owned(), |k| text.replace(k.as_str(), "(your key)"));
    if text.contains("Host key verification failed") || text.contains("HOST IDENTIFICATION HAS CHANGED") {
        return format!("{} now shows a different fingerprint, so NoosCompute did not connect. If you rebuilt the machine, remove it here and add it again.", h.label);
    }
    let last = text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("the connection ended");
    format!("{}: {}", h.label, last.trim().chars().take(300).collect::<String>())
}

async fn list(State(t): T) -> Reply {
    let targets = t.all().await?;
    let (active, save) = { let s = t.settings.lock().unwrap(); (s.active.clone(), s.save.clone()) };
    let live = t.live.lock().unwrap();
    Ok(Json(json!({"active": active, "save": save, "targets": targets, "quota": live.quota, "watching": live.monitor.as_ref().map(|m| &m.target)})))
}

#[derive(Deserialize)]
struct Choose { id: String }

async fn choose(State(t): T, Json(body): Json<Choose>) -> Reply {
    let all = t.all().await?;
    let found = all.iter().find(|x| x["id"] == body.id.as_str()).ok_or_else(|| not_found("GPU session"))?;
    if found["selectable"] != true {
        return Err(conflict(found["note"].as_str().unwrap_or("This session is not ready.")));
    }
    t.change(|s| s.active = body.id)?;
    t.touch();
    list(State(t)).await
}

async fn save_settings(State(t): T, Json(body): Json<Save>) -> Reply {
    if !["off", "cells", "variables"].contains(&body.mode.as_str()) || ![200, 500, 2000].contains(&body.limit_mb) {
        return Err(invalid("Unknown setting."));
    }
    t.change(|s| s.save = body)?;
    list(State(t)).await
}

#[derive(Deserialize)]
struct Renew { #[serde(default)] renew: bool }

async fn connection(State(t): T, Path(id): Path<String>, Json(body): Json<Renew>) -> Reply {
    t.touch();
    Ok(Json(t.access(&id, body.renew).await?))
}

async fn watch(State(t): T, Path(id): Path<String>) -> Reply {
    t.live.lock().unwrap().problems.remove(&id);
    t.touch();
    Ok(Json(json!({})))
}

#[derive(Deserialize)]
struct Window { minutes: Option<i64> }

async fn samples(State(t): T, Path(id): Path<String>, Query(w): Query<Window>) -> Reply {
    let since = Utc::now() - TimeDelta::minutes(w.minutes.unwrap_or(30).clamp(1, 24 * 60));
    if let Some(runtime) = id.strip_prefix("colab:") {
        let runtime = runtime.parse().map_err(|_| not_found("GPU session"))?;
        return Ok(Json(json!(t.cluster.store.samples_since(runtime, since).await?)));
    }
    Ok(Json(json!(t.cluster.store.target_samples_since(&id, since).await?)))
}

#[derive(Deserialize)]
struct NewHost {
    label: String,
    host: String,
    user: String,
    port: Option<u16>,
    key: Option<String>,
    price: Option<f64>,
    budget: Option<f64>,
}

fn amount(v: Option<f64>) -> Result<Option<f64>, ApiError> {
    match v {
        Some(x) if !x.is_finite() || !(0.0..1e6).contains(&x) => Err(invalid("Prices must be positive numbers.")),
        v => Ok(v.filter(|x| *x > 0.0)),
    }
}

async fn add_host(State(t): T, Json(b): Json<NewHost>) -> Reply {
    let plain = |s: &str, extra: &str| !s.is_empty() && !s.starts_with('-') && s.len() < 200 && s.chars().all(|c| c.is_ascii_alphanumeric() || extra.contains(c));
    let (host, user, port) = (b.host.trim().to_owned(), b.user.trim().to_owned(), b.port.unwrap_or(22));
    if !plain(&host, ".-:") || !plain(&user, "._-") {
        return Err(invalid("Enter the machine's address and user name, without \"ssh\" or options."));
    }
    let key = b.key.map(|k| k.trim().to_owned()).filter(|k| !k.is_empty())
        .map(|k| k.strip_prefix("~/").map(|r| t.services.config.home.join(r).display().to_string()).unwrap_or(k));
    if key.as_ref().is_some_and(|k| !PathBuf::from(k).is_absolute() || !PathBuf::from(k).is_file()) {
        return Err(invalid("That key file does not exist on this computer."));
    }
    let (price, budget) = (amount(b.price)?, amount(b.budget)?);
    let scan = Command::new("ssh-keyscan").args(["-T", "10", "-p", &port.to_string(), "--", &host]).stdin(Stdio::null()).output().await
        .map_err(|_| problem("The ssh-keyscan program is missing. Install openssh-client."))?;
    let known_hosts: String = String::from_utf8_lossy(&scan.stdout).lines().filter(|l| !l.starts_with('#') && !l.is_empty()).map(|l| format!("{l}\n")).collect();
    if known_hosts.is_empty() {
        return Err(problem(format!("No SSH server answered at {host} port {port}.")));
    }
    let mut child = Command::new("ssh-keygen").args(["-l", "-f", "-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(anyhow::Error::from)?;
    child.stdin.take().expect("piped").write_all(known_hosts.as_bytes()).await.map_err(anyhow::Error::from)?;
    let out = child.wait_with_output().await.map_err(anyhow::Error::from)?;
    let fingerprints: Vec<String> = String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| {
        let parts: Vec<&str> = l.split_whitespace().collect();
        Some(format!("{} {}", parts.get(1)?, parts.last()?))
    }).collect();
    let label = match b.label.trim() { "" => host.clone(), l => l.chars().take(60).collect() };
    t.change(|s| s.hosts.push(Host { id: Uuid::new_v4(), label, host, user, port, key, price, budget, known_hosts, fingerprints, trusted: false }))?;
    list(State(t)).await
}

async fn trust(State(t): T, Path(id): Path<String>) -> Reply {
    let mut h = t.host(&id)?;
    h.trusted = true;
    t.change(|s| s.hosts.iter_mut().filter(|x| x.id == h.id).for_each(|x| x.trusted = true))?;
    let _ = t.check(&h).await; // The result, good or bad, is in the list.
    list(State(t)).await
}

fn trusted(t: &Targets, id: &str) -> Result<Host, ApiError> {
    Some(t.host(id)?).filter(|h| h.trusted).ok_or_else(|| conflict("Confirm this machine's fingerprint first."))
}

async fn check_host(State(t): T, Path(id): Path<String>) -> Reply {
    let _ = t.check(&trusted(&t, &id)?).await;
    t.live.lock().unwrap().problems.remove(&id);
    list(State(t)).await
}

async fn install_host(State(t): T, Path(id): Path<String>) -> Reply {
    let h = trusted(&t, &id)?;
    t.remote(&h, "python3 -m venv --system-site-packages \"$HOME/.nooscompute/env\" && \"$HOME/.nooscompute/env/bin/python\" -m pip install -q jupyter_server ipykernel 1>&2", "", 600).await?;
    let _ = t.check(&h).await;
    list(State(t)).await
}

#[derive(Deserialize)]
struct Price { price: Option<f64>, budget: Option<f64> }

async fn set_price(State(t): T, Path(id): Path<String>, Json(b): Json<Price>) -> Reply {
    let h = t.host(&id)?;
    let (price, budget) = (amount(b.price)?, amount(b.budget)?);
    t.change(|s| s.hosts.iter_mut().filter(|x| x.id == h.id).for_each(|x| (x.price, x.budget) = (price, budget)))?;
    list(State(t)).await
}

async fn remove_host(State(t): T, Path(id): Path<String>) -> Reply {
    let h = t.host(&id)?;
    if t.jobs.busy_machine(&id).await? {
        return Err(conflict("A training job is running on this machine. Cancel it first, or wait for it to end."));
    }
    t.backends.lock().await.remove(&id);
    t.live.lock().unwrap().keys.remove(&id);
    let _ = fs::remove_file(t.file.with_file_name(format!("known-host-{}", h.id)));
    t.change(|s| {
        s.hosts.retain(|x| x.id != h.id);
        if s.active == id { s.active = "kaggle".into(); }
    })?;
    list(State(t)).await
}

async fn kernels(State(t): T) -> Reply {
    let live = t.live.lock().unwrap();
    let found: Vec<Value> = live.kernels.iter().filter(|(_, (at, _))| at.elapsed() < Duration::from_secs(20))
        .map(|(run, (_, v))| { let mut v = v.clone(); v["run"] = json!(run); v }).collect();
    Ok(Json(json!(found)))
}

/// Every few seconds from each notebook kernel. Answers with what the user chose.
async fn kernel_report(State(t): T, Path(run): Path<String>, Json(body): Json<Value>) -> Reply {
    let active = t.settings.lock().unwrap().active.clone();
    let kind = active.split(':').next().unwrap_or_default().to_owned();
    let key = t.key(&active).await;
    let label = match t.all().await { Ok(all) if kind == "colab" => all.iter().find(|x| x["id"] == active.as_str()).and_then(|x| x["label"].as_str().map(String::from)), _ => None }
        .unwrap_or_else(|| t.label(&active));
    let save = t.settings.lock().unwrap().save.clone();
    let mut live = t.live.lock().unwrap();
    if body["busy"] == true { live.last_use = Utc::now(); }
    let command = live.save_now.remove(&run).map(|_| "save");
    live.kernels.insert(run, (Instant::now(), body));
    Ok(Json(json!({"active": {"id": active, "kind": kind, "label": label, "key": key}, "save": save, "command": command})))
}

async fn kernel_ended(State(t): T, Path(run): Path<String>) -> Reply {
    t.live.lock().unwrap().kernels.remove(&run);
    Ok(Json(json!({})))
}

async fn kernel_save(State(t): T, Path(run): Path<String>) -> Reply {
    let mut live = t.live.lock().unwrap();
    if !live.kernels.contains_key(&run) { return Err(not_found("Notebook")) }
    live.save_now.insert(run, ());
    Ok(Json(json!({})))
}

/// Other Jupyter servers of this user. Their tokens are not passed on.
async fn jupyters(State(t): T) -> Reply {
    let own: Vec<String> = t.backends.lock().await.values().map(|b| b.url.split("/?").next().unwrap_or_default().to_owned())
        .chain([format!("http://127.0.0.1:{}", t.services.config.jupyter_port)]).collect();
    let mut dirs = vec![t.services.config.home.join(if cfg!(windows) { "AppData/Roaming/jupyter/runtime" } else { ".local/share/jupyter/runtime" })];
    dirs.extend(fs::read_dir(t.services.config.home.join("snap/jupyterlab-desktop")).into_iter().flatten().flatten().map(|d| d.path().join(".local/share/jupyter/runtime")));
    let found = dirs.iter().flat_map(|d| fs::read_dir(d).into_iter().flatten().flatten())
        .filter(|f| { let n = f.file_name(); let n = n.to_string_lossy(); n.starts_with("jpserver-") && n.ends_with(".json") })
        .filter_map(|f| serde_json::from_str::<Value>(&fs::read_to_string(f.path()).ok()?).ok())
        .filter(|v| v["pid"].as_u64().is_some_and(|p| platform::alive(p)))
        .filter_map(|v| {
            let url = format!("http://127.0.0.1:{}", v["port"].as_u64()?);
            (!own.contains(&url)).then(|| json!({"url": url, "folder": v["root_dir"]}))
        });
    let mut answers: Vec<Value> = found.collect();
    answers.sort_by_key(|v| v["url"].to_string());
    answers.dedup();
    Ok(Json(json!(answers)))
}
