use crate::{Cluster, Jobs, Services, Targets, cluster::PendingLogin, jobs::JobError};
use axum::{
    body::Body,
    Json, Router,
    extract::{DefaultBodyLimit, Path, Query, Request, State, WebSocketUpgrade, ws::{Message, WebSocket}},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use chrono::{TimeDelta, Utc};
use noos_core::*;
use noos_providers::bridge::BridgeError;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::broadcast::error::RecvError;
use tower_http::services::{ServeDir, ServeFile};
use uuid::Uuid;

type App = State<Arc<Cluster>>;
pub(crate) type Reply = Result<Json<Value>, ApiError>;

pub(crate) struct ApiError(pub StatusCode, pub &'static str, pub String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": {"kind": self.1, "message": self.2}}))).into_response()
    }
}
impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        tracing::error!("request failed: {e:#}");
        Self(StatusCode::INTERNAL_SERVER_ERROR, "internal", "Internal controller error; see its log.".into())
    }
}
impl From<BridgeError> for ApiError {
    fn from(e: BridgeError) -> Self {
        Self(StatusCode::BAD_GATEWAY, "colab", e.message)
    }
}
impl From<JobError> for ApiError {
    fn from(e: JobError) -> Self {
        match e {
            JobError::Invalid(m) => Self(StatusCode::BAD_REQUEST, "invalid", m),
            JobError::Conflict(m) => conflict(&m),
            JobError::NotFound(what) => not_found(what),
            JobError::Internal(e) => e.into(),
        }
    }
}
pub(crate) fn conflict(message: &str) -> ApiError {
    ApiError(StatusCode::CONFLICT, "conflict", message.into())
}
pub(crate) fn not_found(what: &str) -> ApiError {
    ApiError(StatusCode::NOT_FOUND, "not_found", format!("{what} not found."))
}

#[derive(Clone)]
struct Guard {
    token: Arc<str>,
    hosts: Arc<[String]>,
}

/// Blocks DNS rebinding (Host), other websites (Origin) and other local users (token).
async fn guard(State(g): State<Guard>, request: Request, next: Next) -> Response {
    match check(&g, &request) {
        Ok(()) => next.run(request).await,
        Err(e) => e.into_response(),
    }
}

fn check(g: &Guard, request: &Request) -> Result<(), ApiError> {
    let text = |name| request.headers().get(name).and_then(|v| v.to_str().ok());
    let allowed = |host: &str| g.hosts.iter().any(|h| h == host);
    let host_ok = text(header::HOST).is_some_and(allowed);
    let origin_ok = text(header::ORIGIN).is_none_or(|o| o.strip_prefix("http://").is_some_and(allowed));
    if !host_ok || !origin_ok {
        return Err(ApiError(StatusCode::FORBIDDEN, "forbidden", "Request origin is not allowed.".into()));
    }
    let path = request.uri().path();
    if !path.starts_with("/api/") || path == "/api/v1/health" {
        return Ok(());
    }
    let bearer = text(header::AUTHORIZATION).and_then(|v| v.strip_prefix("Bearer "));
    // Browsers cannot set headers on a WebSocket, so that one route takes a query token.
    let query = (path == "/api/v1/events")
        .then(|| request.uri().query().and_then(|q| q.split('&').find_map(|p| p.strip_prefix("token="))))
        .flatten();
    if bearer.or(query) != Some(&*g.token) {
        return Err(ApiError(StatusCode::UNAUTHORIZED, "unauthorized", "Missing or wrong API token.".into()));
    }
    Ok(())
}

pub fn router(cluster: Arc<Cluster>, jobs: Arc<Jobs>, services: Arc<Services>, targets: Arc<Targets>, token: &str, port: u16, dashboard: PathBuf) -> Router {
    let api = Router::new()
        .route("/health", get(async || Json(json!({"ok": true, "version": env!("CARGO_PKG_VERSION")}))))
        .route("/controller", get(controller))
        .route("/controller/stop", post(async || { crate::STOP.notify_one(); Json(json!({})) }))
        .route("/accounts", get(accounts))
        .route("/accounts/login/start", post(login_start))
        .route("/accounts/login/finish", post(login_finish))
        .route("/accounts/{id}", axum::routing::delete(remove_account))
        .route("/accounts/{id}/sync", post(sync_account))
        .route("/accounts/{id}/compute", post(set_compute))
        .route("/sync", post(sync_all))
        .route("/runtimes", get(runtimes).post(create_runtime))
        .route("/runtimes/{id}", axum::routing::delete(stop_runtime))
        .route("/runtimes/{id}/connect", post(connect_runtime))
        .route("/runtimes/{id}/samples", get(samples))
        .route("/gpus", get(gpus))
        .route("/resources", get(resources))
        .route("/cluster", get(topology))
        .route("/events", get(events))
        .with_state(cluster)
        .merge(Router::new()
            .route("/providers/kaggle", get(kaggle))
            .route("/jobs", get(list_jobs).post(create_job).layer(DefaultBodyLimit::max(64 << 20)))
            .route("/notify", get(notify_status))
            .route("/notify/test", post(notify_test))
            .route("/jobs/{id}", get(get_job))
            .route("/jobs/{id}/recovery", get(job_recovery))
            .route("/jobs/{id}/resume", post(resume_job))
            .route("/jobs/{id}/start", post(start_job))
            .route("/jobs/{id}/cancel", post(cancel_job))
            .route("/jobs/{id}/events", get(job_events))
            .route("/jobs/{id}/logs", get(job_logs))
            .route("/jobs/{id}/files", get(job_files))
            .route("/jobs/{id}/files/{*name}", get(job_file))
            .with_state(jobs))
        .merge(crate::services::routes(services))
        .merge(crate::targets::routes(targets))
        .fallback(async || not_found("Endpoint"));
    let guard_state = Guard {
        token: token.into(),
        hosts: [format!("127.0.0.1:{port}"), format!("localhost:{port}")].into(),
    };
    Router::new()
        .nest("/api/v1", api)
        .fallback_service(ServeDir::new(&dashboard).fallback(ServeFile::new(dashboard.join("index.html"))))
        .layer(middleware::from_fn_with_state(guard_state, guard))
}

/// Which build is running, so that `noos` can tell when a newer one is on disk.
async fn controller() -> Json<Value> {
    use std::sync::LazyLock;
    static BUILD: LazyLock<Option<String>> = LazyLock::new(|| crate::platform::build_id(&crate::platform::own_program().ok()?));
    Json(json!({"build": *BUILD, "pid": std::process::id()}))
}

async fn accounts(State(c): App) -> Reply {
    Ok(Json(json!(c.store.accounts().await?)))
}

#[derive(Deserialize)]
struct StartLogin {
    #[serde(default)]
    label: String,
    account_id: Option<Uuid>,
    #[serde(default)]
    own_account: bool,
}

async fn login_start(State(c): App, Json(body): Json<StartLogin>) -> Reply {
    if !body.own_account {
        return Err(ApiError(StatusCode::BAD_REQUEST, "own_account",
            "Confirm that this is your own Google account. Colab's terms prohibit using someone else's.".into()));
    }
    if let Some(id) = body.account_id {
        c.store.account(id).await?.ok_or_else(|| not_found("Account"))?;
    }
    let start = c.bridge.login_start().await?;
    let (id, url) = (Uuid::new_v4(), start.auth_url.clone());
    let mut logins = c.logins.lock().unwrap();
    logins.retain(|_, l| l.created > Utc::now() - TimeDelta::minutes(15));
    logins.insert(id, PendingLogin { start, label: body.label, account: body.account_id, created: Utc::now() });
    Ok(Json(json!({"login_id": id, "auth_url": url})))
}

#[derive(Deserialize)]
struct FinishLogin {
    login_id: Uuid,
    code: String,
}

async fn login_finish(State(c): App, Json(body): Json<FinishLogin>) -> Reply {
    let login = c.logins.lock().unwrap().remove(&body.login_id)
        .ok_or_else(|| conflict("This sign-in expired. Start again."))?;
    let id = login.account.unwrap_or_else(Uuid::new_v4);
    let expected = c.store.subject(id).await?;
    let who = c.bridge.login_finish(id, &login.start, &body.code, expected.as_deref()).await?;
    if login.account.is_some() {
        c.store.set_account_state(id, AccountState::Connected, None).await?;
    } else {
        if c.store.account_by_subject(&who.subject).await?.is_some() {
            c.bridge.logout(id).await?;
            return Err(conflict("This Google account is already connected."));
        }
        let label = match login.label.trim() {
            "" => who.email.as_deref().unwrap_or("Google account"),
            l => l,
        };
        c.store.add_account(id, label, &who.subject, who.email.as_deref()).await?;
    }
    c.changed();
    Ok(Json(json!(c.store.account(id).await?)))
}

async fn account(c: &Cluster, id: Uuid) -> Result<Account, ApiError> {
    c.store.account(id).await?.ok_or_else(|| not_found("Account"))
}

async fn runtimes_of(c: &Cluster, id: Uuid) -> Result<Vec<Runtime>, ApiError> {
    Ok(c.store.runtimes().await?.into_iter().filter(|r| r.account_id == id).collect())
}

async fn remove_account(State(c): App, Path(id): Path<Uuid>) -> Reply {
    account(&c, id).await?;
    c.bridge.logout(id).await?;
    c.forget_account(&runtimes_of(&c, id).await?);
    c.store.remove_account(id).await?;
    c.changed();
    Ok(Json(json!({})))
}

async fn set_compute(State(c): App, Path(id): Path<Uuid>) -> Reply {
    account(&c, id).await?;
    for a in c.store.accounts().await?.iter().filter(|a| a.is_compute && a.id != id) {
        if runtimes_of(&c, a.id).await?.iter().any(|r| r.state.is_live()) {
            return Err(conflict("Stop the current compute account's runtimes first. Colab compute is limited to one account at a time."));
        }
    }
    c.store.set_compute_account(id).await?;
    c.changed();
    Ok(Json(json!({})))
}

async fn sync_account(State(c): App, Path(id): Path<Uuid>) -> Reply {
    account(&c, id).await?;
    tokio::spawn(async move { c.sync_account(id).await });
    Ok(Json(json!({"started": true})))
}

async fn sync_all(State(c): App) -> Reply {
    tokio::spawn(async move {
        if let Err(e) = c.sync_all().await {
            tracing::error!("sync all failed: {e:#}");
        }
    });
    Ok(Json(json!({"started": true})))
}

async fn runtimes(State(c): App) -> Reply {
    Ok(Json(json!(c.store.runtimes().await?)))
}

#[derive(Deserialize)]
struct NewRuntime {
    gpu: Option<String>,
}

async fn create_runtime(State(c): App, Json(body): Json<NewRuntime>) -> Reply {
    let a = c.store.accounts().await?.into_iter().find(|a| a.is_compute)
        .ok_or_else(|| conflict("Connect a Google account first."))?;
    c.bridge.assign(a.id, body.gpu.as_deref()).await?;
    tokio::spawn(async move { c.sync_account(a.id).await });
    Ok(Json(json!({"started": true})))
}

async fn runtime(c: &Cluster, id: Uuid) -> Result<Runtime, ApiError> {
    c.store.runtime(id).await?.ok_or_else(|| not_found("Runtime"))
}

async fn stop_runtime(State(c): App, Path(id): Path<Uuid>) -> Reply {
    let r = runtime(&c, id).await?;
    if !r.state.is_live() {
        return Err(conflict("This runtime has already ended."));
    }
    c.bridge.unassign(r.account_id, &r.endpoint).await?;
    c.sync_account(r.account_id).await;
    Ok(Json(json!({})))
}

async fn connect_runtime(State(c): App, Path(id): Path<Uuid>) -> Reply {
    let r = runtime(&c, id).await?;
    tokio::spawn(async move { c.reconnect(&r).await });
    Ok(Json(json!({"started": true})))
}

#[derive(Deserialize)]
struct Window {
    minutes: Option<i64>,
}

async fn samples(State(c): App, Path(id): Path<Uuid>, Query(w): Query<Window>) -> Reply {
    let minutes = w.minutes.unwrap_or(30).clamp(1, 7 * 24 * 60);
    Ok(Json(json!(c.store.samples_since(id, Utc::now() - TimeDelta::minutes(minutes)).await?)))
}

async fn gpus(State(c): App) -> Reply {
    let samples = c.store.latest_samples().await?;
    let gpus: Vec<Value> = c.store.runtimes().await?.iter()
        .filter(|r| r.state == RuntimeState::Connected)
        .filter_map(|r| samples.iter().find(|s| s.runtime_id == r.id).map(|s| (r, s)))
        .flat_map(|(r, s)| s.host.gpus.iter().map(move |g| {
            let mut v = json!(g);
            v["runtime_id"] = json!(r.id);
            v["account_id"] = json!(r.account_id);
            v["provider"] = json!(r.provider);
            v["cuda_version"] = json!(s.host.cuda_version);
            v["sampled_at"] = json!(s.at);
            v
        })).collect();
    Ok(Json(json!(gpus)))
}

async fn resources(State(c): App) -> Reply {
    Ok(Json(json!(Resources::aggregate(
        c.store.accounts().await?.len(), &c.store.runtimes().await?, &c.store.latest_samples().await?))))
}

async fn topology(State(c): App) -> Reply {
    let samples = c.store.latest_samples().await?;
    let nodes: Vec<Value> = c.store.runtimes().await?.iter().filter(|r| r.state.is_live())
        .map(|r| json!({"runtime": r, "sample": samples.iter().find(|s| s.runtime_id == r.id)}))
        .collect();
    Ok(Json(json!({"cluster_id": c.id, "nodes": nodes})))
}

async fn events(State(c): App, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| stream(socket, c))
}

async fn stream(mut socket: WebSocket, c: Arc<Cluster>) {
    let mut events = c.events.subscribe();
    loop {
        tokio::select! {
            event = events.recv() => {
                let event = match event {
                    Ok(e) => e,
                    Err(RecvError::Lagged(_)) => json!({"type": "changed"}), // The client refetches.
                    Err(RecvError::Closed) => return,
                };
                if socket.send(Message::text(event.to_string())).await.is_err() { return }
            }
            incoming = socket.recv() => if !matches!(incoming, Some(Ok(_))) { return },
        }
    }
}

type JobsApp = State<Arc<Jobs>>;

async fn kaggle(State(j): JobsApp) -> Reply {
    let who = j.kaggle.whoami().await.map_err(|e| ApiError(StatusCode::BAD_GATEWAY, "kaggle", e.message))?;
    Ok(Json(json!(who)))
}

async fn notify_status(State(j): State<Arc<Jobs>>) -> Reply {
    Ok(Json(j.notify.get().ok_or_else(|| not_found("Notifications"))?.status()))
}

async fn notify_test(State(j): State<Arc<Jobs>>) -> Reply {
    let sent = j.notify.get().ok_or_else(|| not_found("Notifications"))?.test().await;
    sent.map(Json).map_err(|m| ApiError(StatusCode::BAD_REQUEST, "invalid", m))
}

async fn list_jobs(State(j): JobsApp) -> Reply {
    Ok(Json(json!(j.store.jobs().await?)))
}

#[derive(Deserialize)]
struct NewJob {
    #[serde(flatten)]
    spec: JobSpec,
    files: std::collections::BTreeMap<String, String>,
}

async fn create_job(State(j): JobsApp, Json(body): Json<NewJob>) -> Reply {
    Ok(Json(json!(j.create(body.spec, body.files).await?)))
}

async fn get_job(State(j): JobsApp, Path(id): Path<Uuid>) -> Reply {
    Ok(Json(json!(j.get(id).await?)))
}

async fn job_recovery(State(j): JobsApp, Path(id): Path<Uuid>) -> Reply {
    Ok(Json(json!(j.recovery(id).await?)))
}

#[derive(Deserialize)]
struct ResumeQuery {
    runtime_id: Option<Uuid>,
}

async fn resume_job(State(j): JobsApp, Path(id): Path<Uuid>, Query(q): Query<ResumeQuery>) -> Reply {
    Ok(Json(json!(j.resume_colab(id, q.runtime_id).await?)))
}

async fn start_job(State(j): JobsApp, Path(id): Path<Uuid>) -> Reply {
    j.start(id).await?;
    Ok(Json(json!(j.get(id).await?)))
}

async fn cancel_job(State(j): JobsApp, Path(id): Path<Uuid>) -> Reply {
    j.cancel(id).await?;
    Ok(Json(json!(j.get(id).await?)))
}

#[derive(Deserialize)]
struct EventQuery {
    r#type: String,
    limit: Option<i64>,
}

async fn job_events(State(j): JobsApp, Path(id): Path<Uuid>, Query(q): Query<EventQuery>) -> Reply {
    j.get(id).await?;
    Ok(Json(json!(j.store.job_events(id, &q.r#type, q.limit.unwrap_or(5000).clamp(1, 100_000)).await?)))
}

#[derive(Deserialize)]
struct LogQuery {
    tail: Option<usize>,
}

async fn job_logs(State(j): JobsApp, Path(id): Path<Uuid>, Query(q): Query<LogQuery>) -> Reply {
    Ok(Json(json!({"text": j.logs(id, q.tail.unwrap_or(200)).await?})))
}

async fn job_files(State(j): JobsApp, Path(id): Path<Uuid>) -> Reply {
    Ok(Json(json!(j.files(id).await?)))
}

async fn job_file(State(j): JobsApp, Path((id, name)): Path<(Uuid, String)>) -> Result<Response, ApiError> {
    let path = j.file(id, &name).await?;
    let file = tokio::fs::File::open(path).await.map_err(anyhow::Error::from)?;
    let stream = futures_util::stream::try_unfold(file, async |mut f| {
        use tokio::io::AsyncReadExt;
        let mut buffer = vec![0; 1 << 18];
        let n = f.read(&mut buffer).await?;
        buffer.truncate(n);
        Ok::<_, std::io::Error>((n > 0).then_some((buffer, f)))
    });
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], Body::from_stream(stream)).into_response())
}
