//! Jupyter REST and kernel WebSocket client, used for Colab's runtime proxy.
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio_tungstenite::tungstenite::{self, Message, client::IntoClientRequest, http::HeaderValue};
use uuid::Uuid;

const AGENT: &str = "nooscompute";

#[derive(Debug, Error)]
pub enum JupyterError {
    #[error("the runtime rejected its access token")]
    Unauthorized,
    #[error("the runtime or kernel no longer exists")]
    Gone,
    #[error("the runtime answered HTTP {0}")]
    Http(u16),
    #[error("could not reach the runtime: {0}")]
    Network(String),
    #[error("the kernel did not answer in time")]
    Timeout,
    #[error("the kernel raised {0}")]
    Execution(String),
    #[error("unexpected runtime response: {0}")]
    Protocol(String),
}

impl From<reqwest::Error> for JupyterError {
    fn from(e: reqwest::Error) -> Self {
        // The URL carries the access token.
        Self::Network(e.without_url().to_string())
    }
}

fn status_error(code: u16) -> JupyterError {
    match code {
        401 | 403 => JupyterError::Unauthorized,
        404 | 410 => JupyterError::Gone,
        c => JupyterError::Http(c),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Kernel {
    pub id: String,
    #[serde(default)]
    pub execution_state: String,
}

#[derive(Clone)]
pub struct Jupyter {
    http: reqwest::Client,
    base: String,
    token: String,
}

impl Jupyter {
    pub fn new(base: &str, token: &str) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("static HTTP client configuration");
        Self { http, base: base.trim_end_matches('/').into(), token: token.into() }
    }

    /// For the notebook kernel on this computer, which opens its own connection.
    pub fn access(&self) -> (&str, &str) {
        (&self.base, &self.token)
    }

    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        self.http
            .request(method, format!("{}{path}", self.base))
            .query(&[("authuser", "0"), ("colab-runtime-proxy-token", &self.token)])
            .header("X-Colab-Client-Agent", AGENT)
            .header("X-Colab-Runtime-Proxy-Token", &self.token)
            .header("Authorization", format!("token {}", self.token))
    }

    async fn send(&self, r: reqwest::RequestBuilder) -> Result<reqwest::Response, JupyterError> {
        let r = r.send().await?;
        if r.status().is_success() { Ok(r) } else { Err(status_error(r.status().as_u16())) }
    }

    pub async fn ping(&self) -> Result<Duration, JupyterError> {
        let start = Instant::now();
        self.send(self.request(reqwest::Method::GET, "/api/status")).await?;
        Ok(start.elapsed())
    }

    pub async fn kernels(&self) -> Result<Vec<Kernel>, JupyterError> {
        Ok(self.send(self.request(reqwest::Method::GET, "/api/kernels")).await?.json().await?)
    }

    pub async fn start_kernel(&self) -> Result<String, JupyterError> {
        let r = self.request(reqwest::Method::POST, "/api/kernels").json(&json!({"name": "python3"}));
        Ok(self.send(r).await?.json::<Kernel>().await?.id)
    }

    pub async fn delete_kernel(&self, id: &str) -> Result<(), JupyterError> {
        self.send(self.request(reqwest::Method::DELETE, &format!("/api/kernels/{id}"))).await.map(drop)
    }

    /// `path` is relative to the server root, which on Colab is the file system root.
    pub async fn read_file(&self, path: &str) -> Result<String, JupyterError> {
        #[derive(Deserialize)]
        struct File { content: String }
        let r = self.request(reqwest::Method::GET, &format!("/api/contents/{}", path.trim_start_matches('/')))
            .query(&[("content", "1"), ("type", "file"), ("format", "base64")]).timeout(Duration::from_secs(300));
        let file: File = self.send(r).await?.json().await?;
        Ok(file.content.replace('\n', ""))
    }

    pub async fn write_file(&self, path: &str, base64: &str) -> Result<(), JupyterError> {
        let r = self.request(reqwest::Method::PUT, &format!("/api/contents/{}", path.trim_start_matches('/')))
            .json(&json!({"type": "file", "format": "base64", "content": base64})).timeout(Duration::from_secs(300));
        self.send(r).await.map(drop)
    }

    /// Starts code and returns once the kernel is working on it, without waiting for the end.
    pub async fn submit(&self, kernel: &str, code: &str) -> Result<(), JupyterError> {
        tokio::time::timeout(Duration::from_secs(60), self.execute_inner(kernel, code, true))
            .await
            .map_err(|_| JupyterError::Timeout)?
            .map(drop)
    }

    /// Runs code and returns its stdout once the kernel reports idle for this request.
    pub async fn execute(&self, kernel: &str, code: &str, limit: Duration) -> Result<String, JupyterError> {
        tokio::time::timeout(limit, self.execute_inner(kernel, code, false))
            .await
            .map_err(|_| JupyterError::Timeout)?
    }

    async fn execute_inner(&self, kernel: &str, code: &str, detach: bool) -> Result<String, JupyterError> {
        let session = Uuid::new_v4().simple().to_string();
        let url = reqwest::Url::parse_with_params(
            &format!("{}/api/kernels/{kernel}/channels", self.base.replacen("http", "ws", 1)),
            [("session_id", session.as_str()), ("colab-runtime-proxy-token", &self.token)],
        )
        .map_err(|_| JupyterError::Protocol("invalid runtime URL".into()))?;
        let mut request = url.as_str().into_client_request().map_err(ws_error)?;
        let header = |v: &str| HeaderValue::from_str(v).map_err(|_| JupyterError::Protocol("invalid token".into()));
        request.headers_mut().insert("X-Colab-Client-Agent", header(AGENT)?);
        request.headers_mut().insert("X-Colab-Runtime-Proxy-Token", header(&self.token)?);
        request.headers_mut().insert("Authorization", header(&format!("token {}", self.token))?);
        let (mut ws, _) = tokio_tungstenite::connect_async(request).await.map_err(ws_error)?;

        let id = Uuid::new_v4().simple().to_string();
        let message = json!({
            "channel": "shell",
            "header": {"msg_id": id, "msg_type": "execute_request", "username": "nooscompute",
                       "session": session, "version": "5.3", "date": chrono::Utc::now().to_rfc3339()},
            "parent_header": {}, "metadata": {}, "buffers": [],
            "content": {"code": code, "silent": false, "store_history": false,
                        "user_expressions": {}, "allow_stdin": false, "stop_on_error": true},
        });
        ws.send(Message::text(message.to_string())).await.map_err(ws_error)?;

        let mut stdout = String::new();
        let mut failure = None;
        while let Some(frame) = ws.next().await {
            let Message::Text(text) = frame.map_err(ws_error)? else { continue };
            let m: Value = serde_json::from_str(&text).map_err(|e| JupyterError::Protocol(e.to_string()))?;
            if m["parent_header"]["msg_id"] != id.as_str() {
                continue;
            }
            let content = &m["content"];
            match m["header"]["msg_type"].as_str().unwrap_or_default() {
                "stream" if content["name"] == "stdout" => stdout.push_str(content["text"].as_str().unwrap_or_default()),
                "error" => failure = Some(format!("{}: {}",
                    content["ename"].as_str().unwrap_or("Error"), content["evalue"].as_str().unwrap_or_default())),
                // Sent after the kernel has taken the request off its queue.
                "execute_input" if detach => {
                    let _ = ws.close(None).await;
                    return Ok(stdout);
                }
                "status" if content["execution_state"] == "idle" => {
                    let _ = ws.close(None).await;
                    return failure.map_or(Ok(stdout), |f| Err(JupyterError::Execution(f)));
                }
                _ => {}
            }
        }
        Err(JupyterError::Network("the kernel connection closed early".into()))
    }
}

fn ws_error(e: tungstenite::Error) -> JupyterError {
    match e {
        tungstenite::Error::Http(r) => status_error(r.status().as_u16()),
        e => JupyterError::Network(e.to_string()),
    }
}
