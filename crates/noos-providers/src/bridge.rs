//! Runs the Python bridge that wraps Google's official Colab client.
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{path::PathBuf, process::Stdio, time::Duration};
use thiserror::Error;
use tokio::{io::AsyncWriteExt, process::Command};
use uuid::Uuid;

#[derive(Debug, Error, Deserialize)]
#[error("{message}")]
pub struct BridgeError {
    pub kind: String,
    pub message: String,
}

impl BridgeError {
    fn internal(message: impl Into<String>) -> Self {
        Self { kind: "internal".into(), message: message.into() }
    }
}

#[derive(Deserialize)]
struct Reply {
    ok: bool,
    #[serde(default)]
    data: Value,
    error: Option<BridgeError>,
}

#[derive(Clone, Deserialize)]
pub struct Proxy {
    pub url: String,
    pub token: String,
    pub expires_in: i64,
}

#[derive(Clone, Deserialize)]
pub struct Assignment {
    pub endpoint: String,
    pub accelerator: String,
    pub shape: String,
    pub proxy: Proxy,
}

#[derive(Deserialize)]
pub struct LoginStart {
    pub auth_url: String,
    pub state: String,
    pub code_verifier: String,
}

#[derive(Deserialize)]
pub struct Identity {
    pub subject: String,
    pub email: Option<String>,
}

#[derive(Deserialize)]
pub struct Usage {
    pub paid_units: f64,
}

#[derive(Clone)]
pub struct Bridge {
    python: PathBuf,
    dir: PathBuf,
    module: &'static str,
}

impl Bridge {
    pub fn new(python: PathBuf, dir: PathBuf) -> Self {
        Self { python, dir, module: "noos_bridge" }
    }

    pub fn kaggle(python: PathBuf, dir: PathBuf) -> Self {
        Self { python, dir, module: "noos_kaggle" }
    }

    pub(crate) fn spawn(&self) -> std::io::Result<tokio::process::Child> {
        Command::new(&self.python)
            .args(["-m", self.module])
            .current_dir(&self.dir)
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
    }

    pub(crate) async fn call<T: DeserializeOwned>(&self, request: Value) -> Result<T, BridgeError> {
        // Job output can be many gigabytes; runtime allocation can take minutes.
        let limit = if request["command"] == "output" { 3600 } else { 240 };
        let run = async {
            let mut child = self.spawn()?;
            let mut stdin = child.stdin.take().expect("stdin is piped");
            stdin.write_all(request.to_string().as_bytes()).await?;
            drop(stdin);
            child.wait_with_output().await
        };
        let out = tokio::time::timeout(Duration::from_secs(limit), run)
            .await
            .map_err(|_| BridgeError::internal("The provider bridge timed out."))?
            .map_err(|e| BridgeError::internal(format!("Could not run the provider bridge: {e}")))?;
        let reply: Reply = serde_json::from_slice(&out.stdout)
            .map_err(|_| BridgeError::internal("The provider bridge exited without an answer."))?;
        if !reply.ok {
            return Err(reply.error.unwrap_or_else(|| BridgeError::internal("Unknown bridge error.")));
        }
        serde_json::from_value(reply.data).map_err(|e| BridgeError::internal(format!("Unexpected bridge answer: {e}")))
    }

    pub async fn login_start(&self) -> Result<LoginStart, BridgeError> {
        self.call(json!({"command": "login_start"})).await
    }

    pub async fn login_finish(&self, profile: Uuid, login: &LoginStart, code: &str, expect_subject: Option<&str>) -> Result<Identity, BridgeError> {
        self.call(json!({"command": "login_finish", "profile": profile, "code": code, "expect_subject": expect_subject,
                         "state": login.state, "code_verifier": login.code_verifier})).await
    }

    pub async fn logout(&self, profile: Uuid) -> Result<(), BridgeError> {
        self.call::<Value>(json!({"command": "logout", "profile": profile})).await.map(drop)
    }

    pub async fn assignments(&self, profile: Uuid) -> Result<Vec<Assignment>, BridgeError> {
        #[derive(Deserialize)]
        struct List { assignments: Vec<Assignment> }
        Ok(self.call::<List>(json!({"command": "assignments", "profile": profile})).await?.assignments)
    }

    pub async fn usage(&self, profile: Uuid) -> Result<Usage, BridgeError> {
        self.call(json!({"command": "usage", "profile": profile})).await
    }

    pub async fn assign(&self, profile: Uuid, gpu: Option<&str>) -> Result<(), BridgeError> {
        self.call::<Value>(json!({"command": "assign", "profile": profile, "gpu": gpu})).await.map(drop)
    }

    pub async fn unassign(&self, profile: Uuid, endpoint: &str) -> Result<(), BridgeError> {
        self.call::<Value>(json!({"command": "unassign", "profile": profile, "endpoint": endpoint})).await.map(drop)
    }
}
