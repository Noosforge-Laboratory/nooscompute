use crate::bridge::{Bridge, BridgeError};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use tokio::{io::{AsyncBufReadExt, AsyncWriteExt, BufReader}, sync::mpsc};

/// Kaggle's T4 accelerator always provides two GPUs.
pub const GPUS: u32 = 2;

#[derive(Serialize, Deserialize)]
pub struct Identity {
    pub user: String,
    pub gpu_hours_used: Option<f64>,
    pub gpu_hours_total: Option<f64>,
    pub refresh_at: Option<String>,
}

#[derive(Deserialize)]
pub struct Pushed {
    #[serde(rename = "ref")]
    pub reference: String,
    pub url: String,
    pub invalid_sources: Vec<String>,
}

#[derive(Deserialize)]
pub struct Status {
    pub status: String,
    pub message: Option<String>,
}

#[derive(Clone)]
pub struct Kaggle(pub Bridge);

impl Kaggle {
    pub async fn whoami(&self) -> Result<Identity, BridgeError> {
        self.0.call(json!({"command": "whoami"})).await
    }

    pub async fn push(&self, folder: &Path, slug: &str, datasets: &[String], kernels: &[String], timeout_seconds: Option<u32>, internet: bool) -> Result<Pushed, BridgeError> {
        self.0.call(json!({"command": "push", "folder": folder, "slug": slug, "datasets": datasets,
                           "kernels": kernels, "timeout_seconds": timeout_seconds, "internet": internet})).await
    }

    pub async fn status(&self, reference: &str) -> Result<Status, BridgeError> {
        self.0.call(json!({"command": "status", "ref": reference})).await
    }

    pub async fn output(&self, reference: &str, folder: &Path) -> Result<(), BridgeError> {
        self.0.call::<Value>(json!({"command": "output", "ref": reference, "folder": folder})).await.map(drop)
    }

    /// Sends log lines until the stream ends. Kaggle replays the log from its start each time.
    pub async fn follow(&self, reference: &str, lines: mpsc::Sender<String>) -> std::io::Result<()> {
        let mut child = self.0.spawn()?;
        let mut stdin = child.stdin.take().expect("stdin is piped");
        stdin.write_all(json!({"command": "follow", "ref": reference}).to_string().as_bytes()).await?;
        drop(stdin);
        let mut out = BufReader::new(child.stdout.take().expect("stdout is piped"));
        let mut buffer = Vec::new();
        // A last line without a newline is incomplete, so it is left for the next replay.
        while out.read_until(b'\n', &mut buffer).await? > 0 && buffer.ends_with(b"\n") {
            if lines.send(String::from_utf8_lossy(&buffer).trim_end().to_owned()).await.is_err() {
                break;
            }
            buffer.clear();
        }
        Ok(())
    }
}
