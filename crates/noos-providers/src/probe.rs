use crate::jupyter::{Jupyter, JupyterError};
use chrono::Utc;
use noos_core::{HostTelemetry, Sample};
use std::time::Duration;
use uuid::Uuid;

pub const CODE: &str = include_str!("probe.py");
const MARKER: &str = "NOOS_PROBE ";

pub fn parse(stdout: &str) -> Result<HostTelemetry, JupyterError> {
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix(MARKER))
        .ok_or_else(|| JupyterError::Protocol("the probe printed no telemetry".into()))?;
    serde_json::from_str(line).map_err(|e| JupyterError::Protocol(format!("bad telemetry: {e}")))
}

/// Success here is what "connected" means: a kernel ran our code and answered.
pub async fn collect(jupyter: &Jupyter, kernel: &str, runtime_id: Uuid) -> Result<Sample, JupyterError> {
    let latency_ms = jupyter.ping().await?.as_secs_f64() * 1000.0;
    let host = parse(&jupyter.execute(kernel, CODE, Duration::from_secs(45)).await?)?;
    Ok(Sample { runtime_id, at: Utc::now(), latency_ms, host })
}
