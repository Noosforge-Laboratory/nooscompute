use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

macro_rules! text_enum {
    ($name:ident { $($variant:ident => $text:literal),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum $name { $(#[serde(rename = $text)] $variant),+ }
        impl $name {
            pub fn as_str(self) -> &'static str { match self { $(Self::$variant => $text),+ } }
        }
        impl std::str::FromStr for $name {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, String> {
                match s { $($text => Ok(Self::$variant),)+ _ => Err(format!("unknown {}: {s}", stringify!($name))) }
            }
        }
    };
}

text_enum!(ProviderKind { Colab => "colab", Kaggle => "kaggle", Ssh => "ssh", LocalCpu => "local_cpu" });
text_enum!(AccountState {
    Connected => "connected", Syncing => "syncing", AuthRequired => "auth_required", Error => "error",
});
text_enum!(RuntimeState {
    Discovered => "discovered", Connecting => "connecting", Connected => "connected",
    Degraded => "degraded", Expired => "expired",
});

text_enum!(JobState {
    Created => "created", Submitting => "submitting", Queued => "queued", Running => "running",
    Collecting => "collecting", Succeeded => "succeeded", Failed => "failed", Cancelled => "cancelled",
});

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// What the user asked to run. File contents live in the job folder, not here.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSpec {
    pub name: String,
    pub provider: ProviderKind,
    pub strategy: String,
    pub data_parallel: u32,
    pub pipeline_parallel: u32,
    pub mixed_precision: String,
    pub script: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub datasets: Vec<String>,
    #[serde(default)]
    pub internet: bool,
    pub timeout_minutes: Option<u32>,
    pub resume_from: Option<Uuid>,
    /// Rented machine to use, by its name or its id on the GPUs page.
    #[serde(default)]
    pub machine: Option<String>,
    /// Name shared by the runs of one hyperparameter sweep.
    #[serde(default)]
    pub sweep: Option<String>,
}

/// Newest first: the step number is zero-padded in the name.
pub fn checkpoints(folder: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found: Vec<_> = std::fs::read_dir(folder).into_iter().flatten().flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("step-") && n.ends_with(".pt")))
        .collect();
    found.sort_unstable_by(|a, b| b.cmp(a));
    found
}

impl JobSpec {
    pub fn ranks(&self) -> u32 {
        self.data_parallel.saturating_mul(self.pipeline_parallel)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Job {
    pub id: Uuid,
    pub spec: JobSpec,
    pub state: JobState,
    pub error: Option<String>,
    /// The provider's own name for the run, e.g. a Kaggle kernel.
    pub external_ref: Option<String>,
    pub url: Option<String>,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
}

impl RuntimeState {
    pub fn is_live(self) -> bool {
        self != Self::Expired
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Account {
    pub id: Uuid,
    pub label: String,
    pub email: Option<String>,
    pub state: AccountState,
    /// The only Colab account on which NoosCompute may create runtimes or run jobs.
    pub is_compute: bool,
    pub error: Option<String>,
    pub paid_units: Option<f64>,
    pub last_sync: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Runtime {
    pub id: Uuid,
    pub account_id: Uuid,
    pub provider: ProviderKind,
    pub endpoint: String,
    pub accelerator: String,
    pub shape: String,
    pub state: RuntimeState,
    pub error: Option<String>,
    pub kernel_id: Option<String>,
    pub first_seen: DateTime<Utc>,
    pub last_seen: DateTime<Utc>,
}

/// `None` always means "the device did not report it"; it is never replaced by zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub memory_total_mib: Option<f64>,
    pub memory_free_mib: Option<f64>,
    pub memory_used_mib: Option<f64>,
    pub utilization_pct: Option<f64>,
    pub memory_utilization_pct: Option<f64>,
    pub temperature_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub compute_capability: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostTelemetry {
    pub gpus: Vec<Gpu>,
    pub cuda_version: Option<String>,
    pub driver_version: Option<String>,
    pub cpu_cores: u32,
    pub cpu_pct: Option<f64>,
    pub ram_total_mib: Option<f64>,
    pub ram_available_mib: Option<f64>,
    pub net_rx_bytes_per_s: Option<f64>,
    pub net_tx_bytes_per_s: Option<f64>,
    pub uptime_s: Option<f64>,
    /// How long the container or machine has been running.
    #[serde(default)]
    pub session_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sample {
    pub runtime_id: Uuid,
    pub at: DateTime<Utc>,
    pub latency_ms: f64,
    #[serde(flatten)]
    pub host: HostTelemetry,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Resources {
    pub accounts: usize,
    pub connected_runtimes: usize,
    pub connected_gpus: usize,
    pub gpu_inventory: std::collections::BTreeMap<String, usize>,
    /// Sum across separate devices. Not addressable as one memory space.
    pub aggregate_physical_vram_mib: f64,
    /// GPUs left out of the sum because they did not report a size.
    pub gpus_without_vram_report: usize,
    /// Smallest single device: the real ceiling for one unsharded replica.
    pub min_gpu_vram_mib: Option<f64>,
    pub status: &'static str,
}

impl Resources {
    /// Counts only runtimes whose connection was verified and that have a sample.
    pub fn aggregate(accounts: usize, runtimes: &[Runtime], samples: &[Sample]) -> Self {
        let connected: Vec<_> = runtimes
            .iter()
            .filter(|r| r.state == RuntimeState::Connected)
            .collect();
        let gpus: Vec<&Gpu> = connected
            .iter()
            .filter_map(|r| samples.iter().find(|s| s.runtime_id == r.id))
            .flat_map(|s| &s.host.gpus)
            .collect();
        let sizes: Vec<f64> = gpus.iter().filter_map(|g| g.memory_total_mib).collect();
        let mut gpu_inventory = std::collections::BTreeMap::new();
        for g in &gpus {
            *gpu_inventory.entry(g.name.clone()).or_default() += 1;
        }
        let degraded = runtimes.iter().any(|r| r.state == RuntimeState::Degraded);
        Self {
            accounts,
            connected_runtimes: connected.len(),
            connected_gpus: gpus.len(),
            gpu_inventory,
            aggregate_physical_vram_mib: sizes.iter().fold(0.0, |a, b| a + b), // sum() of nothing is -0.0
            gpus_without_vram_report: gpus.len() - sizes.len(),
            min_gpu_vram_mib: sizes.iter().copied().reduce(f64::min),
            status: match (gpus.is_empty(), degraded) {
                (_, true) => "DEGRADED",
                (true, false) => "NO GPU",
                (false, false) => "READY",
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime(state: RuntimeState) -> Runtime {
        Runtime {
            id: Uuid::new_v4(), account_id: Uuid::new_v4(), provider: ProviderKind::Colab,
            endpoint: "e".into(), accelerator: "T4".into(), shape: "STANDARD".into(), state,
            error: None, kernel_id: None, first_seen: Utc::now(), last_seen: Utc::now(),
        }
    }
    fn sample(r: &Runtime, vram: &[Option<f64>]) -> Sample {
        let gpus = vram.iter().enumerate().map(|(i, v)| Gpu {
            index: i as u32, uuid: i.to_string(), name: "Tesla T4".into(), memory_total_mib: *v,
            memory_free_mib: None, memory_used_mib: None, utilization_pct: None,
            memory_utilization_pct: None, temperature_c: None, power_w: None,
            power_limit_w: None, compute_capability: None,
        }).collect();
        Sample { runtime_id: r.id, at: Utc::now(), latency_ms: 1.0, host: HostTelemetry {
            gpus, cuda_version: None, driver_version: None, cpu_cores: 2, cpu_pct: None,
            ram_total_mib: None, ram_available_mib: None, net_rx_bytes_per_s: None,
            net_tx_bytes_per_s: None, uptime_s: None, session_s: None,
        }}
    }

    #[test]
    fn only_verified_runtimes_are_counted() {
        let (a, b) = (runtime(RuntimeState::Connected), runtime(RuntimeState::Discovered));
        let samples = [sample(&a, &[Some(15360.0)]), sample(&b, &[Some(15360.0)])];
        let r = Resources::aggregate(1, &[a, b], &samples);
        assert_eq!((r.connected_runtimes, r.connected_gpus), (1, 1));
        assert_eq!(r.aggregate_physical_vram_mib, 15360.0);
    }

    #[test]
    fn missing_vram_is_reported_not_invented() {
        let a = runtime(RuntimeState::Connected);
        let s = sample(&a, &[Some(15360.0), None]);
        let r = Resources::aggregate(1, &[a], &[s]);
        assert_eq!((r.connected_gpus, r.gpus_without_vram_report), (2, 1));
        assert_eq!(r.min_gpu_vram_mib, Some(15360.0));
    }
}
