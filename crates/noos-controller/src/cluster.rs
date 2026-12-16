//! Account sync, verified runtime connections and telemetry.
use chrono::{DateTime, TimeDelta, Utc};
use futures_util::future::join_all;
use noos_core::*;
use noos_providers::{bridge::{Assignment, Bridge, BridgeError, LoginStart}, jupyter::{Jupyter, JupyterError}, probe};
use noos_store::Store;
use serde_json::{Value, json};
use std::{collections::{HashMap, HashSet}, sync::{Arc, Mutex}, time::Duration};
use tokio::sync::broadcast;
use uuid::Uuid;

pub struct Config {
    pub poll_every: Duration,
    /// Telemetry stops this long after the last user action unless another kernel is
    /// busy, so that watching a runtime never defeats Colab's idle timeout.
    pub idle_after: TimeDelta,
}

impl Default for Config {
    fn default() -> Self {
        Self { poll_every: Duration::from_secs(10), idle_after: TimeDelta::minutes(15) }
    }
}

struct Link {
    jupyter: Jupyter,
    token_expires: DateTime<Utc>,
    poll_until: DateTime<Utc>,
}

pub struct PendingLogin {
    pub start: LoginStart,
    pub label: String,
    pub account: Option<Uuid>,
    pub created: DateTime<Utc>,
}

pub struct Cluster {
    pub id: Uuid,
    pub store: Store,
    pub bridge: Bridge,
    pub logins: Mutex<HashMap<Uuid, PendingLogin>>,
    pub events: broadcast::Sender<Value>,
    config: Config,
    links: Mutex<HashMap<Uuid, Link>>,
    syncing: Mutex<HashSet<Uuid>>,
}

/// Releases the per-account sync slot even if the sync task is cancelled.
struct SyncSlot<'a>(&'a Cluster, Uuid);
impl Drop for SyncSlot<'_> {
    fn drop(&mut self) {
        self.0.syncing.lock().unwrap().remove(&self.1);
    }
}

impl Cluster {
    pub async fn new(id: Uuid, store: Store, bridge: Bridge, config: Config) -> anyhow::Result<Arc<Self>> {
        store.forget_connections().await?;
        Ok(Arc::new(Self {
            id, store, bridge, config,
            logins: Mutex::default(),
            events: broadcast::channel(512).0,
            links: Mutex::default(),
            syncing: Mutex::default(),
        }))
    }

    fn emit(&self, event: Value) {
        let _ = self.events.send(event); // No listeners is fine.
    }

    pub fn changed(&self) {
        self.emit(json!({"type": "changed"}));
    }

    fn progress(&self, account: Uuid, runtime: Option<Uuid>, step: &str, message: &str) {
        self.emit(json!({"type": "sync", "account_id": account, "runtime_id": runtime,
                         "step": step, "message": message, "at": Utc::now()}));
    }

    pub async fn sync_all(self: &Arc<Self>) -> anyhow::Result<()> {
        let accounts = self.store.accounts().await?;
        join_all(accounts.iter().map(|a| self.sync_account(a.id))).await;
        Ok(())
    }

    pub async fn sync_account(&self, id: Uuid) {
        if !self.syncing.lock().unwrap().insert(id) {
            return; // A sync of this account is already reporting progress.
        }
        let _slot = SyncSlot(self, id);
        if let Err(e) = self.sync_inner(id).await {
            tracing::error!(account = %id, "sync failed: {e:#}");
            let _ = self.store.set_account_state(id, AccountState::Error, Some("Local database error.")).await;
            self.progress(id, None, "error", "Local database error.");
        }
        self.changed();
    }

    async fn sync_inner(&self, id: Uuid) -> anyhow::Result<()> {
        self.store.set_account_state(id, AccountState::Syncing, None).await?;
        self.changed();
        self.progress(id, None, "query", "Asking Google for active runtimes");
        let assignments = match self.bridge.assignments(id).await {
            Ok(a) => a,
            Err(e) => return self.account_failed(id, &e).await,
        };
        self.progress(id, None, "discovered", &format!("{} runtime(s) found", assignments.len()));
        let runtimes = self.register(id, &assignments).await?;
        join_all(runtimes.iter().map(|r| self.connect(r))).await;
        // The balance is extra information; failing to read it does not fail the sync.
        let units = self.bridge.usage(id).await.ok().map(|u| u.paid_units);
        self.store.finish_sync(id, units).await?;
        self.progress(id, None, "done", "Sync finished");
        Ok(())
    }

    async fn account_failed(&self, id: Uuid, e: &BridgeError) -> anyhow::Result<()> {
        let state = if e.kind == "auth_required" { AccountState::AuthRequired } else { AccountState::Error };
        self.store.set_account_state(id, state, Some(&e.message)).await?;
        // Without an answer from Google, earlier connections are no longer verified.
        for r in self.store.runtimes().await?.iter().filter(|r| r.account_id == id && r.state == RuntimeState::Connected) {
            self.store.set_runtime_state(r.id, RuntimeState::Degraded, Some("Account sync failed.")).await?;
        }
        self.progress(id, None, "error", &e.message);
        Ok(())
    }

    /// Records the runtimes Google lists now and expires the ones it no longer lists.
    async fn register(&self, account: Uuid, assignments: &[Assignment]) -> anyhow::Result<Vec<Runtime>> {
        let mut found = Vec::new();
        for a in assignments {
            let r = self.store.upsert_runtime(account, ProviderKind::Colab, &a.endpoint, &a.accelerator, &a.shape).await?;
            let mut links = self.links.lock().unwrap();
            let poll_until = links.get(&r.id).map_or(Utc::now(), |l| l.poll_until);
            links.insert(r.id, Link {
                jupyter: Jupyter::new(&a.proxy.url, &a.proxy.token),
                token_expires: Utc::now() + TimeDelta::seconds(a.proxy.expires_in),
                poll_until,
            });
            found.push(r);
        }
        for r in self.store.runtimes().await? {
            if r.account_id == account && r.state.is_live() && !found.iter().any(|f| f.id == r.id) {
                self.store.set_runtime_state(r.id, RuntimeState::Expired, Some("Google no longer lists this runtime.")).await?;
                self.links.lock().unwrap().remove(&r.id);
            }
        }
        Ok(found)
    }

    pub(crate) fn jupyter(&self, id: Uuid) -> Option<Jupyter> {
        self.links.lock().unwrap().get(&id).map(|l| l.jupyter.clone())
    }

    /// User-initiated connect: verifies by running the probe, then opens the polling window.
    async fn connect(&self, r: &Runtime) {
        let step = |step: &str, message: &str| self.progress(r.account_id, Some(r.id), step, message);
        let _ = self.store.set_runtime_state(r.id, RuntimeState::Connecting, None).await;
        self.changed();
        // Opened before the probe so that a failed connection keeps retrying, with its real error.
        if let Some(l) = self.links.lock().unwrap().get_mut(&r.id) {
            l.poll_until = Utc::now() + self.config.idle_after;
        }
        step("connecting", "Starting the telemetry kernel");
        match self.measure(r).await {
            Ok(s) => {
                step("connected", &format!("Verified: {} GPU(s), {:.0} ms", s.host.gpus.len(), s.latency_ms));
            }
            Err(e) => step("error", &e.to_string()),
        }
        self.changed();
    }

    /// Runs the probe, then stores the sample and the state the result proves.
    async fn measure(&self, r: &Runtime) -> Result<Sample, JupyterError> {
        let result = self.probe(r).await;
        let saved = match &result {
            Ok(s) => match self.store.add_sample(s).await {
                Ok(()) => self.store.set_runtime_state(r.id, RuntimeState::Connected, None).await,
                Err(e) => Err(e),
            },
            Err(e) => self.store.set_runtime_state(r.id, RuntimeState::Degraded, Some(&e.to_string())).await,
        };
        if let Err(e) = saved {
            tracing::error!(runtime = %r.id, "could not save the probe result: {e:#}");
        }
        result
    }

    async fn probe(&self, r: &Runtime) -> Result<Sample, JupyterError> {
        let (jupyter, kernel) = self.helper_kernel(r).await?;
        probe::collect(&jupyter, &kernel, r.id).await
    }

    /// The kernel used for telemetry and file handling, never for user code.
    pub(crate) async fn helper_kernel(&self, r: &Runtime) -> Result<(Jupyter, String), JupyterError> {
        let jupyter = self.jupyter(r.id).ok_or(JupyterError::Gone)?;
        let saved = self.store.runtime(r.id).await.ok().flatten().and_then(|r| r.kernel_id);
        let alive = jupyter.kernels().await?;
        let kernel = match saved.filter(|k| alive.iter().any(|a| &a.id == k)) {
            Some(k) => k,
            None => {
                let k = jupyter.start_kernel().await?;
                self.store.set_kernel(r.id, &k).await.map_err(|e| JupyterError::Protocol(e.to_string()))?;
                k
            }
        };
        Ok((jupyter, kernel))
    }

    pub async fn run_telemetry(self: Arc<Self>) {
        let mut tick = tokio::time::interval(self.config.poll_every);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            if let Err(e) = self.poll().await {
                tracing::error!("telemetry pass failed: {e:#}");
            }
        }
    }

    async fn poll(&self) -> anyhow::Result<()> {
        let runtimes: Vec<_> = self.store.runtimes().await?.into_iter()
            .filter(|r| matches!(r.state, RuntimeState::Connected | RuntimeState::Degraded))
            .collect();
        if runtimes.is_empty() {
            return Ok(());
        }
        self.renew_tokens(&runtimes).await?;
        join_all(runtimes.iter().map(|r| self.poll_one(r))).await;
        self.store.prune_samples(Utc::now() - TimeDelta::days(7)).await?;
        self.changed();
        Ok(())
    }

    async fn poll_one(&self, r: &Runtime) {
        let Some(until) = self.links.lock().unwrap().get(&r.id).map(|l| l.poll_until) else { return };
        if until < Utc::now() && !self.user_kernel_busy(r).await {
            let _ = self.store.set_runtime_state(r.id, RuntimeState::Discovered,
                Some("Telemetry paused: no activity. Sync to verify again.")).await;
            return;
        }
        if let Err(e) = self.measure(r).await {
            tracing::warn!(runtime = %r.id, "probe failed: {e}");
            if matches!(e, JupyterError::Gone | JupyterError::Unauthorized) {
                self.refresh(r.account_id).await;
            }
        }
    }

    async fn user_kernel_busy(&self, r: &Runtime) -> bool {
        let Some(jupyter) = self.jupyter(r.id) else { return false };
        jupyter.kernels().await.is_ok_and(|ks| {
            ks.iter().any(|k| k.execution_state == "busy" && Some(&k.id) != r.kernel_id.as_ref())
        })
    }

    async fn renew_tokens(&self, runtimes: &[Runtime]) -> anyhow::Result<()> {
        let soon = Utc::now() + TimeDelta::minutes(2);
        let accounts: HashSet<Uuid> = {
            let links = self.links.lock().unwrap();
            runtimes.iter()
                .filter(|r| links.get(&r.id).is_none_or(|l| l.token_expires < soon))
                .map(|r| r.account_id).collect()
        };
        join_all(accounts.into_iter().map(|a| self.refresh(a))).await;
        Ok(())
    }

    /// Gets new proxy tokens and notices runtimes that ended.
    pub(crate) async fn refresh(&self, account: Uuid) {
        if !self.syncing.lock().unwrap().insert(account) {
            return;
        }
        let _slot = SyncSlot(self, account);
        let result = match self.bridge.assignments(account).await {
            Ok(a) => self.register(account, &a).await.map(drop),
            Err(e) => self.account_failed(account, &e).await,
        };
        if let Err(e) = result {
            tracing::error!(%account, "token renewal failed: {e:#}");
        }
    }

    pub async fn reconnect(&self, r: &Runtime) {
        self.refresh(r.account_id).await;
        if let Ok(Some(r)) = self.store.runtime(r.id).await && r.state.is_live() {
            self.connect(&r).await;
        }
        self.changed();
    }

    pub fn forget_account(&self, runtimes: &[Runtime]) {
        let mut links = self.links.lock().unwrap();
        for r in runtimes {
            links.remove(&r.id);
        }
    }
}
