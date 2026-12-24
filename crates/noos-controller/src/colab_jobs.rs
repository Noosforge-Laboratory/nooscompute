//! One-GPU jobs on a runtime of the Colab compute account.
use crate::jobs::{JobError, Jobs};
use anyhow::{Context, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use noos_core::{scheduler::{self, Worker}, *};
use noos_providers::jupyter::JupyterError;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::{Component, Path, PathBuf}, time::{Duration, Instant}};
use tokio::{io::{AsyncReadExt, AsyncWriteExt}, sync::mpsc};
use uuid::Uuid;

const PART: u64 = 32 << 20;
const SOURCE_LIMIT: usize = 4 << 20;
/// Free runtimes can vanish, so checkpoints are copied here while training runs.
const CHECKPOINT_EVERY: Duration = Duration::from_secs(300);
const KEEP_CHECKPOINTS: usize = 2;

#[derive(Deserialize)]
struct Poll {
    data: String,
    exit: Option<i32>,
    started: bool,
    alive: bool,
}

#[derive(Deserialize)]
struct Remote {
    name: String,
    bytes: u64,
    inode: u64,
}

fn device(r: &Runtime) -> &'static str {
    if r.accelerator == "NONE" { "cpu" } else { "cuda" }
}

impl Jobs {
    pub(crate) async fn place_on_colab(&self, spec: &JobSpec) -> Result<Runtime, JobError> {
        let refuse = |m: &str| Err(JobError::Conflict(m.into()));
        let Some(account) = self.store.accounts().await?.into_iter().find(|a| a.is_compute) else {
            return refuse("Connect your Google account first.");
        };
        let busy: Vec<_> = self.store.jobs().await?.into_iter()
            .filter(|j| j.spec.provider == ProviderKind::Colab && !j.state.is_terminal() && j.state != JobState::Created)
            .filter_map(|j| j.external_ref).collect();
        let connected: Vec<_> = self.store.runtimes().await?.into_iter()
            .filter(|r| r.account_id == account.id && r.state == RuntimeState::Connected && matches!(r.accelerator.as_str(), "NONE" | "T4" | "L4" | "G4" | "A100" | "H100"))
            .collect();
        if connected.is_empty() {
            return refuse("The compute account has no connected runtime. Create one on the Colab Runtimes page, or sync.");
        }
        let mut free: Vec<_> = connected.into_iter().filter(|r| !busy.contains(&r.id.to_string())).collect();
        free.sort_by_key(|r| r.accelerator == "NONE"); // GPUs first.
        let Some(r) = free.into_iter().next() else {
            return refuse("The connected Colab runtime is already running a job.");
        };
        let gpus = self.store.latest_samples().await?.iter().find(|s| s.runtime_id == r.id).map_or(0, |s| s.host.gpus.len() as u32);
        if device(&r) == "cuda" && gpus == 0 {
            return refuse("The runtime was listed with a GPU, but none answered the telemetry check.");
        }
        match (spec.mixed_precision.as_str(), r.accelerator.as_str()) {
            ("fp16", "NONE") => return refuse("fp16 training needs a GPU, and the connected runtime has none."),
            ("bf16", "T4") => return refuse("T4 GPUs have no native bf16 support. Use fp16."),
            _ => {}
        }
        let worker = Worker { runtime_id: r.id, account_id: account.id, provider: ProviderKind::Colab, is_compute_account: account.is_compute, gpus: gpus.max(1) };
        scheduler::validate(&[worker], spec.ranks()).map_err(|e| JobError::Conflict(e.to_string()))?;
        Ok(r)
    }

    fn colab_root(&self, id: Uuid) -> String {
        format!("{}/{id}", self.paths.colab_root)
    }

    async fn colab_runtime(&self, job: &Job) -> anyhow::Result<Runtime> {
        let id = Uuid::parse_str(job.external_ref.as_deref().context("the job has no runtime")?)?;
        self.store.runtime(id).await?.context("the runtime's account was removed")
    }

    async fn helper<T: DeserializeOwned>(&self, r: &Runtime, id: Uuid, mut request: Value) -> Result<T, JupyterError> {
        request["root"] = json!(self.colab_root(id));
        let code = include_str!("colab_helper.py").replace("@PAYLOAD@", &BASE64_STANDARD.encode(request.to_string()));
        let (jupyter, kernel) = self.cluster.helper_kernel(r).await?;
        let out = jupyter.execute(&kernel, &code, Duration::from_secs(600)).await?;
        out.lines().find_map(|l| l.strip_prefix("NOOS_RESULT ")).and_then(|l| serde_json::from_str(l).ok())
            .ok_or_else(|| JupyterError::Protocol("the runtime gave no usable answer".into()))
    }

    pub(crate) async fn run_colab(&self, job: &Job, checkpoint: Option<PathBuf>) -> anyhow::Result<()> {
        let r = self.colab_runtime(job).await?;
        let mut env = self.env(&job.spec);
        if let Some(from) = job.spec.resume_from {
            let newest = match checkpoint {
                Some(path) => path,
                None => self.local_checkpoint(from, true).await?.context("no intact checkpoint to resume from")?.path,
            };
            self.upload(&r, job.id, &newest).await.context("could not upload the checkpoint")?;
            env.insert("NOOS_RESUME_DIR", format!("{}/resume", self.colab_root(job.id)));
        }
        let payload = json!({"root": self.colab_root(job.id), "files": self.source_files(job.id)?, "env": env, "nproc": job.spec.ranks(),
                             "device": device(&r), "script": job.spec.script, "args": job.spec.args});
        let code = include_str!("colab_start.py").replace("@PAYLOAD@", &BASE64_STANDARD.encode(payload.to_string()));
        ensure!(code.len() <= SOURCE_LIMIT, "The job files are too large. Have the script download its data instead.");
        let jupyter = self.cluster.jupyter(r.id).context("the runtime is no longer connected")?;
        let kernel = jupyter.start_kernel().await?;
        jupyter.submit(&kernel, &code).await?;
        self.set(job.id, JobState::Running, None).await;
        self.watch_colab(job).await;
        let _ = jupyter.delete_kernel(&kernel).await; // Already gone if the runtime ended.
        Ok(())
    }

    /// Follows a started job to its end. Also used after a controller restart.
    pub(crate) async fn watch_colab(&self, job: &Job) {
        let have = self.saved_lines(job.id).await;
        let (sender, receiver) = mpsc::channel(256);
        let (result, saved) = tokio::join!(self.poll_colab(job, sender), self.ingest(job.id, receiver, have));
        if let Err(e) = saved {
            tracing::error!(job = %job.id, "could not save the log: {e:#}");
        }
        let code = match result {
            Ok(code) => code,
            Err(e) => {
                let kept = checkpoints(&self.dir(job.id).join("work/checkpoints"));
                let hint = if kept.is_empty() { "No checkpoint had been copied here." } else { "The last copied checkpoint is kept; continue with resume_from." };
                return self.set(job.id, JobState::Failed, Some(&format!("{e:#}. {hint}"))).await;
            }
        };
        self.set(job.id, JobState::Collecting, None).await;
        let collected = self.collect(job).await;
        let reason = if code == 0 { None } else { Some(self.exit_reason(job.id).await.unwrap_or("The training process failed; see the log.".into())) };
        let download = collected.err().map(|e| format!("Its files could not be downloaded: {e:#}"));
        match (reason, download) {
            (None, None) => self.set(job.id, JobState::Succeeded, None).await,
            (None, Some(d)) => self.set(job.id, JobState::Failed, Some(&format!("Training finished. {d}"))).await,
            (Some(r), d) => self.set(job.id, JobState::Failed, Some(&[Some(r), d].into_iter().flatten().collect::<Vec<_>>().join(" "))).await,
        }
    }

    async fn poll_colab(&self, job: &Job, lines: mpsc::Sender<String>) -> anyhow::Result<i32> {
        let (mut offset, mut partial, mut silent) = (0, Vec::new(), 0);
        let mut copied: Option<(Instant, String)> = None;
        loop {
            let r = self.colab_runtime(job).await?;
            if r.state == RuntimeState::Expired {
                bail!("Colab ended the runtime before the job finished");
            }
            let p: Poll = match self.helper(&r, job.id, json!({"op": "poll", "offset": offset})).await {
                Ok(p) => p,
                Err(e) => {
                    // Unknown is not failed: only Google no longer listing the runtime ends the job.
                    tracing::warn!(job = %job.id, "cannot reach the runtime: {e}");
                    self.set(job.id, JobState::Running, Some(&format!("Cannot reach the runtime, retrying: {e}"))).await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    self.cluster.refresh(r.account_id).await;
                    silent = -1;
                    continue;
                }
            };
            if silent == -1 {
                self.set(job.id, JobState::Running, None).await;
                silent = 0;
            }
            let data = BASE64_STANDARD.decode(&p.data)?;
            offset += data.len();
            partial.extend_from_slice(&data);
            while let Some(end) = partial.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = partial.drain(..=end).collect();
                let _ = lines.send(String::from_utf8_lossy(&line).trim_end().to_owned()).await;
            }
            if !data.is_empty() {
                continue; // There may be more; the exit marker counts only once the log is read.
            }
            if let Some(code) = p.exit {
                if !partial.is_empty() {
                    let _ = lines.send(String::from_utf8_lossy(&partial).trim_end().to_owned()).await;
                }
                return Ok(code);
            }
            // The exit marker follows the process end by a moment, and starting takes a while.
            silent = if p.alive { 0 } else { silent + 1 };
            if silent > if p.started { 5 } else { 30 } {
                bail!("The job stopped without reporting a result; its kernel was probably restarted");
            }
            if self.store.job(job.id).await?.is_some_and(|j| j.state == JobState::Cancelled) {
                let _: Result<Value, _> = self.helper(&r, job.id, json!({"op": "kill"})).await;
            }
            self.copy_checkpoint(job, &r, &mut copied).await;
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    async fn copy_checkpoint(&self, job: &Job, r: &Runtime, copied: &mut Option<(Instant, String)>) {
        if copied.as_ref().is_some_and(|(at, _)| at.elapsed() < CHECKPOINT_EVERY) {
            return;
        }
        let events = self.store.job_events(job.id, "checkpoint", 1).await.unwrap_or_default();
        let Some(name) = events.first().and_then(|e| e["file"].as_str()).map(String::from) else { return };
        if copied.as_ref().is_some_and(|(_, n)| *n == name) {
            return;
        }
        match self.download(r, job.id, &name).await {
            Ok(()) => {
                let folder = self.dir(job.id).join("work/checkpoints");
                for old in checkpoints(&folder).into_iter().skip(KEEP_CHECKPOINTS) {
                    let _ = tokio::fs::remove_file(old).await;
                }
                *copied = Some((Instant::now(), name));
            }
            // The script may have replaced the file meanwhile; the next pass takes the newer one.
            Err(e) => tracing::warn!(job = %job.id, "checkpoint not copied: {e:#}"),
        }
    }

    async fn collect(&self, job: &Job) -> anyhow::Result<()> {
        let r = self.colab_runtime(job).await?;
        let files: Vec<Remote> = self.helper(&r, job.id, json!({"op": "list"})).await?;
        let mut have: HashMap<u64, PathBuf> = HashMap::new();
        for f in files {
            let target = self.target(job.id, &f.name)?;
            // checkpoint.pt is a second name for the newest file in checkpoints/.
            if let Some(same) = have.get(&f.inode) {
                let _ = tokio::fs::remove_file(&target).await;
                tokio::fs::hard_link(same, &target).await?;
                continue;
            }
            // Checkpoint names contain their hash, and were verified when copied earlier.
            let known = f.name.starts_with("checkpoints/") && target.metadata().is_ok_and(|m| m.len() == f.bytes);
            if !known {
                self.download(&r, job.id, &f.name).await.with_context(|| f.name.clone())?;
            }
            have.insert(f.inode, target);
        }
        let _: Result<Value, _> = self.helper(&r, job.id, json!({"op": "clean"})).await;
        Ok(())
    }

    /// Names come from the runtime, so they must not point outside the job folder.
    fn target(&self, id: Uuid, name: &str) -> anyhow::Result<PathBuf> {
        ensure!(!name.is_empty() && Path::new(name).components().all(|c| matches!(c, Component::Normal(_))), "unsafe file name {name:?}");
        Ok(self.dir(id).join("work").join(name))
    }

    async fn download(&self, r: &Runtime, id: Uuid, name: &str) -> anyhow::Result<()> {
        let target = self.target(id, name)?;
        tokio::fs::create_dir_all(target.parent().context("no parent folder")?).await?;
        let remote = format!("work/{name}");
        let expected: String = self.helper(r, id, json!({"op": "digest", "name": remote})).await?;
        let part = self.dir(id).join("download.part");
        let mut file = tokio::fs::File::create(&part).await?;
        let (mut hash, mut offset) = (Sha256::new(), 0);
        loop {
            let _: Value = self.helper(r, id, json!({"op": "cut", "name": remote, "offset": offset, "bytes": PART})).await?;
            let jupyter = self.cluster.jupyter(r.id).context("the runtime is no longer connected")?;
            let data = BASE64_STANDARD.decode(jupyter.read_file(&format!("{}/part", self.colab_root(id))).await?)?;
            hash.update(&data);
            file.write_all(&data).await?;
            offset += data.len() as u64;
            if (data.len() as u64) < PART {
                break;
            }
        }
        file.sync_all().await?;
        ensure!(format!("{:x}", hash.finalize()) == expected, "the file changed or was damaged in transfer");
        tokio::fs::rename(part, target).await?;
        Ok(())
    }

    async fn upload(&self, r: &Runtime, id: Uuid, path: &Path) -> anyhow::Result<()> {
        let name = format!("resume/{}", path.file_name().and_then(|n| n.to_str()).context("bad file name")?);
        let _: Value = self.helper(r, id, json!({"op": "mkdir"})).await?;
        let mut file = tokio::fs::File::open(path).await?;
        let (mut hash, mut offset) = (Sha256::new(), 0);
        loop {
            let mut data = Vec::new();
            (&mut file).take(PART).read_to_end(&mut data).await?;
            if data.is_empty() {
                break;
            }
            hash.update(&data);
            let jupyter = self.cluster.jupyter(r.id).context("the runtime is no longer connected")?;
            jupyter.write_file(&format!("{}/part", self.colab_root(id)), &BASE64_STANDARD.encode(&data)).await?;
            let _: Value = self.helper(r, id, json!({"op": "append", "name": name, "offset": offset})).await?;
            offset += data.len() as u64;
        }
        let remote: String = self.helper(r, id, json!({"op": "digest", "name": name})).await?;
        ensure!(remote == format!("{:x}", hash.finalize()) && name.ends_with(&format!("-{remote}.pt")),
            "the checkpoint changed or was damaged in transfer");
        Ok(())
    }
}
