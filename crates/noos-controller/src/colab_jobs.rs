//! Jobs that run on another machine without us: one GPU on a runtime of the Colab compute account, or a rented
//! machine over SSH. Both keep their files in one folder there, which `colab_helper.py` reads.
use crate::{Targets, jobs::{JobError, Jobs}};
use anyhow::{Context, anyhow, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use noos_core::{scheduler::{self, Worker}, *};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::{Component, Path, PathBuf}, sync::Arc, time::{Duration, Instant}};
use tokio::{io::{AsyncReadExt, AsyncWriteExt}, sync::mpsc};
use uuid::Uuid;

const PART: u64 = 32 << 20;
/// Over SSH a part of an upload travels inside the program that writes it, so it is smaller.
const UPLOAD_PART: u64 = 8 << 20;
const MACHINE_ROOT: &str = "~/.nooscompute/jobs";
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

enum Place {
    Colab(Runtime),
    /// Its id on the GPUs page.
    Machine(String),
}

impl Place {
    fn word(&self) -> &'static str {
        match self { Self::Colab(_) => "runtime", Self::Machine(_) => "machine" }
    }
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

    fn targets(&self) -> anyhow::Result<Arc<Targets>> {
        self.machines.get().and_then(|t| t.upgrade()).context("rented machines are not available")
    }

    /// The machine this job will run on. It must be free: two jobs would share the GPUs and slow each other down.
    pub(crate) async fn place_on_machine(&self, spec: &JobSpec) -> Result<String, JobError> {
        let (id, label, gpus) = self.targets()?.ready_for_jobs(spec.machine.as_deref()).await.map_err(JobError::Conflict)?;
        if self.busy_machine(&id).await? {
            return Err(JobError::Conflict(format!("{label} is already running a job.")));
        }
        let no_bf16 = gpus.iter().any(|g| g.compute_capability.as_deref().and_then(|c| c.split('.').next()?.parse::<u32>().ok()).is_some_and(|c| c < 8));
        match spec.mixed_precision.as_str() {
            "fp16" if gpus.is_empty() => return Err(JobError::Conflict(format!("fp16 training needs a GPU, and {label} has none."))),
            "bf16" if no_bf16 => return Err(JobError::Conflict(format!("The GPUs of {label} have no native bf16 support. Use fp16."))),
            _ => {}
        }
        let slots = if gpus.is_empty() { crate::jobs::LOCAL_PROCESSES } else { gpus.len() as u32 };
        let worker = Worker { runtime_id: Uuid::nil(), account_id: Uuid::nil(), provider: ProviderKind::Ssh, is_compute_account: true, gpus: slots };
        scheduler::validate(&[worker], spec.ranks()).map_err(|e| JobError::Conflict(format!("{label}: {e}")))?;
        Ok(id)
    }

    pub(crate) async fn busy_machine(&self, id: &str) -> anyhow::Result<bool> {
        Ok(self.store.jobs().await?.iter().any(|j| {
            j.spec.provider == ProviderKind::Ssh && !j.state.is_terminal() && j.state != JobState::Created && j.external_ref.as_deref() == Some(id)
        }))
    }

    fn remote_root(&self, place: &Place, id: Uuid) -> String {
        match place {
            Place::Colab(_) => format!("{}/{id}", self.paths.colab_root),
            Place::Machine(_) => format!("{MACHINE_ROOT}/{id}"),
        }
    }

    async fn place(&self, job: &Job) -> anyhow::Result<Place> {
        let reference = job.external_ref.as_deref().context("the job has no runtime")?;
        if job.spec.provider == ProviderKind::Ssh {
            ensure!(self.targets()?.knows(reference), "The machine was removed from NoosCompute");
            return Ok(Place::Machine(reference.into()));
        }
        Ok(Place::Colab(self.store.runtime(Uuid::parse_str(reference)?).await?.context("the runtime's account was removed")?))
    }

    async fn helper<T: DeserializeOwned>(&self, place: &Place, id: Uuid, mut request: Value) -> anyhow::Result<T> {
        request["root"] = json!(self.remote_root(place, id));
        let code = include_str!("colab_helper.py").replace("@PAYLOAD@", &BASE64_STANDARD.encode(request.to_string()));
        let out = match place {
            Place::Colab(r) => {
                let (jupyter, kernel) = self.cluster.helper_kernel(r).await?;
                jupyter.execute(&kernel, &code, Duration::from_secs(600)).await?
            }
            Place::Machine(m) => self.targets()?.python(m, &code, 600).await?,
        };
        out.lines().find_map(|l| l.strip_prefix("NOOS_RESULT ")).and_then(|l| serde_json::from_str(l).ok())
            .ok_or_else(|| anyhow!("the {} gave no usable answer", place.word()))
    }

    pub(crate) async fn run_remote(&self, job: &Job, checkpoint: Option<PathBuf>) -> anyhow::Result<()> {
        let place = self.place(job).await?;
        let mut env = self.env(&job.spec);
        if let Some(from) = job.spec.resume_from {
            let newest = match checkpoint {
                Some(path) => path,
                None => self.local_checkpoint(from, true).await?.context("no intact checkpoint to resume from")?.path,
            };
            self.upload(&place, job.id, &newest).await.context("could not upload the checkpoint")?;
            env.insert("NOOS_RESUME_DIR", format!("{}/resume", self.remote_root(&place, job.id)));
        }
        let device = match &place {
            Place::Colab(r) => device(r),
            Place::Machine(m) => if self.targets()?.gpus(m).is_empty() { "cpu" } else { "cuda" },
        };
        let payload = json!({"root": self.remote_root(&place, job.id), "files": self.source_files(job.id)?, "env": env, "nproc": job.spec.ranks(),
                             "device": device, "script": job.spec.script, "args": job.spec.args, "detach": matches!(place, Place::Machine(_))});
        let code = include_str!("colab_start.py").replace("@PAYLOAD@", &BASE64_STANDARD.encode(payload.to_string()));
        ensure!(code.len() <= SOURCE_LIMIT, "The job files are too large. Have the script download its data instead.");
        match &place {
            Place::Colab(r) => {
                let jupyter = self.cluster.jupyter(r.id).context("the runtime is no longer connected")?;
                let kernel = jupyter.start_kernel().await?;
                jupyter.submit(&kernel, &code).await?;
                self.set(job.id, JobState::Running, None).await;
                self.watch_remote(job).await;
                let _ = jupyter.delete_kernel(&kernel).await; // Already gone if the runtime ended.
            }
            Place::Machine(m) => {
                if let Err(e) = self.targets()?.python(m, &code, 600).await {
                    // The connection may have ended just after the job began.
                    let began = self.helper::<Poll>(&place, job.id, json!({"op": "poll", "offset": 0})).await.is_ok_and(|p| p.started);
                    ensure!(began, "The job could not be started. {e:#}");
                }
                self.set(job.id, JobState::Running, None).await;
                self.watch_remote(job).await;
            }
        }
        Ok(())
    }

    /// Follows a started job to its end. Also used after a controller restart.
    pub(crate) async fn watch_remote(&self, job: &Job) {
        let have = self.saved_lines(job.id).await;
        let (sender, receiver) = mpsc::channel(256);
        let (result, saved) = tokio::join!(self.poll_remote(job, sender), self.ingest(job.id, receiver, have));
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

    async fn poll_remote(&self, job: &Job, lines: mpsc::Sender<String>) -> anyhow::Result<i32> {
        let (mut offset, mut partial, mut silent) = (0, Vec::new(), 0);
        let mut copied: Option<(Instant, String)> = None;
        loop {
            let r = self.place(job).await?;
            if matches!(&r, Place::Colab(r) if r.state == RuntimeState::Expired) {
                bail!("Colab ended the runtime before the job finished");
            }
            let p: Poll = match self.helper(&r, job.id, json!({"op": "poll", "offset": offset})).await {
                Ok(p) => p,
                Err(e) => {
                    // Unknown is not failed: only Google no longer listing the runtime, or you removing the machine, ends the job.
                    tracing::warn!(job = %job.id, "cannot reach the {}: {e}", r.word());
                    self.set(job.id, JobState::Running, Some(&format!("Cannot reach the {}, retrying: {e}", r.word()))).await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    if let Place::Colab(r) = &r {
                        self.cluster.refresh(r.account_id).await;
                    }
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
                bail!("The job stopped without reporting a result; its {} was probably restarted", if matches!(r, Place::Colab(_)) { "kernel" } else { "machine" });
            }
            if self.store.job(job.id).await?.is_some_and(|j| j.state == JobState::Cancelled) {
                let _: Result<Value, _> = self.helper(&r, job.id, json!({"op": "kill"})).await;
            }
            self.copy_checkpoint(job, &r, &mut copied).await;
            // Every look at a machine is a new SSH connection.
            tokio::time::sleep(Duration::from_secs(if matches!(r, Place::Colab(_)) { 2 } else { 5 })).await;
        }
    }

    async fn copy_checkpoint(&self, job: &Job, r: &Place, copied: &mut Option<(Instant, String)>) {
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
        let r = self.place(job).await?;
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

    async fn download(&self, r: &Place, id: Uuid, name: &str) -> anyhow::Result<()> {
        let target = self.target(id, name)?;
        tokio::fs::create_dir_all(target.parent().context("no parent folder")?).await?;
        let remote = format!("work/{name}");
        let expected: String = self.helper(r, id, json!({"op": "digest", "name": remote})).await?;
        let part = self.dir(id).join("download.part");
        let mut file = tokio::fs::File::create(&part).await?;
        let (mut hash, mut offset) = (Sha256::new(), 0);
        loop {
            let encoded = match r {
                Place::Colab(c) => {
                    let _: Value = self.helper(r, id, json!({"op": "cut", "name": remote, "offset": offset, "bytes": PART})).await?;
                    let jupyter = self.cluster.jupyter(c.id).context("the runtime is no longer connected")?;
                    jupyter.read_file(&format!("{}/part", self.remote_root(r, id))).await?
                }
                Place::Machine(_) => self.helper(r, id, json!({"op": "read", "name": remote, "offset": offset, "bytes": PART})).await?,
            };
            let data = BASE64_STANDARD.decode(encoded)?;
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

    async fn upload(&self, r: &Place, id: Uuid, path: &Path) -> anyhow::Result<()> {
        let name = format!("resume/{}", path.file_name().and_then(|n| n.to_str()).context("bad file name")?);
        let _: Value = self.helper(r, id, json!({"op": "mkdir"})).await?;
        let mut file = tokio::fs::File::open(path).await?;
        let (mut hash, mut offset) = (Sha256::new(), 0);
        loop {
            let mut data = Vec::new();
            (&mut file).take(if matches!(r, Place::Colab(_)) { PART } else { UPLOAD_PART }).read_to_end(&mut data).await?;
            if data.is_empty() {
                break;
            }
            hash.update(&data);
            let mut append = json!({"op": "append", "name": name, "offset": offset});
            match r {
                Place::Colab(c) => {
                    let jupyter = self.cluster.jupyter(c.id).context("the runtime is no longer connected")?;
                    jupyter.write_file(&format!("{}/part", self.remote_root(r, id)), &BASE64_STANDARD.encode(&data)).await?;
                }
                Place::Machine(_) => append["data"] = json!(BASE64_STANDARD.encode(&data)),
            }
            let _: Value = self.helper(r, id, append).await?;
            offset += data.len() as u64;
        }
        let remote: String = self.helper(r, id, json!({"op": "digest", "name": name})).await?;
        ensure!(remote == format!("{:x}", hash.finalize()) && name.ends_with(&format!("-{remote}.pt")),
            "the checkpoint changed or was damaged in transfer");
        Ok(())
    }
}
