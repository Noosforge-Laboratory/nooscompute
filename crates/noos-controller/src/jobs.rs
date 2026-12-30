//! Job lifecycle: validate, place, run, follow the log, collect files.
use crate::{Cluster, Notifier, Targets, platform};
use anyhow::Context;
use base64::{Engine, prelude::BASE64_STANDARD};
use noos_core::{scheduler::{self, Worker}, *};
use noos_providers::{bridge::BridgeError, kaggle::{self, Kaggle}};
use noos_store::Store;
use serde_json::{Value, json};
use std::{collections::{BTreeMap, HashMap}, path::{Component, Path, PathBuf}, process::Stdio, sync::{Arc, Mutex, OnceLock, Weak}, time::Duration};
use tokio::{io::{AsyncBufReadExt, AsyncWriteExt, BufReader}, process::Command, sync::{mpsc}};
use uuid::Uuid;

/// Kaggle stores the job as kernel source, which is meant for code, not data.
const KAGGLE_SOURCE_LIMIT: usize = 900_000;
pub(crate) const LOCAL_PROCESSES: u32 = 4;

pub enum JobError {
    Invalid(String),
    Conflict(String),
    NotFound(&'static str),
    Internal(anyhow::Error),
}
impl<E: Into<anyhow::Error>> From<E> for JobError {
    fn from(e: E) -> Self {
        Self::Internal(e.into())
    }
}
fn invalid<T>(message: impl Into<String>) -> Result<T, JobError> {
    Err(JobError::Invalid(message.into()))
}

pub struct JobPaths {
    pub data: PathBuf,
    /// Folder that contains the `nooscompute` Python package.
    pub package: PathBuf,
    /// Python with PyTorch, for local CPU jobs.
    pub python: PathBuf,
    /// Folder for jobs on a Colab runtime.
    pub colab_root: String,
}

pub struct Jobs {
    pub store: Store,
    pub kaggle: Kaggle,
    pub(crate) cluster: Arc<Cluster>,
    pub(crate) paths: JobPaths,
    /// Process group ids of running local jobs.
    local: Mutex<HashMap<Uuid, u32>>,
    /// Keep runtime selection and claiming together, including starts from the SDK.
    pub(crate) colab_start: tokio::sync::Mutex<()>,
    /// Knows the rented machines. Weak, because it holds these jobs.
    pub(crate) machines: OnceLock<Weak<Targets>>,
    pub notify: OnceLock<Arc<Notifier>>,
}

/// Splits a log line into user output and a launcher event. Progress bars leave their line
/// unfinished, so an event can follow other text on the same line.
fn split_event(line: &str) -> (&str, Option<Value>) {
    line.rfind("NOOS {")
        .and_then(|at| serde_json::from_str(&line[at + 5..]).ok().map(|e| (&line[..at], Some(e))))
        .unwrap_or((line, None))
}

fn plain_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!((parts.next(), parts.next()), (Some(Component::Normal(_)), None)) && !name.starts_with('.')
}

fn validate(spec: &JobSpec, files: &BTreeMap<String, String>) -> Result<(), JobError> {
    if spec.data_parallel == 0 || spec.pipeline_parallel == 0 {
        return invalid("data_parallel and pipeline_parallel must be at least 1.");
    }
    match (spec.strategy.as_str(), spec.data_parallel, spec.pipeline_parallel) {
        ("ddp" | "fsdp", _, 1) | ("pipeline", 1, 2..) | ("hybrid", 2.., 2..) => {}
        ("ddp" | "fsdp", ..) => return invalid("ddp and fsdp need pipeline_parallel=1. Use strategy=\"hybrid\" to combine data_parallel and pipeline_parallel."),
        ("pipeline", ..) => return invalid("pipeline needs data_parallel=1 and pipeline_parallel of at least 2."),
        ("hybrid", ..) => return invalid("hybrid needs data_parallel and pipeline_parallel of at least 2, so at least four GPUs."),
        (s, ..) => return invalid(format!("Unknown strategy {s:?}. Use ddp, fsdp, pipeline or hybrid.")),
    }
    if !files.contains_key(&spec.script) {
        return invalid("The training script is missing from the job files.");
    }
    if let Some(bad) = files.keys().find(|n| !plain_name(n) || *n == "nooscompute") {
        return invalid(format!("Invalid file name: {bad}"));
    }
    match (spec.provider, spec.mixed_precision.as_str()) {
        (_, "no") | (ProviderKind::Colab | ProviderKind::Ssh, "fp16" | "bf16") | (ProviderKind::Kaggle, "fp16") | (ProviderKind::LocalCpu, "bf16") => {}
        (ProviderKind::Kaggle, "bf16") => return invalid("T4 GPUs have no native bf16 support. Use fp16."),
        (ProviderKind::LocalCpu, "fp16") => return invalid("fp16 training needs a GPU."),
        (_, p) => return invalid(format!("mixed_precision {p:?} is not supported here.")),
    }
    if spec.machine.is_some() && spec.provider != ProviderKind::Ssh {
        return invalid("machine=... is only for provider=\"ssh\".");
    }
    let gpus = match spec.provider {
        ProviderKind::Kaggle => kaggle::GPUS,
        ProviderKind::LocalCpu => LOCAL_PROCESSES,
        ProviderKind::Colab if spec.ranks() > 1 => return invalid(
            "Colab jobs use one GPU: Google gives one per runtime, and free Colab prohibits distributed workers. Use strategy=\"ddp\" with data_parallel=1, or use provider=\"kaggle\" for two GPUs."),
        ProviderKind::Colab | ProviderKind::Ssh => return Ok(()), // Placed on an actual runtime or machine when the job starts.
    };
    let worker = Worker { runtime_id: Uuid::nil(), account_id: Uuid::nil(), provider: spec.provider, is_compute_account: true, gpus };
    scheduler::validate(&[worker], spec.ranks()).map_err(|e| JobError::Invalid(e.to_string()))
}

impl Jobs {
    pub fn new(cluster: Arc<Cluster>, kaggle: Kaggle, paths: JobPaths) -> Arc<Self> {
        Arc::new(Self { store: cluster.store.clone(), kaggle, paths, cluster, local: Mutex::default(), colab_start: Default::default(), machines: OnceLock::new(), notify: OnceLock::new() })
    }

    pub(crate) fn dir(&self, id: Uuid) -> PathBuf {
        self.paths.data.join(id.to_string())
    }

    pub async fn get(&self, id: Uuid) -> Result<Job, JobError> {
        self.store.job(id).await?.ok_or(JobError::NotFound("Job"))
    }

    pub(crate) async fn set(&self, id: Uuid, state: JobState, error: Option<&str>) {
        let changed = loop {
            match self.store.set_job_state(id, state, error).await {
                Ok(changed) => break changed,
                Err(e) => tracing::error!(job = %id, "could not save job state {}: {e:#}", state.as_str()),
            }
            if !state.is_terminal() {
                break false; // The next check sets it again.
            }
            // A lost final state would leave the job unfinished forever, e.g. while the disk is full.
            tokio::time::sleep(Duration::from_secs(10)).await;
        };
        if changed && state.is_terminal() && let Some(notify) = self.notify.get().cloned() && let Ok(Some(job)) = self.store.job(id).await {
            tokio::spawn(async move { notify.job(&job).await });
        }
        let _ = self.cluster.events.send(json!({"type": "job", "job_id": id, "state": state}));
    }

    pub async fn create(&self, spec: JobSpec, files: BTreeMap<String, String>) -> Result<Job, JobError> {
        validate(&spec, &files)?;
        if let Some(from) = spec.resume_from {
            let old = self.get(from).await?;
            if spec.provider == ProviderKind::Kaggle && old.spec.provider != ProviderKind::Kaggle {
                return invalid("A Kaggle job can resume only from another Kaggle job.");
            }
            if !old.state.is_terminal() {
                return Err(JobError::Conflict("The job to resume from has not finished.".into()));
            }
            if spec.provider != ProviderKind::Kaggle && checkpoints(&self.dir(from).join("work/checkpoints")).is_empty() {
                return invalid("The job to resume from has no checkpoint on this computer.");
            }
        }
        let decoded = files.iter()
            .map(|(n, d)| BASE64_STANDARD.decode(d).map(|d| (n, d)))
            .collect::<Result<Vec<_>, _>>()
            .or_else(|_| invalid("Job files must be base64."))?;
        let id = Uuid::new_v4();
        let (src, work) = (self.dir(id).join("src"), self.dir(id).join("work"));
        tokio::fs::create_dir_all(&src).await?;
        tokio::fs::create_dir_all(&work).await?;
        for (name, data) in decoded {
            tokio::fs::write(src.join(name), data).await?;
        }
        self.store.add_job(id, &spec).await?;
        self.get(id).await
    }

    pub async fn start(self: &Arc<Self>, id: Uuid) -> Result<(), JobError> {
        let job = self.get(id).await?;
        if job.spec.provider == ProviderKind::Colab {
            let _guard = self.colab_start.lock().await;
            if self.get(id).await?.state != JobState::Created {
                return Err(JobError::Conflict("This job was already started.".into()));
            }
            let runtime = self.place_on_colab(&job.spec).await?;
            return self.launch(job, Some(runtime.id.to_string()), None).await;
        }
        if job.spec.provider == ProviderKind::Ssh {
            let _guard = self.colab_start.lock().await;
            if self.get(id).await?.state != JobState::Created {
                return Err(JobError::Conflict("This job was already started.".into()));
            }
            let machine = self.place_on_machine(&job.spec).await?;
            return self.launch(job, Some(machine), None).await;
        }
        self.launch(job, None, None).await
    }

    pub(crate) async fn launch(self: &Arc<Self>, mut job: Job, place: Option<String>, checkpoint: Option<PathBuf>) -> Result<(), JobError> {
        let id = job.id;
        if let Some(place) = place {
            self.store.set_job_ref(id, &place, "").await?;
            job.external_ref = Some(place);
        }
        if !self.store.claim_job(id).await? {
            return Err(JobError::Conflict("This job was already started.".into()));
        }
        self.set(id, JobState::Submitting, None).await;
        let jobs = self.clone();
        tokio::spawn(async move {
            let result = match job.spec.provider {
                ProviderKind::Kaggle => jobs.run_kaggle(&job).await,
                ProviderKind::Colab | ProviderKind::Ssh => jobs.run_remote(&job, checkpoint).await,
                _ => jobs.run_local(&job).await,
            };
            if let Err(e) = result {
                tracing::error!(job = %id, "job failed: {e:#}");
                jobs.set(id, JobState::Failed, Some(&format!("{e:#}"))).await;
            }
        });
        Ok(())
    }

    /// Jobs on other machines run without us, so they are followed again. Local ones died with the controller.
    pub async fn resume_after_restart(self: &Arc<Self>) -> anyhow::Result<()> {
        for job in self.store.jobs().await? {
            if job.state.is_terminal() || job.state == JobState::Created {
                continue;
            }
            match job.external_ref.clone() {
                Some(reference) if job.spec.provider == ProviderKind::Kaggle => {
                    let jobs = self.clone();
                    tokio::spawn(async move { jobs.watch_kaggle(job.id, &reference).await });
                }
                // While submitting, the code may never have reached the runtime.
                Some(_) if matches!(job.spec.provider, ProviderKind::Colab | ProviderKind::Ssh) && job.state != JobState::Submitting => {
                    let jobs = self.clone();
                    tokio::spawn(async move { jobs.watch_remote(&job).await });
                }
                _ => self.set(job.id, JobState::Failed, Some("The controller stopped while this job was running.")).await,
            }
        }
        Ok(())
    }

    pub async fn cancel(&self, id: Uuid) -> Result<(), JobError> {
        let job = self.get(id).await?;
        if job.state.is_terminal() {
            return Err(JobError::Conflict("This job has already finished.".into()));
        }
        if job.spec.provider == ProviderKind::Kaggle && job.state != JobState::Created {
            return Err(JobError::Conflict(format!(
                "Kaggle's client cannot stop a run. Stop it on its page: {}", job.url.as_deref().unwrap_or("https://www.kaggle.com/code"))));
        }
        // Recorded first, so the exit caused by the signal is not reported as a failure.
        self.set(id, JobState::Cancelled, None).await;
        let group = self.local.lock().unwrap().get(&id).copied();
        if let Some(group) = group {
            platform::terminate_group(group).await;
        }
        Ok(())
    }

    pub async fn stop_local(&self) {
        let groups: Vec<u32> = self.local.lock().unwrap().values().copied().collect();
        for g in groups {
            platform::terminate_group(g).await;
        }
    }

    pub(crate) fn env(&self, spec: &JobSpec) -> BTreeMap<&'static str, String> {
        BTreeMap::from([("NOOS_STRATEGY", spec.strategy.clone()), ("NOOS_PIPELINE_PARALLEL", spec.pipeline_parallel.to_string()), ("NOOS_MIXED_PRECISION", spec.mixed_precision.clone())])
    }

    async fn run_local(&self, job: &Job) -> anyhow::Result<()> {
        let dir = self.dir(job.id);
        let mut command = Command::new(&self.paths.python);
        command.args(["-m", "nooscompute.launch", "--device=cpu"])
            .arg(format!("--nproc={}", job.spec.ranks()))
            .arg(dir.join("src").join(&job.spec.script)).args(&job.spec.args)
            .current_dir(dir.join("work")).env("PYTHONPATH", &self.paths.package).env("PYTHONUTF8", "1").envs(self.env(&job.spec))
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        platform::own_group(&mut command);
        if let Some(from) = job.spec.resume_from {
            command.env("NOOS_RESUME_DIR", self.dir(from).join("work"));
        }
        let mut child = command.spawn().context("could not start local Python")?;
        let group = child.id().context("the local job ended immediately")?;
        self.local.lock().unwrap().insert(job.id, group);
        self.set(job.id, JobState::Running, None).await;
        if self.store.job(job.id).await?.is_some_and(|j| j.state == JobState::Cancelled) {
            platform::terminate_group(group).await; // Cancelled before the process existed.
        }

        let (sender, receiver) = mpsc::channel(256);
        let read = async |stream: Option<Box<dyn tokio::io::AsyncRead + Send + Unpin>>, sender: mpsc::Sender<String>| {
            let mut lines = BufReader::new(stream.expect("stream is piped")).split(b'\n');
            while let Ok(Some(l)) = lines.next_segment().await {
                let _ = sender.send(String::from_utf8_lossy(&l).trim_end().to_owned()).await;
            }
        };
        let out = child.stdout.take().map(|s| Box::new(s) as _);
        let err = child.stderr.take().map(|s| Box::new(s) as _);
        let (_, _, reason, status) = tokio::join!(read(out, sender.clone()), read(err, sender), self.ingest(job.id, receiver, 0), child.wait());
        self.local.lock().unwrap().remove(&job.id);
        match (status?.success(), reason?) {
            (true, _) => self.set(job.id, JobState::Succeeded, None).await,
            (false, reason) => self.set(job.id, JobState::Failed, Some(&reason.unwrap_or("The training process failed; see the log.".into()))).await,
        }
        Ok(())
    }

    /// Writes log lines and stores the events among them, skipping the first `skip` lines.
    /// Returns the launcher's explanation if the run failed.
    pub(crate) async fn ingest(&self, id: Uuid, mut lines: mpsc::Receiver<String>, skip: usize) -> anyhow::Result<Option<String>> {
        let mut log = tokio::fs::OpenOptions::new().create(true).append(true).open(self.dir(id).join("log.txt")).await?;
        let (mut seen, mut reason) = (0, None);
        while let Some(line) = lines.recv().await {
            seen += 1;
            if seen <= skip {
                continue;
            }
            log.write_all(format!("{}\n", line.replace('\r', " ")).as_bytes()).await?;
            log.flush().await?;
            let (_, Some(event)) = split_event(&line) else { continue };
            let Some(kind) = event["type"].as_str() else { continue };
            if kind == "exit" {
                reason = event["reason"].as_str().map(String::from);
            }
            self.store.add_job_event(id, kind, &event).await?;
            let _ = self.cluster.events.send(json!({"type": "job_event", "job_id": id, "event": event}));
        }
        Ok(reason)
    }

    /// The job's own files plus the `nooscompute` package, base64-encoded.
    pub(crate) fn source_files(&self, id: Uuid) -> anyhow::Result<BTreeMap<String, String>> {
        let mut files = self.submitted_files(id)?;
        files.extend(Self::encode_files(&self.paths.package.join("nooscompute"), "nooscompute/")?);
        Ok(files)
    }

    pub(crate) fn submitted_files(&self, id: Uuid) -> anyhow::Result<BTreeMap<String, String>> {
        Self::encode_files(&self.dir(id).join("src"), "")
    }

    fn encode_files(folder: &Path, prefix: &str) -> anyhow::Result<BTreeMap<String, String>> {
        let mut files = BTreeMap::new();
        for entry in std::fs::read_dir(folder)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                files.insert(format!("{prefix}{}", entry.file_name().to_string_lossy()), BASE64_STANDARD.encode(std::fs::read(entry.path())?));
            }
        }
        Ok(files)
    }

    pub(crate) async fn exit_reason(&self, id: Uuid) -> Option<String> {
        let events = self.store.job_events(id, "exit", 1).await.ok()?;
        events.first()?["reason"].as_str().map(String::from)
    }

    async fn run_kaggle(&self, job: &Job) -> anyhow::Result<()> {
        let spec = &job.spec;
        let files = self.source_files(job.id)?;
        let resume = match spec.resume_from {
            Some(id) => Some(self.store.job(id).await?.and_then(|j| j.external_ref).context("the job to resume from never reached Kaggle")?),
            None => None,
        };
        let payload = json!({"files": files, "env": self.env(spec), "nproc": spec.ranks(), "script": spec.script, "args": spec.args,
                             "resume_slug": resume.as_deref().and_then(|r| r.rsplit('/').next())});
        let code = include_str!("kaggle_main.py").replace("@PAYLOAD@", &BASE64_STANDARD.encode(payload.to_string()));
        anyhow::ensure!(code.len() <= KAGGLE_SOURCE_LIMIT,
            "The job files are too large for a Kaggle script. Put data in a Kaggle dataset and pass it with datasets=[...].");
        let folder = self.dir(job.id).join("push");
        tokio::fs::create_dir_all(&folder).await?;
        tokio::fs::write(folder.join("main.py"), code).await?;

        let slug = format!("nooscompute-{}", &job.id.simple().to_string()[..12]);
        let kernels: Vec<String> = resume.into_iter().collect();
        let pushed = self.kaggle.push(&folder, &slug, &spec.datasets, &kernels, spec.timeout_minutes.map(|m| m.saturating_mul(60)), spec.internet).await?;
        self.store.set_job_ref(job.id, &pushed.reference, &pushed.url).await?;
        if !pushed.invalid_sources.is_empty() {
            tracing::warn!(job = %job.id, "Kaggle ignored inputs: {:?}", pushed.invalid_sources);
            self.store.add_job_event(job.id, "warning", &json!({"type": "warning",
                "message": format!("Kaggle could not attach: {}", pushed.invalid_sources.join(", "))})).await?;
        }
        self.watch_kaggle(job.id, &pushed.reference).await;
        Ok(())
    }

    /// Follows a run until Kaggle reports its end. Lost contact is never treated as a result.
    async fn watch_kaggle(&self, id: Uuid, reference: &str) {
        loop {
            let wait = match self.kaggle.status(reference).await {
                Ok(s) => match s.status.as_str() {
                    "QUEUED" => {
                        self.set(id, JobState::Queued, None).await;
                        10
                    }
                    "COMPLETE" => return self.finish_kaggle(id, reference, JobState::Succeeded, None).await,
                    "ERROR" => return self.finish_kaggle(id, reference, JobState::Failed, s.message).await,
                    "CANCEL_ACKNOWLEDGED" => return self.finish_kaggle(id, reference, JobState::Cancelled, None).await,
                    _ => {
                        self.set(id, JobState::Running, None).await;
                        self.follow(id, reference).await;
                        5
                    }
                },
                Err(BridgeError { message, .. }) => {
                    if let Ok(Some(job)) = self.store.job(id).await {
                        self.set(id, job.state, Some(&format!("Cannot check this run, retrying: {message}"))).await;
                    }
                    30
                }
            };
            tokio::time::sleep(Duration::from_secs(wait)).await;
        }
    }

    pub(crate) async fn saved_lines(&self, id: Uuid) -> usize {
        tokio::fs::read(self.dir(id).join("log.txt")).await.map_or(0, |b| b.iter().filter(|c| **c == b'\n').count())
    }

    async fn follow(&self, id: Uuid, reference: &str) -> Option<String> {
        // Kaggle replays the log from its start, so skip what is already on disk.
        let have = self.saved_lines(id).await;
        let (sender, receiver) = mpsc::channel(256);
        let (followed, reason) = tokio::join!(self.kaggle.follow(reference, sender), self.ingest(id, receiver, have));
        if let Err(e) = followed {
            tracing::warn!(job = %id, "log stream ended: {e}");
        }
        reason.unwrap_or_else(|e| {
            tracing::error!(job = %id, "could not save the log: {e:#}");
            None
        })
    }

    async fn finish_kaggle(&self, id: Uuid, reference: &str, state: JobState, message: Option<String>) {
        self.follow(id, reference).await;
        self.set(id, JobState::Collecting, None).await;
        let reason = self.exit_reason(id).await;
        let mut collected = Ok(());
        for attempt in 0..3 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
            collected = self.kaggle.output(reference, &self.dir(id).join("work")).await;
            if collected.is_ok() {
                break;
            }
        }
        let download = collected.err().map(|e| format!("Its files could not be downloaded and remain on Kaggle: {e}"));
        match (state, download) {
            // The caller expects files, so a run without them is not a success.
            (JobState::Succeeded, Some(d)) => self.set(id, JobState::Failed, Some(&format!("Training finished. {d}"))).await,
            (JobState::Failed, d) => {
                let text = [reason.or(message).or(Some("The Kaggle run failed; see the log.".into())), d].into_iter().flatten().collect::<Vec<_>>().join(" ");
                self.set(id, JobState::Failed, Some(&text)).await;
            }
            (s, d) => self.set(id, s, d.as_deref()).await,
        }
    }

    pub async fn logs(&self, id: Uuid, tail: usize) -> Result<String, JobError> {
        self.get(id).await?;
        let text = tokio::fs::read_to_string(self.dir(id).join("log.txt")).await.unwrap_or_default();
        let lines: Vec<&str> = text.lines()
            .filter_map(|l| match split_event(l) {
                ("", Some(_)) => None,
                (before, _) => Some(before),
            })
            .collect();
        Ok(lines[lines.len().saturating_sub(tail)..].join("\n"))
    }

    pub async fn files(&self, id: Uuid) -> Result<Vec<Value>, JobError> {
        self.get(id).await?;
        let root = self.dir(id).join("work");
        let (mut found, mut pending) = (Vec::new(), vec![root.clone()]);
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir)? {
                let entry = entry?;
                let kind = entry.file_type()?;
                if kind.is_dir() {
                    pending.push(entry.path());
                } else if kind.is_file() {
                    let path = entry.path();
                    let name = path.strip_prefix(&root)?.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>().join("/");
                    found.push(json!({"name": name, "bytes": entry.metadata()?.len()}));
                }
            }
        }
        found.sort_by_key(|f| f["name"].to_string());
        Ok(found)
    }

    pub async fn file(&self, id: Uuid, name: &str) -> Result<PathBuf, JobError> {
        self.get(id).await?;
        let root = self.dir(id).join("work").canonicalize()?;
        // Canonical paths, so neither ".." nor a symlink made by the script can leave the folder.
        match root.join(name).canonicalize() {
            Ok(p) if p.starts_with(&root) && p.is_file() => Ok(p),
            _ => Err(JobError::NotFound("File")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_event;

    #[test]
    fn events_are_found_after_unfinished_output() {
        assert_eq!(split_event("plain"), ("plain", None));
        let (before, event) = split_event("\r 50%|## |NOOS {\"type\":\"metric\"}");
        assert_eq!((before, event.unwrap()["type"].as_str()), ("\r 50%|## |", Some("metric")));
        assert_eq!(split_event("NOOS {broken").1, None);
    }
}
