//! User-initiated recovery from a Colab checkpoint copied to this controller.
use crate::jobs::{JobError, Jobs};
use chrono::{DateTime, Utc};
use noos_core::{Job, JobState, ProviderKind, checkpoints};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
};
use uuid::Uuid;

#[derive(Serialize)]
pub(crate) struct Checkpoint {
    step: u64,
    bytes: u64,
    saved_at: DateTime<Utc>,
    fallback: bool,
    #[serde(skip)]
    pub(crate) path: PathBuf,
}

#[derive(Serialize)]
pub(crate) struct Recovery {
    checkpoint: Option<Checkpoint>,
    blocked: Option<String>,
    accelerator: Option<String>,
    runtime_id: Option<Uuid>,
    needs_runtime: bool,
    resumed_job_id: Option<Uuid>,
}

// Match the format written by train.save_checkpoint. A partial download or a
// file with just the right prefix and extension is not a checkpoint.
fn inspect(path: &Path, verify: bool) -> Option<Checkpoint> {
    let name = path.file_name()?.to_str()?;
    let (step, digest) = name.strip_prefix("step-")?.strip_suffix(".pt")?.split_once('-')?;
    if step.len() != 12
        || !step.bytes().all(|b| b.is_ascii_digit())
        || digest.len() != 64
        || !digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return None;
    }
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    if verify {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(path).ok()?, &mut hash).ok()?;
        if format!("{:x}", hash.finalize()) != digest {
            return None;
        }
    }
    Some(Checkpoint {
        step: step.parse().ok()?,
        bytes: meta.len(),
        saved_at: meta.modified().ok()?.into(),
        path: path.to_owned(),
        fallback: false,
    })
}

fn latest(folder: &Path, verify: bool) -> Option<Checkpoint> {
    if !folder.symlink_metadata().ok()?.is_dir() {
        return None;
    }
    checkpoints(folder).into_iter().enumerate().find_map(|(i, path)| {
        let mut checkpoint = inspect(&path, verify)?;
        checkpoint.fallback = i > 0;
        Some(checkpoint)
    })
}

impl Jobs {
    pub(crate) async fn local_checkpoint(&self, id: Uuid, verify: bool) -> anyhow::Result<Option<Checkpoint>> {
        let folder = self.dir(id).join("work/checkpoints");
        // Reading a multi-GB model must not hold the scheduler lock or a Tokio worker.
        Ok(tokio::task::spawn_blocking(move || latest(&folder, verify)).await?)
    }

    async fn continuation(&self, id: Uuid) -> Result<Option<Uuid>, JobError> {
        Ok(self
            .store
            .jobs()
            .await?
            .into_iter()
            .find(|j| {
                j.spec.provider == ProviderKind::Colab
                    && j.spec.resume_from == Some(id)
                    && !matches!(j.state, JobState::Failed | JobState::Cancelled)
            })
            .map(|j| j.id))
    }

    pub(crate) async fn recovery(&self, id: Uuid) -> Result<Recovery, JobError> {
        let job = self.get(id).await?;
        if job.spec.provider != ProviderKind::Colab {
            return Err(JobError::Invalid("Recovery is available only for Colab jobs.".into()));
        }
        // A running job only needs metadata for the progress display.
        let checkpoint = self.local_checkpoint(id, job.state == JobState::Failed).await?;
        let mut info = Recovery {
            checkpoint,
            blocked: None,
            accelerator: None,
            runtime_id: None,
            needs_runtime: false,
            resumed_job_id: None,
        };
        let blocked = if job.state != JobState::Failed {
            "Only failed Colab jobs can be resumed.".into()
        } else if let Some(child) = self.continuation(id).await? {
            info.resumed_job_id = Some(child);
            "A continuation already exists.".into()
        } else if info.checkpoint.is_none() {
            "No intact checkpoint is available on this computer.".into()
        } else if !self.dir(id).join("src").join(&job.spec.script).symlink_metadata().is_ok_and(|m| m.is_file()) {
            "The original training script is missing.".into()
        } else {
            match self.place_on_colab(&job.spec).await {
                Ok(runtime) => {
                    info.accelerator = Some(runtime.accelerator);
                    info.runtime_id = Some(runtime.id);
                    return Ok(info);
                }
                Err(JobError::Conflict(reason)) => {
                    info.needs_runtime = true;
                    reason
                }
                Err(e) => return Err(e),
            }
        };
        info.blocked = Some(blocked);
        Ok(info)
    }

    pub(crate) async fn resume_colab(
        self: &Arc<Self>,
        id: Uuid,
        expected_runtime: Option<Uuid>,
    ) -> Result<Job, JobError> {
        let parent = self.get(id).await?;
        if parent.spec.provider != ProviderKind::Colab || parent.state != JobState::Failed {
            return Err(JobError::Conflict("Only failed Colab jobs can be resumed.".into()));
        }
        let checkpoint = self
            .local_checkpoint(id, true)
            .await?
            .ok_or_else(|| JobError::Conflict("No intact checkpoint is available on this computer.".into()))?;
        let files =
            self.submitted_files(id).map_err(|_| JobError::Conflict("Cannot read the original job files.".into()))?;
        let mut spec = parent.spec;
        spec.resume_from = Some(id);

        // Recheck after verification. Two browser tabs can both have a ready preview.
        let _guard = self.colab_start.lock().await;
        if self.continuation(id).await?.is_some() {
            return Err(JobError::Conflict("A continuation already exists.".into()));
        }
        let runtime = self.place_on_colab(&spec).await?;
        if expected_runtime.is_some_and(|expected| expected != runtime.id) {
            return Err(JobError::Conflict(
                "The available runtime changed. Check the new runtime before resuming.".into(),
            ));
        }
        let child = self.create(spec, files).await?;
        let child_id = child.id;
        self.launch(child, Some(runtime.id.to_string()), Some(checkpoint.path)).await?;
        self.get(child_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_only_intact_checkpoint_files_in_step_order() {
        let folder = std::env::temp_dir().join(format!("noos-checkpoints-{}", Uuid::new_v4()));
        fs::create_dir(&folder).unwrap();
        let file = |step: u64| folder.join(format!("step-{step:012}-{:x}.pt", Sha256::digest(b"saved")));
        fs::write(folder.join("writing.part"), b"saved").unwrap();
        fs::write(folder.join("step-123.pt"), b"saved").unwrap();
        fs::create_dir(file(100)).unwrap();
        assert!(latest(&folder, true).is_none());

        fs::write(file(4), b"saved").unwrap();
        fs::write(file(12), b"saved").unwrap();
        let checkpoint = latest(&folder, true).unwrap();
        assert_eq!(checkpoint.step, 12);
        assert_eq!(checkpoint.bytes, 5);
        assert!(serde_json::to_value(checkpoint).unwrap().get("path").is_none());

        fs::write(file(12), b"other").unwrap();
        let older = latest(&folder, true).unwrap();
        assert_eq!(older.step, 4);
        assert!(older.fallback);
        fs::remove_file(file(4)).unwrap();
        assert!(latest(&folder, true).is_none());
        fs::remove_dir_all(folder).unwrap();
    }
}
