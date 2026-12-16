//! Placement rules. They live here, not in the UI, so every client is bound by them.
use crate::ProviderKind;
use std::collections::HashSet;
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct Worker {
    pub runtime_id: Uuid,
    pub account_id: Uuid,
    pub provider: ProviderKind,
    pub is_compute_account: bool,
    pub gpus: u32,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PlacementError {
    #[error("no workers selected")]
    Empty,
    #[error("a job cannot combine Colab runtimes from different Google accounts (Colab FAQ: multiple accounts may not be used to work around resource limits)")]
    MixedColabAccounts,
    #[error("Colab runtimes cannot take part in a multi-worker job (free Colab prohibits distributed computing workers)")]
    ColabMultiWorker,
    #[error("NoosCompute runs work only on the designated Colab compute account")]
    NotComputeAccount,
    #[error("{needed} ranks requested but only {available} available")]
    NotEnoughDevices { needed: u32, available: u32 },
}

/// Whether a notebook may run there. Other Google accounts are shown but not used: moving to another
/// account when one runs out would be a way around Colab's limits, also when done by hand.
pub fn selectable(provider: ProviderKind, is_compute_account: bool) -> Result<(), PlacementError> {
    if provider == ProviderKind::Colab && !is_compute_account {
        return Err(PlacementError::NotComputeAccount);
    }
    Ok(())
}

pub fn validate(workers: &[Worker], ranks: u32) -> Result<(), PlacementError> {
    if workers.is_empty() {
        return Err(PlacementError::Empty);
    }
    let colab: Vec<_> = workers.iter().filter(|w| w.provider == ProviderKind::Colab).collect();
    if colab.iter().map(|w| w.account_id).collect::<HashSet<_>>().len() > 1 {
        return Err(PlacementError::MixedColabAccounts);
    }
    if !colab.is_empty() && workers.len() > 1 {
        return Err(PlacementError::ColabMultiWorker);
    }
    if colab.iter().any(|w| !w.is_compute_account) {
        return Err(PlacementError::NotComputeAccount);
    }
    let available = workers.iter().map(|w| w.gpus).sum();
    if ranks > available {
        return Err(PlacementError::NotEnoughDevices { needed: ranks, available });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(provider: ProviderKind, account_id: Uuid, gpus: u32) -> Worker {
        Worker { runtime_id: Uuid::new_v4(), account_id, provider, is_compute_account: true, gpus }
    }

    #[test]
    fn colab_accounts_never_mix() {
        let ws = [w(ProviderKind::Colab, Uuid::new_v4(), 1), w(ProviderKind::Colab, Uuid::new_v4(), 1)];
        assert_eq!(validate(&ws, 2), Err(PlacementError::MixedColabAccounts));
    }

    #[test]
    fn colab_is_single_worker_and_compute_account_only() {
        let a = Uuid::new_v4();
        let ws = [w(ProviderKind::Colab, a, 1), w(ProviderKind::Ssh, Uuid::new_v4(), 4)];
        assert_eq!(validate(&ws, 2), Err(PlacementError::ColabMultiWorker));
        let mut one = w(ProviderKind::Colab, a, 1);
        assert_eq!(validate(std::slice::from_ref(&one), 1), Ok(()));
        one.is_compute_account = false;
        assert_eq!(validate(&[one], 1), Err(PlacementError::NotComputeAccount));
    }

    #[test]
    fn notebooks_use_one_colab_account() {
        assert_eq!(selectable(ProviderKind::Colab, false), Err(PlacementError::NotComputeAccount));
        assert_eq!(selectable(ProviderKind::Colab, true), Ok(()));
        assert_eq!(selectable(ProviderKind::Ssh, false), Ok(()));
    }

    #[test]
    fn kaggle_dual_gpu_and_ssh_clusters_are_allowed() {
        let a = Uuid::new_v4();
        assert_eq!(validate(&[w(ProviderKind::Kaggle, a, 2)], 2), Ok(()));
        assert_eq!(validate(&[w(ProviderKind::Ssh, a, 2), w(ProviderKind::Ssh, a, 2)], 4), Ok(()));
        assert_eq!(validate(&[w(ProviderKind::Kaggle, a, 2)], 4),
            Err(PlacementError::NotEnoughDevices { needed: 4, available: 2 }));
    }
}
