# Changelog

All notable changes to NoosCompute are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org).

## [Unreleased]

### Added
- Messages on Telegram, Slack, Discord or any webhook when a job succeeds or fails. Off until you create `~/.config/nooscompute/notify.json`; `noos notify test` tries it.
- Hyperparameter sweeps: `compute.sweep(script, {"lr": [...]})` tries every combination or a random part, and ranks the runs.
- Compare up to four runs: any metric in one chart in **Training Jobs**, and `compute.compare(jobs, metric)` in the SDK.
- Training jobs on a rented machine over SSH: `compute.submit(..., provider="ssh")`. They keep running when this computer is off or offline.

### Fixed
- Windows: when one training process of a local job failed, PyTorch's Ctrl+C also reached other programs in the same console window and could stop them. The training processes now have a hidden console of their own.
- Windows: training speed was missing when a step took less than about 15 ms.
- A notebook could fail to connect with "answered HTTP 500" when another kernel was starting in the same session.
- Rented machines: connecting waited a minute when the chosen port was taken there. Such ports are now avoided, and the end of the server is noticed at once.
- Rented machines: a Jupyter server that does not react to being stopped is now ended by force after 10 seconds.

## [0.1.0] - 2026-12-29

First release.

### Added
- Dashboard for GPUs on Kaggle, Colab, this computer and rented machines, with live charts and a system map.
- Python SDK and training jobs: DDP, FSDP and pipeline on two Kaggle GPUs, and one-GPU jobs on Colab.
- Notebook cells on a Kaggle session, with file sync and a kernel that keeps variables and models when the GPU changes.
- Ollama and chat with the model on Kaggle's GPUs.
- Resuming failed Colab jobs from the last intact checkpoint.
- Install scripts for Linux and Windows.

### Not tested on real hardware yet
- The hybrid strategy (needs 4 GPUs), notebook cells on a Colab runtime, and rented machines over SSH.
