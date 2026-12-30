<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Noosforge-Laboratory/.github/main/profile/assets/logo-dark.png">
  <img src="https://raw.githubusercontent.com/Noosforge-Laboratory/.github/main/profile/assets/logo-light.png" alt="Noosforge" width="96">
</picture>

<h1>NoosCompute</h1>

<p><b>A local controller for your GPU runtimes</b></p>

<p>Verified Colab connections, real telemetry, and distributed training jobs<br>submitted from JupyterLab.</p>

<p>
<img src="https://img.shields.io/badge/Rust-controller-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust controller">
<img src="https://img.shields.io/badge/Python-3.10+_SDK-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+ SDK">
<img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 19">
<img src="https://img.shields.io/badge/PyTorch-training-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch training">
<img src="https://img.shields.io/badge/Jupyter-kernel-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter kernel">
<img src="https://img.shields.io/badge/Kaggle-2x_T4-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle 2x T4">
<img src="https://img.shields.io/badge/Colab-one_GPU-F9AB00?style=flat-square&logo=googlecolab&logoColor=black" alt="Colab one GPU">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2EAD33?style=flat-square" alt="license Apache-2.0"></a>
</p>

<p>
<a href="#install"><b>Install</b></a> · <a href="#usage"><b>Usage</b></a> · <a href="#architecture"><b>Architecture</b></a> · <a href="docs/install.md"><b>Full guide</b></a> · <a href="#documentation"><b>Documentation</b></a> · <a href="README.vi.md"><b>Tiếng Việt</b></a>
</p>

</div>

---

> **Status:** v0.1. Works on Linux and Windows. [Limits](#limits) says what was tried on real GPUs and what was only tested with stand-in servers.

> **Authors:** Nguyễn Huỳnh Đăng Nhựt ([@nhdnhut](https://github.com/nhdnhut)) · [@BlackMatter-egne](https://github.com/BlackMatter-egne)

> **Why we built it**
>
> People who are learning often have GPUs in several places: Kaggle, Colab, their own computer, a rented machine. Each one connects differently, has its own limits, and can end in the middle of your work. NoosCompute puts them in one place, and shows only what has really answered.

![A finished training job with its loss, throughput and step time](docs/images/training.jpg)

| GPUs | Jupyter | System Map |
|---|---|---|
| ![GPUs page](docs/images/gpus.jpg) | ![Jupyter page](docs/images/jupyter.jpg) | ![System Map page](docs/images/system-map.jpg) |

Screenshots are from the real app on a laptop without an NVIDIA GPU. The job above ran on its CPU; Kaggle and Colab were not connected.

## Features

| Part | What it does |
|---|---|
| **GPUs** | Every GPU you have, with live charts; choose where notebook cells run |
| **Training** | DDP, FSDP, pipeline and hybrid, submitted with `compute.submit` |
| **Jupyter** | Notebooks on your computer, cells on Kaggle's GPUs |
| **Changing GPU** | Variables, models and optimizers are saved and restored in the new place |
| **Resume** | Checkpoints are copied to your computer and checked with SHA-256 |
| **Language models** | Ollama and chat, with the model on Kaggle's GPUs |
| **System Map** | What is connected to what |

## Architecture

```mermaid
flowchart LR
  dash["Dashboard<br/>React"] --> ctl
  sdk["Python SDK<br/>JupyterLab"] --> ctl["Controller<br/>Rust · 127.0.0.1"]
  ctl --> db[("SQLite")]
  ctl -- "Jupyter session, jobs" --> kaggle["Kaggle"]
  ctl -- "Google's official CLI" --> colab["Google Colab"]
  ctl -- "SSH" --> ssh["Rented machine"]
  ctl --> local["GPU or CPU of this computer"]
```

| Layer | Implementation |
|---|---|
| Dashboard | React 19, TypeScript, Vite, Tailwind CSS |
| Controller | Rust and axum. Listens on 127.0.0.1 only and needs a token |
| SDK and kernel | Python 3.10 or newer |
| Bridge | Python, with the official Google Colab and Kaggle libraries |
| Storage | SQLite; Google sign-ins stay in the system keyring |

## Install

Works on Linux and Windows. First install Git, [Node.js](https://nodejs.org) 22+,
[uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs) with a C compiler. The
**[install and user guide](docs/install.md)** has the commands for each system.

Linux:

```sh
git clone https://github.com/Noosforge-Laboratory/nooscompute && cd nooscompute
scripts/setup.sh
noos                                  # starts everything and opens the dashboard
```

Windows (PowerShell):

```powershell
git clone https://github.com/Noosforge-Laboratory/nooscompute; cd nooscompute
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
noos                                  # starts everything and opens the dashboard
```

For two-GPU jobs sign in to Kaggle once: `.venv-kaggle/bin/kaggle auth login`
(Windows: `.venv-kaggle\Scripts\kaggle auth login`). To use the SDK in your own Jupyter environment:
`uv pip install --python PATH_TO_ITS_PYTHON ./python`.

`noos` is the one command: `noos chat` talks to a model in the terminal, `noos status` shows what is
running, `noos stop` ends it all and frees the GPUs, and `noos help` lists the rest. It runs in the
background, so the terminal can be closed.

## Usage

### Train on two GPUs

from nooscompute import Compute
```python
compute = Compute().connect()
job = compute.submit("examples/train_ddp.py", strategy="ddp", data_parallel=2, mixed_precision="fp16")
job.start()
job.metrics(); job.gpu_usage(); job.logs()
job.wait(); job.download("model.pt")
```

Large data belongs in a Kaggle dataset: `datasets=["owner/name"]`. Continue an earlier
run with `resume_from=old_job`.

### Compare runs

`ctx.log(step, loss, val_accuracy=acc)` records any extra number. In **Training Jobs**, tick two to four
jobs to see one metric of all of them in one chart, with each run's arguments and its last, lowest and
highest value. In a notebook: `compute.compare([job1, job2], metric="val_accuracy")`.

### Try several settings

```python
sweep = compute.sweep("train.py", {"lr": [1e-3, 3e-3], "width": [256, 1024]}, metric="val_loss", name="first try")
sweep.run()                          # one after another; at_once=2 for two at a time
sweep.results()                      # best first
sweep.best().download("model.pt")
```

Your script receives the settings as `--lr 0.001 --width 256`. `runs=10` tries only ten combinations, picked
at random; `mode="max"` is for metrics that should be high. Other options are those of `compute.submit`. The
notebook has to stay open, because it starts the next run. To go on after a restart:
`compute.open_sweep("first try", metric="val_loss").run()`. Each run counts toward your GPU quota.

### A model too large for one GPU

```python
compute.submit("examples/train_gpt.py", strategy="fsdp", mixed_precision="fp16")
compute.submit("examples/train_gpt.py", strategy="pipeline", mixed_precision="fp16")
```

| Strategy | What each GPU holds | Needs |
|---|---|---|
| `ddp` | the whole model, its own data | a model that fits one GPU |
| `fsdp` | a slice of every layer | layers in an `nn.ModuleList`, or `prepare(model, layers=[...])` |
| `pipeline` | some of the layers | modules that run one after another |
| `hybrid` | some of the layers, in several pipelines on different data | at least 4 GPUs |

For pipeline and hybrid, list the modules in the order they run (not needed for `nn.Sequential`):

```python
model = ctx.prepare(model, sequence=[model.embed, *model.blocks, model.head])
loss = ctx.train_step(model, optimizer, inputs, targets, loss_fn)
```

`train_step` works with every strategy. Pipeline limits: one input and one target tensor, the same
shape in every batch, no weights shared between modules, and no evaluation during training.
Modules are divided by parameter count, so layers with few weights but much computation can
leave one GPU waiting.

A checkpoint holds the full model and optimizer: rank 0 needs that much CPU memory, and the
disk briefly needs room for three. Jobs can resume each other's checkpoints across strategies.

### Notifications

NoosCompute can write to you when a job succeeds or fails. It is off until you create
`~/.config/nooscompute/notify.json`, readable only by you (`chmod 600`), with one or both of:

```json
{
  "telegram": {"token": "TOKEN FROM @BotFather", "chat": 123456789},
  "webhook": {"url": "https://...", "format": "discord"},
  "failures_only": false
}
```

`format` is `slack`, `discord` or `json` (the default, with the job's id, name, state and error). Try it with
`noos notify test`; no restart is needed. A message contains the job's name, how long it took and, after a failure,
its error, so these leave your computer. Cancelled jobs are not reported. It is sent by this computer, so for a Kaggle,
Colab or SSH job that ends while NoosCompute is not running, it comes after the next start.

### Notebooks on this computer, cells on Kaggle's GPUs

```sh
noos-jupyter ~/my-notebooks
```

This connects to Kaggle, starts JupyterLab on this computer (127.0.0.1:8890) and prints its URL and
token, which also work in VS Code and other Jupyter clients. The token stays the same until
`--new-token`; `--new-session` enters another Kaggle URL. Every other Jupyter of this user also gets
the kernel "NoosCompute GPU". The command or the first cell asks for a URL: on Kaggle,
start a GPU session and copy the "VSCode Compatible URL" from Run > Kaggle Jupyter Server. The URL is
kept in `~/.config/nooscompute/kaggle-session` (readable only by you), never in the notebook.

```python
%kaggle sync .                                   # keep this folder the same here and on Kaggle
%kaggle run --strategy pipeline train_gpt.py     # train on both GPUs
%lm load Qwen/Qwen2.5-Coder-7B-Instruct          # needs Internet on in the Kaggle session
```

`%%lm` sends the rest of its cell to the model; `%kaggle help` lists every command. Nothing is sent
until you sync it. Hidden files, notebooks, virtual environments and names that look like keys or
secrets are never sent. Files are copied back when a cell ends, so for long training prefer
`compute.submit(...)`: Kaggle ends an interactive session after 20 idle minutes or 12 hours.

### The same from the dashboard

- **Jupyter**: start JupyterLab, copy its link and token, see what is saved, switch GPU.
- **GPUs**: every GPU you have (Kaggle, Colab, this computer, rented machines) with live charts and
  what the session uses. **Use** decides where notebook cells run.
- **Connect**: paste the Kaggle link, see the session's GPUs, start and stop Ollama and JupyterLab.
  When a session has ended, paste a new link here and start Ollama again.
- **Chat**: paste a Kaggle link once, choose a model and write. Ollama starts and the model downloads
  by itself; other models stay usable meanwhile. Any model from ollama.com can be added if it fits
  the GPUs. Models marked "uncensored" are community versions with refusals removed. Chats are kept
  in the browser. Each new Kaggle session downloads its models again.
- **System Map**: what is connected to what. It shows only what has answered.

Services started here end with the controller. Those started in a terminal are shown but not stopped.
NoosCompute uses one Kaggle session and does not switch accounts to get around usage limits.

### Changing GPU without losing the notebook

After each cell, the kernel "NoosCompute GPU" saves your variables, models and optimizers to
`~/.local/share/nooscompute/sessions` (readable only by you). When you choose another GPU, or a
session ends, it restores them there and continues after the last finished cell. The Jupyter page
sets what is saved (variables, only the list of cells, or nothing) and the size limit. Variables
over the limit, open files and the like are skipped and named. A cell that was cut off starts over,
so long training still needs its own checkpoints.

```python
%noos save          # now, whatever the setting
%noos restore       # load the last save
%noos skip big_df   # do not save this variable
```

The dashboard reminds you 60 and 15 minutes before Kaggle's 12-hour limit, when less than 2 hours
of weekly quota are left, and when a rented machine passes your budget. It never switches by itself.
Colab does not announce when it ends a runtime, so there you only hear about it afterwards.

Cost is shown only where it is known: Kaggle's quota hours, Colab's paid units, and for rented
machines your price times the machine's uptime, which is an estimate.

`compute.submit(..., provider="selected")` sends a job to the chosen target.

### Rented machines over SSH

On the GPUs page choose **Add rented machine** and enter the address, user and private key file. The
first connection shows the machine's fingerprint for you to confirm; if it changes later, NoosCompute
refuses to connect. The machine needs Python; Jupyter is installed there (in `~/.nooscompute`) only
when you press the button. Its Jupyter listens only on that machine and is reached through the SSH
tunnel. NoosCompute cannot stop a rented machine, so stop it at the provider to end the billing.

```python
compute.submit("train.py", provider="ssh", machine="My 2x A100", data_parallel=2, mixed_precision="bf16")
```

A training job uses all strategies, as many GPUs as the machine has, and one job runs there at a time.
The machine must run Linux and already have PyTorch. The job does not need Jupyter, and it goes on when
this computer sleeps or loses its connection; NoosCompute follows it again afterwards. Checkpoints are
copied here at most every five minutes, and all files at the end, when the copy on the machine
(`~/.nooscompute/jobs`) is removed. If the machine ends first, continue elsewhere with `resume_from=old_job`.
`machine` can be left out when there is only one.

### Ollama on this computer, the model on Kaggle's GPUs

```sh
noos-ollama                  # qwen3.6:35b; or any model: noos-ollama qwen3-coder:30b
ollama run qwen3.6:35b       # in another terminal
```

`noos-ollama` installs and starts Ollama in your Kaggle session (Internet must be on), downloads the
model there, and answers on 127.0.0.1:11434 like a local Ollama, including the OpenAI-compatible
`/v1`. Requests take turns. Web pages from other sites are refused; every program on this computer
can use it. This computer needs only the `ollama` program, not its service. Each new Kaggle session
downloads the model again. Ctrl+C frees the GPUs, but hours count until you stop the session on Kaggle.

### One GPU on Colab

```python
compute.submit("train.py", provider="colab", mixed_precision="fp16")
```

Create or sync a runtime on the Colab Runtimes page first. Google can end a free runtime at any
time, so checkpoints are copied to this computer during training, at most every five minutes.
Continue on a new runtime with `resume_from=old_job`.

You can also select a failed Colab job in **Training Jobs**. The dashboard shows the last
intact checkpoint on this computer, its step, size and save time. If necessary, connect a
compatible runtime in **Colab Runtimes**, then return and choose **Resume Training**.
Confirm the device to start a separate job with the original script, files and arguments.
If the newest copy fails its SHA-256 check, NoosCompute tries the previous copy.

Your script must save and load checkpoints with `ctx.save_checkpoint` and `ctx.load_checkpoint`
as in `examples/train_ddp.py`. Steps after the last local save may run again. To change
the code or training settings, submit a new job from the SDK with `resume_from`.

## Limits

| | Status |
|---|---|
| Colab account profiles, sync, verified connection, telemetry | implemented |
| DDP, FSDP and pipeline on Kaggle 2x T4 | implemented |
| Hybrid | implemented; only run on local CPU processes, since it needs 4 GPUs |
| JupyterLab kernel on a Kaggle session, file sync, LM chat | implemented (uses a Kaggle feature marked experimental) |
| One-GPU jobs on a Colab runtime | implemented |
| Switching GPU with variables and models kept | implemented; tried from 2x T4 on Kaggle to this computer |
| Notebook cells on a Colab runtime | implemented; tested only with a stand-in server |
| Notebook cells on a rented machine over SSH | implemented; tested only with an SSH server on this computer |
| All strategies on local CPU processes | implemented, for testing |
| Training jobs (`compute.submit`) on a rented machine over SSH | implemented; tested only on the CPU, with an SSH server on this computer |

### Rules the scheduler enforces

- Colab's terms prohibit using someone else's account, and its FAQ prohibits using multiple
  accounts to work around resource limits. A job never combines Colab accounts, and only one
  account at a time provides Colab compute. Runtimes of other accounts are listed but cannot be chosen.
- Colab runtimes never join multi-worker jobs.
- Telemetry pauses after 15 minutes without activity, so it does not defeat Colab's idle timeout.
- Aggregate VRAM is the sum of separate devices. It is not one addressable memory space.

## Documentation

| Document | Content |
|---|---|
| [Install and user guide](docs/install.md) | Step by step for Linux and Windows |
| [examples](examples) | Sample training scripts |
| [Changelog](CHANGELOG.md) | What changed in each version |

## Contributing

Read the [contributing guide](https://github.com/Noosforge-Laboratory/.github/blob/main/CONTRIBUTING.md).

`scripts/test.sh` runs every test.

## Security

Google sign-ins are stored in the system keyring. The API listens on 127.0.0.1 and needs the
token in `~/.config/nooscompute/token`.

Please do not open a public issue for a security problem. Read the [security policy](https://github.com/Noosforge-Laboratory/.github/blob/main/SECURITY.md).

## License

[Apache-2.0](LICENSE).

---

<p align="center"><sub>Built by <b><a href="https://github.com/Noosforge-Laboratory">Noosforge</a></b> · <a href="#top">Back to top ↑</a></sub></p>
