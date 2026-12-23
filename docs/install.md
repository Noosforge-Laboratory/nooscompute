# Install and use NoosCompute

[Tiếng Việt](install.vi.md) · [Back to the README](../README.md)

NoosCompute runs on Linux and on Windows 10 and 11, without WSL. It needs about 5 GB of disk space.
Your computer does not need a GPU: Kaggle, Colab or a rented machine provides it.

## 1. Install the tools

You need Git, [Node.js](https://nodejs.org) 22 or newer, [uv](https://docs.astral.sh/uv/) and
[Rust](https://rustup.rs) with a C compiler. Skip what you already have. uv downloads Python by itself.

### Linux (Ubuntu, Debian)

    sudo apt update && sudo apt install -y git curl build-essential python3 openssh-client
    curl -LsSf https://astral.sh/uv/install.sh | sh
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash

Open a new terminal, then:

    nvm install 24

### Windows (PowerShell)

    winget install --id Git.Git -e
    winget install --id OpenJS.NodeJS.LTS -e
    winget install --id astral-sh.uv -e
    winget install --id Rustlang.Rustup -e
    winget install --id BrechtSanders.WinLibs.POSIX.UCRT -e

Open a new PowerShell window, then choose the Rust toolchain that uses this compiler:

    rustup default stable-x86_64-pc-windows-gnu

If you already have the Visual Studio C++ Build Tools, skip the last `winget` line and the `rustup` line.

## 2. Install NoosCompute

### Linux

    git clone https://github.com/Noosforge-Laboratory/nooscompute
    cd nooscompute
    scripts/setup.sh

### Windows

    git clone https://github.com/Noosforge-Laboratory/nooscompute
    cd nooscompute
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

The first run takes 5 to 15 minutes. It ends with `Done. Start with: noos`. If the command `noos` is not
found, add `~/.local/bin` (Windows: `%USERPROFILE%\.local\bin`) to your PATH and open a new terminal.

## 3. Start it

    noos

This starts NoosCompute in the background and opens the dashboard. You can close the terminal.

| Command | What it does |
|---|---|
| `noos` | start, and open the dashboard |
| `noos status` | what is running |
| `noos chat` | talk to a model in the terminal |
| `noos models` | models you can chat with |
| `noos logs` | the controller's log |
| `noos restart` | stop and start |
| `noos stop` | stop everything and free the GPUs |

## 4. Try it without an account

1. On the **GPUs** page, press **Use** next to "This computer".
2. On the **Jupyter** page, start JupyterLab and open its link.
3. Create a notebook with the kernel **NoosCompute GPU** and run a cell.

The cells run on your own computer. This is for trying it out; for real speed connect a GPU.

## 5. Use Kaggle's GPUs

### Notebooks and chat

1. On kaggle.com open a notebook and choose Settings > Accelerator > GPU T4 x2. Start the session.
2. Choose Run > Kaggle Jupyter Server and copy the "VSCode Compatible URL". It works like a password.
3. Paste it on the **Connect** page. Turn on Internet in the Kaggle session if you want to chat.
4. On the **GPUs** page press **Use** next to Kaggle. Notebook cells now run there.
5. On the **Chat** page choose a model and write. The first message waits for the download.

Useful in a notebook:

    %noos status                    # GPUs, synced folders and last save
    %noos sync .                    # keep this folder the same here and in the session
    %noos run --strategy ddp train.py
    %noos save                      # save the variables now
    %noos help

### Training jobs on two GPUs

Sign in once, from the nooscompute folder:

    .venv-kaggle/bin/kaggle auth login            # Linux
    .venv-kaggle\Scripts\kaggle auth login        # Windows

Install the Python package into the environment that you run scripts with, for example the included one:

    uv pip install --python .venv-ml/bin/python ./python                  # Linux
    uv pip install --python .venv-ml\Scripts\python.exe .\python          # Windows

Save this as `job.py`, and run it with that Python while NoosCompute is running:

    from nooscompute import Compute

    compute = Compute().connect()
    job = compute.submit("examples/train_ddp.py", strategy="ddp", provider="kaggle", mixed_precision="fp16")
    job.start()
    job.wait()
    print(job.logs())
    job.download("model.pt")

To test a script first on your own computer, use `provider="local_cpu"` and leave out `mixed_precision`.
The [README](../README.md) explains the strategies, Colab and rented machines.

## Update

    noos stop
    git pull
    scripts/setup.sh                                               # Linux
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # Windows
    noos

On Windows `noos stop` is required, because a running program cannot be replaced.

## Remove

Run `noos stop`, then delete the `nooscompute` folder, `~/.local/bin/noos` (Windows: `noos.cmd`),
`~/.config/nooscompute` (settings and tokens) and `~/.local/share/nooscompute` (jobs and saved notebooks).

## Problems

| What you see | What to do |
|---|---|
| `uv`, `npm` or `cargo` is missing | install it (step 1) and open a new terminal |
| `noos` is not found | add `~/.local/bin` to your PATH and open a new terminal |
| Port 8765 is used by another program | set another one: `NOOS_PORT=8770 noos` (PowerShell: `$env:NOOS_PORT=8770; noos`) |
| Windows: `linking with x86_64-w64-mingw32-gcc failed` | build with `scripts\setup.ps1`, not with `cargo` alone. It handles user names that contain a space |
| Windows: `link.exe not found` | run `rustup default stable-x86_64-pc-windows-gnu` |
| Windows: `Access is denied` while building | run `noos stop` first |
| Windows: the stop button does not end a cell that runs on this computer | Python on Windows finishes a long `time.sleep()` or library call first |
| The Kaggle link stopped working | the session ended; start a new one and paste its link on the Connect page |
| Anything else | `noos logs` |
