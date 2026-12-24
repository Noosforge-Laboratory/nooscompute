# Creates the project's Python environments and builds the app. Safe to run again.
# Needs uv, Node.js and Rust, with a C compiler: Visual Studio Build Tools, or GCC for Rust's "gnu" toolchain.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
function Invoke-Step { $program, $rest = $args; & $program @rest; if ($LASTEXITCODE) { throw "$program failed (exit code $LASTEXITCODE)." } }
function New-Venv($name) { if (-not (Test-Path "$name\Scripts\python.exe")) { Invoke-Step uv venv -q --python ">=3.12" $name } }

foreach ($tool in "uv", "npm", "cargo") { if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is missing. Install it and open a new terminal." } }
New-Venv .venv-bridge; Invoke-Step uv pip install -q --python .venv-bridge\Scripts\python.exe google-colab-cli==0.8.0 pytest
New-Venv .venv-kaggle; Invoke-Step uv pip install -q --python .venv-kaggle\Scripts\python.exe kaggle==2.2.5 six  # six: missing from kaggle's metadata
New-Venv .venv-ml; Invoke-Step uv pip install -q --python .venv-ml\Scripts\python.exe torch numpy pytest jupyterlab ipykernel transformers `
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
Push-Location apps\dashboard
try { Invoke-Step npm.cmd ci --silent; Invoke-Step npm.cmd run build } finally { Pop-Location }
# GCC cannot link when its own path contains a space, as in C:\Users\First Last. The short form of the path has none.
$gcc = Get-Command x86_64-w64-mingw32-gcc -ErrorAction SilentlyContinue
if ($gcc -and $gcc.Source.Contains(' ')) {
  $env:LIBRARY_PATH = (New-Object -ComObject Scripting.FileSystemObject).GetFolder((Join-Path (Split-Path $gcc.Source) '..\x86_64-w64-mingw32\lib')).ShortPath
}
Invoke-Step cargo build --release -p noos-controller

# A small script instead of a link, because links need administrator rights on Windows.
$bin = Join-Path $HOME ".local\bin"
New-Item -ItemType Directory -Force $bin | Out-Null
"@`"$((Get-Location).Path)\target\release\noos.exe`" %*" | Set-Content -Encoding Oem (Join-Path $bin "noos.cmd")
if (($env:Path -split ";").TrimEnd("\") -notcontains $bin) { Write-Host "Add $bin to your PATH to use the command noos." }
Write-Host "Done. Start with: noos"
