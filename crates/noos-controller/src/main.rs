use anyhow::{Context, Result};
use noos_controller::{Cluster, Config, JobPaths, Jobs, ServiceConfig, Services, Targets, router};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use std::{fs, io::Write, os::unix::fs::{DirBuilderExt, OpenOptionsExt}, path::{Path, PathBuf}};
use uuid::Uuid;

fn private_dir(path: &Path) -> Result<()> {
    fs::DirBuilder::new().recursive(true).mode(0o700).create(path)
        .with_context(|| format!("cannot create {}", path.display()))
}

/// Reads a one-line file, creating it (mode 0600) with a fresh random id.
fn persistent_id(path: &Path) -> Result<String> {
    if !path.exists() {
        let mut f = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
        f.write_all(Uuid::new_v4().to_string().as_bytes())?;
    }
    Ok(fs::read_to_string(path)?.trim().to_owned())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let home = PathBuf::from(std::env::var("HOME").context("HOME is not set")?);
    let root = std::env::var("NOOS_ROOT").map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .canonicalize().context("cannot find the NoosCompute folder; set NOOS_ROOT")?;
    let port: u16 = std::env::var("NOOS_PORT").ok().map(|p| p.parse()).transpose().context("bad NOOS_PORT")?.unwrap_or(8765);
    let (config, data) = (home.join(".config/nooscompute"), home.join(".local/share/nooscompute"));
    private_dir(&config)?;
    private_dir(&data)?;

    let token = persistent_id(&config.join("token"))?;
    let cluster_id = persistent_id(&data.join("cluster-id"))?.parse()?;
    let store = Store::open(&data.join("nooscompute.db")).await?;
    let bridge = Bridge::new(root.join(".venv-bridge/bin/python"), root.join("bridge"));
    let kaggle = Kaggle(Bridge::kaggle(root.join(".venv-kaggle/bin/python"), root.join("bridge")));
    let paths = JobPaths {
        data: data.join("jobs"),
        package: root.join("python/src"),
        python: root.join(".venv-ml/bin/python"),
        colab_root: "/content/nooscompute".into(),
    };
    let cluster = Cluster::new(cluster_id, store, bridge, Config::default()).await?;
    tokio::spawn(cluster.clone().run_telemetry());

    let jobs = Jobs::new(cluster.clone(), kaggle, paths);
    jobs.resume_after_restart().await?;

    // The user's own Jupyter environment when it has the SDK, so notebooks see its packages.
    let own = home.join("jupyter-env/bin");
    let services = Services::new(ServiceConfig {
        python: if own.join("noos-ollama").exists() { own.join("python") } else { root.join(".venv-ml/bin/python") },
        package: root.join("python/src"),
        home,
        ollama_port: 11434,
        jupyter_port: 8890,
        port,
        registry: "https://registry.ollama.ai".into(),
    });
    let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), root.join(".venv-ml/bin/python"))?;
    tokio::spawn(targets.clone().run());

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await
        .with_context(|| format!("cannot listen on 127.0.0.1:{port}"))?;
    println!("NoosCompute is running. Open http://127.0.0.1:{port}/#token={token}");
    let app = router(cluster, jobs.clone(), services.clone(), targets.clone(), &token, port, root.join("apps/dashboard/dist"));
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        r = axum::serve(listener, app) => r?,
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate.recv() => {}
        _ = noos_controller::STOP.notified() => {}
    }
    tokio::join!(jobs.stop_local(), services.stop_all(), targets.stop_all());
    Ok(())
}
