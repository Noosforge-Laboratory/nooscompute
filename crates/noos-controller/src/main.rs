use anyhow::{Context, Result};
use noos_controller::{Cluster, Config, JobPaths, Jobs, Notifier, ServiceConfig, Services, Targets, platform, router};
use noos_providers::{bridge::Bridge, kaggle::Kaggle};
use noos_store::Store;
use std::{fs, io::Write, path::{Path, PathBuf}};
use uuid::Uuid;

fn private_dir(path: &Path) -> Result<()> {
    platform::private_dir(path).with_context(|| format!("cannot create {}", path.display()))
}

/// Reads a one-line file, creating it (for this user only) with a fresh random id.
fn persistent_id(path: &Path) -> Result<String> {
    if !path.exists() {
        let mut f = platform::private_file().create_new(true).open(path)?;
        f.write_all(Uuid::new_v4().to_string().as_bytes())?;
    }
    Ok(fs::read_to_string(path)?.trim().to_owned())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let home = std::env::home_dir().context("cannot find your home folder")?;
    let root = platform::canonical(&std::env::var("NOOS_ROOT").map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")))
        .context("cannot find the NoosCompute folder; set NOOS_ROOT")?;
    let port: u16 = std::env::var("NOOS_PORT").ok().map(|p| p.parse()).transpose().context("bad NOOS_PORT")?.unwrap_or(8765);
    let (config, data) = (home.join(".config/nooscompute"), home.join(".local/share/nooscompute"));
    private_dir(&config)?;
    private_dir(&data)?;

    let token = persistent_id(&config.join("token"))?;
    let cluster_id = persistent_id(&data.join("cluster-id"))?.parse()?;
    let store = Store::open(&data.join("nooscompute.db")).await?;
    let bridge = Bridge::new(platform::venv(&root.join(".venv-bridge"), "python"), root.join("bridge"));
    let kaggle = Kaggle(Bridge::kaggle(platform::venv(&root.join(".venv-kaggle"), "python"), root.join("bridge")));
    let python = platform::venv(&root.join(".venv-ml"), "python");
    let paths = JobPaths {
        data: data.join("jobs"),
        package: root.join("python/src"),
        python: python.clone(),
        colab_root: "/content/nooscompute".into(),
    };
    let cluster = Cluster::new(cluster_id, store, bridge, Config::default()).await?;
    tokio::spawn(cluster.clone().run_telemetry());

    let jobs = Jobs::new(cluster.clone(), kaggle, paths);
    let _ = jobs.notify.set(Notifier::new(config.join("notify.json"))?.into());

    // The user's own Jupyter environment when it has the SDK, so notebooks see its packages.
    let own = home.join("jupyter-env");
    let services = Services::new(ServiceConfig {
        python: if platform::venv(&own, "noos-ollama").exists() { platform::venv(&own, "python") } else { python.clone() },
        package: root.join("python/src"),
        home,
        ollama_port: 11434,
        jupyter_port: 8890,
        port,
        registry: "https://registry.ollama.ai".into(),
    });
    let targets = Targets::new(cluster.clone(), jobs.clone(), services.clone(), python)?;
    jobs.resume_after_restart().await?; // Needs the rented machines, which `targets` knows.
    tokio::spawn(targets.clone().run());

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await
        .with_context(|| format!("cannot listen on 127.0.0.1:{port}"))?;
    println!("NoosCompute is running. Open http://127.0.0.1:{port}/#token={token}");
    let app = router(cluster, jobs.clone(), services.clone(), targets.clone(), &token, port, root.join("apps/dashboard/dist"));
    tokio::select! {
        r = axum::serve(listener, app) => r?,
        _ = tokio::signal::ctrl_c() => {}
        r = platform::asked_to_end() => r?,
        _ = noos_controller::STOP.notified() => {}
    }
    tokio::join!(jobs.stop_local(), services.stop_all(), targets.stop_all());
    Ok(())
}
