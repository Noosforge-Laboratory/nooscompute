//! Runs against a real Jupyter server. Set NOOS_TEST_JUPYTER to a `jupyter` executable
//! (default: the one in .venv-ml).
use noos_providers::{jupyter::{Jupyter, JupyterError}, probe};
use std::{path::PathBuf, process::Stdio, time::Duration};
use uuid::Uuid;

#[tokio::test]
async fn kernel_round_trip_and_telemetry() {
    let exe = std::env::var("NOOS_TEST_JUPYTER").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.venv-ml")
            .join(if cfg!(windows) { "Scripts/jupyter-server.exe" } else { "bin/jupyter-server" })
    });
    assert!(exe.exists(), "this test needs a Jupyter server at {}", exe.display());
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let _server = tokio::process::Command::new(exe)
        .args(["--no-browser", &format!("--port={port}"), "--IdentityProvider.token=secret", &format!("--ServerApp.root_dir={}", std::env::temp_dir().display())])
        .stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true).spawn().unwrap();
    let base = format!("http://127.0.0.1:{port}");
    let jupyter = Jupyter::new(&base, "secret");
    for attempt in 0.. {
        match jupyter.ping().await {
            Ok(_) => break,
            Err(e) if attempt > 120 => panic!("server did not start: {e}"),
            Err(_) => tokio::time::sleep(Duration::from_millis(500)).await,
        }
    }

    assert!(matches!(Jupyter::new(&base, "wrong").kernels().await, Err(JupyterError::Unauthorized)));

    let kernel = jupyter.start_kernel().await.unwrap();
    let limit = Duration::from_secs(60);
    assert_eq!(jupyter.execute(&kernel, "print(6*7)", limit).await.unwrap(), "42\n");
    assert!(matches!(jupyter.execute(&kernel, "1/0", limit).await, Err(JupyterError::Execution(e)) if e.contains("ZeroDivision")));

    let sample = probe::collect(&jupyter, &kernel, Uuid::new_v4()).await.unwrap();
    assert!(sample.host.cpu_cores > 0 && sample.host.ram_total_mib.unwrap() > 100.0);
    assert!(sample.latency_ms > 0.0);

    jupyter.delete_kernel(&kernel).await.unwrap();
    assert!(matches!(jupyter.execute(&kernel, "1", limit).await, Err(JupyterError::Gone)));
}
