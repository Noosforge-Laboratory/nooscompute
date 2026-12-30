//! The one command for the whole system: start, chat, status, stop.
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use noos_controller::platform;
use reqwest::Client;
use serde_json::{Value, json};
use std::{fs, io::{IsTerminal, Write}, path::PathBuf, process::Stdio, time::{Duration, Instant}};

const HELP: &str = "noos: GPU notebooks, chat and training

  noos                 start everything (if needed) and open the dashboard
  noos chat [MODEL]    chat here in the terminal; downloads the model the first time
  noos models          models you can chat with
  noos status          what is running
  noos stop            stop NoosCompute and free the GPUs it uses
  noos restart         stop and start, for example after an update
  noos notify          Telegram or webhook messages when a job ends; noos notify test sends one
  noos logs            the controller's log";

struct Noos { http: Client, home: PathBuf, port: u16, token: String }

impl Noos {
    fn new() -> Result<Self> {
        let home = std::env::home_dir().context("cannot find your home folder")?;
        let port = std::env::var("NOOS_PORT").ok().map(|p| p.parse()).transpose().context("bad NOOS_PORT")?.unwrap_or(8765);
        let mut me = Self { http: Client::builder().no_proxy().connect_timeout(Duration::from_secs(3)).build()?, home, port, token: String::new() };
        me.read_token();
        Ok(me)
    }
    fn read_token(&mut self) {
        self.token = fs::read_to_string(self.home.join(".config/nooscompute/token")).unwrap_or_default().trim().to_owned();
    }
    fn log(&self) -> PathBuf { self.home.join(".local/share/nooscompute/controller.log") }
    fn link(&self) -> String { format!("http://127.0.0.1:{}/#token={}", self.port, self.token) }

    async fn call(&self, post: Option<Value>, path: &str) -> Result<Value> {
        let url = format!("http://127.0.0.1:{}/api/v1{path}", self.port);
        let r = match post { Some(v) => self.http.post(url).json(&v), None => self.http.get(url) }
            .bearer_auth(&self.token).timeout(Duration::from_secs(120)).send().await.map_err(|_| anyhow::anyhow!("NoosCompute is not running. Start it with: noos"))?;
        let ok = r.status().is_success();
        let v: Value = r.json().await.unwrap_or_default();
        if !ok { bail!("{}", v["error"]["message"].as_str().unwrap_or("NoosCompute gave no usable answer.")) }
        Ok(v)
    }
    async fn running(&self) -> bool { self.call(None, "/health").await.is_ok() }

    async fn start(&mut self) -> Result<()> {
        let program = std::env::current_exe()?.canonicalize()?.with_file_name(format!("noos-controller{}", std::env::consts::EXE_SUFFIX));
        if self.running().await {
            let build = self.call(None, "/controller").await.ok().map(|v| v["build"].clone());
            match build {
                None => eprintln!("An older NoosCompute is running. Press Ctrl+C in its terminal, then run noos again."),
                Some(b) if platform::build_id(&program).is_some_and(|id| b != json!(id)) => eprintln!("NoosCompute was updated since it started. To use the new version: noos restart"),
                _ => {}
            }
            return Ok(());
        }
        if std::net::TcpStream::connect(("127.0.0.1", self.port)).is_ok() {
            bail!("Port {} is used by another program. Choose another one with NOOS_PORT.", self.port);
        }
        let log = self.log();
        platform::private_dir(log.parent().expect("has a folder"))?;
        let file = platform::private_file().create(true).truncate(true).open(&log)?;
        // In its own session, so it stays when this terminal closes.
        let mut child = platform::detached(&program)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(file).spawn().with_context(|| format!("cannot start {}", program.display()))?;
        let began = Instant::now();
        loop {
            if self.running().await {
                self.read_token(); // Only now: the first start creates it.
                return Ok(());
            }
            if child.try_wait()?.is_some() || began.elapsed() > Duration::from_secs(20) {
                bail!("NoosCompute did not start:\n{}", fs::read_to_string(&log).unwrap_or_default());
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn stop(&self) -> Result<()> {
        if !self.running().await { println!("NoosCompute is not running."); return Ok(()) }
        let pid = self.call(None, "/controller").await.unwrap_or_default()["pid"].as_u64();
        self.call(Some(json!({})), "/controller/stop").await.context("This NoosCompute cannot be stopped from here. Press Ctrl+C in its terminal")?;
        println!("Stopping...");
        for _ in 0..600 {
            // Its port closes first; it ends after Ollama and Jupyter have.
            if pid.is_none_or(|p| !platform::alive(p)) { println!("Stopped."); return Ok(()) }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        bail!("It is still stopping. See: noos logs")
    }

    fn open(&self) {
        println!("Dashboard: {}", self.link());
        if cfg!(windows) {
            let _ = std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", &self.link()]).spawn();
        } else if std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some() {
            let _ = std::process::Command::new("xdg-open").arg(self.link()).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
        }
    }

    async fn status(&self) -> Result<()> {
        let (session, services, targets) = (self.call(None, "/session").await?, self.call(None, "/services").await?, self.call(None, "/targets").await?);
        let checked = &session["checked"];
        println!("Dashboard  http://127.0.0.1:{}", self.port);
        println!("Kaggle     {}", match (&session["saved"], &checked["ok"]) {
            (Value::Bool(true), Value::Bool(true)) => checked["gpus"].as_array().map(|g| g.iter().filter_map(|g| g["name"].as_str()).collect::<Vec<_>>().join(" + ")).filter(|g| !g.is_empty()).unwrap_or("connected, but this session has no GPU".into()),
            (Value::Bool(true), Value::Bool(false)) => checked["error"].as_str().unwrap_or("not connected").into(),
            (Value::Bool(true), _) => "not checked yet".into(),
            _ => "not connected".into(),
        });
        println!("Ollama     {}", services["ollama"]["state"].as_str().unwrap_or("?"));
        println!("Jupyter    {}", services["jupyter"]["state"].as_str().unwrap_or("?"));
        println!("Notebooks  run on {}", targets["active"].as_str().unwrap_or("?"));
        Ok(())
    }

    async fn notify(&self, test: bool) -> Result<()> {
        if test {
            let sent = self.call(Some(json!({})), "/notify/test").await?;
            for c in sent.as_array().into_iter().flatten() {
                println!("{:<10} {}", c["channel"].as_str().unwrap_or("?"), c["error"].as_str().map_or("sent".into(), |e| format!("not sent: {e}")));
            }
            if sent.as_array().is_some_and(|l| l.iter().any(|c| !c["error"].is_null())) { std::process::exit(1) }
            return Ok(());
        }
        let v = self.call(None, "/notify").await?;
        let on: Vec<&str> = v["channels"].as_array().into_iter().flatten().filter_map(|c| c.as_str()).collect();
        match v["problem"].as_str() {
            Some(p) => println!("Problem    {p}"),
            None if on.is_empty() => println!("Off. To turn it on, create the file below; the README shows how."),
            None => println!("On         {}", on.join(", ")),
        }
        println!("File       {}", v["file"].as_str().unwrap_or("?"));
        Ok(())
    }

    async fn models(&self) -> Result<()> {
        let v = self.models_known().await?;
        let here: Vec<&str> = v["models"].as_array().into_iter().flatten().filter_map(|m| m["name"].as_str()).collect();
        for name in &here { println!("ready      {name}"); }
        for m in v["suggested"].as_array().into_iter().flatten().filter(|m| !here.contains(&m["name"].as_str().unwrap_or(""))) {
            println!("{:>5} GB   {}{}", m["gb"], m["name"].as_str().unwrap_or(""), if m["uncensored"] == true { "  (uncensored)" } else { "" });
        }
        println!("Any other model from ollama.com works too, if it fits on the GPUs.");
        Ok(())
    }

    /// Waits for the list when Ollama is ready but has not been asked yet.
    async fn models_known(&self) -> Result<Value> {
        let ready = self.call(None, "/services").await?["ollama"]["state"] == "ready";
        for _ in 0..60 {
            let v = self.call(None, "/chat/models").await?;
            if !ready || v["known"] == true { return Ok(v) }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        self.call(None, "/chat/models").await
    }

    async fn prepare(&self, model: &str) -> Result<String> {
        let name = self.call(Some(json!({"model": model, "allow_cpu": std::env::var_os("NOOS_ALLOW_CPU").is_some()})), "/chat/models").await?["model"].as_str().unwrap_or(model).to_owned();
        let mut shown = String::new();
        loop {
            let v = self.call(None, "/chat/models").await?;
            if v["models"].as_array().is_some_and(|l| l.iter().any(|m| m["name"] == name.as_str())) { break }
            let d = &v["downloads"][&name];
            if d["state"] == "failed" {
                let error = d["error"].as_str().unwrap_or("The download failed.").to_owned();
                let _ = self.call(Some(json!({"model": name})), "/chat/models/cancel").await;
                bail!("{error}");
            }
            let (done, total) = (d["completed"].as_f64().unwrap_or(0.0), d["total"].as_f64().unwrap_or(0.0));
            let text = if d["state"] == "downloading" && total > 0.0 { format!("Downloading {name} to Kaggle: {:.1} of {:.1} GB ({:.0}%)", done / 1e9, total / 1e9, 100.0 * done / total) } else { "Starting Ollama on Kaggle...".into() };
            if text != shown {
                if std::io::stderr().is_terminal() { eprint!("\r\x1b[K{text}"); } else if d["state"] != "downloading" { eprintln!("{text}"); }
                shown = text;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        if !shown.is_empty() && std::io::stderr().is_terminal() { eprint!("\r\x1b[K"); }
        Ok(name)
    }

    /// Prints the answer as it arrives. None: stopped with Ctrl+C before anything came.
    async fn answer(&self, model: &str, history: &[Value]) -> Result<Option<String>> {
        let r = self.http.post(format!("http://127.0.0.1:{}/api/v1/chat", self.port)).bearer_auth(&self.token)
            .json(&json!({"model": model, "messages": history, "think": false})).send();
        let r = tokio::select! { r = r => r?, _ = tokio::signal::ctrl_c() => return Ok(None) };
        if !r.status().is_success() { bail!("{}", r.json::<Value>().await.unwrap_or_default()["error"]["message"].as_str().unwrap_or("The model did not answer.")) }
        let (mut stream, mut rest, mut text) = (r.bytes_stream(), vec![], String::new());
        loop {
            let piece = tokio::select! { p = stream.next() => p, _ = tokio::signal::ctrl_c() => { println!(" [stopped]"); break } };
            let Some(piece) = piece else { println!(); bail!("The answer was cut off.") };
            rest.extend_from_slice(&piece?);
            let mut done = false;
            while let Some(end) = rest.iter().position(|b| *b == b'\n') {
                let e: Value = serde_json::from_slice(&rest.drain(..=end).collect::<Vec<u8>>()).unwrap_or_default();
                if let Some(error) = e["error"].as_str() { println!(); bail!("{error}") }
                if let Some(t) = e["message"]["content"].as_str() { text += t; print!("{t}"); std::io::stdout().flush()?; }
                done |= e["done"] == true;
            }
            if done { println!(); break }
        }
        // What a model wrote while reasoning is not part of the conversation.
        Ok(Some(text.rsplit("</think>").next().unwrap_or_default().trim().to_owned()).filter(|t| !t.is_empty()))
    }

    async fn chat(&self, model: Option<String>) -> Result<()> {
        let v = self.models_known().await?;
        let default = v["models"][0]["name"].as_str().or(v["suggested"][0]["name"].as_str()).unwrap_or_default().to_owned();
        let mut model = self.prepare(&model.unwrap_or(default)).await?;
        println!("{model}   /model NAME changes it, /new starts over, /exit leaves, Ctrl+C stops an answer");
        let mut history: Vec<Value> = vec![];
        loop {
            print!("> ");
            std::io::stdout().flush()?;
            let line = tokio::task::spawn_blocking(|| { let mut s = String::new(); std::io::stdin().read_line(&mut s).map(|n| (n > 0).then_some(s)) });
            let line = tokio::select! { l = line => l??, _ = tokio::signal::ctrl_c() => None };
            let Some(line) = line else { println!(); std::process::exit(0) };
            match line.trim() {
                "" => {}
                "/exit" | "/bye" => return Ok(()),
                "/new" => { history.clear(); println!("New chat."); }
                "/model" => self.models().await?,
                l if l.starts_with("/model ") => match self.prepare(l[7..].trim()).await { Ok(m) => { model = m; println!("Now: {model}"); } Err(e) => eprintln!("{e}") },
                l => {
                    history.push(json!({"role": "user", "content": l}));
                    match self.answer(&model, &history).await {
                        Ok(Some(text)) => history.push(json!({"role": "assistant", "content": text})),
                        Ok(None) => { history.pop(); }
                        Err(e) => { history.pop(); eprintln!("{e}"); }
                    }
                }
            }
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    if let Err(e) = run().await { eprintln!("{e:#}"); std::process::exit(1) }
}

async fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut noos = Noos::new()?;
    match args.next().as_deref() {
        None | Some("start") => { noos.start().await?; noos.open(); }
        Some("chat") => {
            noos.start().await?;
            if noos.call(None, "/session").await?["saved"] != true && noos.call(None, "/services").await?["ollama"]["state"] != "ready" {
                println!("Connect a Kaggle session on the dashboard's Chat page first.");
                noos.open();
                return Ok(());
            }
            noos.chat(args.next()).await?;
        }
        Some("models") => { noos.start().await?; noos.models().await?; }
        Some("status") => noos.status().await?,
        Some("notify") => match args.next().as_deref() {
            None => noos.notify(false).await?,
            Some("test") => noos.notify(true).await?,
            Some(other) => bail!("Unknown: noos notify {other}\n\n{HELP}"),
        },
        Some("stop") => noos.stop().await?,
        Some("restart") => { noos.stop().await?; noos.start().await?; println!("Started."); }
        Some("logs") => print!("{}", fs::read_to_string(noos.log()).unwrap_or_default()),
        Some("help" | "-h" | "--help") => println!("{HELP}"),
        Some(other) => bail!("Unknown command: {other}\n\n{HELP}"),
    }
    Ok(())
}
