//! Tells the user on Telegram or a webhook that a job succeeded or failed. Sends nothing until
//! they write `notify.json`, which is read again for every message.
use noos_core::{Job, JobState};
use reqwest::{Client, StatusCode, Url, redirect};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::{Path, PathBuf}, time::Duration};

const RETRY_AFTER: [Duration; 2] = [Duration::from_secs(5), Duration::from_secs(60)];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings { telegram: Option<Telegram>, webhook: Option<Webhook>, #[serde(default)] failures_only: bool }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Telegram { token: String, chat: Value }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Webhook { url: String, #[serde(default)] format: Format }

#[derive(Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Format { #[default] Json, Slack, Discord }

pub struct Notifier { http: Client, file: PathBuf, telegram: String }

/// One address to post to. The address is a secret, so it is in no error or log line.
struct Channel { name: &'static str, url: Url, body: Value }

/// What went wrong, and whether trying again can help.
struct Failed { why: String, again: bool }

fn read(file: &Path) -> Result<Option<Settings>, String> {
    let name = file.display();
    let text = match std::fs::read_to_string(file) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("Cannot read {name}: {}.", e.kind())),
    };
    #[cfg(unix)]
    if std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(file).map_err(|e| e.kind().to_string())?.permissions()) & 0o077 != 0 {
        return Err(format!("Other users can read {name}. Run: chmod 600 {name}"));
    }
    // serde's own message can quote a value from the file, so only the place is given.
    serde_json::from_str(&text).map(Some).map_err(|e| format!("{name} is not valid: line {}, column {}. See Notifications in the README.", e.line(), e.column()))
}

fn webhook_url(url: &str) -> Option<Url> {
    let url = Url::parse(url).ok()?;
    let here = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    (url.scheme() == "https" || url.scheme() == "http" && here).then_some(url)
}

fn text(job: &Job) -> String {
    let good = job.state == JobState::Succeeded;
    let took = job.started_at.zip(job.finished_at).map(|(a, b)| (b - a).num_seconds().max(0)).map(|s| match s {
        0..60 => format!(" after {s} s"),
        60..3600 => format!(" after {} min", s / 60),
        _ => format!(" after {} h {} min", s / 3600, s % 3600 / 60),
    }).unwrap_or_default();
    let name: String = job.spec.name.chars().take(100).collect();
    let mut text = format!("{} NoosCompute: {name} {}{took}", if good { "✅" } else { "❌" }, job.state.as_str());
    if let Some(error) = job.error.as_deref().filter(|_| !good) {
        text.push('\n');
        text.extend(error.chars().take(300));
    }
    text
}

impl Notifier {
    pub fn new(file: PathBuf) -> anyhow::Result<Self> { Self::with_telegram(file, "https://api.telegram.org") }

    fn with_telegram(file: PathBuf, telegram: &str) -> anyhow::Result<Self> {
        // No redirects: a message goes only to the address in the file.
        let http = Client::builder().redirect(redirect::Policy::none()).timeout(Duration::from_secs(15)).build()?;
        Ok(Self { http, file, telegram: telegram.into() })
    }

    fn channels(&self, settings: &Settings, text: &str, details: Value) -> Result<Vec<Channel>, String> {
        let mut found = vec![];
        if let Some(t) = &settings.telegram {
            let good = t.token.split_once(':').is_some_and(|(id, key)| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit())
                && key.len() >= 20 && key.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)));
            let url = Url::parse(&format!("{}/bot{}/sendMessage", self.telegram, t.token)).ok().filter(|_| good)
                .ok_or("The Telegram token is not one that @BotFather gives.")?;
            found.push(Channel { name: "Telegram", url, body: json!({"chat_id": t.chat, "text": text, "link_preview_options": {"is_disabled": true}}) });
        }
        if let Some(w) = &settings.webhook {
            let url = webhook_url(&w.url).ok_or("The webhook needs an https address.")?;
            let body = match w.format {
                Format::Slack => json!({"text": text}),
                Format::Discord => json!({"content": text, "allowed_mentions": {"parse": []}}),
                Format::Json => { let mut d = details; d["text"] = text.into(); d }
            };
            found.push(Channel { name: "Webhook", url, body });
        }
        Ok(found)
    }

    async fn post(&self, c: &Channel) -> Result<(), Failed> {
        match self.http.post(c.url.clone()).json(&c.body).send().await {
            Ok(r) if r.status().is_success() => Ok(()),
            Ok(r) => Err(Failed { why: format!("it answered HTTP {}", r.status().as_u16()), again: r.status().is_server_error() || r.status() == StatusCode::TOO_MANY_REQUESTS }),
            Err(e) => Err(Failed { why: if e.is_timeout() { "no answer in time" } else { "cannot connect" }.into(), again: true }),
        }
    }

    /// Reports a finished job. A cancelled one is not news: the user did that.
    pub(crate) async fn job(&self, job: &Job) {
        let settings = match read(&self.file) {
            Ok(Some(s)) => s,
            Ok(None) => return,
            Err(e) => return tracing::warn!("no notification: {e}"),
        };
        if job.state != JobState::Failed && (job.state != JobState::Succeeded || settings.failures_only) { return }
        let details = json!({"job": job.id, "name": job.spec.name, "state": job.state, "error": job.error});
        match self.channels(&settings, &text(job), details) {
            Ok(all) => { futures_util::future::join_all(all.iter().map(|c| self.deliver(c))).await; }
            Err(e) => tracing::warn!("no notification: {e}"),
        }
    }

    async fn deliver(&self, c: &Channel) {
        for wait in RETRY_AFTER.into_iter().map(Some).chain([None]) {
            let Err(e) = self.post(c).await else { return };
            let Some(wait) = wait.filter(|_| e.again) else { return tracing::warn!("{} notification not sent: {}", c.name, e.why) };
            tokio::time::sleep(wait).await;
        }
    }

    /// Which channels are set up, and what is wrong with the file, if anything.
    pub(crate) fn status(&self) -> Value {
        let (channels, problem) = match read(&self.file).and_then(|s| s.map_or(Ok(vec![]), |s| self.channels(&s, "", json!({})))) {
            Ok(c) => (c.iter().map(|c| c.name).collect(), None),
            Err(e) => (vec![], Some(e)),
        };
        json!({"file": self.file, "channels": channels, "problem": problem})
    }

    /// Sends one test message to each channel; `error` is null for those that took it.
    pub(crate) async fn test(&self) -> Result<Value, String> {
        let settings = read(&self.file)?.ok_or_else(|| format!("Notifications are off. Create {} first; the README shows how.", self.file.display()))?;
        let all = self.channels(&settings, "NoosCompute: test message", json!({"state": "test"}))?;
        if all.is_empty() { return Err(format!("{} names no channel.", self.file.display())) }
        Ok(futures_util::future::join_all(all.iter().map(async |c| json!({"channel": c.name, "error": self.post(c).await.err().map(|e| e.why)}))).await.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::{Request, State}, http::{StatusCode, header}, routing::{any, post}};
    use std::{io::Write, sync::{Arc, Mutex}};

    type Seen = Arc<Mutex<Vec<(String, Value)>>>;
    const TOKEN: &str = "12345:abcdefghijklmnopqrstuvwxyz";

    async fn receiver() -> (String, Seen) {
        let seen = Seen::default();
        let app = Router::new().route("/moved", any(async || (StatusCode::FOUND, [(header::LOCATION, "/elsewhere")])))
            .route("/bad", any(async || StatusCode::BAD_REQUEST))
            .route("/{*path}", post(async |State(seen): State<Seen>, r: Request| {
                let path = r.uri().path().to_owned();
                let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
                seen.lock().unwrap().push((path, serde_json::from_slice(&body).unwrap_or_default()));
                Json(json!({"ok": true}))
            })).with_state(seen.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, seen)
    }
    struct Setup { n: Notifier, dir: PathBuf }
    impl Setup {
        fn new(telegram: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("noos-notify-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&dir).unwrap();
            Self { n: Notifier::with_telegram(dir.join("notify.json"), telegram).unwrap(), dir }
        }
        fn write(&self, v: Value) {
            crate::platform::private_file().create(true).truncate(true).open(&self.n.file).unwrap().write_all(v.to_string().as_bytes()).unwrap();
        }
    }
    impl Drop for Setup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.dir); } }

    fn job(state: JobState, error: Option<&str>) -> Job {
        let now = chrono::Utc::now();
        let spec = json!({"name": "digits", "provider": "local_cpu", "strategy": "ddp", "data_parallel": 1, "pipeline_parallel": 1, "mixed_precision": "no", "script": "t.py"});
        Job { id: uuid::Uuid::nil(), spec: serde_json::from_value(spec).unwrap(), state, error: error.map(Into::into), external_ref: None, url: None,
            created_at: now, started_at: Some(now - chrono::TimeDelta::seconds(3900)), finished_at: Some(now) }
    }

    #[tokio::test]
    async fn tells_each_channel_about_the_end_of_a_job() {
        let (url, seen) = receiver().await;
        let s = Setup::new(&url);
        s.n.job(&job(JobState::Failed, None)).await;
        assert!(seen.lock().unwrap().is_empty() && s.n.status()["channels"] == json!([]), "off without the file");
        assert!(s.n.test().await.unwrap_err().contains("are off"));

        s.write(json!({"telegram": {"token": TOKEN, "chat": 42}, "webhook": {"url": format!("{url}/hook")}}));
        assert_eq!(s.n.status()["channels"], json!(["Telegram", "Webhook"]));
        s.n.job(&job(JobState::Cancelled, None)).await;
        s.n.job(&job(JobState::Failed, Some(&"x".repeat(1000)))).await;
        let mut got = std::mem::take(&mut *seen.lock().unwrap());
        got.sort_by(|a, b| a.0.cmp(&b.0));
        let text = format!("❌ NoosCompute: digits failed after 1 h 5 min\n{}", "x".repeat(300));
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].0.as_str(), &got[0].1["chat_id"], &got[0].1["text"]), (format!("/bot{TOKEN}/sendMessage").as_str(), &json!(42), &json!(text)));
        assert_eq!((got[1].0.as_str(), &got[1].1["state"], &got[1].1["text"]), ("/hook", &json!("failed"), &json!(text)));

        s.write(json!({"webhook": {"url": format!("{url}/hook"), "format": "discord"}, "failures_only": true}));
        s.n.job(&job(JobState::Succeeded, None)).await;
        assert!(seen.lock().unwrap().is_empty());
        assert_eq!(s.n.test().await.unwrap(), json!([{"channel": "Webhook", "error": null}]));
        assert_eq!(seen.lock().unwrap()[0].1, json!({"content": "NoosCompute: test message", "allowed_mentions": {"parse": []}}));
    }

    #[tokio::test]
    async fn refuses_what_could_leak() {
        let (url, seen) = receiver().await;
        let s = Setup::new(&url);
        for path in ["moved", "bad"] {
            s.write(json!({"webhook": {"url": format!("{url}/{path}?key=secret")}}));
            let error = s.n.test().await.unwrap()[0]["error"].as_str().unwrap().to_owned();
            assert!(error.contains("HTTP") && !error.contains("secret"), "{error}");
        }
        s.write(json!({"webhook": {"url": "http://127.0.0.1:1/secret"}}));
        assert_eq!(s.n.test().await.unwrap()[0]["error"], "cannot connect");
        for bad in [json!({"webhook": {"url": "http://example.com/secret"}}), json!({"telegram": {"token": "secret", "chat": 1}}),
            json!({"telegram": {"token": "1:secret/../../secretsecretsecret", "chat": 1}}), json!({"webhook": "secret"}), json!({"secret": 1})] {
            s.write(bad);
            let error = s.n.test().await.unwrap_err();
            assert!(!error.contains("secret"), "{error}");
            assert!(s.n.status()["problem"].is_string());
        }
        #[cfg(unix)] {
            s.write(json!({"webhook": {"url": format!("{url}/hook")}}));
            std::fs::set_permissions(&s.n.file, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
            assert!(s.n.test().await.unwrap_err().contains("chmod 600"));
        }
        assert!(seen.lock().unwrap().is_empty());
    }
}
