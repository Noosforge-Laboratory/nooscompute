mod api;
mod cluster;
mod colab_jobs;
mod recovery;
mod jobs;
mod models;
pub mod platform;
mod services;
mod targets;
pub use api::router;

/// Set off by `noos stop`.
pub static STOP: tokio::sync::Notify = tokio::sync::Notify::const_new();
pub use cluster::{Cluster, Config};
pub use jobs::{JobPaths, Jobs};
pub use targets::Targets;
pub use services::{ServiceConfig, Services};
