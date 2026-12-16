-- Readings of sessions that are not Colab runtimes. Links, tokens and SSH settings are never stored here.
CREATE TABLE target_samples (
    target TEXT NOT NULL,
    at TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX target_samples_by_time ON target_samples(target, at);
