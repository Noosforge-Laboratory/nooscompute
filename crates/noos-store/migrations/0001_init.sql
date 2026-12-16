CREATE TABLE accounts (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    subject TEXT NOT NULL UNIQUE,
    email TEXT,
    state TEXT NOT NULL,
    is_compute INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    paid_units REAL,
    last_sync TEXT,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX one_compute_account ON accounts(is_compute) WHERE is_compute = 1;
CREATE TABLE runtimes (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    accelerator TEXT NOT NULL,
    shape TEXT NOT NULL,
    state TEXT NOT NULL,
    error TEXT,
    kernel_id TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    UNIQUE(account_id, endpoint)
);
CREATE TABLE samples (
    runtime_id TEXT NOT NULL REFERENCES runtimes(id) ON DELETE CASCADE,
    at TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX samples_by_time ON samples(runtime_id, at);
