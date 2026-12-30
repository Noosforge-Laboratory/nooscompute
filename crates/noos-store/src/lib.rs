use anyhow::{Result, anyhow};
use chrono::{DateTime, Utc};
use noos_core::*;
use sqlx::{Row, SqlitePool, sqlite::*};
use std::{path::Path, str::FromStr};
use uuid::Uuid;

#[derive(Clone)]
pub struct Store {
    pool: SqlitePool,
}

fn parse<T: FromStr<Err = String>>(row: &SqliteRow, column: &str) -> Result<T> {
    row.try_get::<String, _>(column)?.parse().map_err(|e: String| anyhow!(e))
}

fn id(row: &SqliteRow, column: &str) -> Result<Uuid> {
    Ok(Uuid::parse_str(&row.try_get::<String, _>(column)?)?)
}

fn account(row: &SqliteRow) -> Result<Account> {
    Ok(Account {
        id: id(row, "id")?,
        label: row.try_get("label")?,
        email: row.try_get("email")?,
        state: parse(row, "state")?,
        is_compute: row.try_get("is_compute")?,
        error: row.try_get("error")?,
        paid_units: row.try_get("paid_units")?,
        last_sync: row.try_get("last_sync")?,
        created_at: row.try_get("created_at")?,
    })
}

fn runtime(row: &SqliteRow) -> Result<Runtime> {
    Ok(Runtime {
        id: id(row, "id")?,
        account_id: id(row, "account_id")?,
        provider: parse(row, "provider")?,
        endpoint: row.try_get("endpoint")?,
        accelerator: row.try_get("accelerator")?,
        shape: row.try_get("shape")?,
        state: parse(row, "state")?,
        error: row.try_get("error")?,
        kernel_id: row.try_get("kernel_id")?,
        first_seen: row.try_get("first_seen")?,
        last_seen: row.try_get("last_seen")?,
    })
}

fn job(row: &SqliteRow) -> Result<Job> {
    Ok(Job {
        id: id(row, "id")?,
        spec: serde_json::from_str(row.try_get("spec")?)?,
        state: parse(row, "state")?,
        error: row.try_get("error")?,
        external_ref: row.try_get("external_ref")?,
        url: row.try_get("url")?,
        created_at: row.try_get("created_at")?,
        started_at: row.try_get("started_at")?,
        finished_at: row.try_get("finished_at")?,
    })
}

impl Store {
    pub async fn open(path: &Path) -> Result<Self> {
        let options = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .foreign_keys(true)
            .journal_mode(SqliteJournalMode::Wal);
        Self::connect(SqlitePoolOptions::new(), options).await
    }

    pub async fn in_memory() -> Result<Self> {
        let options = SqliteConnectOptions::from_str("sqlite::memory:")?.foreign_keys(true);
        Self::connect(SqlitePoolOptions::new().max_connections(1).idle_timeout(None).max_lifetime(None), options).await
    }

    async fn connect(pool: SqlitePoolOptions, options: SqliteConnectOptions) -> Result<Self> {
        let pool = pool.connect_with(options).await?;
        sqlx::migrate!().run(&pool).await?;
        Ok(Self { pool })
    }

    pub async fn accounts(&self) -> Result<Vec<Account>> {
        let rows = sqlx::query("SELECT * FROM accounts ORDER BY created_at").fetch_all(&self.pool).await?;
        rows.iter().map(account).collect()
    }

    pub async fn account(&self, id: Uuid) -> Result<Option<Account>> {
        let row = sqlx::query("SELECT * FROM accounts WHERE id = ?")
            .bind(id.to_string()).fetch_optional(&self.pool).await?;
        row.as_ref().map(account).transpose()
    }

    pub async fn account_by_subject(&self, subject: &str) -> Result<Option<Account>> {
        let row = sqlx::query("SELECT * FROM accounts WHERE subject = ?")
            .bind(subject).fetch_optional(&self.pool).await?;
        row.as_ref().map(account).transpose()
    }

    pub async fn subject(&self, id: Uuid) -> Result<Option<String>> {
        Ok(sqlx::query_scalar("SELECT subject FROM accounts WHERE id = ?")
            .bind(id.to_string()).fetch_optional(&self.pool).await?)
    }

    /// Proxy tokens live only in memory, so no connection survives a restart.
    pub async fn forget_connections(&self) -> Result<()> {
        sqlx::query("UPDATE runtimes SET state='discovered', error=NULL WHERE state IN ('connecting','connected','degraded')")
            .execute(&self.pool).await?;
        sqlx::query("UPDATE accounts SET state='connected' WHERE state='syncing'").execute(&self.pool).await?;
        Ok(())
    }

    /// The first account becomes the compute account.
    pub async fn add_account(&self, id: Uuid, label: &str, subject: &str, email: Option<&str>) -> Result<()> {
        sqlx::query("INSERT INTO accounts(id,label,subject,email,state,is_compute,created_at)
                     VALUES(?,?,?,?,'connected',NOT EXISTS(SELECT 1 FROM accounts WHERE is_compute=1),?)")
            .bind(id.to_string()).bind(label).bind(subject).bind(email).bind(Utc::now())
            .execute(&self.pool).await?;
        Ok(())
    }

    pub async fn remove_account(&self, id: Uuid) -> Result<()> {
        sqlx::query("DELETE FROM accounts WHERE id = ?").bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn set_compute_account(&self, id: Uuid) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        sqlx::query("UPDATE accounts SET is_compute = 0").execute(&mut *tx).await?;
        sqlx::query("UPDATE accounts SET is_compute = 1 WHERE id = ?").bind(id.to_string()).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn set_account_state(&self, id: Uuid, state: AccountState, error: Option<&str>) -> Result<()> {
        sqlx::query("UPDATE accounts SET state = ?, error = ? WHERE id = ?")
            .bind(state.as_str()).bind(error).bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn finish_sync(&self, id: Uuid, paid_units: Option<f64>) -> Result<()> {
        sqlx::query("UPDATE accounts SET state='connected', error=NULL, paid_units=?, last_sync=? WHERE id=?")
            .bind(paid_units).bind(Utc::now()).bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn runtimes(&self) -> Result<Vec<Runtime>> {
        let rows = sqlx::query("SELECT * FROM runtimes ORDER BY first_seen").fetch_all(&self.pool).await?;
        rows.iter().map(runtime).collect()
    }

    pub async fn runtime(&self, id: Uuid) -> Result<Option<Runtime>> {
        let row = sqlx::query("SELECT * FROM runtimes WHERE id = ?")
            .bind(id.to_string()).fetch_optional(&self.pool).await?;
        row.as_ref().map(runtime).transpose()
    }

    pub async fn upsert_runtime(&self, account: Uuid, provider: ProviderKind, endpoint: &str, accelerator: &str, shape: &str) -> Result<Runtime> {
        let now = Utc::now();
        let row = sqlx::query(
            "INSERT INTO runtimes(id,account_id,provider,endpoint,accelerator,shape,state,first_seen,last_seen)
             VALUES(?,?,?,?,?,?,'discovered',?,?)
             ON CONFLICT(account_id,endpoint) DO UPDATE SET
               last_seen=excluded.last_seen, accelerator=excluded.accelerator, shape=excluded.shape,
               state=CASE runtimes.state WHEN 'expired' THEN 'discovered' ELSE runtimes.state END
             RETURNING *")
            .bind(Uuid::new_v4().to_string()).bind(account.to_string()).bind(provider.as_str())
            .bind(endpoint).bind(accelerator).bind(shape).bind(now).bind(now)
            .fetch_one(&self.pool).await?;
        runtime(&row)
    }

    pub async fn set_runtime_state(&self, id: Uuid, state: RuntimeState, error: Option<&str>) -> Result<()> {
        sqlx::query("UPDATE runtimes SET state = ?, error = ? WHERE id = ?")
            .bind(state.as_str()).bind(error).bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn set_kernel(&self, id: Uuid, kernel: &str) -> Result<()> {
        sqlx::query("UPDATE runtimes SET kernel_id = ? WHERE id = ?")
            .bind(kernel).bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn add_sample(&self, s: &Sample) -> Result<()> {
        sqlx::query("INSERT INTO samples(runtime_id,at,data) VALUES(?,?,?)")
            .bind(s.runtime_id.to_string()).bind(s.at).bind(serde_json::to_string(s)?)
            .execute(&self.pool).await?;
        Ok(())
    }

    pub async fn samples_since(&self, id: Uuid, since: DateTime<Utc>) -> Result<Vec<Sample>> {
        let rows: Vec<(String,)> = sqlx::query_as("SELECT data FROM samples WHERE runtime_id=? AND at>=? ORDER BY at")
            .bind(id.to_string()).bind(since).fetch_all(&self.pool).await?;
        rows.iter().map(|(d,)| Ok(serde_json::from_str(d)?)).collect()
    }

    pub async fn latest_samples(&self) -> Result<Vec<Sample>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT data FROM samples s WHERE at=(SELECT MAX(at) FROM samples WHERE runtime_id=s.runtime_id)")
            .fetch_all(&self.pool).await?;
        rows.iter().map(|(d,)| Ok(serde_json::from_str(d)?)).collect()
    }

    pub async fn add_job(&self, id: Uuid, spec: &JobSpec) -> Result<()> {
        sqlx::query("INSERT INTO jobs(id,spec,state,created_at) VALUES(?,?,'created',?)")
            .bind(id.to_string()).bind(serde_json::to_string(spec)?).bind(Utc::now())
            .execute(&self.pool).await?;
        Ok(())
    }

    pub async fn jobs(&self) -> Result<Vec<Job>> {
        let rows = sqlx::query("SELECT * FROM jobs ORDER BY created_at DESC").fetch_all(&self.pool).await?;
        rows.iter().map(job).collect()
    }

    pub async fn job(&self, id: Uuid) -> Result<Option<Job>> {
        let row = sqlx::query("SELECT * FROM jobs WHERE id = ?").bind(id.to_string()).fetch_optional(&self.pool).await?;
        row.as_ref().map(job).transpose()
    }

    /// Claims a new job for starting. False if it was already started.
    pub async fn claim_job(&self, id: Uuid) -> Result<bool> {
        let r = sqlx::query("UPDATE jobs SET state='submitting', started_at=? WHERE id=? AND state='created'")
            .bind(Utc::now()).bind(id.to_string()).execute(&self.pool).await?;
        Ok(r.rows_affected() == 1)
    }

    /// A finished job never changes again.
    /// False when the job had already ended: a final state never changes.
    pub async fn set_job_state(&self, id: Uuid, state: JobState, error: Option<&str>) -> Result<bool> {
        let done = sqlx::query("UPDATE jobs SET state=?, error=?, finished_at=?
                     WHERE id=? AND state NOT IN ('succeeded','failed','cancelled')")
            .bind(state.as_str()).bind(error).bind(state.is_terminal().then(Utc::now)).bind(id.to_string())
            .execute(&self.pool).await?;
        Ok(done.rows_affected() > 0)
    }

    pub async fn set_job_ref(&self, id: Uuid, external_ref: &str, url: &str) -> Result<()> {
        sqlx::query("UPDATE jobs SET external_ref=?, url=? WHERE id=?")
            .bind(external_ref).bind(url).bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn add_job_event(&self, job: Uuid, kind: &str, data: &serde_json::Value) -> Result<()> {
        sqlx::query("INSERT INTO job_events(job_id,type,data) VALUES(?,?,?)")
            .bind(job.to_string()).bind(kind).bind(data.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    /// The newest `limit` events, oldest first.
    pub async fn job_events(&self, job: Uuid, kind: &str, limit: i64) -> Result<Vec<serde_json::Value>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT data FROM (SELECT seq, data FROM job_events WHERE job_id=? AND type=? ORDER BY seq DESC LIMIT ?) ORDER BY seq")
            .bind(job.to_string()).bind(kind).bind(limit).fetch_all(&self.pool).await?;
        rows.iter().map(|(d,)| Ok(serde_json::from_str(d)?)).collect()
    }

    pub async fn add_target_sample(&self, target: &str, at: DateTime<Utc>, data: &serde_json::Value) -> Result<()> {
        sqlx::query("INSERT INTO target_samples(target,at,data) VALUES(?,?,?)")
            .bind(target).bind(at).bind(data.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    pub async fn target_samples_since(&self, target: &str, since: DateTime<Utc>) -> Result<Vec<serde_json::Value>> {
        let rows: Vec<(String,)> = sqlx::query_as("SELECT data FROM target_samples WHERE target=? AND at>=? ORDER BY at")
            .bind(target).bind(since).fetch_all(&self.pool).await?;
        rows.iter().map(|(d,)| Ok(serde_json::from_str(d)?)).collect()
    }

    pub async fn prune_samples(&self, before: DateTime<Utc>) -> Result<()> {
        sqlx::query("DELETE FROM target_samples WHERE at < ?").bind(before).execute(&self.pool).await?;
        sqlx::query("DELETE FROM samples WHERE at < ?").bind(before).execute(&self.pool).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn one_compute_account_and_cascade() {
        let s = Store::in_memory().await.unwrap();
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        s.add_account(a, "a", "sub-a", None).await.unwrap();
        s.add_account(b, "b", "sub-b", None).await.unwrap();
        assert!(s.add_account(Uuid::new_v4(), "dup", "sub-a", None).await.is_err());
        let compute = |v: Vec<Account>| v.into_iter().filter(|x| x.is_compute).map(|x| x.id).collect::<Vec<_>>();
        assert_eq!(compute(s.accounts().await.unwrap()), [a]);
        s.set_compute_account(b).await.unwrap();
        assert_eq!(compute(s.accounts().await.unwrap()), [b]);

        let r = s.upsert_runtime(a, ProviderKind::Colab, "e", "T4", "STANDARD").await.unwrap();
        s.set_runtime_state(r.id, RuntimeState::Expired, None).await.unwrap();
        let again = s.upsert_runtime(a, ProviderKind::Colab, "e", "T4", "STANDARD").await.unwrap();
        assert_eq!((again.id, again.state), (r.id, RuntimeState::Discovered));
        s.remove_account(a).await.unwrap();
        assert!(s.runtimes().await.unwrap().is_empty());
    }
}
