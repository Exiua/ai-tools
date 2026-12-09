//! Persistent log of failed downloads, so they can be inspected and retried later.
//!
//! Failures live in the `failed_downloads` table of the SQLite database `<root>/civitai.db`, which
//! keeps concurrent processes from losing each other's updates. Rows are keyed by what failed (a
//! file, a whole version, or an input that never resolved to a version); recording the same target
//! again replaces the row and bumps its failure count, and a later success deletes it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{SecondsFormat, Utc};
use rusqlite::{Connection, Row, params};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::utils::append_to_name;

pub const DATABASE_FILE: &str = "civitai.db";

/// How long to wait for another process's write to finish before giving up.
const BUSY_TIMEOUT: Duration = Duration::from_secs(30);

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS failed_downloads (
    target     TEXT PRIMARY KEY,
    input      TEXT NOT NULL,
    options    TEXT NOT NULL,
    version_id INTEGER,
    file_id    INTEGER,
    file_name  TEXT,
    url        TEXT,
    path       TEXT,
    error      TEXT NOT NULL,
    failed_at  TEXT NOT NULL,
    failures   INTEGER NOT NULL DEFAULT 1
);";

/// The download options an input was run with, so a retry plans the same files.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DownloadOptions {
    pub all_versions: bool,
    pub file_ids: Vec<u64>,
    pub components: bool,
    pub precision: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FailedDownload {
    /// The ID or URL the user passed, as given.
    pub input: String,
    pub options: DownloadOptions,
    /// `None` if the input failed before a version was known (bad input, model lookup failed).
    pub version_id: Option<u64>,
    /// `None` if the whole version failed (version lookup or file planning).
    pub file_id: Option<u64>,
    pub file_name: Option<String>,
    /// The Civitai download URL that was requested, if it got that far.
    pub url: Option<String>,
    /// Where the file was being saved; a `.part` file next to it holds any partial download.
    pub path: Option<PathBuf>,
    pub error: String,
    pub failed_at: String,
    /// How many times this target has failed in a row.
    pub failures: u32,
}

impl FailedDownload {
    pub fn new(input: &str, options: &DownloadOptions, error: String) -> Self {
        Self {
            input: input.to_owned(),
            options: options.clone(),
            version_id: None,
            file_id: None,
            file_name: None,
            url: None,
            path: None,
            error,
            failed_at: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
            failures: 1,
        }
    }

    /// The `.part` file holding a partial download, if one exists.
    pub fn partial_file(&self) -> Option<PathBuf> {
        let path = self.path.as_ref()?;
        let part = append_to_name(path, ".part");
        part.exists().then_some(part)
    }

    /// Primary key: what failed, independent of when or why.
    fn target(&self, options_json: &str) -> String {
        match (self.version_id, self.file_id) {
            (Some(version), Some(file)) => file_target(version, file),
            (Some(version), None) => version_target(version),
            (None, _) => input_target(&self.input, options_json),
        }
    }

    fn from_row(row: &Row<'_>) -> rusqlite::Result<Self> {
        let options: String = row.get("options")?;
        Ok(Self {
            input: row.get("input")?,
            options: serde_json::from_str(&options).unwrap_or_default(),
            version_id: row.get("version_id")?,
            file_id: row.get("file_id")?,
            file_name: row.get("file_name")?,
            url: row.get("url")?,
            path: row.get::<_, Option<String>>("path")?.map(PathBuf::from),
            error: row.get("error")?,
            failed_at: row.get("failed_at")?,
            failures: row.get("failures")?,
        })
    }
}

fn file_target(version_id: u64, file_id: u64) -> String {
    format!("version:{version_id}:file:{file_id}")
}

fn version_target(version_id: u64) -> String {
    format!("version:{version_id}")
}

fn input_target(input: &str, options_json: &str) -> String {
    format!("input:{options_json}:{input}")
}

/// What succeeded, for removing it from the log.
#[derive(Debug, Clone, Copy)]
pub enum Resolved<'a> {
    /// One file of a version.
    File { version_id: u64, file_id: u64 },
    /// A version planned and downloaded without a version-level error. Files are resolved
    /// separately, since a retry may only have covered some of them.
    Version(u64),
    /// An input resolved to versions; clears input-level failures for it.
    Input(&'a str),
}

#[derive(Debug, Clone)]
pub struct FailureLog {
    path: PathBuf,
}

impl FailureLog {
    pub fn new(root: &Path) -> Self {
        Self {
            path: root.join(DATABASE_FILE),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Open (creating if needed) the database.
    fn open(&self) -> Result<Connection> {
        let conn = Connection::open(&self.path)?;
        conn.busy_timeout(BUSY_TIMEOUT)?;
        conn.execute_batch(SCHEMA)?;
        Ok(conn)
    }

    /// Open the database only if it exists, so reads and cleanups never create it.
    fn open_existing(&self) -> Result<Option<Connection>> {
        if !self.path.exists() {
            return Ok(None);
        }
        self.open().map(Some)
    }

    /// All recorded failures, oldest first.
    pub fn load(&self) -> Result<Vec<FailedDownload>> {
        let Some(conn) = self.open_existing()? else {
            return Ok(Vec::new());
        };
        let mut statement =
            conn.prepare("SELECT * FROM failed_downloads ORDER BY failed_at, rowid")?;
        let entries = statement
            .query_map([], FailedDownload::from_row)?
            .collect::<rusqlite::Result<_>>()?;
        Ok(entries)
    }

    /// Add `failure`, replacing any row for the same target.
    pub fn record(&self, failure: FailedDownload) -> Result<()> {
        let mut conn = self.open()?;
        let options = serde_json::to_string(&failure.options)?;
        let target = failure.target(&options);
        let tx = conn.transaction()?;
        // A file-level failure supersedes the version-level one it was retried from.
        if let (Some(version_id), Some(_)) = (failure.version_id, failure.file_id) {
            tx.execute(
                "DELETE FROM failed_downloads WHERE target = ?1",
                [version_target(version_id)],
            )?;
        }
        tx.execute(
            "INSERT INTO failed_downloads
                (target, input, options, version_id, file_id, file_name, url, path, error,
                 failed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT (target) DO UPDATE SET
                input = excluded.input, options = excluded.options,
                file_name = excluded.file_name, url = excluded.url, path = excluded.path,
                error = excluded.error, failed_at = excluded.failed_at,
                failures = failures + 1",
            params![
                target,
                failure.input,
                options,
                failure.version_id,
                failure.file_id,
                failure.file_name,
                failure.url,
                failure.path.map(|p| p.to_string_lossy().into_owned()),
                failure.error,
                failure.failed_at,
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Remove rows covered by a success.
    pub fn resolve(&self, resolved: Resolved<'_>) -> Result<()> {
        let Some(conn) = self.open_existing()? else {
            return Ok(());
        };
        match resolved {
            Resolved::File {
                version_id,
                file_id,
            } => conn.execute(
                "DELETE FROM failed_downloads WHERE target = ?1",
                [file_target(version_id, file_id)],
            )?,
            Resolved::Version(version_id) => conn.execute(
                "DELETE FROM failed_downloads WHERE target = ?1",
                [version_target(version_id)],
            )?,
            Resolved::Input(input) => conn.execute(
                "DELETE FROM failed_downloads WHERE version_id IS NULL AND input = ?1",
                [input],
            )?,
        };
        Ok(())
    }

    pub fn clear(&self) -> Result<()> {
        if let Some(conn) = self.open_existing()? {
            conn.execute("DELETE FROM failed_downloads", [])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("civitai-failures-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn file_failure(version_id: u64, file_id: u64) -> FailedDownload {
        FailedDownload {
            version_id: Some(version_id),
            file_id: Some(file_id),
            ..FailedDownload::new("1", &DownloadOptions::default(), "boom".into())
        }
    }

    #[test]
    fn records_counts_and_resolves() {
        let root = temp_root("record");
        let log = FailureLog::new(&root);
        log.resolve(Resolved::Version(1)).unwrap();
        assert!(
            !log.path().exists(),
            "resolving must not create the database"
        );

        log.record(file_failure(1, 10)).unwrap();
        log.record(file_failure(1, 10)).unwrap();
        log.record(file_failure(1, 11)).unwrap();
        let entries = log.load().unwrap();
        assert_eq!(entries.len(), 2);
        let first = entries.iter().find(|e| e.file_id == Some(10)).unwrap();
        assert_eq!(first.failures, 2);

        log.resolve(Resolved::File {
            version_id: 1,
            file_id: 10,
        })
        .unwrap();
        assert_eq!(log.load().unwrap().len(), 1);
        log.resolve(Resolved::Version(1)).unwrap();
        assert_eq!(log.load().unwrap().len(), 1);
        log.resolve(Resolved::File {
            version_id: 1,
            file_id: 11,
        })
        .unwrap();
        assert!(log.load().unwrap().is_empty());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn concurrent_writers_keep_every_entry() {
        // Each thread has its own connection, so they contend like separate processes.
        let root = temp_root("concurrent");
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                let root = root.clone();
                std::thread::spawn(move || {
                    let log = FailureLog::new(&root);
                    for i in 0..10 {
                        log.record(file_failure(t, i)).unwrap();
                    }
                    log.resolve(Resolved::File {
                        version_id: t,
                        file_id: 0,
                    })
                    .unwrap();
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(FailureLog::new(&root).load().unwrap().len(), 8 * 9);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_failure_supersedes_version_failure() {
        let root = temp_root("supersede");
        let log = FailureLog::new(&root);
        let mut version = file_failure(1, 0);
        version.file_id = None;
        log.record(version).unwrap();
        log.record(file_failure(1, 10)).unwrap();
        let entries = log.load().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_id, Some(10));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn input_failures_resolve_by_input() {
        let root = temp_root("input");
        let log = FailureLog::new(&root);
        log.record(FailedDownload::new(
            "a",
            &DownloadOptions::default(),
            "x".into(),
        ))
        .unwrap();
        log.record(FailedDownload::new(
            "a",
            &DownloadOptions::default(),
            "y".into(),
        ))
        .unwrap();
        let entries = log.load().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].failures, entries[0].error.as_str()), (2, "y"));
        log.resolve(Resolved::Input("a")).unwrap();
        assert!(log.load().unwrap().is_empty());
        fs::remove_dir_all(root).unwrap();
    }
}
