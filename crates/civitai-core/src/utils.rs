use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Replace anything outside `[a-zA-Z0-9._-]` with `_` and trim surrounding dots.
pub fn safe_name(value: &str) -> Result<String> {
    let replaced: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let name = replaced.trim_matches('.');
    if name.is_empty() {
        return Err(Error::InvalidName);
    }
    Ok(name.to_owned())
}

/// Append `suffix` to the final component of `path` (`foo` + `.part` -> `foo.part`).
pub fn append_to_name(path: &Path, suffix: impl AsRef<OsStr>) -> PathBuf {
    let mut os = path.as_os_str().to_owned();
    os.push(suffix);
    PathBuf::from(os)
}

/// File extension including the leading dot, or `None` if there is none.
pub fn dotted_extension(name: &str) -> Option<String> {
    Path::new(name)
        .extension()
        .and_then(OsStr::to_str)
        .filter(|ext| !ext.is_empty())
        .map(|ext| format!(".{ext}"))
}

pub fn atomic_write_text(path: &Path, text: &str) -> Result<()> {
    // Per-process temp name, so concurrent writers never clobber each other's temp file.
    let tmp = append_to_name(path, format!(".{}.tmp", std::process::id()));
    fs::write(&tmp, text)?;
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

pub fn atomic_write_json<T: Serialize>(path: &Path, data: &T) -> Result<()> {
    let mut text = serde_json::to_string_pretty(data)?;
    text.push('\n');
    atomic_write_text(path, &text)
}

pub fn sha256sum(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => digest.update(&buf[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(hex::encode(digest.finalize()))
}

/// Whether the file at `path` has the given SHA-256 (case-insensitive).
pub fn sha256_matches(path: &Path, expected: &str) -> Result<bool> {
    Ok(sha256sum(path)?.eq_ignore_ascii_case(expected))
}

pub fn is_all_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}
