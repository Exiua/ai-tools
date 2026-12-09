use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::thread;
use std::time::Duration;

use regex::Regex;
use reqwest::header::{
    ACCEPT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, HeaderMap, RANGE,
};
use sha2::{Digest, Sha256};
use url::Url;

use crate::api::{CivitaiClient, Model, ModelFile, ModelVersion};
use crate::constants::{MAIN_FILE_TYPES, is_allowed_host};
use crate::error::{Error, Result};
use crate::lookup::read_metadata;
use crate::metadata::Metadata;
use crate::selection::{
    DownloadRequest, EMBEDDING_TYPES, FileRole, PlannedFile, is_embedding_file_type, plan_files,
};
use crate::storage::{
    descriptive_stem, destination_directory, destination_stem, directory_bucket_for_file,
    normalized_model_type, versioned_stem,
};
use crate::utils::{
    append_to_name, atomic_write_json, atomic_write_text, dotted_extension, sha256_matches,
};

const MAX_ATTEMPTS: u32 = 3;
const CHUNK_SIZE: usize = 1024 * 1024;
/// Directory under the root holding the destination lock files.
const LOCK_DIR: &str = ".civitai-locks";

static CONTENT_RANGE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^bytes (\d+)-(\d+)/(\d+|\*)$").unwrap());

/// Progress notifications emitted while saving an item, for the frontend to render.
#[derive(Debug)]
pub enum Event<'a> {
    /// The files that will be downloaded for `version`.
    Plan {
        version: &'a ModelVersion,
        files: &'a [PlannedFile<'a>],
        dry_run: bool,
    },
    /// About to save `file` of `version` to `path`.
    Item {
        model: &'a Model,
        version: &'a ModelVersion,
        file: &'a ModelFile,
        path: &'a Path,
    },
    /// Another process is saving a file that shares `path`'s lock; waiting for it to finish.
    WaitingForLock {
        path: &'a Path,
    },
    /// The model file is already present (and verified, if a hash is known).
    AlreadyExists,
    /// Bytes written so far, and the expected total if the server reported one.
    Progress {
        downloaded: u64,
        total: Option<u64>,
    },
    /// The transfer loop for one attempt has finished.
    ProgressDone,
    /// A download attempt failed and attempt number `attempt` of `max` is starting.
    Retrying {
        attempt: u32,
        max: u32,
    },
    Verifying,
    /// Metadata sidecars were written.
    Saved {
        metadata: &'a Metadata,
    },
}

fn validate_download_url(url: &str) -> Result<()> {
    let parsed = Url::parse(url).map_err(|_| Error::UntrustedDownloadUrl)?;
    if parsed.scheme() != "https"
        || !is_allowed_host(parsed.host_str())
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(Error::UntrustedDownloadUrl);
    }
    Ok(())
}

fn with_file_id(url: &str, file_id: u64) -> Result<String> {
    let mut parsed = Url::parse(url).map_err(|_| Error::UntrustedDownloadUrl)?;
    let mut pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    let file_id = file_id.to_string();
    match pairs.iter_mut().find(|(k, _)| k == "fileId") {
        Some((_, v)) => *v = file_id,
        None => pairs.push(("fileId".to_owned(), file_id)),
    }
    pairs.retain({
        let mut seen_file_id = false;
        move |(k, _)| k != "fileId" || !std::mem::replace(&mut seen_file_id, true)
    });
    parsed.query_pairs_mut().clear().extend_pairs(pairs);
    Ok(parsed.into())
}

enum Attempt {
    /// The `.part` file holds the complete download.
    Finished,
    /// The `.part` file was already complete and verified, and has been moved into place.
    AlreadyInPlace,
    /// The `.part` file was discarded; start over.
    Restart,
}

fn header_str(headers: &HeaderMap, name: impl reqwest::header::AsHeaderName) -> &str {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
}

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(err) if err.kind() != io::ErrorKind::NotFound => Err(err),
        _ => Ok(()),
    }
}

fn download_attempt(
    client: &CivitaiClient,
    url: &str,
    path: &Path,
    part: &Path,
    expected_sha256: Option<&str>,
    on_event: &mut dyn FnMut(Event<'_>),
) -> Result<Attempt> {
    let offset = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let mut request = client.http().get(url).header(ACCEPT_ENCODING, "identity");
    if offset > 0 {
        request = request.header(RANGE, format!("bytes={offset}-"));
    }
    let response = request.send()?;

    if response.status().as_u16() == 416 && offset > 0 {
        if let Some(expected) = expected_sha256
            && sha256_matches(part, expected)?
        {
            fs::rename(part, path)?;
            return Ok(Attempt::AlreadyInPlace);
        }
        remove_if_exists(part)?;
        return Ok(Attempt::Restart);
    }

    let mut response = response.error_for_status()?;
    let headers = response.headers();
    let (offset, total, append) = match response.status().as_u16() {
        206 => {
            let caps = CONTENT_RANGE_RE
                .captures(header_str(headers, CONTENT_RANGE))
                .ok_or(Error::InvalidContentRange)?;
            if caps[1].parse::<u64>().ok() != Some(offset) {
                return Err(Error::InvalidContentRange);
            }
            (offset, caps[3].parse::<u64>().ok(), true)
        }
        200 => (
            0,
            header_str(headers, CONTENT_LENGTH).parse::<u64>().ok(),
            false,
        ),
        status => return Err(Error::UnexpectedStatus(status)),
    };

    let content_type = header_str(headers, CONTENT_TYPE);
    if content_type.contains("text/html") || content_type.contains("application/json") {
        return Err(Error::NotModelWeights);
    }

    let mut options = OpenOptions::new();
    if append {
        options.append(true).create(true);
    } else {
        options.write(true).create(true).truncate(true);
    }
    let mut out = options.open(part)?;
    let mut count = offset;
    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        let n = match response.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        };
        out.write_all(&buf[..n])?;
        count += n as u64;
        on_event(Event::Progress {
            downloaded: count,
            total,
        });
    }
    out.flush()?;
    drop(out);
    on_event(Event::ProgressDone);

    if total.is_some_and(|total| count != total) {
        return Err(Error::IncompleteDownload);
    }
    Ok(Attempt::Finished)
}

/// Download `url` to `path` via a resumable `.part` file, retrying transient failures and
/// verifying the SHA-256 when one is known.
pub fn download_file(
    client: &CivitaiClient,
    url: &str,
    path: &Path,
    expected_sha256: Option<&str>,
    on_event: &mut dyn FnMut(Event<'_>),
) -> Result<()> {
    validate_download_url(url)?;
    let part = append_to_name(path, ".part");

    let mut finished = false;
    for attempt in 0..MAX_ATTEMPTS {
        match download_attempt(client, url, path, &part, expected_sha256, on_event) {
            Ok(Attempt::Finished) => {
                finished = true;
                break;
            }
            Ok(Attempt::AlreadyInPlace) => return Ok(()),
            Ok(Attempt::Restart) => continue,
            Err(err) if attempt + 1 < MAX_ATTEMPTS && err.is_retryable() => {
                on_event(Event::Retrying {
                    attempt: attempt + 2,
                    max: MAX_ATTEMPTS,
                });
                thread::sleep(Duration::from_secs(1 << attempt));
            }
            Err(err) => return Err(err),
        }
    }
    if !finished {
        return Err(Error::DownloadFailed);
    }

    if let Some(expected) = expected_sha256 {
        on_event(Event::Verifying);
        if !sha256_matches(&part, expected)? {
            return Err(Error::HashMismatch(part));
        }
    }
    fs::rename(&part, path)?;
    Ok(())
}

fn validated_embedding_filename(file: &ModelFile) -> Result<&str> {
    let name = file.name.as_deref().ok_or(Error::MissingField("name"))?;
    let is_plain = !name.is_empty()
        && !name.contains(['/', '\\'])
        && name != "."
        && name != ".."
        && Path::new(name).file_name().and_then(|n| n.to_str()) == Some(name);
    if is_plain {
        Ok(name)
    } else {
        Err(Error::InvalidEmbeddingFilename)
    }
}

/// Result of saving one planned file.
#[derive(Debug)]
pub struct FileOutcome {
    pub file_id: Option<u64>,
    pub file_name: Option<String>,
    /// Where the file is (or was being) saved, once known.
    pub path: Option<PathBuf>,
    /// The download URL, if a download was attempted.
    pub url: Option<String>,
    pub result: Result<()>,
}

/// Download the files of one model version selected by `request` into `root`, writing
/// `.civitai.json` and `.txt` sidecars next to each.
///
/// `model` may be passed when the caller already fetched it (e.g. when saving every version of a
/// model). Fails as a whole only if the version can't be fetched or no file matches; each planned
/// file then succeeds or fails on its own.
pub fn save_version(
    client: &CivitaiClient,
    root: &Path,
    version_id: u64,
    model: Option<&Model>,
    request: &DownloadRequest,
    on_event: &mut dyn FnMut(Event<'_>),
) -> Result<Vec<FileOutcome>> {
    let version = client.get_model_version(version_id)?;
    let fetched;
    let model = match model {
        Some(model) => model,
        None => {
            fetched = client.get_model(version.model_id)?;
            &fetched
        }
    };
    let mut plan = plan_files(&version, model.model_type.as_deref(), request)?;
    if !request.only_file_ids.is_empty() {
        if let Some(&file_id) = request
            .only_file_ids
            .iter()
            .find(|&&id| !plan.iter().any(|p| p.file.id == Some(id)))
        {
            return Err(Error::FileNotInVersion {
                file_id,
                version_id,
            });
        }
        plan.retain(|p| {
            p.file
                .id
                .is_some_and(|id| request.only_file_ids.contains(&id))
        });
    }
    on_event(Event::Plan {
        version: &version,
        files: &plan,
        dry_run: request.dry_run,
    });
    if request.dry_run {
        return Ok(Vec::new());
    }

    Ok(plan
        .iter()
        .map(|planned| {
            // Anything other than the default pick is named and fetched by its file ID.
            let by_file_id = planned.role != FileRole::Main || !request.selectors.is_empty();
            let mut outcome = FileOutcome {
                file_id: planned.file.id,
                file_name: planned.file.name.clone(),
                path: None,
                url: None,
                result: Ok(()),
            };
            outcome.result = save_file(
                client,
                root,
                model,
                &version,
                planned.file,
                by_file_id,
                &mut outcome,
                on_event,
            );
            outcome
        })
        .collect())
}

/// Take the exclusive lock guarding `path` (its `.part` file and sidecars), so concurrent
/// processes never write the same destination. Waits if another process holds it.
///
/// Destinations hash into 256 lock files, so the lock directory stays bounded; two unrelated
/// files rarely share a lock, and when they do one download merely waits for the other.
fn lock_destination(root: &Path, path: &Path, on_event: &mut dyn FnMut(Event<'_>)) -> Result<File> {
    let directory = root.join(LOCK_DIR);
    fs::create_dir_all(&directory)?;
    let key = path.strip_prefix(root).unwrap_or(path);
    let digest = Sha256::digest(key.to_string_lossy().as_bytes());
    let lock_path = directory.join(format!("{:02x}.lock", digest[0]));
    // Lock files are never deleted: removing one while another process waits on it would let
    // a third process lock a fresh file at the same path.
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => {
            on_event(Event::WaitingForLock { path });
            lock.lock()?;
        }
        Err(fs::TryLockError::Error(err)) => return Err(err.into()),
    }
    Ok(lock)
}

/// Whether a candidate destination is free, already holds this file, or belongs to another.
#[derive(Debug, PartialEq, Eq)]
enum Claim {
    Free,
    Ours,
    Taken,
}

fn claim_state(
    model_path: &Path,
    metadata_path: &Path,
    version_id: u64,
    file: &ModelFile,
) -> Result<Claim> {
    if metadata_path.exists() {
        let ours = read_metadata(metadata_path).is_ok_and(|previous| {
            previous.model_version_id == Some(version_id) && previous.file_id == file.id
        });
        return Ok(if ours { Claim::Ours } else { Claim::Taken });
    }
    if model_path.exists() {
        // Adopt an unclaimed file only if it is verifiably this one.
        return Ok(match file.sha256() {
            Some(expected) if sha256_matches(model_path, expected)? => Claim::Ours,
            _ => Claim::Taken,
        });
    }
    if append_to_name(model_path, ".part").exists() {
        // Downloads claim their name before starting, so an unclaimed partial is someone else's.
        return Ok(Claim::Taken);
    }
    Ok(Claim::Free)
}

/// Pick and lock the destination stem for a non-embedding file.
///
/// Prefers a descriptive name (Civitai's filename, or the model title when that is generic),
/// falling back to `<name>__v<version>__f<file>` when another file already uses it. A file saved
/// earlier under the older always-suffixed name keeps that name, so it isn't downloaded twice.
#[allow(clippy::too_many_arguments)]
fn claim_stem(
    root: &Path,
    directory: &Path,
    model: &Model,
    version: &ModelVersion,
    file: &ModelFile,
    by_file_id: bool,
    suffix: &str,
    on_event: &mut dyn FnMut(Event<'_>),
) -> Result<(PathBuf, File)> {
    let name = file.name.as_deref().ok_or(Error::MissingField("name"))?;
    let file_type = file.file_type();
    let component =
        (!MAIN_FILE_TYPES.contains(&file_type.to_lowercase().as_str())).then_some(file_type);
    let readable = descriptive_stem(
        name,
        model.name.as_deref(),
        version.name.as_deref(),
        component,
    )?;

    let legacy = destination_stem(directory, name, version.id, file.id.filter(|_| by_file_id))?;
    let legacy_model = append_to_name(&legacy, suffix);
    if legacy_model.exists() || append_to_name(&legacy_model, ".part").exists() {
        let lock = lock_destination(root, &legacy_model, on_event)?;
        let legacy_metadata = append_to_name(&legacy, ".civitai.json");
        if !legacy_metadata.exists()
            || claim_state(&legacy_model, &legacy_metadata, version.id, file)? == Claim::Ours
        {
            return Ok((legacy, lock));
        }
    }

    let preferred = directory.join(&readable);
    let preferred_model = append_to_name(&preferred, suffix);
    let lock = lock_destination(root, &preferred_model, on_event)?;
    let metadata_path = append_to_name(&preferred, ".civitai.json");
    if claim_state(&preferred_model, &metadata_path, version.id, file)? != Claim::Taken {
        return Ok((preferred, lock));
    }
    drop(lock);

    let fallback = directory.join(versioned_stem(&readable, version.id, file.id));
    let lock = lock_destination(root, &append_to_name(&fallback, suffix), on_event)?;
    Ok((fallback, lock))
}

/// Download one file of a version and write its sidecars, filling in `outcome`'s path and URL
/// as they become known.
#[allow(clippy::too_many_arguments)]
fn save_file(
    client: &CivitaiClient,
    root: &Path,
    model: &Model,
    version: &ModelVersion,
    file: &ModelFile,
    by_file_id: bool,
    outcome: &mut FileOutcome,
    on_event: &mut dyn FnMut(Event<'_>),
) -> Result<()> {
    let version_id = version.id;
    let file_type = file.file_type().to_lowercase();
    let embedding_model =
        EMBEDDING_TYPES.contains(&normalized_model_type(model.model_type.as_deref()).as_str());
    let is_embedding = is_embedding_file_type(file)
        || (embedding_model && MAIN_FILE_TYPES.contains(&file_type.as_str()));
    let bucket = if is_embedding {
        directory_bucket_for_file(Some("TextualInversion"), "model")?
    } else {
        directory_bucket_for_file(model.model_type.as_deref(), &file_type)?
    };
    let directory = destination_directory(root, &bucket, version.base_model.as_deref())?;

    // Embeddings keep Civitai's filename exactly, since prompts refer to them by it.
    let (model_path, stem, _lock) = if is_embedding {
        let filename = validated_embedding_filename(file)?;
        let stem = Path::new(filename).file_stem().unwrap_or(filename.as_ref());
        let model_path = directory.join(filename);
        outcome.path = Some(model_path.clone());
        let lock = lock_destination(root, &model_path, on_event)?;
        (model_path, directory.join(stem), lock)
    } else {
        let name = file.name.as_deref().ok_or(Error::MissingField("name"))?;
        let suffix = dotted_extension(name).unwrap_or_else(|| ".bin".to_owned());
        let (stem, lock) = claim_stem(
            root, &directory, model, version, file, by_file_id, &suffix, on_event,
        )?;
        (append_to_name(&stem, &suffix), stem, lock)
    };
    let saved_filename = model_path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    outcome.path = Some(model_path.clone());
    let metadata_path = append_to_name(&stem, ".civitai.json");
    let expected = file.sha256();

    if is_embedding
        && (metadata_path.exists()
            || model_path.exists()
            || append_to_name(&model_path, ".part").exists())
    {
        if metadata_path.exists() {
            let previous = read_metadata(&metadata_path)?;
            if previous.model_version_id != Some(version_id)
                || previous.file_id != file.id
                || previous.filename.as_deref() != Some(saved_filename.as_str())
            {
                return Err(Error::EmbeddingCollision(model_path));
            }
        } else {
            let verified = model_path.exists()
                && match expected {
                    Some(expected) => sha256_matches(&model_path, expected)?,
                    None => false,
                };
            if !verified {
                return Err(Error::UnidentifiedEmbedding(model_path));
            }
        }
    }

    on_event(Event::Item {
        model,
        version,
        file,
        path: &model_path,
    });

    if model_path.exists() {
        if let Some(expected) = expected
            && !sha256_matches(&model_path, expected)?
        {
            return Err(Error::ExistingHashMismatch(model_path));
        }
        on_event(Event::AlreadyExists);
    } else {
        let url = file
            .download_url
            .as_deref()
            .or(version.download_url.as_deref())
            .ok_or(Error::MissingField("downloadUrl"))?;
        let url = match file.id {
            Some(file_id) if by_file_id && file_id != 0 => with_file_id(url, file_id)?,
            _ => url.to_owned(),
        };
        outcome.url = Some(url.clone());
        if !metadata_path.exists() {
            // Claim the filename up front so a resumed download can be identified later.
            atomic_write_json(
                &metadata_path,
                &Metadata::build(model, version, file, &saved_filename),
            )?;
        }
        download_file(client, &url, &model_path, expected, on_event)?;
    }

    let metadata = Metadata::build(model, version, file, &saved_filename);
    atomic_write_json(&metadata_path, &metadata)?;
    atomic_write_text(&append_to_name(&stem, ".txt"), &metadata.describe())?;
    on_event(Event::Saved {
        metadata: &metadata,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_file_id() {
        let url = with_file_id(
            "https://civitai.com/api/download/models/5?type=Model&fileId=1",
            9,
        )
        .unwrap();
        assert_eq!(
            url,
            "https://civitai.com/api/download/models/5?type=Model&fileId=9"
        );
        assert!(validate_download_url("https://evil.example/x").is_err());
    }
}
