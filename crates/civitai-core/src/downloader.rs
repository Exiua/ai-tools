use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::thread;
use std::time::Duration;

use regex::Regex;
use reqwest::header::{
    ACCEPT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, HeaderMap, RANGE,
};
use serde_json::Value;
use url::Url;

use crate::api::{CivitaiClient, Model, ModelFile, ModelVersion};
use crate::constants::is_allowed_host;
use crate::error::{Error, Result};
use crate::lookup::read_metadata;
use crate::metadata::Metadata;
use crate::parsing::{Selectors, query_value};
use crate::storage::{destination_directory, destination_stem, normalized_model_type};
use crate::utils::{
    append_to_name, atomic_write_json, atomic_write_text, dotted_extension, sha256_matches,
};

const EMBEDDING_EXTENSIONS: &[&str] = &[".safetensors", ".pt", ".bin", ".ckpt", ".pth"];
const EMBEDDING_TYPES: &[&str] = &["TEXTUALINVERSION", "EMBEDDING"];
const EMBEDDING_FILE_TYPES: &[&str] = &["negative", "embedding", "textualinversion"];

const MAX_ATTEMPTS: u32 = 3;
const CHUNK_SIZE: usize = 1024 * 1024;

static CONTENT_RANGE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^bytes (\d+)-(\d+)/(\d+|\*)$").unwrap());

/// Progress notifications emitted while saving an item, for the frontend to render.
#[derive(Debug)]
pub enum Event<'a> {
    /// About to save `version` of `model` to `path`.
    Item {
        model: &'a Model,
        version: &'a ModelVersion,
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

fn is_embedding_extension(name: Option<&str>) -> bool {
    dotted_extension(name.unwrap_or_default())
        .is_some_and(|ext| EMBEDDING_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
}

fn is_embedding_file_type(file: &ModelFile) -> bool {
    EMBEDDING_FILE_TYPES.contains(&file.file_type().to_lowercase().as_str())
}

fn value_as_string(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

fn file_matches_selectors(file: &ModelFile, selectors: &Selectors) -> bool {
    let download_url = file
        .download_url
        .as_deref()
        .and_then(|u| Url::parse(u).ok());
    selectors.iter().all(|(key, wanted)| {
        let actual = match key.as_str() {
            "fileId" => file.id.map(|id| id.to_string()),
            "type" => file.file_type.clone(),
            _ => file
                .metadata
                .as_ref()
                .and_then(|m| m.get(key))
                .and_then(value_as_string),
        };
        let actual = actual.or_else(|| download_url.as_ref().and_then(|u| query_value(u, key)));
        actual.is_some_and(|actual| actual.to_lowercase() == wanted.to_lowercase())
    })
}

/// Pick the file to download from a version, honouring download-URL selectors.
pub fn choose_file<'v>(
    version: &'v ModelVersion,
    selectors: &Selectors,
    model_type: Option<&str>,
) -> Result<&'v ModelFile> {
    let standalone_embedding =
        EMBEDDING_TYPES.contains(&normalized_model_type(model_type).as_str());
    let explicit_selection = selectors.contains_key("fileId") || selectors.contains_key("type");

    let files: Vec<&ModelFile> = version
        .files
        .iter()
        .filter(|file| {
            let kind = file.file_type().to_lowercase();
            let embedding_ext = is_embedding_extension(file.name.as_deref());
            if standalone_embedding {
                (kind == "model" || is_embedding_file_type(file)) && embedding_ext
            } else if kind == "model" || kind == "pruned model" {
                true
            } else {
                explicit_selection && is_embedding_file_type(file) && embedding_ext
            }
        })
        .filter(|file| file_matches_selectors(file, selectors))
        .collect();

    let preferred: Vec<&ModelFile> = files
        .iter()
        .copied()
        .filter(|f| {
            f.name
                .as_deref()
                .is_some_and(|n| n.to_lowercase().ends_with(".safetensors"))
        })
        .collect();
    let pool = if preferred.is_empty() {
        &files
    } else {
        &preferred
    };
    pool.iter()
        .find(|f| f.is_primary())
        .or_else(|| pool.first())
        .copied()
        .ok_or(Error::NoMatchingFile)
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

/// Download one model version into `root` and write its `.civitai.json` and `.txt` sidecars.
///
/// `model` may be passed when the caller already fetched it (e.g. when saving every version of a
/// model). Returns the path of the saved model file.
pub fn save_item(
    client: &CivitaiClient,
    root: &Path,
    version_id: u64,
    model: Option<&Model>,
    selectors: &Selectors,
    on_event: &mut dyn FnMut(Event<'_>),
) -> Result<PathBuf> {
    let version = client.get_model_version(version_id)?;
    let fetched;
    let model = match model {
        Some(model) => model,
        None => {
            fetched = client.get_model(version.model_id)?;
            &fetched
        }
    };
    let file = choose_file(&version, selectors, model.model_type.as_deref())?;
    let is_embedding = EMBEDDING_TYPES
        .contains(&normalized_model_type(model.model_type.as_deref()).as_str())
        || is_embedding_file_type(file);
    let routing_type = if is_embedding {
        Some("TextualInversion")
    } else {
        model.model_type.as_deref()
    };
    let directory = destination_directory(root, routing_type, version.base_model.as_deref())?;

    let (model_path, stem) = if is_embedding {
        let filename = validated_embedding_filename(file)?;
        let stem = Path::new(filename).file_stem().unwrap_or(filename.as_ref());
        (directory.join(filename), directory.join(stem))
    } else {
        let name = file.name.as_deref().ok_or(Error::MissingField("name"))?;
        let file_id = if selectors.is_empty() { None } else { file.id };
        let stem = destination_stem(&directory, name, version_id, file_id)?;
        let suffix = dotted_extension(file.name.as_deref().unwrap_or("download.bin"))
            .unwrap_or_else(|| ".bin".to_owned());
        (append_to_name(&stem, suffix), stem)
    };
    let saved_filename = model_path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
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
        version: &version,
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
            Some(file_id) if selectors.contains_key("fileId") && file_id != 0 => {
                with_file_id(url, file_id)?
            }
            _ => url.to_owned(),
        };
        if is_embedding && !metadata_path.exists() {
            // Claim the filename up front so a resumed download can be identified later.
            atomic_write_json(
                &metadata_path,
                &Metadata::build(model, &version, file, &saved_filename),
            )?;
        }
        download_file(client, &url, &model_path, expected, on_event)?;
    }

    let metadata = Metadata::build(model, &version, file, &saved_filename);
    atomic_write_json(&metadata_path, &metadata)?;
    atomic_write_text(&append_to_name(&stem, ".txt"), &metadata.describe())?;
    on_event(Event::Saved {
        metadata: &metadata,
    });
    Ok(model_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn version(files: Value) -> ModelVersion {
        serde_json::from_value(json!({ "id": 2, "modelId": 1, "files": files })).unwrap()
    }

    #[test]
    fn prefers_primary_safetensors() {
        let v = version(json!([
            { "id": 1, "name": "a.ckpt", "type": "Model", "primary": true },
            { "id": 2, "name": "b.safetensors", "type": "Model" },
            { "id": 3, "name": "c.safetensors", "type": "Pruned Model", "primary": true },
            { "id": 4, "name": "d.safetensors", "type": "Training Data" },
        ]));
        assert_eq!(
            choose_file(&v, &Selectors::new(), Some("LORA")).unwrap().id,
            Some(3)
        );
    }

    #[test]
    fn selectors_filter_by_metadata_and_url() {
        let v = version(json!([
            { "id": 1, "name": "a.safetensors", "type": "Model", "metadata": { "fp": "fp16" } },
            { "id": 2, "name": "b.safetensors", "type": "Model",
              "downloadUrl": "https://civitai.com/api/download/models/2?fp=fp32" },
            { "id": 3, "name": "neg.pt", "type": "Negative" },
        ]));
        let sel = |k: &str, v: &str| Selectors::from([(k.to_owned(), v.to_owned())]);
        assert_eq!(
            choose_file(&v, &sel("fp", "FP32"), Some("Checkpoint"))
                .unwrap()
                .id,
            Some(2)
        );
        assert_eq!(
            choose_file(&v, &sel("fileId", "3"), Some("Checkpoint"))
                .unwrap()
                .id,
            Some(3)
        );
        assert!(choose_file(&v, &sel("fp", "bf16"), Some("Checkpoint")).is_err());
    }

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
