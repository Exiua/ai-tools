use std::fs;
use std::path::{Path, PathBuf};

use walkdir::WalkDir;

use crate::error::{Error, Result};
use crate::metadata::Metadata;
use crate::utils::is_all_digits;

const METADATA_SUFFIX: &str = ".civitai.json";

/// Search saved `*.civitai.json` files under `root` offline.
///
/// A numeric `query` matches model, version, or file IDs; anything else is a case-insensitive
/// substring match on names, base model, model type, and the metadata filename. Unreadable
/// metadata files are reported as [`Error::UnreadableMetadata`] entries, in path order.
pub fn lookup(root: &Path, query: &str) -> Vec<Result<Metadata>> {
    let mut paths: Vec<PathBuf> = WalkDir::new(root)
        .into_iter()
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry.file_type().is_file()
                && entry
                    .file_name()
                    .to_string_lossy()
                    .ends_with(METADATA_SUFFIX)
        })
        .map(walkdir::DirEntry::into_path)
        .collect();
    paths.sort();

    let numeric = is_all_digits(query);
    let needle = query.to_lowercase();

    paths
        .into_iter()
        .filter_map(|path| match read_metadata(&path) {
            Ok(data) => matches(&data, &path, query, numeric, &needle).then_some(Ok(data)),
            Err(source) => Some(Err(Error::UnreadableMetadata {
                path,
                source: Box::new(source),
            })),
        })
        .collect()
}

pub fn read_metadata(path: &Path) -> Result<Metadata> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn matches(data: &Metadata, path: &Path, query: &str, numeric: bool, needle: &str) -> bool {
    let ids = [data.model_id, data.model_version_id, data.file_id];
    if ids.iter().flatten().any(|id| id.to_string() == query) {
        return true;
    }
    if numeric {
        return false;
    }
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    [
        &data.name,
        &data.version_name,
        &data.filename,
        &data.base_model,
        &data.model_type,
    ]
    .into_iter()
    .flatten()
    .map(String::as_str)
    .chain([file_name.as_ref()])
    .collect::<Vec<_>>()
    .join(" ")
    .to_lowercase()
    .contains(needle)
}
