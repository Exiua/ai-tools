//! Deciding which files of a model version to download.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;
use url::Url;

use crate::api::{ModelFile, ModelVersion};
use crate::constants::{COMPONENT_FILE_TYPES, MAIN_WEIGHT_FILE_TYPES};
use crate::error::{Error, Result};
use crate::parsing::{Selectors, query_value};
use crate::storage::normalized_model_type;
use crate::utils::dotted_extension;

const EMBEDDING_EXTENSIONS: &[&str] = &[".safetensors", ".pt", ".bin", ".ckpt", ".pth"];
pub(crate) const EMBEDDING_TYPES: &[&str] = &["TEXTUALINVERSION", "EMBEDDING"];
const EMBEDDING_FILE_TYPES: &[&str] = &["negative", "embedding", "textualinversion"];

/// Name tokens that only describe precision/quantization, so `x_fp16` and `x_int8_awq` are
/// recognised as variants of the same component.
static QUANT_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:(?:fp|bf|int|uint|nvfp|mxfp|f)\d+[a-z0-9]*|q\d+(?:k)?|e4m3fn|e4m3|e5m2|scaled|convrot|awq|gptq|gguf|nf4|svdq)$",
    )
    .unwrap()
});
static GGUF_QUANT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^q\d+$").unwrap());

/// What to download from a model version.
#[derive(Debug, Clone, Default)]
pub struct DownloadRequest {
    /// Selectors from an API download URL (`fileId`, `type`, `fp`, ...).
    pub selectors: Selectors,
    /// Extra files to download by ID.
    pub file_ids: Vec<u64>,
    /// Also download the components (VAE, text encoder, CLIP vision) the version ships.
    pub components: bool,
    /// Preferred precision (`fp16`, `int8`, ...). Required for the automatically chosen main
    /// file; a preference for components, which otherwise follow the main file's precision.
    pub precision: Option<String>,
    /// Plan only; download nothing.
    pub dry_run: bool,
    /// If non-empty, plan as usual but only download these file IDs (for retrying failures
    /// without changing how the files are named).
    pub only_file_ids: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileRole {
    /// The model's main weights, chosen automatically or by a download URL.
    Main,
    /// Requested explicitly by file ID.
    Requested,
    /// A component picked by `--components`.
    Component,
}

#[derive(Debug, Clone, Copy)]
pub struct PlannedFile<'v> {
    pub file: &'v ModelFile,
    pub role: FileRole,
}

pub(crate) fn is_embedding_file_type(file: &ModelFile) -> bool {
    EMBEDDING_FILE_TYPES.contains(&file.file_type().to_lowercase().as_str())
}

fn is_embedding_extension(name: Option<&str>) -> bool {
    dotted_extension(name.unwrap_or_default())
        .is_some_and(|ext| EMBEDDING_EXTENSIONS.contains(&ext.to_lowercase().as_str()))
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

/// Prefer `.safetensors`, then the primary file, then API order.
fn pick_preferred<'v>(files: &[&'v ModelFile]) -> Option<&'v ModelFile> {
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
        files
    } else {
        &preferred
    };
    pool.iter()
        .find(|f| f.is_primary())
        .or_else(|| pool.first())
        .copied()
}

/// Pick the main file to download from a version, honouring download-URL selectors.
pub fn choose_file<'v>(
    version: &'v ModelVersion,
    selectors: &Selectors,
    model_type: Option<&str>,
) -> Result<&'v ModelFile> {
    let standalone_embedding =
        EMBEDDING_TYPES.contains(&normalized_model_type(model_type).as_str());
    // A download URL naming a file or file type may point at any kind of file.
    let explicit_selection = selectors.contains_key("fileId") || selectors.contains_key("type");

    let files: Vec<&ModelFile> = version
        .files
        .iter()
        .filter(|file| {
            let kind = file.file_type().to_lowercase();
            if standalone_embedding {
                (kind == "model" || is_embedding_file_type(file))
                    && is_embedding_extension(file.name.as_deref())
            } else {
                explicit_selection || MAIN_WEIGHT_FILE_TYPES.contains(&kind.as_str())
            }
        })
        .filter(|file| file_matches_selectors(file, selectors))
        .collect();

    pick_preferred(&files).ok_or(Error::NoMatchingFile)
}

/// The file's precision, from its metadata or else its name (`fp16`, `int8`, ...).
pub fn precision_of(file: &ModelFile) -> Option<String> {
    if let Some(fp) = file.metadata_str("fp") {
        return Some(fp.to_lowercase());
    }
    name_tokens(file)
        .into_iter()
        .find(|t| QUANT_TOKEN.is_match(t) && t.starts_with(['f', 'b', 'i', 'u', 'n', 'm']))
}

fn name_tokens(file: &ModelFile) -> Vec<String> {
    let name = file.name.as_deref().unwrap_or_default().to_lowercase();
    let stem = match name.rfind('.') {
        Some(dot) if dot > 0 => &name[..dot],
        _ => &name,
    };
    stem.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Group key for "the same component at a different precision".
fn variant_key(file: &ModelFile) -> (String, String) {
    let tokens = name_tokens(file);
    let gguf = tokens.iter().any(|t| GGUF_QUANT.is_match(t));
    let kept: Vec<&str> = tokens
        .iter()
        .map(String::as_str)
        .filter(|t| !QUANT_TOKEN.is_match(t) && !(gguf && t.len() == 1))
        .collect();
    (file.file_type().to_lowercase(), kept.join("_"))
}

/// One file per distinct component (VAE, text encoder, CLIP vision), preferring `precision`.
///
/// Files whose names differ only by precision/quantization tokens are alternatives and one is
/// picked; differently named files (e.g. a video VAE and an audio VAE) are all kept.
pub fn choose_components<'v>(
    version: &'v ModelVersion,
    precision: Option<&str>,
) -> Vec<&'v ModelFile> {
    let mut groups: Vec<((String, String), Vec<&ModelFile>)> = Vec::new();
    for file in &version.files {
        if !COMPONENT_FILE_TYPES.contains(&file.file_type().to_lowercase().as_str()) {
            continue;
        }
        let key = variant_key(file);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, files)) => files.push(file),
            None => groups.push((key, vec![file])),
        }
    }

    groups
        .into_iter()
        .filter_map(|(_, files)| {
            let wanted = precision.map(str::to_lowercase);
            files
                .iter()
                .copied()
                .find(|f| wanted.is_some() && precision_of(f) == wanted)
                .or_else(|| pick_preferred(&files))
        })
        .collect()
}

/// Work out every file to download for `request`.
pub fn plan_files<'v>(
    version: &'v ModelVersion,
    model_type: Option<&str>,
    request: &DownloadRequest,
) -> Result<Vec<PlannedFile<'v>>> {
    fn push<'v>(plan: &mut Vec<PlannedFile<'v>>, file: &'v ModelFile, role: FileRole) {
        if !plan.iter().any(|p| std::ptr::eq(p.file, file)) {
            plan.push(PlannedFile { file, role });
        }
    }

    let mut plan = Vec::new();

    // An explicit download URL always counts; a bare version only picks a main file when no
    // file IDs were requested.
    if request.file_ids.is_empty() || !request.selectors.is_empty() {
        let mut selectors = request.selectors.clone();
        if let Some(fp) = &request.precision
            && !selectors.contains_key("fp")
            && !selectors.contains_key("fileId")
        {
            selectors.insert("fp".to_owned(), fp.clone());
        }
        push(
            &mut plan,
            choose_file(version, &selectors, model_type)?,
            FileRole::Main,
        );
    }

    for &file_id in &request.file_ids {
        let file = version.files.iter().find(|f| f.id == Some(file_id)).ok_or(
            Error::FileNotInVersion {
                file_id,
                version_id: version.id,
            },
        )?;
        push(&mut plan, file, FileRole::Requested);
    }

    if request.components {
        let precision = request
            .precision
            .clone()
            .or_else(|| plan.first().and_then(|p| precision_of(p.file)));
        for file in choose_components(version, precision.as_deref()) {
            push(&mut plan, file, FileRole::Component);
        }
    }

    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn version(files: Value) -> ModelVersion {
        serde_json::from_value(json!({ "id": 2, "modelId": 1, "files": files })).unwrap()
    }

    fn ids(plan: &[PlannedFile<'_>]) -> Vec<u64> {
        plan.iter().filter_map(|p| p.file.id).collect()
    }

    #[test]
    fn prefers_primary_safetensors() {
        let v = version(json!([
            { "id": 1, "name": "a.ckpt", "type": "Model", "primary": true },
            { "id": 2, "name": "b.safetensors", "type": "Model" },
            { "id": 3, "name": "c.safetensors", "type": "Pruned Model", "primary": true },
            { "id": 4, "name": "d.safetensors", "type": "Training Data" },
        ]));
        let file = choose_file(&v, &Selectors::new(), Some("LORA")).unwrap();
        assert_eq!(file.id, Some(3));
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
        let pick = |s| choose_file(&v, &s, Some("Checkpoint")).map(|f| f.id);
        assert_eq!(pick(sel("fp", "FP32")).unwrap(), Some(2));
        assert_eq!(pick(sel("fileId", "3")).unwrap(), Some(3));
        assert!(pick(sel("fp", "bf16")).is_err());
    }

    /// Shaped like https://civitai.com/models/2821932?modelVersionId=3216500.
    fn split_model() -> ModelVersion {
        let file = |id: u64, ty: &str, name: &str, fp: &str, primary: bool| {
            json!({ "id": id, "type": ty, "name": name, "primary": primary,
                    "metadata": { "format": "SafeTensor", "fp": fp } })
        };
        version(json!([
            file(
                1,
                "VAE",
                "minimax_h3_video_vae_fp16.safetensors",
                "fp16",
                false
            ),
            file(
                2,
                "CLIPVision",
                "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "int8",
                false
            ),
            file(
                3,
                "Diffusion Model",
                "minimax_h3_fl2va_bf16.safetensors",
                "bf16",
                true
            ),
            file(
                4,
                "Diffusion Model",
                "minimax_h3_ref2va_bf16.safetensors",
                "bf16",
                false
            ),
            file(
                5,
                "CLIPVision",
                "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "nvfp4",
                false
            ),
            file(
                6,
                "Diffusion Model",
                "minimax_h3_fl2va_int8_convrot.safetensors",
                "int8",
                false
            ),
            file(
                8,
                "CLIPVision",
                "qwen3vl_32b_minimax_h3_bf16.safetensors",
                "bf16",
                false
            ),
            file(
                9,
                "Enhancement LoRA",
                "minimaxH3_comfy_bf16.safetensors",
                "bf16",
                false
            ),
            file(
                13,
                "VAE",
                "minimax_h3_audio_vae_fp32.safetensors",
                "fp32",
                false
            ),
        ]))
    }

    #[test]
    fn diffusion_model_is_a_main_file() {
        let v = split_model();
        assert_eq!(
            choose_file(&v, &Selectors::new(), Some("Checkpoint"))
                .unwrap()
                .id,
            Some(3)
        );
    }

    #[test]
    fn components_follow_main_precision() {
        let v = split_model();
        let request = DownloadRequest {
            selectors: Selectors::from([("fileId".to_owned(), "3".to_owned())]),
            components: true,
            ..Default::default()
        };
        let plan = plan_files(&v, Some("Checkpoint"), &request).unwrap();
        assert_eq!(ids(&plan), [3, 1, 8, 13]);
        assert_eq!(plan[0].role, FileRole::Main);
        assert!(plan[1..].iter().all(|p| p.role == FileRole::Component));
    }

    #[test]
    fn precision_overrides_components_and_main() {
        let v = split_model();
        let request = DownloadRequest {
            components: true,
            precision: Some("int8".to_owned()),
            ..Default::default()
        };
        let plan = plan_files(&v, Some("Checkpoint"), &request).unwrap();
        assert_eq!(ids(&plan), [6, 1, 2, 13]);
    }

    #[test]
    fn explicit_file_ids() {
        let v = split_model();
        let request = DownloadRequest {
            file_ids: vec![9, 13],
            ..Default::default()
        };
        assert_eq!(ids(&plan_files(&v, None, &request).unwrap()), [9, 13]);
        let missing = DownloadRequest {
            file_ids: vec![99],
            ..Default::default()
        };
        assert!(matches!(
            plan_files(&v, None, &missing),
            Err(Error::FileNotInVersion { file_id: 99, .. })
        ));
    }
}
