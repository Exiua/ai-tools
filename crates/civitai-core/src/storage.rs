use std::fs;
use std::path::{Path, PathBuf};

use crate::constants::{
    BASEMODEL_SUBDIR_BUCKETS, MAIN_FILE_TYPES, file_type_directory, model_type_directory,
};
use crate::error::Result;
use crate::utils::safe_name;

pub fn normalized_model_type(model_type: Option<&str>) -> String {
    model_type
        .unwrap_or("Unknown")
        .replace(' ', "")
        .to_uppercase()
}

pub fn directory_bucket_for_model_type(model_type: Option<&str>) -> Result<String> {
    let normalized = normalized_model_type(model_type);
    match model_type_directory(&normalized) {
        Some(bucket) => Ok(bucket.to_owned()),
        None => {
            let name = if normalized.is_empty() {
                "Unknown"
            } else {
                &normalized
            };
            Ok(format!("other/{}", safe_name(name)?))
        }
    }
}

/// Bucket for one file of a model: main weights follow the model type, components (VAE, text
/// encoder, ...) follow their own file type.
pub fn directory_bucket_for_file(model_type: Option<&str>, file_type: &str) -> Result<String> {
    let file_type = file_type.to_lowercase();
    if MAIN_FILE_TYPES.contains(&file_type.as_str()) {
        return directory_bucket_for_model_type(model_type);
    }
    match file_type_directory(&file_type) {
        Some(bucket) => Ok(bucket.to_owned()),
        None => Ok(format!(
            "other/{}",
            safe_name(&normalized_model_type(Some(&file_type)))?
        )),
    }
}

/// Resolve (and create) the directory for `bucket` under `root`.
pub fn destination_directory(
    root: &Path,
    bucket: &str,
    base_model: Option<&str>,
) -> Result<PathBuf> {
    let mut directory = root.join(bucket);
    if BASEMODEL_SUBDIR_BUCKETS.contains(&bucket) {
        directory.push(safe_name(base_model.unwrap_or("Unknown"))?);
    }
    fs::create_dir_all(&directory)?;
    Ok(directory)
}

/// `<directory>/<sanitized original stem>__v<version>[__f<file>]`, without an extension.
pub fn destination_stem(
    directory: &Path,
    original_filename: &str,
    version_id: u64,
    file_id: Option<u64>,
) -> Result<PathBuf> {
    let safe = safe_name(original_filename)?;
    let stem = Path::new(&safe)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&safe);
    Ok(directory.join(versioned_stem(stem, version_id, file_id)))
}

/// `<stem>__v<version>[__f<file>]`, with `stem` truncated to keep paths reasonable.
pub fn versioned_stem(stem: &str, version_id: u64, file_id: Option<u64>) -> String {
    let mut name = format!("{}__v{version_id}", truncate(stem));
    if let Some(file_id) = file_id.filter(|&id| id != 0) {
        name.push_str(&format!("__f{file_id}"));
    }
    name
}

fn truncate(stem: &str) -> &str {
    // safe_name output is ASCII, so byte slicing is char slicing.
    &stem[..stem.len().min(180)]
}

/// Like [`safe_name`], but collapses the `_` runs left by spaces and punctuation
/// (`My Lora (v2)` -> `My_Lora_v2`).
pub fn readable_name(value: &str) -> Result<String> {
    let safe = safe_name(value)?;
    let mut name = String::with_capacity(safe.len());
    // Runs of separators that include a replaced character become one `_`; plain `-` runs stay.
    for run in safe.split_inclusive(|c| c != '_' && c != '-') {
        let (separators, rest) = run.split_at(run.trim_end_matches(|c| c != '_' && c != '-').len());
        if separators.contains('_') {
            name.push('_');
        } else {
            name.push_str(separators);
        }
        name.push_str(rest);
    }
    let name = name.trim_matches(['_', '-', '.']);
    if name.is_empty() {
        return Err(crate::error::Error::InvalidName);
    }
    Ok(truncate(name).to_owned())
}

/// Words that say nothing about what a file is when they make up its whole name.
const GENERIC_WORDS: &[&str] = &[
    "lora",
    "loras",
    "lycoris",
    "locon",
    "loha",
    "lokr",
    "dora",
    "model",
    "models",
    "checkpoint",
    "ckpt",
    "safetensors",
    "weights",
    "pytorch",
    "diffusion",
    "diffusers",
    "adapter",
    "unet",
    "vae",
    "text",
    "encoder",
    "te",
    "clip",
    "embedding",
    "embeddings",
    "ti",
    "final",
    "last",
    "latest",
    "best",
    "output",
    "out",
    "untitled",
    "test",
    "new",
    "file",
    "download",
    "ver",
    "version",
    "epoch",
    "ep",
    "step",
    "steps",
    "fp",
    "bf",
    "pruned",
    "ema",
    "emaonly",
    "only",
    "full",
    "half",
    "merge",
    "merged",
    "sd",
    "sdxl",
    "xl",
    "pony",
    "flux",
    "illustrious",
    "il",
    "noob",
    "noobai",
    "base",
    "my",
];

/// Whether a file stem is too generic to identify the model on its own, e.g. `lora`,
/// `pytorch_lora_weights`, `last-000010`, `model_v2_fp16`, or a bare hash.
pub fn is_vague_stem(stem: &str) -> bool {
    fn is_noise(token: &str) -> bool {
        let word = token.trim_end_matches(|c: char| c.is_ascii_digit());
        let hash_like = token.len() >= 8
            && token.bytes().all(|b| b.is_ascii_hexdigit())
            && token.bytes().any(|b| b.is_ascii_digit());
        word.len() <= 1 || GENERIC_WORDS.contains(&word) || hash_like
    }
    stem.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty() && !is_noise(token))
        .all(|token| token.chars().count() < 3)
}

/// Stem to save a file under: Civitai's own filename, or the model title (plus version name,
/// and the file type for components) when that filename is too generic to tell what it is.
pub fn descriptive_stem(
    original_filename: &str,
    model_name: Option<&str>,
    version_name: Option<&str>,
    component_type: Option<&str>,
) -> Result<String> {
    let original = Path::new(original_filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(original_filename);
    let from_original = readable_name(original);
    if !is_vague_stem(original)
        && let Ok(name) = &from_original
    {
        return Ok(name.clone());
    }

    let mut title = model_name.unwrap_or_default().trim().to_owned();
    if let Some(version) = version_name.map(str::trim).filter(|v| !v.is_empty())
        && !title.to_lowercase().contains(&version.to_lowercase())
    {
        title.push_str(&format!(" {version}"));
    }
    if let Some(component) = component_type {
        title.push_str(&format!(" {component}"));
    }
    readable_name(&title).or(from_original)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets() {
        assert_eq!(
            directory_bucket_for_model_type(Some("LORA")).unwrap(),
            "loras"
        );
        assert_eq!(
            directory_bucket_for_model_type(Some("Textual Inversion")).unwrap(),
            "embeddings"
        );
        assert_eq!(
            directory_bucket_for_model_type(Some("Poses")).unwrap(),
            "other/POSES"
        );
        assert_eq!(
            directory_bucket_for_model_type(None).unwrap(),
            "other/UNKNOWN"
        );
    }

    #[test]
    fn file_buckets() {
        let bucket = |file_type| directory_bucket_for_file(Some("Checkpoint"), file_type).unwrap();
        assert_eq!(bucket("Model"), "checkpoints");
        assert_eq!(bucket("Diffusion Model"), "diffusion_models");
        assert_eq!(bucket("VAE"), "vae");
        assert_eq!(bucket("Text Encoder"), "text_encoders");
        assert_eq!(bucket("CLIPVision"), "clip_vision");
        assert_eq!(bucket("Enhancement LoRA"), "loras");
        assert_eq!(bucket("Training Data"), "other/TRAININGDATA");
    }

    #[test]
    fn stem() {
        let stem =
            destination_stem(Path::new("d"), "My Lora (v2).safetensors", 5, Some(9)).unwrap();
        assert_eq!(stem, Path::new("d").join("My_Lora__v2___v5__f9"));
    }

    #[test]
    fn readable() {
        assert_eq!(readable_name("My Lora (v2.0)").unwrap(), "My_Lora_v2.0");
        assert_eq!(readable_name("Eyes - XL").unwrap(), "Eyes_XL");
        assert_eq!(readable_name("pixel-art_xl").unwrap(), "pixel-art_xl");
        assert!(readable_name("???").is_err());
    }

    #[test]
    fn vague_stems() {
        for stem in [
            "Lora",
            "pytorch_lora_weights",
            "last-000010",
            "model_v2_fp16",
            "adapter_model",
            "diffusion_pytorch_model",
            "sdxl_vae",
            "123456",
            "a1b2c3d4e5f6",
            "xl",
        ] {
            assert!(is_vague_stem(stem), "{stem} should be vague");
        }
        for stem in [
            "DetailedEyes_v2",
            "add_detail",
            "pixel-art-xl",
            "Juggernaut_X_RunDiffusion",
        ] {
            assert!(!is_vague_stem(stem), "{stem} should be descriptive");
        }
    }

    #[test]
    fn descriptive() {
        let name = |file, model, version, component| {
            descriptive_stem(file, model, version, component).unwrap()
        };
        assert_eq!(
            name(
                "add_detail.safetensors",
                Some("Detail Tweaker"),
                Some("v1.0"),
                None
            ),
            "add_detail"
        );
        assert_eq!(
            name(
                "Lora.safetensors",
                Some("Detailed Eyes"),
                Some("v2.0"),
                None
            ),
            "Detailed_Eyes_v2.0"
        );
        assert_eq!(
            name("lora.safetensors", Some("Cool Style v3"), Some("v3"), None),
            "Cool_Style_v3"
        );
        assert_eq!(
            name(
                "vae.safetensors",
                Some("Some Checkpoint"),
                Some("v1"),
                Some("VAE")
            ),
            "Some_Checkpoint_v1_VAE"
        );
        // Untransliterable titles fall back to the original filename.
        assert_eq!(name("lora.safetensors", Some("可爱"), None, None), "lora");
    }
}
