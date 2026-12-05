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
    // safe_name output is ASCII, so byte slicing is char slicing.
    let stem = &stem[..stem.len().min(180)];
    let mut name = format!("{stem}__v{version_id}");
    if let Some(file_id) = file_id.filter(|&id| id != 0) {
        name.push_str(&format!("__f{file_id}"));
    }
    Ok(directory.join(name))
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
}
