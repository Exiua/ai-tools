use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::{Model, ModelFile, ModelVersion};
use crate::html::html_to_text;

/// Contents of a `*.civitai.json` sidecar file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Metadata {
    pub model_id: Option<u64>,
    pub model_version_id: Option<u64>,
    pub file_id: Option<u64>,
    #[serde(default)]
    pub file_type: Option<String>,
    pub name: Option<String>,
    pub version_name: Option<String>,
    pub base_model: Option<String>,
    pub model_type: Option<String>,
    pub creator: Option<String>,
    #[serde(default)]
    pub trigger_words: Vec<String>,
    pub model_description: Option<String>,
    pub version_description: Option<String>,
    pub filename: Option<String>,
    pub original_filename: Option<String>,
    pub hashes: Option<Value>,
    pub url: Option<String>,
    pub metadata_updated_at: Option<String>,
    #[serde(default)]
    pub raw_version_metadata: Value,
    #[serde(default)]
    pub raw_model_metadata: Value,
}

impl Metadata {
    pub fn build(
        model: &Model,
        version: &ModelVersion,
        file: &ModelFile,
        saved_filename: &str,
    ) -> Self {
        let (model_id, version_id) = (version.model_id, version.id);
        Self {
            model_id: Some(model_id),
            model_version_id: Some(version_id),
            file_id: file.id,
            file_type: Some(file.file_type().to_owned()),
            name: model.name.clone(),
            version_name: version.name.clone(),
            base_model: version.base_model.clone(),
            model_type: model.model_type.clone(),
            creator: model.creator.as_ref().and_then(|c| c.username.clone()),
            trigger_words: version.trained_words.clone(),
            model_description: model.description.clone(),
            version_description: version.description.clone(),
            filename: Some(saved_filename.to_owned()),
            original_filename: file.name.clone(),
            hashes: file.hashes.clone(),
            url: Some(format!(
                "https://civitai.com/models/{model_id}?modelVersionId={version_id}"
            )),
            metadata_updated_at: Some(Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false)),
            raw_version_metadata: version.raw.clone(),
            raw_model_metadata: model.raw.clone(),
        }
    }

    pub fn trigger_words_display(&self) -> String {
        if self.trigger_words.is_empty() {
            "(none provided)".to_owned()
        } else {
            self.trigger_words.join(", ")
        }
    }

    /// Human-readable summary, as written to the `.txt` sidecar.
    pub fn describe(&self) -> String {
        fn show<T: ToString>(value: &Option<T>) -> String {
            value
                .as_ref()
                .map_or_else(|| "Unknown".to_owned(), T::to_string)
        }
        fn or_none(text: String) -> String {
            if text.is_empty() {
                "(none provided)".to_owned()
            } else {
                text
            }
        }
        [
            format!("Model: {}", show(&self.name)),
            format!("Version: {}", show(&self.version_name)),
            format!("Creator: {}", show(&self.creator)),
            format!("Model type: {}", show(&self.model_type)),
            format!("Base model: {}", show(&self.base_model)),
            format!("Model ID: {}", show(&self.model_id)),
            format!("Version ID: {}", show(&self.model_version_id)),
            format!("File ID: {}", show(&self.file_id)),
            format!("File type: {}", show(&self.file_type)),
            format!("URL: {}", show(&self.url)),
            format!("File: {}", show(&self.filename)),
            String::new(),
            "=== Trigger words ===".to_owned(),
            self.trigger_words_display(),
            String::new(),
            "=== Version description / usage tips ===".to_owned(),
            or_none(html_to_text(self.version_description.as_deref())),
            String::new(),
            "=== Model description ===".to_owned(),
            or_none(html_to_text(self.model_description.as_deref())),
            String::new(),
        ]
        .join("\n")
    }
}
