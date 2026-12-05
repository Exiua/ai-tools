use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue, USER_AGENT};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::constants::{self, API_BASE};
use crate::error::{Error, Result};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// Applies to sending the request and to each body read, so it acts as a read timeout for downloads.
const READ_TIMEOUT: Duration = Duration::from_secs(90);
const API_TIMEOUT: Duration = Duration::from_secs(60);

/// Blocking Civitai API client. The bearer token, if any, is sent with every request.
#[derive(Debug, Clone)]
pub struct CivitaiClient {
    http: Client,
}

impl CivitaiClient {
    pub fn new(token: Option<&str>) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(USER_AGENT, HeaderValue::from_static(constants::USER_AGENT));
        if let Some(token) = token.filter(|t| !t.is_empty()) {
            let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                .map_err(|_| Error::InvalidInput("API token contains invalid characters."))?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }
        let http = Client::builder()
            .default_headers(headers)
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(READ_TIMEOUT)
            .build()?;
        Ok(Self { http })
    }

    pub(crate) fn http(&self) -> &Client {
        &self.http
    }

    fn get_json(&self, path: &str) -> Result<Value> {
        let response = self
            .http
            .get(format!("{API_BASE}{path}"))
            .timeout(API_TIMEOUT)
            .send()?
            .error_for_status()?;
        Ok(serde_json::from_slice(&response.bytes()?)?)
    }

    pub fn get_model(&self, model_id: u64) -> Result<Model> {
        from_raw(self.get_json(&format!("/models/{model_id}"))?)
    }

    pub fn get_model_version(&self, version_id: u64) -> Result<ModelVersion> {
        from_raw(self.get_json(&format!("/model-versions/{version_id}"))?)
    }
}

/// Response types keep the full JSON in `raw` so it can be archived alongside the model.
trait HasRaw: DeserializeOwned {
    fn set_raw(&mut self, raw: Value);
}

fn from_raw<T: HasRaw>(raw: Value) -> Result<T> {
    let mut value = T::deserialize(&raw)?;
    value.set_raw(raw);
    Ok(value)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: u64,
    pub name: Option<String>,
    #[serde(rename = "type")]
    pub model_type: Option<String>,
    pub description: Option<String>,
    pub creator: Option<Creator>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub model_versions: Vec<VersionSummary>,
    #[serde(skip)]
    pub raw: Value,
}

impl HasRaw for Model {
    fn set_raw(&mut self, raw: Value) {
        self.raw = raw;
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Creator {
    pub username: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VersionSummary {
    pub id: u64,
    pub name: Option<String>,
    pub base_model: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelVersion {
    pub id: u64,
    pub model_id: u64,
    pub name: Option<String>,
    pub base_model: Option<String>,
    pub description: Option<String>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub trained_words: Vec<String>,
    pub download_url: Option<String>,
    #[serde(default, deserialize_with = "null_as_default")]
    pub files: Vec<ModelFile>,
    #[serde(skip)]
    pub raw: Value,
}

impl HasRaw for ModelVersion {
    fn set_raw(&mut self, raw: Value) {
        self.raw = raw;
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFile {
    pub id: Option<u64>,
    pub name: Option<String>,
    #[serde(rename = "type")]
    pub file_type: Option<String>,
    pub download_url: Option<String>,
    #[serde(rename = "sizeKB")]
    pub size_kb: Option<f64>,
    pub primary: Option<bool>,
    pub hashes: Option<Value>,
    pub metadata: Option<Map<String, Value>>,
}

impl ModelFile {
    pub fn is_primary(&self) -> bool {
        self.primary == Some(true)
    }

    /// The file type, defaulting to `Model` when Civitai omits it.
    pub fn file_type(&self) -> &str {
        self.file_type.as_deref().unwrap_or("Model")
    }

    /// A metadata value such as `fp` or `format`, as a string.
    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.as_ref()?.get(key)?.as_str()
    }

    pub fn size_bytes(&self) -> Option<u64> {
        self.size_kb.map(|kb| (kb * 1024.0) as u64)
    }

    pub fn sha256(&self) -> Option<&str> {
        self.hashes.as_ref()?.get("SHA256")?.as_str()
    }
}

fn null_as_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}
