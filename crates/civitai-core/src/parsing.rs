use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use url::Url;

use crate::constants::is_allowed_host;
use crate::error::{Error, Result};
use crate::utils::is_all_digits;

/// Download options taken from an API download URL query (`type`, `format`, `size`, `fp`, `fileId`).
pub type Selectors = BTreeMap<String, String>;

const SELECTOR_KEYS: &[&str] = &["type", "format", "size", "fp", "fileId"];

static DOWNLOAD_PATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^/api/download/models/([0-9]+)/?$").unwrap());
static VERSION_PATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^/(?:api/v1/model-versions|model-versions)/([0-9]+)(?:/|$)").unwrap()
});
static MODEL_PATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^/(?:models|api/v1/models)/([0-9]+)(?:/|$)").unwrap());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    Model,
    Version,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedInput {
    pub kind: InputKind,
    pub identifier: u64,
    pub selectors: Selectors,
}

impl ParsedInput {
    fn new(kind: InputKind, identifier: u64) -> Self {
        Self {
            kind,
            identifier,
            selectors: Selectors::new(),
        }
    }
}

/// Strip whitespace, stray quotes/angle brackets, and HTML-escaped ampersands from pasted input.
pub fn normalize_user_input(value: &str) -> String {
    value
        .trim()
        .trim_matches(['<', '>', '"', '\''])
        .replace("&amp;", "&")
}

fn validated_url(value: &str) -> Result<Url> {
    const ERR: Error = Error::InvalidInput("Expected a Civitai HTTPS URL or numeric ID.");
    let url = if value.contains("://") {
        Url::parse(value)
    } else {
        Url::parse(&format!("https://{value}"))
    }
    .map_err(|_| ERR)?;
    if url.scheme() != "https"
        || !is_allowed_host(url.host_str())
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(ERR);
    }
    Ok(url)
}

/// First non-empty value for `key` in the URL query.
pub(crate) fn query_value(url: &Url, key: &str) -> Option<String> {
    url.query_pairs()
        .find(|(k, v)| k == key && !v.is_empty())
        .map(|(_, v)| v.into_owned())
}

fn parse_id(value: &str, err: &'static str) -> Result<u64> {
    value.parse().map_err(|_| Error::InvalidInput(err))
}

pub fn parse_input(value: &str) -> Result<ParsedInput> {
    let raw = normalize_user_input(value);
    if is_all_digits(&raw) {
        return Ok(ParsedInput::new(
            InputKind::Version,
            parse_id(&raw, "ID is too large.")?,
        ));
    }

    let url = validated_url(&raw)?;
    let path = url.path();

    if let Some(caps) = DOWNLOAD_PATH.captures(path) {
        let selectors = SELECTOR_KEYS
            .iter()
            .filter_map(|&key| query_value(&url, key).map(|v| (key.to_owned(), v)))
            .collect();
        return Ok(ParsedInput {
            kind: InputKind::Version,
            identifier: parse_id(&caps[1], "ID is too large.")?,
            selectors,
        });
    }

    if let Some(version) = query_value(&url, "modelVersionId") {
        if !is_all_digits(&version) {
            return Err(Error::InvalidInput("Invalid modelVersionId."));
        }
        return Ok(ParsedInput::new(
            InputKind::Version,
            parse_id(&version, "Invalid modelVersionId.")?,
        ));
    }

    if let Some(caps) = VERSION_PATH.captures(path) {
        return Ok(ParsedInput::new(
            InputKind::Version,
            parse_id(&caps[1], "ID is too large.")?,
        ));
    }

    if let Some(caps) = MODEL_PATH.captures(path) {
        return Ok(ParsedInput::new(
            InputKind::Model,
            parse_id(&caps[1], "ID is too large.")?,
        ));
    }

    Err(Error::InvalidInput(
        "Could not extract a model or version ID.",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_id_is_version() {
        assert_eq!(
            parse_input(" 3479492 ").unwrap(),
            ParsedInput::new(InputKind::Version, 3479492)
        );
    }

    #[test]
    fn download_url_with_selectors() {
        let parsed =
            parse_input("\"https://civitai.com/api/download/models/3479492?fileId=3385647&amp;fp=fp16&other=1\"").unwrap();
        assert_eq!(parsed.kind, InputKind::Version);
        assert_eq!(parsed.identifier, 3479492);
        assert_eq!(
            parsed.selectors.get("fileId").map(String::as_str),
            Some("3385647")
        );
        assert_eq!(parsed.selectors.get("fp").map(String::as_str), Some("fp16"));
        assert!(!parsed.selectors.contains_key("other"));
    }

    #[test]
    fn model_page_urls() {
        assert_eq!(
            parse_input("civitai.com/models/123456/some-name").unwrap(),
            ParsedInput::new(InputKind::Model, 123456)
        );
        assert_eq!(
            parse_input("https://civitai.com/models/123456?modelVersionId=42").unwrap(),
            ParsedInput::new(InputKind::Version, 42)
        );
        assert_eq!(
            parse_input("https://civitai.com/api/v1/model-versions/7").unwrap(),
            ParsedInput::new(InputKind::Version, 7)
        );
    }

    #[test]
    fn rejects_foreign_or_insecure_urls() {
        assert!(parse_input("https://example.com/models/1").is_err());
        assert!(parse_input("http://civitai.com/models/1").is_err());
        assert!(parse_input("https://user:pw@civitai.com/models/1").is_err());
        assert!(parse_input("https://civitai.com/models/1?modelVersionId=abc").is_err());
    }
}
