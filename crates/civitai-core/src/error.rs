use std::path::PathBuf;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("HTTP {0}")]
    HttpStatus(u16),

    /// Network-level failure. The URL is stripped so signed download links never leak into logs.
    #[error("request failed")]
    Request(#[source] reqwest::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    InvalidInput(&'static str),

    #[error("Empty or invalid filename/directory.")]
    InvalidName,

    #[error("missing field `{0}` in Civitai response")]
    MissingField(&'static str),

    #[error("No model file matches the requested download options.")]
    NoMatchingFile,

    #[error("File {file_id} is not part of model version {version_id}.")]
    FileNotInVersion { file_id: u64, version_id: u64 },

    #[error("Unexpected download URL host; refusing to send API credentials.")]
    UntrustedDownloadUrl,

    #[error("Invalid Content-Range; refusing to append.")]
    InvalidContentRange,

    #[error("Unexpected HTTP status {0}.")]
    UnexpectedStatus(u16),

    #[error("Server returned a page or JSON instead of model weights.")]
    NotModelWeights,

    #[error("Incomplete download.")]
    IncompleteDownload,

    #[error("Unable to complete download.")]
    DownloadFailed,

    #[error("SHA-256 mismatch. Remove {} before retrying.", .0.display())]
    HashMismatch(PathBuf),

    #[error("Existing file hash mismatch: {}. Move it before retrying.", .0.display())]
    ExistingHashMismatch(PathBuf),

    #[error("Invalid embedding filename.")]
    InvalidEmbeddingFilename,

    #[error("Embedding filename collision: {}. Move the existing file and metadata first.", .0.display())]
    EmbeddingCollision(PathBuf),

    #[error("Unidentified existing embedding or partial file: {}. Move it before retrying.", .0.display())]
    UnidentifiedEmbedding(PathBuf),

    #[error("Skipping unreadable metadata: {}", .path.display())]
    UnreadableMetadata {
        path: PathBuf,
        #[source]
        source: Box<Error>,
    },
}

impl From<reqwest::Error> for Error {
    fn from(err: reqwest::Error) -> Self {
        match err.status() {
            Some(status) => Error::HttpStatus(status.as_u16()),
            None => Error::Request(err.without_url()),
        }
    }
}

impl Error {
    /// Whether a failed download attempt is worth retrying.
    pub(crate) fn is_retryable(&self) -> bool {
        match self {
            Error::HttpStatus(status) => !matches!(status, 400 | 401 | 403 | 404),
            Error::Request(_) | Error::Io(_) | Error::IncompleteDownload => true,
            _ => false,
        }
    }
}
