//! Civitai API client, downloader, and offline metadata catalog for
//! ComfyUI-style model directories.

pub mod api;
pub mod constants;
pub mod downloader;
pub mod error;
pub mod failures;
pub mod html;
pub mod lookup;
pub mod metadata;
pub mod parsing;
pub mod selection;
pub mod storage;
pub mod utils;

pub use api::{CivitaiClient, Model, ModelFile, ModelVersion, VersionSummary};
pub use downloader::{Event, FileOutcome, save_version};
pub use error::{Error, Result};
pub use failures::{DownloadOptions, FailedDownload, FailureLog, Resolved};
pub use lookup::lookup;
pub use metadata::Metadata;
pub use parsing::{InputKind, ParsedInput, Selectors, parse_input};
pub use selection::{DownloadRequest, FileRole, PlannedFile, plan_files, precision_of};
