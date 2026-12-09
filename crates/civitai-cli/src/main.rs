use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use civitai_core::constants::DEFAULT_ROOT;
use civitai_core::utils::is_all_digits;
use civitai_core::{
    CivitaiClient, DownloadOptions, DownloadRequest, Event, FailedDownload, FailureLog,
    FileOutcome, FileRole, InputKind, Model, ModelFile, PlannedFile, Resolved, Selectors, lookup,
    parse_input, precision_of, save_version,
};
use clap::{Parser, Subcommand};

const TOKEN_ENV: &str = "CIVITAI_TOKEN";
const PROGRESS_INTERVAL: Duration = Duration::from_millis(500);
const MIB: f64 = (1 << 20) as f64;

/// Download and catalog Civitai models for ComfyUI.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {
    /// Base ComfyUI models directory
    #[arg(long, global = true, default_value = DEFAULT_ROOT)]
    root: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Download models by URL or version ID
    Download {
        /// Version IDs, model URLs, or API download URLs (quote URLs containing &)
        #[arg(required = true)]
        inputs: Vec<String>,

        /// Download every version of a model-page URL without a version ID
        #[arg(long)]
        all_versions: bool,

        /// Also download this file by ID (repeatable; see `files`). Without a download URL,
        /// only the listed files are downloaded
        #[arg(
            short,
            long = "file",
            value_name = "ID",
            conflicts_with = "all_versions"
        )]
        files: Vec<u64>,

        /// Also download the VAE, text encoder, and CLIP vision files the version ships,
        /// one per component, matching the main file's precision
        #[arg(short, long)]
        components: bool,

        /// Preferred precision (e.g. fp16, bf16, fp8, int8). Required for an automatically
        /// picked main file; a preference for components
        #[arg(long, value_name = "PRECISION")]
        fp: Option<String>,

        /// Show which files would be downloaded without downloading anything
        #[arg(short = 'n', long)]
        dry_run: bool,
    },
    /// List the files of a model version (ID, type, precision, size)
    Files {
        /// Version ID, version URL, or API download URL
        version: String,
    },
    /// Show failed downloads recorded in <root>/civitai.db
    Failed {
        /// Forget all recorded failures
        #[arg(long)]
        clear: bool,
    },
    /// Retry failed downloads recorded in <root>/civitai.db
    Retry {
        /// Only retry failures of these version IDs
        versions: Vec<u64>,

        /// Show which files would be downloaded without downloading anything
        #[arg(short = 'n', long)]
        dry_run: bool,
    },
    /// Look up saved metadata offline
    Info { query: String },
    /// List versions by model-page URL or model ID
    Versions { model: String },
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse_from(with_implicit_download(std::env::args_os().collect()));

    let failed = match &cli.command {
        Command::Info { query } => info(&cli.root, query),
        Command::Download {
            inputs,
            all_versions,
            files,
            components,
            fp,
            dry_run,
        } => {
            let client = connect()?;
            let options = DownloadOptions {
                all_versions: *all_versions,
                file_ids: files.clone(),
                components: *components,
                precision: fp.clone(),
            };
            let mut downloader = Downloader::new(&client, &cli.root, *dry_run);
            for raw in inputs {
                downloader.input(raw, &options);
            }
            downloader.finish()
        }
        Command::Failed { clear } => report(failed(&cli.root, *clear)),
        Command::Retry { versions, dry_run } => {
            let client = connect()?;
            report(retry(&client, &cli.root, versions, *dry_run))
        }
        Command::Files { version } => {
            let client = connect()?;
            report(list_files(&client, version))
        }
        Command::Versions { model } => {
            let client = connect()?;
            report(versions(&client, model))
        }
    };
    Ok(if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// `civitai <id-or-url> ...` is shorthand for `civitai download <id-or-url> ...`.
fn with_implicit_download(mut args: Vec<OsString>) -> Vec<OsString> {
    // Skip leading global options to find the first positional argument.
    let mut index = 1;
    while let Some(arg) = args.get(index).and_then(|a| a.to_str()) {
        match arg {
            "--root" => index += 2,
            _ if arg.starts_with("--root=") => index += 1,
            _ => break,
        }
    }
    // Download flags may come before the input (`civitai -c <url>`), so look past them.
    let mut rest = args[index.min(args.len())..].iter().map(|a| a.to_str());
    let mut first_positional = None;
    while let Some(arg) = rest.next() {
        match arg {
            Some("--root" | "--fp" | "-f" | "--file") => {
                rest.next();
            }
            Some(arg) if arg.starts_with('-') => {}
            arg => {
                first_positional = arg;
                break;
            }
        }
    }
    if first_positional.is_some_and(|arg| is_all_digits(arg) || arg.contains("civitai.")) {
        args.insert(index, "download".into());
    }
    args
}

fn connect() -> Result<CivitaiClient> {
    let token = match std::env::var(TOKEN_ENV) {
        Ok(token) if !token.is_empty() => token,
        _ => rpassword::prompt_password("Civitai API key (blank for public access): ")
            .context("failed to read API key")?,
    };
    Ok(CivitaiClient::new(Some(token.trim()))?)
}

/// Print a per-input error. Returns whether the input failed.
fn report(result: Result<bool>) -> bool {
    match result {
        Ok(failed) => failed,
        Err(err) => {
            eprintln!("Error: {err:#}");
            true
        }
    }
}

fn info(root: &Path, query: &str) -> bool {
    let mut found = false;
    for entry in lookup(root, query) {
        match entry {
            Ok(metadata) => {
                println!("{}", metadata.describe());
                found = true;
            }
            Err(err) => eprintln!("{err}"),
        }
    }
    !found
}

fn print_versions(model: &Model) {
    for entry in &model.model_versions {
        println!(
            "{}\t{}\t{}",
            entry.id,
            entry.name.as_deref().unwrap_or("Unknown"),
            entry.base_model.as_deref().unwrap_or("Unknown"),
        );
    }
}

fn versions(client: &CivitaiClient, raw: &str) -> Result<bool> {
    let parsed = parse_input(raw)?;
    // A bare number here is a model ID, not a version ID.
    let model_id = if is_all_digits(raw) || parsed.kind == InputKind::Model {
        parsed.identifier
    } else {
        client.get_model_version(parsed.identifier)?.model_id
    };
    print_versions(&client.get_model(model_id)?);
    Ok(false)
}

fn list_files(client: &CivitaiClient, raw: &str) -> Result<bool> {
    let parsed = parse_input(raw)?;
    if parsed.kind == InputKind::Model {
        anyhow::bail!("`files` needs a version; run `versions` to list them");
    }
    let version = client.get_model_version(parsed.identifier)?;
    println!("ID\tTYPE\tPRECISION\tSIZE\tPRIMARY\tNAME");
    for file in &version.files {
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}",
            file.id.map_or_else(|| "?".to_owned(), |id| id.to_string()),
            file.file_type(),
            precision_of(file).unwrap_or_else(|| "-".to_owned()),
            format_size(file),
            if file.is_primary() { "*" } else { "" },
            file.name.as_deref().unwrap_or("Unknown"),
        );
    }
    Ok(false)
}

/// Runs downloads, printing errors and recording them in the failure log (unless dry-running).
struct Downloader<'a> {
    client: &'a CivitaiClient,
    root: &'a Path,
    log: FailureLog,
    dry_run: bool,
    progress: ProgressPrinter,
    /// Failures recorded during this run.
    recorded: usize,
    failed: bool,
}

impl<'a> Downloader<'a> {
    fn new(client: &'a CivitaiClient, root: &'a Path, dry_run: bool) -> Self {
        Self {
            client,
            root,
            log: FailureLog::new(root),
            dry_run,
            progress: ProgressPrinter::default(),
            recorded: 0,
            failed: false,
        }
    }

    /// Download everything `raw` refers to.
    fn input(&mut self, raw: &str, options: &DownloadOptions) {
        let parsed = match parse_input(raw) {
            Ok(parsed) => parsed,
            Err(err) => return self.input_failed(raw, options, err.into()),
        };
        if parsed.kind == InputKind::Version {
            self.resolve(Resolved::Input(raw));
            let request = request_for(options, parsed.selectors, Vec::new(), self.dry_run);
            return self.version(raw, options, parsed.identifier, None, &request);
        }

        let model = match self.client.get_model(parsed.identifier) {
            Ok(model) => model,
            Err(err) => return self.input_failed(raw, options, err.into()),
        };
        self.resolve(Resolved::Input(raw));
        if !options.all_versions {
            print_versions(&model);
            eprintln!("Select a version ID above, or use --all-versions.");
            self.failed = true;
            return;
        }
        let request = request_for(options, Selectors::new(), Vec::new(), self.dry_run);
        for entry in &model.model_versions {
            self.version(raw, options, entry.id, Some(&model), &request);
        }
    }

    /// Download the files `request` selects from one version.
    fn version(
        &mut self,
        raw: &str,
        options: &DownloadOptions,
        version_id: u64,
        model: Option<&Model>,
        request: &DownloadRequest,
    ) {
        let progress = &mut self.progress;
        let result = save_version(
            self.client,
            self.root,
            version_id,
            model,
            request,
            &mut |e| progress.handle(e),
        );
        let outcomes = match result {
            Ok(outcomes) => outcomes,
            Err(err) => {
                let error = format!("{:#}", anyhow::Error::from(err));
                eprintln!("Error: Version {version_id}: {error}");
                return self.record(FailedDownload {
                    version_id: Some(version_id),
                    ..FailedDownload::new(raw, options, error)
                });
            }
        };
        self.resolve(Resolved::Version(version_id));
        for outcome in outcomes {
            self.file(raw, options, version_id, outcome);
        }
    }

    fn file(
        &mut self,
        raw: &str,
        options: &DownloadOptions,
        version_id: u64,
        outcome: FileOutcome,
    ) {
        let err = match outcome.result {
            Ok(()) => {
                if let Some(file_id) = outcome.file_id {
                    self.resolve(Resolved::File {
                        version_id,
                        file_id,
                    });
                }
                return;
            }
            Err(err) => err,
        };
        let error = format!("{:#}", anyhow::Error::from(err));
        let name = outcome.file_name.as_deref().unwrap_or("file");
        eprintln!("Error: Version {version_id}, {name}: {error}");
        self.record(FailedDownload {
            version_id: Some(version_id),
            file_id: outcome.file_id,
            file_name: outcome.file_name,
            url: outcome.url,
            path: outcome.path,
            ..FailedDownload::new(raw, options, error)
        });
    }

    fn input_failed(&mut self, raw: &str, options: &DownloadOptions, err: anyhow::Error) {
        let error = format!("{err:#}");
        eprintln!("Error: {raw}: {error}");
        self.record(FailedDownload::new(raw, options, error));
    }

    fn record(&mut self, failure: FailedDownload) {
        self.failed = true;
        if self.dry_run {
            return;
        }
        match self.log.record(failure) {
            Ok(()) => self.recorded += 1,
            Err(err) => eprintln!(
                "Warning: could not record failure in {}: {err}",
                self.log.path().display()
            ),
        }
    }

    fn resolve(&self, resolved: Resolved<'_>) {
        if self.dry_run {
            return;
        }
        if let Err(err) = self.log.resolve(resolved) {
            eprintln!(
                "Warning: could not update {}: {err}",
                self.log.path().display()
            );
        }
    }

    /// Print where failures were recorded. Returns whether anything failed.
    fn finish(self) -> bool {
        if self.recorded > 0 {
            eprintln!(
                "\n{} failure(s) recorded in {}. Inspect with `civitai failed`; retry with `civitai retry`.",
                self.recorded,
                self.log.path().display()
            );
        }
        self.failed
    }
}

fn request_for(
    options: &DownloadOptions,
    selectors: Selectors,
    only_file_ids: Vec<u64>,
    dry_run: bool,
) -> DownloadRequest {
    DownloadRequest {
        selectors,
        file_ids: options.file_ids.clone(),
        components: options.components,
        precision: options.precision.clone(),
        dry_run,
        only_file_ids,
    }
}

fn failed(root: &Path, clear: bool) -> Result<bool> {
    let log = FailureLog::new(root);
    if clear {
        log.clear()?;
        println!("Cleared {}.", log.path().display());
        return Ok(false);
    }
    let entries = log.load()?;
    if entries.is_empty() {
        println!("No failed downloads recorded.");
        return Ok(false);
    }
    for entry in &entries {
        let target = match (entry.version_id, entry.file_id) {
            (Some(version), Some(file)) => format!("Version {version}, file {file}"),
            (Some(version), None) => format!("Version {version}"),
            (None, _) => "Input".to_owned(),
        };
        let name = entry
            .file_name
            .as_deref()
            .map(|n| format!(" ({n})"))
            .unwrap_or_default();
        println!(
            "\n{target}{name}: failed {}x, last at {}",
            entry.failures, entry.failed_at
        );
        println!("  input:   {}", entry.input);
        println!("  error:   {}", entry.error);
        if let Some(url) = &entry.url {
            println!("  url:     {url}");
        }
        if let Some(path) = &entry.path {
            println!("  path:    {}", path.display());
        }
        if let Some(part) = entry.partial_file() {
            let size = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            println!(
                "  partial: {} ({:.1} MiB, resumed on retry)",
                part.display(),
                size as f64 / MIB
            );
        }
    }
    println!(
        "\n{} failure(s) in {}. Retry with `civitai retry [VERSION_ID...]`.",
        entries.len(),
        log.path().display()
    );
    Ok(false)
}

/// Retry recorded failures with the options they originally ran with. Failed files of a
/// version are retried together; failed inputs are re-run from scratch.
fn retry(client: &CivitaiClient, root: &Path, versions: &[u64], dry_run: bool) -> Result<bool> {
    let entries: Vec<FailedDownload> = FailureLog::new(root)
        .load()?
        .into_iter()
        .filter(|e| versions.is_empty() || e.version_id.is_some_and(|v| versions.contains(&v)))
        .collect();
    if entries.is_empty() {
        println!("Nothing to retry.");
        return Ok(false);
    }

    // One group per (input, options, version), with the file IDs to retry; `None` retries the
    // whole version or input.
    let mut groups: Vec<(&FailedDownload, Option<Vec<u64>>)> = Vec::new();
    for entry in &entries {
        let group = groups.iter_mut().find(|(g, _)| {
            g.input == entry.input && g.options == entry.options && g.version_id == entry.version_id
        });
        match (group, entry.file_id) {
            (Some((_, Some(ids))), Some(id)) => ids.push(id),
            (Some((_, ids)), None) => *ids = None,
            (Some((_, None)), Some(_)) => {}
            (None, id) => groups.push((entry, id.map(|id| vec![id]))),
        }
    }

    let mut downloader = Downloader::new(client, root, dry_run);
    for (entry, file_ids) in groups {
        let Some(version_id) = entry.version_id else {
            println!("\nRetrying {}", entry.input);
            downloader.input(&entry.input, &entry.options);
            continue;
        };
        println!("\nRetrying version {version_id} (from {})", entry.input);
        // URL selectors only apply when the input itself named this version.
        let selectors = parse_input(&entry.input)
            .ok()
            .filter(|p| p.kind == InputKind::Version && p.identifier == version_id)
            .map(|p| p.selectors)
            .unwrap_or_default();
        let request = request_for(
            &entry.options,
            selectors,
            file_ids.unwrap_or_default(),
            dry_run,
        );
        downloader.version(&entry.input, &entry.options, version_id, None, &request);
    }
    Ok(downloader.finish())
}

fn format_size(file: &ModelFile) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    match file.size_bytes() {
        Some(bytes) if bytes as f64 >= GIB => format!("{:.1} GiB", bytes as f64 / GIB),
        Some(bytes) => format!("{:.1} MiB", bytes as f64 / MIB),
        None => "?".to_owned(),
    }
}

fn print_plan(version_name: &str, files: &[PlannedFile<'_>], dry_run: bool) {
    let total: u64 = files.iter().filter_map(|p| p.file.size_bytes()).sum();
    let heading = if dry_run {
        "Would download"
    } else {
        "Downloading"
    };
    println!(
        "\n{heading} {} file(s) from {version_name} ({:.1} GiB):",
        files.len(),
        total as f64 / (1u64 << 30) as f64
    );
    for planned in files {
        let role = match planned.role {
            FileRole::Main => "main",
            FileRole::Requested => "requested",
            FileRole::Component => "component",
        };
        let file = planned.file;
        println!(
            "  {role:<10} {:>9}  {:<16} {:<6} {:>10}  {}",
            file.id.map_or_else(|| "?".to_owned(), |id| id.to_string()),
            file.file_type(),
            precision_of(file).unwrap_or_else(|| "-".to_owned()),
            format_size(file),
            file.name.as_deref().unwrap_or("Unknown"),
        );
    }
}

/// Renders download events to stdout, throttling the progress line.
#[derive(Default)]
struct ProgressPrinter {
    last_update: Option<Instant>,
    /// Latest progress, possibly not yet printed because of throttling.
    latest: Option<(u64, Option<u64>)>,
}

impl ProgressPrinter {
    fn print_progress(&mut self) {
        let Some((downloaded, total)) = self.latest else {
            return;
        };
        let done = downloaded as f64 / MIB;
        match total {
            Some(total) if total > 0 => {
                let percent = downloaded as f64 / total as f64 * 100.0;
                print!(
                    "\r{done:.1} MiB / {:.1} MiB ({percent:.1}%)",
                    total as f64 / MIB
                );
            }
            _ => print!("\r{done:.1} MiB"),
        }
        let _ = io::stdout().flush();
        self.last_update = Some(Instant::now());
    }

    fn handle(&mut self, event: Event<'_>) {
        match event {
            Event::Plan {
                version,
                files,
                dry_run,
            } => {
                if dry_run || files.len() > 1 {
                    print_plan(version.name.as_deref().unwrap_or("Unknown"), files, dry_run);
                }
            }
            Event::Item {
                model,
                version,
                file,
                path,
            } => println!(
                "\n{} / {} [{} | {} | {}]\n{}",
                model.name.as_deref().unwrap_or("Unknown"),
                version.name.as_deref().unwrap_or("Unknown"),
                model.model_type.as_deref().unwrap_or("Unknown"),
                file.file_type(),
                version.base_model.as_deref().unwrap_or("Unknown"),
                path.display(),
            ),
            Event::WaitingForLock { path } => println!(
                "\nWaiting for another civitai process to release the lock for {}...",
                path.display()
            ),
            Event::AlreadyExists => println!("File already exists; refreshing metadata."),
            Event::Progress { downloaded, total } => {
                self.latest = Some((downloaded, total));
                if !self
                    .last_update
                    .is_some_and(|last| last.elapsed() < PROGRESS_INTERVAL)
                {
                    self.print_progress();
                }
            }
            Event::ProgressDone => {
                self.print_progress();
                println!();
                *self = Self::default();
            }
            Event::Retrying { attempt, max } => {
                println!("\nRetrying download ({attempt}/{max})...")
            }
            Event::Verifying => println!("Verifying SHA-256..."),
            Event::Saved { metadata } => {
                println!("Trigger words: {}", metadata.trigger_words_display());
                println!("Metadata saved.");
            }
        }
    }
}
