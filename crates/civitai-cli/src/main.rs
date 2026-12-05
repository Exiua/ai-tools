use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use civitai_core::constants::DEFAULT_ROOT;
use civitai_core::utils::is_all_digits;
use civitai_core::{
    CivitaiClient, DownloadRequest, Event, FileOutcome, FileRole, InputKind, Model, ModelFile,
    PlannedFile, lookup, parse_input, precision_of, save_version,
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
            let options = DownloadRequest {
                file_ids: files.clone(),
                components: *components,
                precision: fp.clone(),
                dry_run: *dry_run,
                ..Default::default()
            };
            let mut failed = false;
            for raw in inputs {
                failed |= report(download(&client, &cli.root, raw, *all_versions, &options));
            }
            failed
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

fn download(
    client: &CivitaiClient,
    root: &Path,
    raw: &str,
    all_versions: bool,
    options: &DownloadRequest,
) -> Result<bool> {
    let parsed = parse_input(raw)?;
    let mut progress = ProgressPrinter::default();

    if parsed.kind == InputKind::Version {
        let request = DownloadRequest {
            selectors: parsed.selectors,
            ..options.clone()
        };
        let outcomes = save_version(client, root, parsed.identifier, None, &request, &mut |e| {
            progress.handle(e)
        })?;
        return Ok(report_outcomes(None, outcomes));
    }

    let model = client.get_model(parsed.identifier)?;
    if !all_versions {
        print_versions(&model);
        eprintln!("Select a version ID above, or use --all-versions.");
        return Ok(true);
    }

    let mut failed = false;
    for entry in &model.model_versions {
        let result = save_version(client, root, entry.id, Some(&model), options, &mut |e| {
            progress.handle(e)
        });
        failed |= match result {
            Ok(outcomes) => report_outcomes(Some(entry.id), outcomes),
            Err(err) => {
                eprintln!(
                    "Version {} failed: {:#}",
                    entry.id,
                    anyhow::Error::from(err)
                );
                true
            }
        };
    }
    Ok(failed)
}

/// Print per-file failures. Returns whether any file failed.
fn report_outcomes(version_id: Option<u64>, outcomes: Vec<FileOutcome>) -> bool {
    let mut failed = false;
    for outcome in outcomes {
        if let Err(err) = outcome.result {
            let version = version_id
                .map(|id| format!("Version {id}, "))
                .unwrap_or_default();
            let name = outcome.file_name.as_deref().unwrap_or("file");
            eprintln!("Error: {version}{name}: {:#}", anyhow::Error::from(err));
            failed = true;
        }
    }
    failed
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
