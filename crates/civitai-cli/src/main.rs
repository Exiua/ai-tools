use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use civitai_core::constants::DEFAULT_ROOT;
use civitai_core::utils::is_all_digits;
use civitai_core::{
    CivitaiClient, Event, InputKind, Model, Selectors, lookup, parse_input, save_item,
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
        } => {
            let client = connect()?;
            let mut failed = false;
            for raw in inputs {
                failed |= report(download(&client, &cli.root, raw, *all_versions));
            }
            failed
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
    if let Some(first) = args.get(index).and_then(|a| a.to_str())
        && !first.starts_with('-')
        && (is_all_digits(first) || first.contains("civitai."))
    {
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

fn download(client: &CivitaiClient, root: &Path, raw: &str, all_versions: bool) -> Result<bool> {
    let parsed = parse_input(raw)?;
    let mut progress = ProgressPrinter::default();

    if parsed.kind == InputKind::Version {
        save_item(
            client,
            root,
            parsed.identifier,
            None,
            &parsed.selectors,
            &mut |e| progress.handle(e),
        )?;
        return Ok(false);
    }

    let model = client.get_model(parsed.identifier)?;
    if !all_versions {
        print_versions(&model);
        eprintln!("Select a version ID above, or use --all-versions.");
        return Ok(true);
    }

    let mut failed = false;
    for entry in &model.model_versions {
        let result = save_item(
            client,
            root,
            entry.id,
            Some(&model),
            &Selectors::new(),
            &mut |e| progress.handle(e),
        );
        if let Err(err) = result {
            eprintln!(
                "Version {} failed: {:#}",
                entry.id,
                anyhow::Error::from(err)
            );
            failed = true;
        }
    }
    Ok(failed)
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
            Event::Item {
                model,
                version,
                path,
            } => println!(
                "\n{} / {} [{} | {}]\n{}",
                model.name.as_deref().unwrap_or("Unknown"),
                version.name.as_deref().unwrap_or("Unknown"),
                model.model_type.as_deref().unwrap_or("Unknown"),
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
