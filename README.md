# ai-tools

Rust workspace for AI model tooling.

## Crates

- `crates/civitai-core` — library: Civitai API client, file selection, resumable/verified downloads,
  ComfyUI directory routing, metadata sidecars, offline lookup. Errors use `thiserror`.
- `crates/civitai-cli` — the `civitai` executable (clap frontend, `anyhow` at the top level).

## Build

```bash
cargo build --release
```

The binary is `target/release/civitai` (`civitai.exe` on Windows).

## Usage

```bash
civitai download "https://civitai.com/api/download/models/3479492?fileId=3385647"
civitai versions "https://civitai.com/models/123456"
civitai info 3479492
```

A bare version ID or Civitai URL implies `download` (`civitai 3479492`). Use `--root <dir>` to
change the models directory (default `/mnt/comfyui`). The API key is read from `CIVITAI_TOKEN`,
or prompted for if unset (leave blank for public access).

### Split models and components

Some versions ship the diffusion model, VAE(s), and text encoder as separate files.

```bash
civitai files 3216500                                        # list file IDs, types, precision, size
civitai -c -n "https://civitai.com/api/download/models/3216500?fileId=3085784"   # dry run
civitai -c "https://civitai.com/api/download/models/3216500?fileId=3085784"      # main + components
civitai -c --fp int8 3216500                                 # pick the int8 variants
civitai -f 3098344 -f 3085494 3216500                        # exact files by ID
```

`--components` (`-c`) adds one file per distinct VAE / text encoder / CLIP vision component,
matching the main file's precision (or `--fp`). Files that differ only by precision are treated
as alternatives; differently named ones (e.g. a video VAE and an audio VAE) are all included.
Always check the plan with `--dry-run` (`-n`) first. Enhancement LoRAs, configs, and other extras
are never picked automatically; add them with `--file`.

Main files are routed into ComfyUI folders by model type (`loras/<base model>/`, `checkpoints/...`,
`embeddings/...`, etc.); other files by file type (`diffusion_models/`, `vae/`, `text_encoders/`,
`clip_vision/`, ...). Every downloaded file gets a `.civitai.json` metadata file and a
human-readable `.txt` summary next to it.

### Failed downloads

Failures are recorded in the SQLite database `<root>/civitai.db` (table `failed_downloads`): the input and options used, the version and
file, the download URL, the destination path, the error, and how many times it has failed in a row.
Partial downloads are kept as `.part` files and resumed on retry. Entries are removed once they
succeed.

```bash
civitai failed              # inspect recorded failures
civitai retry               # retry all of them with their original options
civitai retry 3216500       # retry only failures of these version IDs
civitai failed --clear      # forget them
```

Several `civitai` processes can safely share a root: SQLite serializes updates to the failure log,
and each destination file is locked while it is saved, so a process that wants a file another one
is downloading waits, then finds it complete. The lock files in `<root>/.civitai-locks/` are safe
to ignore.
