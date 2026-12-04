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

Files are routed into ComfyUI folders by model type (`loras/<base model>/`, `checkpoints/...`,
`embeddings/...`, etc.), with a `.civitai.json` metadata file and a human-readable `.txt` summary
next to each model.
