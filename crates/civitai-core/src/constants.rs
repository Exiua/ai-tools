pub const API_BASE: &str = "https://civitai.com/api/v1";

pub const ALLOWED_HOSTS: &[&str] = &[
    "civitai.com",
    "www.civitai.com",
    "civitai.red",
    "www.civitai.red",
    "civitai.green",
    "www.civitai.green",
];

pub const DEFAULT_ROOT: &str = "/mnt/comfyui";

pub const USER_AGENT: &str = "civitai-downloader/2.0";

/// Map Civitai `model.type` (normalized) to a ComfyUI storage directory.
pub fn model_type_directory(normalized_type: &str) -> Option<&'static str> {
    Some(match normalized_type {
        "CHECKPOINT" => "checkpoints",
        "LORA" | "LOCON" | "DORA" | "MOTIONMODULE" => "loras",
        "TEXTUALINVERSION" | "EMBEDDING" | "AESTHETICGRADIENT" => "embeddings",
        "VAE" => "vae",
        "CONTROLNET" => "controlnet",
        "UPSCALE" | "UPSCALER" => "upscale_models",
        "HYPERNETWORK" => "hypernetworks",
        "WORKFLOW" => "workflows",
        _ => return None,
    })
}

/// Map a Civitai file `type` (lowercased) to a ComfyUI storage directory, for files that are
/// not the model's main weights. `None` means "route by model type".
pub fn file_type_directory(file_type: &str) -> Option<&'static str> {
    Some(match file_type {
        "diffusion model" => "diffusion_models",
        "vae" => "vae",
        "text encoder" => "text_encoders",
        "clipvision" | "clip vision" => "clip_vision",
        "enhancement lora" => "loras",
        "workflow" => "workflows",
        _ => return None,
    })
}

/// File types routed by the model type (the model's own weights and their config).
pub const MAIN_FILE_TYPES: &[&str] = &["model", "pruned model", "config"];

/// File types that are the model's main weights and can be chosen automatically.
pub const MAIN_WEIGHT_FILE_TYPES: &[&str] = &["model", "pruned model", "diffusion model"];

/// File types pulled in by `--components`.
pub const COMPONENT_FILE_TYPES: &[&str] = &["vae", "text encoder", "clipvision", "clip vision"];

/// For these buckets, sort by base model subdirectory as well.
pub const BASEMODEL_SUBDIR_BUCKETS: &[&str] = &[
    "checkpoints",
    "loras",
    "embeddings",
    "controlnet",
    "hypernetworks",
    "diffusion_models",
    "text_encoders",
    "clip_vision",
];

pub fn is_allowed_host(host: Option<&str>) -> bool {
    host.is_some_and(|host| ALLOWED_HOSTS.contains(&host))
}
