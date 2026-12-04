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

/// For these buckets, sort by base model subdirectory as well.
pub const BASEMODEL_SUBDIR_BUCKETS: &[&str] = &[
    "checkpoints",
    "loras",
    "embeddings",
    "controlnet",
    "hypernetworks",
];

pub fn is_allowed_host(host: Option<&str>) -> bool {
    host.is_some_and(|host| ALLOWED_HOSTS.contains(&host))
}
