use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetVersion {
    pub id: Uuid,
    pub asset_id: Uuid,
    pub version_number: u32,
    pub source: VersionSource,
    pub file_path: String,
    pub file_format: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum VersionSource {
    Generated,
    Regenerated,
    Optimized,
    ManualFix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub id: Uuid,
    pub version_id: Uuid,
    pub generator: String,
    pub model: String,
    pub model_version: String,
    pub seed: Option<i64>,
    pub prompt: String,
    pub asset_spec_version: u32,
    pub reference_images: Vec<String>,
    pub generation_parameters: serde_json::Value,
    pub processing_pipeline: Vec<String>,
    pub created_at: DateTime<Utc>,
}
