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

/// One level of detail generated from an asset version (level 0 is the full mesh).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetLod {
    pub id: Uuid,
    pub version_id: Uuid,
    pub level: u32,
    pub file_path: String,
    /// Decimation ratio relative to the version's mesh
    pub ratio: f32,
    pub face_count: u64,
    pub vertex_count: u64,
    pub created_at: DateTime<Utc>,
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
