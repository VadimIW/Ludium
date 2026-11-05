use crate::domain::project::GameEngine;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetSpec {
    pub id: Uuid,
    pub asset_id: Uuid,
    pub description: String,
    pub visual: VisualSpec,
    pub geometry: GeometrySpec,
    pub dimensions: Option<DimensionsSpec>,
    pub textures: TextureSpec,
    pub engine_targets: Vec<GameEngine>,
    pub preferred_generation_mode: GenerationMode,
    pub reference_image_ids: Vec<Uuid>,
}

/// A saved version of an asset's specification (1 = first saved spec).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetSpecRevision {
    pub asset_id: Uuid,
    pub version: u32,
    pub spec: AssetSpec,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualSpec {
    pub style: String,
    pub references: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometrySpec {
    pub target: GeometryTarget,
    pub max_triangles: Option<u32>,
    pub manifold_preferred: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum GeometryTarget {
    GameReady,
    HighPoly,
    LowPoly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionsSpec {
    pub height_m: Option<f32>,
    pub width_m: Option<f32>,
    pub depth_m: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextureSpec {
    pub resolution: u32,
    pub pbr: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum GenerationMode {
    TextTo3D,
    ImageTo3D,
    MultiImageTo3D,
    Variation,
}
