//! Reference images: the 2D pictures an asset's 3D model is generated from.
//!
//! Generated candidates wait for a human (or agent) decision; approved references are what
//! image-to-3D uses. Uploaded images are approved on arrival, since the user chose them.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetReference {
    pub id: Uuid,
    pub asset_id: Uuid,
    pub project_id: Uuid,
    /// PNG/JPG/WEBP file in the project's references folder
    pub file_path: String,
    pub source: ReferenceSource,
    pub status: ReferenceStatus,
    /// Prompt it was generated from (empty for uploads)
    pub prompt: String,
    pub negative_prompt: String,
    pub seed: Option<i64>,
    /// Generator model id and exact revision (empty for uploads)
    pub model: String,
    pub model_version: String,
    /// Original generation job. For camera views this also identifies the set.
    pub job_id: Option<Uuid>,
    /// Camera role in a generated multi-view set. Null for older and ordinary references.
    #[serde(default)]
    pub view: Option<ReferenceView>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Display, EnumString)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ReferenceView {
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
}

impl ReferenceView {
    pub const ORDER: [Self; 6] = [
        Self::Front,
        Self::Back,
        Self::Left,
        Self::Right,
        Self::Top,
        Self::Bottom,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum ReferenceSource {
    Generated,
    Uploaded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum ReferenceStatus {
    /// Generated, waiting for approve / reject
    Candidate,
    /// Used for image-to-3D
    Approved,
    Rejected,
}
