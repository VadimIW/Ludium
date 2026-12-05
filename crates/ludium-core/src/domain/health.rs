use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetHealthReport {
    pub id: Uuid,
    pub asset_id: Uuid,
    pub version_id: Uuid,
    pub overall_score: u32,
    pub geometry: HealthCheck,
    pub normals: HealthCheck,
    pub uv: HealthCheck,
    pub materials: HealthCheck,
    /// Unapplied rotation/scale, pivot, size against the spec
    #[serde(default = "HealthCheck::not_checked")]
    pub transform: HealthCheck,
    /// Triangles against the spec's budget
    #[serde(default = "HealthCheck::not_checked")]
    pub polycount: HealthCheck,
    /// The measurements behind the checks (counts, size, UV figures, textures)
    #[serde(default)]
    pub metrics: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthCheck {
    pub status: HealthStatus,
    pub details: String,
}

impl HealthCheck {
    pub fn new(status: HealthStatus, details: impl Into<String>) -> Self {
        Self {
            status,
            details: details.into(),
        }
    }

    pub fn not_checked() -> Self {
        Self::new(HealthStatus::NotChecked, "Not checked")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum HealthStatus {
    Ok,
    Fixed,
    Warning,
    Fail,
    /// The check could not run (e.g. needs Blender, or no spec to compare with); not scored
    NotChecked,
}
