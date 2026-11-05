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
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthCheck {
    pub status: HealthStatus,
    pub details: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum HealthStatus {
    Ok,
    Fixed,
    Warning,
    Fail,
}
