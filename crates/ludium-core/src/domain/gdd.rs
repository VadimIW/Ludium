use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameDesignDocument {
    pub id: Uuid,
    pub project_id: Uuid,
    pub title: String,
    pub tagline: Option<String>,
    pub description: Option<String>,
    pub genre: Option<String>,
    pub style: Option<String>,
    pub sections: Vec<GddSection>,
}

#[derive(Debug, Default)]
pub struct UpdateGddBrief {
    pub title: Option<String>,
    pub tagline: Option<Option<String>>,
    pub description: Option<Option<String>>,
    pub genre: Option<Option<String>>,
    pub style: Option<Option<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GddSection {
    pub id: Uuid,
    pub gdd_id: Uuid,
    pub parent_id: Option<Uuid>,
    pub title: String,
    pub content: String,
    pub status: SectionStatus,
    pub order: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum SectionStatus {
    Draft,
    InProgress,
    Review,
    Approved,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignGap {
    pub id: Uuid,
    pub gdd_id: Uuid,
    pub title: String,
    pub description: String,
    pub severity: GapSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_fix: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum GapSeverity {
    Low,
    Medium,
    High,
}
