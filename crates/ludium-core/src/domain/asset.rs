use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub asset_type: AssetType,
    pub category: AssetCategory,
    pub status: AssetStatus,
    pub source: AssetSource,
    pub reusable: bool,
    pub style: String,
    pub current_version_id: Option<Uuid>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum AssetType {
    Model3D,
    Character,
    Environment,
    Prop,
    Weapon,
    Vehicle,
    Building,
    Sprite2D,
    Texture,
    Material,
    Icon,
    UIElement,
    Animation,
    VFX,
    Audio,
    Music,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum AssetCategory {
    Environment,
    Characters,
    Props,
    Weapons,
    Vehicles,
    Buildings,
    UI,
    Effects,
    Audio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum AssetStatus {
    Planned,
    NeedsSpec,
    SpecReady,
    ReadyToGenerate,
    Generating,
    Generated,
    Processing,
    Review,
    Approved,
    Exported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum AssetSource {
    AiPlanned,
    AiGenerated,
    ManuallyCreated,
    Imported,
}
