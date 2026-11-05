use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtStyleGuide {
    pub id: Uuid,
    pub project_id: Uuid,
    pub style_description: String,
    pub geometry: String,
    pub textures: String,
    pub characters: String,
    pub environment: String,
    pub avoid: String,
    pub reference_image_ids: Vec<Uuid>,
    pub updated_at: DateTime<Utc>,
}
