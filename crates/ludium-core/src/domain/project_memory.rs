use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scene {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub description: Option<String>,
    pub is_active: bool,
    pub environment: Option<String>,
    pub objects: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Character {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub archetype: String,
    pub faction: Option<String>,
    pub description: String,
    pub asset_id: Option<Uuid>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Script {
    pub id: Uuid,
    pub project_id: Uuid,
    pub file_path: String,
    pub language: String,
    pub symbols: Vec<String>,
    pub dependencies: Vec<String>,
    pub content_summary: Option<String>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameSystem {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub description: String,
    pub components: Vec<String>,
    pub dependencies: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decision {
    pub id: Uuid,
    pub project_id: Uuid,
    pub title: String,
    pub rationale: String,
    pub alternatives: Vec<String>,
    pub impact: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectTask {
    pub id: Uuid,
    pub project_id: Uuid,
    pub title: String,
    pub description: String,
    pub role: String,
    pub status: String,
    pub priority: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectError {
    pub id: Uuid,
    pub project_id: Uuid,
    pub error_type: String,
    pub message: String,
    pub file_path: Option<String>,
    pub line_number: Option<u32>,
    pub resolved: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub id: Uuid,
    pub project_id: Uuid,
    pub asset_id: Option<Uuid>,
    pub prompt: String,
    pub model_used: String,
    pub vram_peak_mb: Option<u64>,
    pub duration_ms: Option<u64>,
    pub success: bool,
    pub output_path: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecution {
    pub id: Uuid,
    pub project_id: Uuid,
    pub tool_name: String,
    pub arguments: serde_json::Value,
    pub result: Option<serde_json::Value>,
    pub success: bool,
    pub duration_ms: u64,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreeDGenerationSpec {
    pub name: String,
    pub asset_type: String,
    pub category: String,
    pub visual_style: String,
    pub prompt: String,
    pub reference_image_url: Option<String>,
    pub target_triangles: Option<u32>,
    pub dimensions: Option<[f32; 3]>,
    pub engine_target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProjectMemory {
    pub project_id: Uuid,
    pub scenes: Vec<Scene>,
    pub characters: Vec<Character>,
    pub scripts: Vec<Script>,
    pub systems: Vec<GameSystem>,
    pub decisions: Vec<Decision>,
    pub tasks: Vec<ProjectTask>,
    pub errors: Vec<ProjectError>,
    pub generations: Vec<GenerationRecord>,
    pub tool_executions: Vec<ToolExecution>,
}
