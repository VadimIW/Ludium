use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub id: Uuid,
    pub name: String,
    pub description: String,
    pub stage: ProjectStage,
    pub engine: GameEngine,
    pub project_path: Option<PathBuf>,
    pub assets_path: Option<PathBuf>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum ProjectStage {
    Prototype,
    MVP,
    VerticalSlice,
    Production,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum GameEngine {
    Godot,
    Unity,
    Unreal,
    Custom,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateProjectRequest {
    pub name: String,
    pub description: String,
    pub stage: ProjectStage,
    pub engine: GameEngine,
    pub project_path: Option<PathBuf>,
    pub assets_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UpdateProjectRequest {
    pub name: Option<String>,
    pub description: Option<String>,
    pub stage: Option<ProjectStage>,
    pub engine: Option<GameEngine>,
    pub project_path: Option<Option<PathBuf>>,
    pub assets_path: Option<Option<PathBuf>>,
}
