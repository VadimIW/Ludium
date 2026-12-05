//! Project Memory (LLM runtime requirements §26): decisions and tool executions that outlive the
//! context window, model swaps and restarts. Decisions are part of every assistant prompt
//! (see `project_context`).

use crate::AppState;
use chrono::Utc;
use ludium_core::{
    domain::project_memory::{Decision, ToolExecution},
    error::{LudiumError, Result},
    storage::repository::{ProjectMemoryRepository, ProjectRepository},
};
use uuid::Uuid;

pub async fn record_decision(
    state: &AppState,
    project_id: Uuid,
    title: &str,
    rationale: &str,
    alternatives: Vec<String>,
    impact: Option<String>,
) -> Result<Decision> {
    let (title, rationale) = (title.trim(), rationale.trim());
    if title.is_empty() || rationale.is_empty() {
        return Err(LudiumError::ValidationError(
            "A decision needs a title and a rationale".into(),
        ));
    }
    ProjectRepository::get(state.storage.as_ref(), project_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Project {project_id} not found")))?;
    let decision = Decision {
        id: Uuid::new_v4(),
        project_id,
        title: title.to_string(),
        rationale: rationale.to_string(),
        alternatives: alternatives
            .into_iter()
            .map(|a| a.trim().to_string())
            .filter(|a| !a.is_empty())
            .collect(),
        impact: impact.map(|i| i.trim().to_string()).filter(|i| !i.is_empty()),
        created_at: Utc::now(),
    };
    ProjectMemoryRepository::save_decision(state.storage.as_ref(), &decision).await?;
    Ok(decision)
}

/// Oldest first
pub async fn list_decisions(state: &AppState, project_id: Uuid) -> Result<Vec<Decision>> {
    ProjectMemoryRepository::list_decisions(state.storage.as_ref(), project_id).await
}

pub async fn delete_decision(state: &AppState, id: Uuid) -> Result<()> {
    ProjectMemoryRepository::delete_decision(state.storage.as_ref(), id).await
}

/// Newest first
pub async fn list_tool_executions(
    state: &AppState,
    project_id: Uuid,
    limit: u32,
) -> Result<Vec<ToolExecution>> {
    ProjectMemoryRepository::list_tool_executions(state.storage.as_ref(), project_id, limit).await
}
