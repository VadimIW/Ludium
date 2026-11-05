use crate::AppState;
use ludium_core::{
    domain::project::{
        CreateProjectRequest, GameEngine, Project, ProjectStage, UpdateProjectRequest,
    },
    error::Result,
    storage::repository::ProjectRepository,
};
use std::path::PathBuf;
use uuid::Uuid;

pub async fn create_project(
    state: &AppState,
    name: String,
    description: String,
    engine: GameEngine,
    stage: ProjectStage,
) -> Result<Project> {
    let req = CreateProjectRequest {
        name,
        description,
        stage,
        engine,
        project_path: None,
        assets_path: None,
    };
    state.storage.create(req).await
}

pub async fn get_project(state: &AppState, id: Uuid) -> Result<Option<Project>> {
    state.storage.get(id).await
}

pub async fn list_projects(state: &AppState) -> Result<Vec<Project>> {
    state.storage.list().await
}

pub async fn update_project(
    state: &AppState,
    id: Uuid,
    req: UpdateProjectRequest,
) -> Result<Project> {
    state.storage.update(id, req).await
}

pub async fn open_project(_state: &AppState, _path: PathBuf) -> Result<Project> {
    // For now, this is a stub that should probably locate a project by path
    // in the DB, or read some metadata from the folder and import it.
    // Let's just create a dummy error or a simple read.
    Err(ludium_core::error::LudiumError::InvalidState(
        "open_project not fully implemented yet".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::storage::sqlite::SqliteStorage;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_project_service_workflow() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let created = create_project(
            &state,
            "Imperial Rome".into(),
            "A strategy game".into(),
            GameEngine::Godot,
            ProjectStage::Prototype,
        )
        .await
        .unwrap();

        assert_eq!(created.name, "Imperial Rome");
        assert_eq!(created.engine, GameEngine::Godot);

        let fetched = get_project(&state, created.id).await.unwrap();
        assert!(fetched.is_some());
        assert_eq!(fetched.unwrap().name, "Imperial Rome");

        let all = list_projects(&state).await.unwrap();
        assert_eq!(all.len(), 1);

        let updated = update_project(
            &state,
            created.id,
            UpdateProjectRequest {
                name: Some("Imperial Rome Remastered".into()),
                description: None,
                stage: Some(ProjectStage::MVP),
                engine: None,
                project_path: None,
                assets_path: None,
            },
        )
        .await
        .unwrap();

        assert_eq!(updated.name, "Imperial Rome Remastered");
        assert_eq!(updated.stage, ProjectStage::MVP);
    }
}
