use crate::AppState;
use chrono::Utc;
use ludium_core::{
    domain::job::{Job, JobStatus, JobType},
    error::{LudiumError, Result},
    storage::repository::JobRepository,
};
use uuid::Uuid;

/// Newest first; jobs abandoned by a stopped process are marked failed first.
pub async fn list_jobs(state: &AppState, project_id: Uuid) -> Result<Vec<Job>> {
    crate::services::generation_service::list_jobs_checked(state, project_id).await
}

pub async fn get_job(state: &AppState, id: Uuid) -> Result<Option<Job>> {
    crate::services::generation_service::fail_stale_jobs(state).await?;
    state.storage.get(id).await
}

pub async fn create_job(
    state: &AppState,
    project_id: Uuid,
    asset_id: Option<Uuid>,
    job_type: JobType,
) -> Result<Job> {
    let now = Utc::now();
    let job = Job {
        id: Uuid::new_v4(),
        project_id,
        asset_id,
        job_type,
        status: JobStatus::Queued,
        progress: 0.0,
        error: None,
        created_at: now,
        started_at: None,
        completed_at: None,
        worker_job_id: None,
        heartbeat_at: None,
    };
    state.storage.save(&job).await?;
    Ok(job)
}

pub async fn update_job_status(
    state: &AppState,
    id: Uuid,
    status: JobStatus,
    progress: f32,
    error: Option<String>,
) -> Result<Job> {
    let mut job = state
        .storage
        .get(id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Job {} not found", id)))?;

    job.status = status;
    job.progress = progress;
    job.error = error;
    if status == JobStatus::Ready || status == JobStatus::Failed || status == JobStatus::Cancelled {
        job.completed_at = Some(Utc::now());
    } else if job.started_at.is_none() {
        job.started_at = Some(Utc::now());
    }

    state.storage.save(&job).await?;
    Ok(job)
}

pub async fn create_job_with_id(
    state: &AppState,
    id: Uuid,
    project_id: Uuid,
    asset_id: Option<Uuid>,
    job_type: JobType,
) -> Result<Job> {
    let now = Utc::now();
    let job = Job {
        id,
        project_id,
        asset_id,
        job_type,
        status: JobStatus::Queued,
        progress: 0.0,
        error: None,
        created_at: now,
        started_at: None,
        completed_at: None,
        worker_job_id: None,
        heartbeat_at: None,
    };
    state.storage.save(&job).await?;
    Ok(job)
}

/// Cancels a running job, including the worker-side job if one was submitted.
pub async fn cancel_job(state: &AppState, id: Uuid) -> Result<Job> {
    crate::services::generation_service::cancel_generation(state, id).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::{
        domain::project::{CreateProjectRequest, GameEngine, ProjectStage},
        storage::{repository::ProjectRepository, sqlite::SqliteStorage},
    };
    use std::sync::Arc;

    #[tokio::test]
    async fn test_job_service_workflow() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "Job Test Project".into(),
                description: "Test".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        let job = create_job(&state, project.id, None, JobType::Generate3D)
            .await
            .unwrap();

        assert_eq!(job.status, JobStatus::Queued);
        assert_eq!(job.progress, 0.0);

        let list = list_jobs(&state, project.id).await.unwrap();
        assert_eq!(list.len(), 1);

        let updated = update_job_status(&state, job.id, JobStatus::GeneratingGeometry, 0.45, None)
            .await
            .unwrap();
        assert_eq!(updated.status, JobStatus::GeneratingGeometry);
        assert_eq!(updated.progress, 0.45);
        assert!(updated.started_at.is_some());

        let cancelled = cancel_job(&state, job.id).await.unwrap();
        assert_eq!(cancelled.status, JobStatus::Cancelled);
        assert!(cancelled.completed_at.is_some());

        let specific_id = Uuid::new_v4();
        let specific_job =
            create_job_with_id(&state, specific_id, project.id, None, JobType::Optimize)
                .await
                .unwrap();
        assert_eq!(specific_job.id, specific_id);
    }
}
