use crate::AppState;
use crate::providers::{WorkerJobResponse, WorkerType};
use crate::services::generation_service::{RunError, heartbeat, is_cancelled, update_job};
use crate::services::runtime_timing::{RuntimeTiming, record_elapsed};
use ludium_core::domain::job::{JobStatus, JobType};
use std::ops::Range;
use std::time::{Duration, Instant};
use uuid::Uuid;

pub(super) struct WorkerStage {
    pub worker: WorkerType,
    pub label: &'static str,
    pub progress: Range<f32>,
    pub queued: f32,
    pub timeout: Duration,
}

/// Track the submitted process until completion. A local cancellation, database error or
/// lost HTTP connection must also release the remote job that has already started.
pub(super) async fn await_completion(
    state: &AppState,
    job_id: Uuid,
    submitted: &WorkerJobResponse,
    stage: WorkerStage,
    dispatched: Instant,
) -> Result<WorkerJobResponse, RunError> {
    let remote = &submitted.job_id;
    let bridge = &state.docker_bridge;
    let mut remote_active = true;
    let result = async {
        let job = update_job(state, job_id, |job| {
            let id = if job.job_type == JobType::Generate3D && stage.worker == WorkerType::ImageGen
            {
                format!("image:{remote}")
            } else {
                remote.clone()
            };
            job.worker_job_id = Some(id);
        })
        .await?;
        if job.status.is_terminal() {
            return Err(super::generation_service::stopped_job(job));
        }
        let started = Instant::now();
        loop {
            if is_cancelled(state, job_id).await? {
                return Err(RunError::Cancelled);
            }
            if started.elapsed() > stage.timeout {
                return Err(RunError::Failed(format!(
                    "{} exceeded {} minutes",
                    stage.label,
                    stage.timeout.as_secs() / 60
                )));
            }
            let response = bridge.get_job_status(stage.worker, remote).await?;
            if matches!(
                response.status.as_str(),
                "completed" | "cancelled" | "failed"
            ) {
                remote_active = false;
                record_elapsed(&format!("{}.worker_wait", stage.label), started);
                if let Some(timing) = RuntimeTiming::current() {
                    timing.record_worker(stage.label, dispatched, &response.timings_ms);
                    if let Some(model) = response
                        .model_name
                        .as_ref()
                        .or(submitted.model_name.as_ref())
                    {
                        timing.detail(&format!("{}.model", stage.label), model);
                    }
                    if let Some(revision) = response
                        .model_revision
                        .as_ref()
                        .or(submitted.model_revision.as_ref())
                    {
                        timing.detail(&format!("{}.revision", stage.label), revision);
                    }
                    if let Some(seed) = response
                        .seed
                        .or(response.seeds.first().copied())
                        .or(submitted.seed)
                    {
                        timing.detail(&format!("{}.seed", stage.label), seed.to_string());
                    }
                    if stage.worker == WorkerType::ImageGen {
                        timing.detail(
                            &format!("{}.result_count", stage.label),
                            response.result_count.to_string(),
                        );
                        if let Some(runtime) = response.generation_parameters["runtime"].as_str() {
                            timing.detail(&format!("{}.runtime", stage.label), runtime);
                        }
                    }
                }
            }
            let (status, progress) = match response.status.as_str() {
                "completed" => return Ok(response),
                "cancelled" => return Err(RunError::Cancelled),
                "failed" => {
                    return Err(RunError::Failed(format!(
                        "{} failed: {}",
                        stage.label,
                        response.error.unwrap_or_else(|| "unknown error".into())
                    )));
                }
                "queued" => (JobStatus::Queued, stage.queued),
                "downloading_model" => (JobStatus::DownloadingModel, stage.progress.start),
                "running" => {
                    let status = if stage.worker == WorkerType::ImageGen {
                        JobStatus::GeneratingReference
                    } else {
                        JobStatus::GeneratingGeometry
                    };
                    (
                        status,
                        stage.progress.start
                            + (stage.progress.end - stage.progress.start)
                                * response.progress.clamp(0., 1.),
                    )
                }
                other => {
                    return Err(RunError::Failed(format!(
                        "{} returned unknown job status '{other}'",
                        stage.label
                    )));
                }
            };
            heartbeat(state, job_id, status, progress).await?;
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }
    .await;
    if result.is_err() && remote_active {
        let _ = bridge.cancel_job(stage.worker, remote).await;
    }
    result
}
