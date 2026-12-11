//! 3D generation job runner.
//!
//! One path for every client (desktop app, MCP agents): a job is created for an asset, then a
//! background task waits for the GPU, unloads the LLM, runs the 3D worker on the selected reference,
//! downloads the model into the project folder, inspects it with the Asset Doctor, records a
//! new asset version with provenance, repairs it into a further version (unless the
//! `auto_repair` setting is "false"), scales it to the spec's real-world dimensions, and
//! moves the asset to Review.
//!
//! Progress, cancellation and liveness go through the jobs table, so another process sharing
//! the database (e.g. the MCP server) sees and can cancel the same job.
//!
//! Unlabelled uploads use the first image. An approved six-camera set conditions one mesh.
//! The job-runner helpers here are shared with reference generation.

use crate::AppState;
use crate::providers::{DockerBridge, WorkerType, http_endpoint};
use crate::services::gpu_scheduler::GpuLease;
use crate::services::{asset_service, doctor_service, reference_service};
use chrono::{Duration as ChronoDuration, Utc};
use ludium_core::{
    domain::{
        asset::{Asset, AssetStatus},
        asset_version::{AssetVersion, Provenance, VersionSource},
        job::{Job, JobStatus, JobType},
        reference::{AssetReference, ReferenceView},
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetSpecRepository, AssetVersionRepository, JobRepository,
        ProvenanceRepository, SettingsRepository,
    },
};
use std::path::Path;
use std::time::{Duration, Instant};
use uuid::Uuid;
use sha2::{Digest, Sha256};
use super::worker_job::{WorkerStage, await_completion};
use super::{gpu_runtime, runtime_timing::{RuntimeTiming, record_elapsed}};

/// A job whose runner has not reported for this long is considered abandoned.
pub const STALE_JOB_AFTER_SECS: i64 = 120;
const GPU_WAIT_POLL: Duration = Duration::from_secs(1);
/// Upper bound for one generation (the worker enforces its own, shorter timeout)
const MAX_GENERATION_TIME: Duration = Duration::from_secs(45 * 60);
pub const MAX_REFERENCE_IMAGES: usize = 8;
pub const MAX_REFERENCE_BYTES: usize = 20 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ReferenceImage {
    pub bytes: Vec<u8>,
    pub filename: String,
}

pub(super) fn validate_reference_images(images: &[ReferenceImage]) -> Result<()> {
    for (index, image) in images.iter().enumerate() {
        if image.bytes.is_empty() {
            return Err(LudiumError::ValidationError(format!("Reference image #{} is empty", index + 1)));
        }
        if image.bytes.len() > MAX_REFERENCE_BYTES {
            return Err(LudiumError::ValidationError(format!("Reference image #{} exceeds 20 MiB", index + 1)));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct GenerateAssetRequest {
    pub asset_id: Uuid,
    pub images: Vec<ReferenceImage>,
    pub seed: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GeometryMode {
    #[default]
    Auto,
    Single,
    Multiview,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceReference {
    #[default]
    Rgb,
    FluxWhiteClay,
}

/// Validates the request, creates the job and starts the runner in the background.
///
/// Uploaded images are stored as approved references, with the first image used for this job.
/// Without uploads, a complete approved view set uses multiview geometry.
pub async fn start_generation(state: &AppState, req: GenerateAssetRequest) -> Result<Job> {
    start_generation_with_mode(state, req, GeometryMode::Auto, None).await
}

pub async fn start_generation_with_mode(
    state: &AppState, req: GenerateAssetRequest, mode: GeometryMode, view_set_id: Option<Uuid>,
) -> Result<Job> {
    start_generation_with_surface(state, req, mode, view_set_id, SurfaceReference::Rgb).await
}

pub async fn start_generation_with_surface(
    state: &AppState, req: GenerateAssetRequest, mode: GeometryMode, view_set_id: Option<Uuid>,
    surface: SurfaceReference,
) -> Result<Job> {
    if req.seed.is_some_and(|s| u32::try_from(s).is_err()) {
        return Err(LudiumError::ValidationError("Seed must be an integer from 0 to 4294967295".into()));
    }
    if req.images.len() > MAX_REFERENCE_IMAGES {
        return Err(LudiumError::ValidationError(format!(
            "At most {MAX_REFERENCE_IMAGES} reference images are supported"
        )));
    }
    let asset = AssetRepository::get(state.storage.as_ref(), req.asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", req.asset_id)))?;

    validate_reference_images(&req.images)?;

    if (!req.images.is_empty() && (mode == GeometryMode::Multiview || view_set_id.is_some()))
        || (mode == GeometryMode::Single && view_set_id.is_some()) {
        return Err(LudiumError::ValidationError("A multiview job requires one complete approved camera set. Supply its view_set_id without unlabelled uploads or single-view mode.".into()));
    }
    let references: Vec<AssetReference> = if let Some(set_id) = view_set_id {
        reference_service::approved_view_set(state, asset.id, set_id).await?
    } else if !req.images.is_empty() {
        Vec::new() // Register uploads only after winning the database reservation.
    } else if mode == GeometryMode::Single {
        reference_service::geometry_reference(state, asset.id).await?.into_iter().collect()
    } else {
        let approved = reference_service::approved_references(state, asset.id).await?;
        if approved.len() == ReferenceView::ORDER.len() && approved.iter().all(|v| v.view.is_some()) {
            approved
        } else if mode == GeometryMode::Multiview {
            return Err(LudiumError::ValidationError("Approve a complete set of six labelled views before multiview generation".into()));
        } else {
            approved.into_iter().take(1).collect()
        }
    };
    if references.is_empty() && req.images.is_empty() {
        return Err(LudiumError::ValidationError(format!(
            "Asset '{}' has no approved reference image for 3D generation. Approve a reference or attach an image.", asset.name
        )));
    }
    let runner_state = with_configured_workers(state).await;
    let job_id = Uuid::new_v4();

    let now = Utc::now();
    let job = Job {
        id: job_id,
        project_id: asset.project_id,
        asset_id: Some(asset.id),
        job_type: JobType::Generate3D,
        status: JobStatus::Queued,
        progress: 0.0,
        error: None,
        created_at: now,
        started_at: None,
        completed_at: None,
        worker_job_id: None,
        heartbeat_at: Some(now),
    };
    fail_stale_jobs(state).await?;
    if !JobRepository::reserve_geometry(state.storage.as_ref(), &job).await? {
        return Err(LudiumError::InvalidState(format!("Asset '{}' already has a generation in progress", asset.name)));
    }
    let prepared: Result<_> = async {
        let references = if req.images.is_empty() {
            references
        } else {
            reference_service::add_uploaded_references(state, &asset, &req.images).await?
                .into_iter().take(1).collect()
        };
        let current = AssetRepository::get(state.storage.as_ref(), asset.id).await?
            .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", asset.id)))?;
        let previous = match current.status {
            AssetStatus::Generating if current.current_version_id.is_some() => AssetStatus::Review,
            AssetStatus::Generating => AssetStatus::ReadyToGenerate,
            status => status,
        };
        set_asset_status(state, asset.id, AssetStatus::Generating).await?;
        Ok((references, previous))
    }.await;
    let (references, previous_status) = match prepared {
        Ok(input) => input,
        Err(error) => {
            finish_job(state, job_id, JobStatus::Failed, Some(error.to_string())).await?;
            return Err(error);
        }
    };

    let seed = req.seed;
    tokio::spawn(async move {
        run_generation(
            runner_state,
            job_id,
            asset,
            previous_status,
            references,
            seed,
            surface,
        )
        .await;
    });

    Ok(job)
}

/// Requests cancellation. The runner (in whichever process owns the job) notices within a
/// poll interval, stops the worker and restores the asset status. The worker job is also
/// cancelled right away, in case the process that ran the job has exited.
pub async fn cancel_generation(state: &AppState, job_id: Uuid) -> Result<Job> {
    let mut job = JobRepository::get(state.storage.as_ref(), job_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Job {job_id} not found")))?;
    if job.status.is_terminal() {
        return Err(LudiumError::InvalidState(format!(
            "Job {job_id} already finished ({})",
            job.status
        )));
    }
    job.status = JobStatus::Cancelled;
    job.error = Some("Cancelled by user".into());
    job.completed_at = Some(Utc::now());
    if !JobRepository::save(state.storage.as_ref(), &job).await? {
        return Err(LudiumError::InvalidState(format!("Job {job_id} already finished")));
    }

    if let Some(mut worker_job_id) = job.worker_job_id.clone() {
        let targets = if job.job_type == JobType::Generate3D && worker_job_id.starts_with("image:") {
            worker_job_id = worker_job_id["image:".len()..].to_owned();
            let mut config = worker_bridge(state).await.config;
            config.timeout_secs = 10;
            vec![(WorkerType::ImageGen, DockerBridge::new(config))]
        } else {
            cancel_targets(state, job.job_type).await
        };
        // Best effort and in the background: an unreachable worker must not delay the reply.
        tokio::spawn(async move {
            for (worker, bridge) in targets {
                if let Err(error) = bridge.cancel_job(worker, &worker_job_id).await {
                    tracing::debug!("Worker cancel of {worker_job_id} on {}: {error}", bridge.base_url(worker));
                }
            }
        });
    }
    Ok(job)
}

/// Workers that may hold the worker-side job. A reference job can submit to the geometry
/// worker (camera guides) and to the image or six-view worker; an unknown id is a 404 there.
async fn cancel_targets(state: &AppState, job_type: JobType) -> Vec<(WorkerType, DockerBridge)> {
    let mut config = worker_bridge(state).await.config;
    config.timeout_secs = 10;
    let mut targets = vec![(WorkerType::Geometry, DockerBridge::new(config.clone()))];
    if job_type == JobType::GenerateReference {
        targets.push((WorkerType::ImageGen, DockerBridge::new(config.clone())));
        if let Ok(Some(url)) = SettingsRepository::get_setting(state.storage.as_ref(), "multi_view_url").await
            && let Ok(url) = http_endpoint(&url)
        {
            let mut views = config.clone();
            views.image_gen_url = url.as_str().trim_end_matches('/').to_owned();
            targets.push((WorkerType::ImageGen, DockerBridge::new(views)));
        }
        if let Ok(url) = reference_service::configured_independent_view_url(state).await
            && !targets.iter().any(|(w, b)| *w == WorkerType::ImageGen && b.base_url(*w) == url)
        {
            config.image_gen_url = url;
            targets.push((WorkerType::ImageGen, DockerBridge::new(config)));
        }
    } else if job_type != JobType::Generate3D {
        targets.clear();
    }
    targets
}

/// Lists a project's jobs after marking abandoned ones (no heartbeat) as failed.
pub async fn list_jobs_checked(state: &AppState, project_id: Uuid) -> Result<Vec<Job>> {
    fail_stale_jobs(state).await?;
    JobRepository::list_for_project(state.storage.as_ref(), project_id).await
}

pub async fn fail_stale_jobs(state: &AppState) -> Result<u64> {
    let cutoff = Utc::now() - ChronoDuration::seconds(STALE_JOB_AFTER_SECS);
    JobRepository::fail_stale_jobs(
        state.storage.as_ref(),
        cutoff,
        "Interrupted: the Ludium process running this job stopped",
    )
    .await
}

// ---------------- Runner ----------------

pub(crate) enum RunError {
    Cancelled,
    Failed(String),
}

impl RunError {
    pub(crate) fn timing_status(&self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "failed",
        }
    }
}

impl From<LudiumError> for RunError {
    fn from(e: LudiumError) -> Self {
        RunError::Failed(e.to_string())
    }
}

struct WorkerOutput {
    glb: Vec<u8>,
    worker_job_id: String,
    seed: Option<i64>,
    model: String,
    model_revision: String,
    worker_url: String,
    parameters: serde_json::Value,
}

async fn run_generation(
    state: AppState,
    job_id: Uuid,
    asset: Asset,
    previous_status: AssetStatus,
    references: Vec<AssetReference>,
    seed: Option<i64>,
    surface: SurfaceReference,
) {
    let timing = RuntimeTiming::new(job_id, "geometry");
    let outcome = timing.scope(drive_generation(&state, job_id, &asset, &references, seed, surface)).await;
    let (status, error) = match outcome {
        Ok(()) => (JobStatus::Ready, None),
        Err(RunError::Cancelled) => (JobStatus::Cancelled, Some("Cancelled by user".to_string())),
        Err(RunError::Failed(msg)) => (JobStatus::Failed, Some(msg)),
    };
    let finished = JobRepository::finish_geometry(state.storage.as_ref(), job_id, status, error.as_deref(), previous_status).await;
    let timing_status = match finished {
        Ok(JobStatus::Ready) => "ready",
        Ok(JobStatus::Cancelled) => "cancelled",
        Ok(_) => { tracing::warn!("Generation job {job_id} failed: {error:?}"); "failed" }
        Err(e) => { tracing::error!("Failed to finish geometry job {job_id}: {e}"); "failed" }
    };
    timing.finish(&state.data_dir, timing_status).await;
}

async fn drive_generation(
    state: &AppState,
    job_id: Uuid,
    asset: &Asset,
    references: &[AssetReference],
    seed: Option<i64>,
    surface: SurfaceReference,
) -> std::result::Result<(), RunError> {
    let started = Instant::now();
    let multiview = references.len() == ReferenceView::ORDER.len();
    let payload = if multiview {
        let mut views = Vec::with_capacity(references.len());
        for reference in references {
            let role = reference.view.ok_or_else(|| RunError::Failed("Missing multiview camera role".into()))?;
            let path = Path::new(&reference.file_path);
            let bytes = tokio::fs::read(path).await.map_err(LudiumError::from)?;
            views.push((role, bytes, path.file_name().unwrap_or_default().to_string_lossy().into_owned()));
        }
        WorkerInput::Views(views)
    } else {
        let path = Path::new(&references[0].file_path);
        WorkerInput::Image {
            bytes: tokio::fs::read(path).await.map_err(LudiumError::from)?,
            name: path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            coarse_only: false,
        }
    };
    record_elapsed("read_reference", started);
    // 1. Wait for the GPU (another generation or an LLM inference may hold it)
    let lease = wait_for_gpu(state, job_id).await?;

    // 2. Switch models and render while holding the shared GPU lease.
    let released_previous = gpu_runtime::prepare_generation(state).await?;
    let limits = state.gpu_scheduler.config().await;
    let required_mb = match surface {
        SurfaceReference::Rgb => limits.default_geometry_vram_mb,
        SurfaceReference::FluxWhiteClay => limits.default_geometry_vram_mb.max(limits.default_image_vram_mb),
    };
    let worker_result = state
        .gpu_scheduler
        .run_exclusive_gpu(&lease, required_mb, released_previous, async {
            Ok(run_on_worker(state, job_id, payload, seed, surface).await)
        })
        .await;
    drop(lease);
    let output = worker_result??;
    let postprocess = Instant::now();

    // 3. Store the model in the project folder
    heartbeat(state, job_id, JobStatus::Processing, 0.85).await?;
    let last_version = AssetVersionRepository::get_latest_for_asset(state.storage.as_ref(), asset.id).await?;
    let version_number = last_version.as_ref().map_or(1_u64, |v| u64::from(v.version_number) + 1);
    let model_dir = state
        .project_dir(asset.project_id)
        .join("generated")
        .join(asset.id.to_string());
    tokio::fs::create_dir_all(&model_dir).await.map_err(LudiumError::from)?;
    let model_path = model_dir.join(format!("v{version_number}_{}.glb", job_id.simple()));
    // This path is unique to this job. Keep it only once the database owns the version.
    let mut unpublished = tempfile::TempPath::try_from_path(model_path.clone()).map_err(LudiumError::from)?;
    tokio::fs::write(&model_path, &output.glb).await.map_err(LudiumError::from)?;

    // 4. Asset Doctor inspection (a failed inspection is recorded, not fatal)
    let inspection = during_postprocessing(state, job_id, JobStatus::Validating, 0.9,
        doctor_service::inspect_asset(state, asset.id, Some(model_path.clone()))).await?;
    let doctor_step = match &inspection {
        Ok(report) => format!("doctor.inspect: score {}", report.overall_score),
        Err(e) => {
            tracing::warn!("Asset Doctor inspection of {} failed: {e}", model_path.display());
            format!("doctor.inspect: failed ({e})")
        }
    };

    // 5. New version with provenance becomes the asset's current version
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset.id).await?;
    let spec_version =
        AssetSpecRepository::current_spec_version(state.storage.as_ref(), asset.id).await?;
    let (generator, mut processing_pipeline) = if multiview {
        ("direct3d-v3-multiview", vec!["geometry.six_view_visual_hull".into(), "direct3d-v3.refine".into()])
    } else if output.model == "wushuang98/Direct3D-V3" {
        ("direct3d-v3", vec!["vecshape.image_to_mesh".into(), "direct3d-v3.refine".into()])
    } else {
        ("geometry", vec!["geometry.image_to_3d".into()])
    };
    if surface == SurfaceReference::FluxWhiteClay {
        processing_pipeline.insert(0, "flux.white_clay".into());
    }
    let game_budget = if generator.starts_with("direct3d-v3") {
        doctor_service::generated_budget(spec.as_ref(), output.parameters["triangles"].as_u64())
    } else {
        None
    };
    processing_pipeline.push(doctor_step);
    let provenance = Provenance {
        id: Uuid::new_v4(),
        version_id: Uuid::nil(),
        generator: generator.into(),
        model: output.model,
        model_version: output.model_revision,
        seed: output.seed,
        prompt: spec
            .as_ref()
            .map(|s| s.description.clone())
            .unwrap_or_else(|| asset.name.clone()),
        asset_spec_version: spec_version,
        reference_images: references.iter().map(|r| r.file_path.clone()).collect(),
        generation_parameters: serde_json::json!({
            "mode": if multiview { "multiview_to_3d" } else { "image_to_3d" },
            "requested_seed": seed,
            "surface_reference": surface,
            "worker_job_id": output.worker_job_id,
            "worker_url": output.worker_url,
            "job_id": job_id.to_string(),
            "reference_ids": references.iter().map(|r| r.id).collect::<Vec<_>>(),
            "reference_views": references.iter().filter_map(|r| r.view).collect::<Vec<_>>(),
            "view_set_id": if multiview { references[0].job_id } else { None },
            "verified_front_anchor_id": reference_service::verified_front_anchor_from_set(references),
            "object_camera_projection": references.first().and_then(|r| r.prompt.lines()
                .find_map(|line| line.strip_prefix("Object camera projection: ")))
                .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok()),
            "worker_parameters": output.parameters,
        }),
        processing_pipeline,
        created_at: Utc::now(),
    };
    let source = if last_version.is_none() {
        VersionSource::Generated
    } else {
        VersionSource::Regenerated
    };
    heartbeat(state, job_id, JobStatus::Validating, 0.92).await?;
    let raw_version = asset_service::add_asset_version(
        state,
        asset.id,
        source,
        model_path.to_string_lossy().into_owned(),
        "glb".into(),
        Some(provenance),
    )
    .await?;
    unpublished.disable_cleanup(true);
    if let Ok(mut report) = inspection {
        doctor_service::store_health_report(state, &mut report, raw_version.id).await?;
    }

    // 6. Automatic repair: the repaired mesh becomes the next (current) version, the raw
    //    Direct3D-V3 output stays one version back. A failed or skipped repair is recorded, not fatal.
    if auto_repair_enabled(state).await {
        heartbeat(state, job_id, JobStatus::Processing, 0.95).await?;
        if let Some(blender) = doctor_service::find_blender_binary_with_state(state).await {
            let repair = async {
                match game_budget {
                    Some(target) => doctor_service::prepare_generated_mesh(state, &blender, &raw_version, target).await,
                    None => doctor_service::repair_asset(state, asset.id, Some(model_path.clone())).await,
                }
            };
            if let Err(e) = during_postprocessing(state, job_id, JobStatus::Processing, 0.95, repair).await? {
                tracing::warn!("Automatic repair of asset {} failed: {e}", asset.id);
                note_processing_step(state, &raw_version, &format!("doctor.repair: failed ({e})")).await;
            }
            // Generated geometry has no real-world size: match the spec's dimensions when set.
            let dimensions = spec.as_ref().and_then(|s| s.dimensions.as_ref());
            if doctor_service::scale_target(dimensions, None).is_ok() {
                let scale = doctor_service::optimize_mesh(
                    state,
                    asset.id,
                    doctor_service::MeshOptimization::ScaleToSpec { axis: None },
                );
                if let Err(e) = during_postprocessing(state, job_id, JobStatus::Processing, 0.97, scale).await? {
                    tracing::warn!("Automatic scaling of asset {} failed: {e}", asset.id);
                    note_processing_step(state, &raw_version, &format!("doctor.scale_to_spec: failed ({e})")).await;
                }
            }
        } else {
            note_processing_step(state, &raw_version, "doctor.repair: skipped (Blender not found)")
                .await;
        }
    }

    // Generated, inspected and waiting for a human decision
    record_elapsed("postprocess", postprocess);
    Ok(())
}

/// Blender can be busy longer than the stale-job cutoff. Keep this job alive and
/// let cancellation drop its kill-on-drop subprocess while inspection or repair is running.
async fn during_postprocessing<T>(
    state: &AppState, job_id: Uuid, status: JobStatus, progress: f32, work: impl std::future::Future<Output = T>,
) -> std::result::Result<T, RunError> {
    heartbeat(state, job_id, status, progress).await?;
    tokio::pin!(work);
    loop {
        tokio::select! {
            outcome = &mut work => return Ok(outcome),
            _ = tokio::time::sleep(Duration::from_secs(5)) => heartbeat(state, job_id, status, progress).await?,
        }
    }
}

/// Builds the mesh needed for camera guides when the concept has no matching generated GLB.
/// The reference job holds the GPU lease for both the coarse mesh and the image worker.
pub(crate) async fn coarse_view_mesh(
    state: &AppState,
    job_id: Uuid,
    image: Vec<u8>,
    seed: Option<i64>,
) -> std::result::Result<Vec<u8>, RunError> {
    let required = state.gpu_scheduler.config().await.default_geometry_vram_mb;
    state.gpu_scheduler.check_admission(required, 0).await?;
    Ok(run_on_worker(state, job_id, WorkerInput::Image {
        bytes: image, name: "reference.png".into(), coarse_only: true,
    }, seed, SurfaceReference::Rgb).await?.glb)
}

enum WorkerInput {
    Image { bytes: Vec<u8>, name: String, coarse_only: bool },
    Views(Vec<(ReferenceView, Vec<u8>, String)>),
}

impl WorkerInput {
    fn surface_source(&self) -> std::result::Result<&[u8], RunError> {
        match self {
            Self::Image { bytes, .. } => Ok(bytes),
            Self::Views(views) => views.iter().find(|(role, _, _)| *role == ReferenceView::Front)
                .map(|(_, data, _)| data.as_slice())
                .ok_or_else(|| RunError::Failed("Missing frontal reference for white clay".into())),
        }
    }
}

struct WhiteClay {
    png: Vec<u8>,
    seed: i64,
    provenance: serde_json::Value,
}

async fn generate_white_clay(
    state: &AppState, job_id: Uuid, source: &[u8], requested_seed: Option<i64>,
) -> std::result::Result<WhiteClay, RunError> {
    let bridge = &state.docker_bridge;
    let image_status = bridge.get_worker_status(WorkerType::ImageGen).await?;
    if image_status["supports_white_clay"] != true {
        return Err(RunError::Failed("The selected reference image worker must support White clay via FLUX. Update the FLUX worker or select RGB.".into()));
    }
    gpu_runtime::run_worker(state, WorkerType::ImageGen, async {
        heartbeat(state, job_id, JobStatus::GeneratingReference, 0.02).await?;
        let started = Instant::now();
        let submitted = bridge.image_white_clay(source.to_vec(), requested_seed).await?;
        record_elapsed("white_clay.submit", started);
        let completed = await_completion(state, job_id, &submitted, WorkerStage {
            worker: WorkerType::ImageGen, label: "white_clay", progress: 0.02..0.30,
            queued: 0.02, timeout: Duration::from_secs(20 * 60),
        }, started).await?;
        let source_hash = format!("{:x}", Sha256::digest(source));
        let parameters = &completed.generation_parameters;
        if completed.result_count != 1 || parameters["surface_reference"] != "flux_white_clay"
            || parameters["source_sha256"] != source_hash {
            return Err(RunError::Failed("The FLUX result does not match the requested white-clay source".into()));
        }
        let seed = completed.seed.or(submitted.seed)
            .filter(|s| u32::try_from(*s).is_ok() && requested_seed.is_none_or(|requested| requested == *s))
            .ok_or_else(|| RunError::Failed("The white-clay worker returned an invalid seed".into()))?;
        let png = bridge.download_image_result(&submitted.job_id, 0).await?;
        if !png.starts_with(b"\x89PNG\r\n\x1a\n") {
            return Err(RunError::Failed("The white-clay worker returned an invalid PNG".into()));
        }
        let provenance = serde_json::json!({
            "model": completed.model_name, "model_revision": completed.model_revision,
            "worker_job_id": submitted.job_id, "seed": seed, "source_sha256": source_hash,
            "clay_image_sha256": format!("{:x}", Sha256::digest(&png)),
            "parameters": parameters,
        });
        Ok(WhiteClay { png, seed, provenance })
    }).await
}

/// Submits the selected reference to the 3D worker and follows the job to completion.
async fn run_on_worker(
    state: &AppState,
    job_id: Uuid,
    input: WorkerInput,
    seed: Option<i64>,
    surface: SurfaceReference,
) -> std::result::Result<WorkerOutput, RunError> {
    let bridge = &state.docker_bridge;
    let worker_url = bridge.config.geometry_url.clone();
    let coarse_only = matches!(&input, WorkerInput::Image { coarse_only: true, .. });
    let multiview = matches!(&input, WorkerInput::Views(_));
    let phase = if coarse_only { "guide_geometry" } else { "geometry" };

    let started = Instant::now();
    let status = bridge
        .get_worker_status(WorkerType::Geometry)
        .await
        .map_err(|e| {
            RunError::Failed(format!(
                "Direct3D-V3 worker is not reachable at {worker_url} ({e}). Start it with: \
                 docker compose -f docker/docker-compose.yml up -d direct3d"
            ))
        })?;
    record_elapsed(&format!("{phase}.status_request"), started);
    if multiview && status["supports_multiview_geometry"].as_bool() != Some(true) {
        return Err(RunError::Failed("Update the geometry worker to one that supports six-view reconstruction, or explicitly select single-view generation.".into()));
    }
    if is_cancelled(state, job_id).await? {
        return Err(RunError::Cancelled);
    }
    let (clay, seed, clay_provenance) = match surface {
        SurfaceReference::Rgb => (None, seed, None),
        SurfaceReference::FluxWhiteClay => {
            if !status["surface_reference_modes"].as_array().is_some_and(|modes| modes.iter().any(|m| m == "flux_white_clay")) {
                return Err(RunError::Failed("Update the Direct3D-V3 worker to use white-clay refinement".into()));
            }
            let result = generate_white_clay(state, job_id, input.surface_source()?, seed).await?;
            (Some(result.png), Some(result.seed), Some(result.provenance))
        }
    };
    gpu_runtime::run_worker(state, WorkerType::Geometry, async {
        if clay.is_some() {
            heartbeat(state, job_id, JobStatus::GeneratingGeometry, 0.30).await?;
        }
        let dispatched = Instant::now();
        let submitted = match input {
            WorkerInput::Image { bytes, name, coarse_only } =>
                bridge.geometry_generate_image_with_surface(bytes, &name, seed, coarse_only, clay).await?,
            WorkerInput::Views(views) => bridge.geometry_generate_multiview_with_surface(views, seed, clay).await?,
        };
        record_elapsed(&format!("{phase}.submit"), dispatched);
        let worker_job_id = submitted.job_id.clone();
        let progress_limit = if coarse_only { 0.37 } else { 0.80 };
        let start = if surface == SurfaceReference::FluxWhiteClay { 0.30 } else { 0.05 };
        let mut completed = await_completion(state, job_id, &submitted, WorkerStage {
            worker: WorkerType::Geometry, label: phase, progress: start..progress_limit,
            queued: if clay_provenance.is_some() { start } else { 0.02 }, timeout: MAX_GENERATION_TIME,
        }, dispatched).await?;
        let seed_used = completed.seed.or(submitted.seed);
        if let Some(provenance) = clay_provenance {
            let metadata = &mut completed.generation_parameters;
            let source_hash = if multiview { &metadata["reference_sha256"]["front"] } else { &metadata["source_sha256"] };
            if metadata["surface_reference"] != "flux_white_clay"
                || metadata["clay_image_sha256"] != provenance["clay_image_sha256"]
                || *source_hash != provenance["source_sha256"]
                || metadata["clay_registration"]["aligned_iou"].as_f64().is_none()
                || seed_used != seed {
                return Err(RunError::Failed("Direct3D-V3 did not confirm the requested white-clay reference".into()));
            }
            metadata["white_clay"] = provenance;
        }

        if multiview {
            let metadata = &completed.generation_parameters;
            let checked_hash = |value: &serde_json::Value| value.as_str().is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
            if metadata["mode"] != "multiview_to_3d"
                || !checked_hash(&metadata["coarse_geometry_sha256"])
                || !ReferenceView::ORDER.iter().all(|role| checked_hash(&metadata["reference_sha256"][role.to_string()])) {
                return Err(RunError::Failed("Geometry worker did not report a six-view coarse mesh and six input fingerprints".into()));
            }
        }
        heartbeat(state, job_id, JobStatus::Processing, progress_limit).await?;
        let started = Instant::now();
        let glb = bridge
            .download_job_result(WorkerType::Geometry, &worker_job_id)
            .await?;
        record_elapsed(&format!("{phase}.download"), started);
        if glb.len() < 12 || &glb[0..4] != b"glTF" {
            return Err(RunError::Failed(
                "Direct3D-V3 returned a file that is not a GLB".into(),
            ));
        }

        Ok(WorkerOutput {
            glb,
            worker_job_id,
            seed: seed_used,
            model: completed.model_name.or(submitted.model_name).unwrap_or_else(|| {
                status["model_name"].as_str().unwrap_or("unknown").into()
            }),
            model_revision: completed.model_revision.or(submitted.model_revision).unwrap_or_else(|| {
                status["model_revision"].as_str().unwrap_or("unknown").into()
            }),
            worker_url,
            parameters: completed.generation_parameters,
        })
    })
    .await
}

// ---------------- Helpers ----------------

/// Generated models are repaired automatically unless the `auto_repair` setting is "false".
async fn auto_repair_enabled(state: &AppState) -> bool {
    !matches!(
        SettingsRepository::get_setting(state.storage.as_ref(), "auto_repair").await,
        Ok(Some(v)) if v.trim().eq_ignore_ascii_case("false")
    )
}

/// Appends a step note to a version's provenance (best effort).
async fn note_processing_step(state: &AppState, version: &AssetVersion, step: &str) {
    match ProvenanceRepository::get_for_version(state.storage.as_ref(), version.id).await {
        Ok(Some(mut prov)) => {
            prov.processing_pipeline.push(step.to_string());
            if let Err(e) = ProvenanceRepository::save(state.storage.as_ref(), &prov).await {
                tracing::warn!("Could not record '{step}' for version {}: {e}", version.id);
            }
        }
        Ok(None) => {}
        Err(e) => tracing::warn!("Could not read provenance of version {}: {e}", version.id),
    }
}

/// Worker client honoring the `geometry_url` and `image_gen_url` settings.
pub async fn worker_bridge(state: &AppState) -> DockerBridge {
    let mut config = state.docker_bridge.config.clone();
    if let Ok(settings) = SettingsRepository::get_all_settings(state.storage.as_ref()).await {
        for (key, endpoint) in [
            ("geometry_url", &mut config.geometry_url),
            ("image_gen_url", &mut config.image_gen_url),
        ] {
            if let Some(url) = settings.get(key).map(|url| url.trim().trim_end_matches('/'))
                .filter(|url| !url.is_empty())
            {
                *endpoint = url.to_owned();
            }
        }
    }
    DockerBridge::new(config)
}

/// Keep submission, polling, result retrieval and cancellation on the same worker.
pub(crate) async fn with_configured_workers(state: &AppState) -> AppState {
    let mut runner = state.clone();
    runner.docker_bridge = std::sync::Arc::new(worker_bridge(state).await);
    runner
}

#[derive(Debug, serde::Deserialize, serde::Serialize)]
pub struct WorkerModelStatus {
    pub model_name: String,
    pub model_revision: Option<String>,
    pub model_downloaded: Option<bool>,
    pub gpu_available: Option<bool>,
    #[serde(default)]
    pub supports_views: bool,
}

/// Read the model configured in a compatible worker without starting a job or loading weights.
pub async fn probe_worker_model(worker: WorkerType, endpoint: &str) -> Result<WorkerModelStatus> {
    let mut config = crate::providers::DockerBridgeConfig {
        timeout_secs: 5,
        ..Default::default()
    };
    let configured = match worker {
        WorkerType::Geometry => &mut config.geometry_url,
        WorkerType::ImageGen => &mut config.image_gen_url,
        WorkerType::StableFast3D => return Err(LudiumError::ValidationError(
            "Model discovery is available for Direct3D-V3 and reference image workers".into(),
        )),
    };
    if !endpoint.trim().is_empty() {
        *configured = http_endpoint(endpoint)?.as_str().trim_end_matches('/').to_owned();
    }
    let status = DockerBridge::new(config).get_worker_status(worker).await?;
    let status: WorkerModelStatus = serde_json::from_value(status)
        .map_err(|_| LudiumError::Provider("Endpoint did not return compatible worker model status".into()))?;
    if status.model_name.trim().is_empty() {
        return Err(LudiumError::Provider("Worker did not report a model name".into()));
    }
    Ok(status)
}

/// Waits until this process can take the GPU lease, sending heartbeats meanwhile.
pub(crate) async fn wait_for_gpu(
    state: &AppState,
    job_id: Uuid,
) -> std::result::Result<GpuLease, RunError> {
    let started = Instant::now();
    let result = async {
        loop {
            heartbeat(state, job_id, JobStatus::Queued, 0.0).await?;
            if let Some(lease) = state.gpu_scheduler.try_acquire()? {
                return Ok(lease);
            }
            tokio::time::sleep(GPU_WAIT_POLL).await;
        }
    }.await;
    record_elapsed("gpu_wait", started);
    result
}

pub(crate) async fn set_asset_status(state: &AppState, asset_id: Uuid, status: AssetStatus) -> Result<()> {
    let mut asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    asset.status = status;
    asset.updated_at = Utc::now();
    AssetRepository::save(state.storage.as_ref(), &asset).await
}

pub(crate) async fn update_job(state: &AppState, job_id: Uuid, f: impl FnOnce(&mut Job)) -> Result<Job> {
    let mut job = JobRepository::get(state.storage.as_ref(), job_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Job {job_id} not found")))?;
    if job.status.is_terminal() {
        return Ok(job);
    }
    f(&mut job);
    if JobRepository::save(state.storage.as_ref(), &job).await? {
        return Ok(job);
    }
    JobRepository::get(state.storage.as_ref(), job_id).await?
        .ok_or_else(|| LudiumError::NotFound(format!("Job {job_id} not found")))
}

pub(crate) async fn is_cancelled(state: &AppState, job_id: Uuid) -> Result<bool> {
    Ok(JobRepository::get(state.storage.as_ref(), job_id)
        .await?
        .map(|j| j.status == JobStatus::Cancelled)
        .unwrap_or(true))
}

/// Records progress and proves the runner is alive. Stops the run if the job was cancelled.
pub(crate) async fn heartbeat(
    state: &AppState,
    job_id: Uuid,
    status: JobStatus,
    progress: f32,
) -> std::result::Result<(), RunError> {
    let mut job = JobRepository::get(state.storage.as_ref(), job_id)
        .await?
        .ok_or_else(|| RunError::Failed(format!("Job {job_id} disappeared")))?;
    if job.status.is_terminal() {
        return Err(stopped_job(job));
    }
    // Update the row just read instead of fetching it a second time
    if job.started_at.is_none() && status != JobStatus::Queued {
        job.started_at = Some(Utc::now());
    }
    job.status = status;
    job.progress = job.progress.max(progress);
    job.heartbeat_at = Some(Utc::now());
    if JobRepository::save(state.storage.as_ref(), &job).await? {
        return Ok(());
    }
    let current = JobRepository::get(state.storage.as_ref(), job_id).await?
        .ok_or_else(|| RunError::Failed(format!("Job {job_id} disappeared")))?;
    Err(stopped_job(current))
}

pub(super) fn stopped_job(job: Job) -> RunError {
    if job.status == JobStatus::Cancelled {
        RunError::Cancelled
    } else {
        RunError::Failed(job.error.unwrap_or_else(|| format!("Job {} ended as {}", job.id, job.status)))
    }
}

pub(crate) async fn finish_ready(state: &AppState, job_id: Uuid) -> std::result::Result<(), RunError> {
    let job = finish_job(state, job_id, JobStatus::Ready, None).await?;
    if job.status == JobStatus::Ready {
        Ok(())
    } else {
        Err(stopped_job(job))
    }
}

pub(crate) async fn finish_job(
    state: &AppState,
    job_id: Uuid,
    status: JobStatus,
    error: Option<String>,
) -> Result<Job> {
    update_job(state, job_id, |job| {
        job.status = status;
        job.error = error;
        if status == JobStatus::Ready {
            job.progress = 1.0;
        }
        job.completed_at = Some(Utc::now());
        job.heartbeat_at = Some(Utc::now());
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use super::*;
    use crate::services::{gpu_scheduler::VramMetrics, project_service};
    use ludium_core::domain::{
        asset::{AssetCategory, AssetType},
        project::{GameEngine, ProjectStage},
    };
    use ludium_core::storage::sqlite::SqliteStorage;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Minimal GLB: header + JSON chunk with one triangle mesh
    fn tiny_glb() -> Vec<u8> {
        let json = br#"{"asset":{"version":"2.0"},"accessors":[{"count":3,"type":"VEC3","componentType":5126},{"count":3,"type":"SCALAR","componentType":5123}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]}"#;
        let mut padded = json.to_vec();
        while padded.len() % 4 != 0 {
            padded.push(b' ');
        }
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((12 + 8 + padded.len()) as u32).to_le_bytes());
        glb.extend_from_slice(&(padded.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&padded);
        glb
    }

    #[derive(Clone, Copy)]
    enum Outcome {
        Completes,
        Fails,
    }

    /// Fake Direct3D-V3 worker: /status, /generate/image-to-3d, /jobs/{id}, /jobs/{id}/result
    async fn fake_geometry(outcome: Outcome, submits: Arc<AtomicUsize>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let polls = Arc::new(AtomicUsize::new(0));
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let polls = polls.clone();
                let submits = submits.clone();
                tokio::spawn(async move {
                    let mut req = Vec::new();
                    let mut buf = [0u8; 8192];
                    loop {
                        let n = sock.read(&mut buf).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        req.extend_from_slice(&buf[..n]);
                        let text = String::from_utf8_lossy(&req).to_string();
                        if let Some(head_end) = text.find("\r\n\r\n") {
                            let len = text[..head_end]
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse::<usize>().ok())?
                                })
                                .unwrap_or(0);
                            if req.len() >= head_end + 4 + len {
                                break;
                            }
                        }
                    }
                    let line = String::from_utf8_lossy(&req)
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_string();
                    let (status, ctype, body): (u16, &str, Vec<u8>) =
                        if line.starts_with("GET /status") {
                            (200, "application/json", br#"{"model_name":"wushuang98/Direct3D-V3","model_revision":"rev-test","model_loaded":false}"#.to_vec())
                        } else if line.starts_with("POST /model/unload") {
                            (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
                        } else if line.starts_with("POST /generate/image-to-3d") {
                            submits.fetch_add(1, Ordering::SeqCst);
                            (200, "application/json", br#"{"job_id":"w-1","status":"queued","progress":0.0,"seed":7}"#.to_vec())
                        } else if line.starts_with("GET /jobs/w-1/result") {
                            (200, "model/gltf-binary", tiny_glb())
                        } else if line.starts_with("GET /jobs/w-1") {
                            let n = polls.fetch_add(1, Ordering::SeqCst);
                            let body = match (outcome, n) {
                                (_, 0) => r#"{"job_id":"w-1","status":"running","progress":0.5,"seed":7}"#,
                                (Outcome::Completes, _) => r#"{"job_id":"w-1","status":"completed","progress":1.0,"seed":7,"generation_parameters":{"resolution":512,"num_steps":15},"timings_ms":{"vecshape_load":18}}"#,
                                (Outcome::Fails, _) => r#"{"job_id":"w-1","status":"failed","progress":0.2,"error":"CUDA_OOM: out of memory","seed":7}"#,
                            };
                            (200, "application/json", body.as_bytes().to_vec())
                        } else if line.starts_with("DELETE /jobs/") {
                            (200, "application/json", br#"{"status":"cancelled"}"#.to_vec())
                        } else {
                            (404, "application/json", br#"{"detail":"not found"}"#.to_vec())
                        };
                    let head = format!(
                        "HTTP/1.1 {status} X\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(head.as_bytes()).await;
                    let _ = sock.write_all(&body).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        format!("http://{addr}")
    }

    async fn setup(geometry_url: &str) -> (AppState, Asset, PathBuf) {
        let data_dir = std::env::temp_dir().join(format!("ludium-gen-test-{}", Uuid::new_v4()));
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let mut state = AppState::new(Arc::new(storage)).with_data_dir(data_dir.clone());
        state.llm_provider = Arc::new(crate::providers::MockLLMProvider::default());
        // Plenty of free VRAM, independent of the machine running the tests
        state
            .gpu_scheduler
            .set_simulated_vram(Some(VramMetrics {
                total_mb: 16384,
                used_mb: 1024,
                free_mb: 15360,
                queried_at: Utc::now(),
                is_hardware_reported: true,
            }))
            .await;
        SettingsRepository::set_setting(state.storage.as_ref(), "geometry_url", geometry_url)
            .await
            .unwrap();
        // Same Asset Doctor results whether or not Blender is installed on this machine
        #[cfg(unix)]
        {
            let blender = crate::test_support::fake_blender(&data_dir.join("bin"));
            SettingsRepository::set_setting(
                state.storage.as_ref(),
                "blender_path",
                &blender.to_string_lossy(),
            )
            .await
            .unwrap();
        }
        let project = project_service::create_project(
            &state,
            "Tavern".into(),
            "Survival tavern".into(),
            GameEngine::Godot,
            ProjectStage::Prototype,
        )
        .await
        .unwrap();
        let mut asset = asset_service::create_asset(
            &state,
            project.id,
            "Wooden Barrel".into(),
            AssetType::Prop,
            AssetCategory::Props,
        )
        .await
        .unwrap();
        asset.status = AssetStatus::SpecReady;
        AssetRepository::save(state.storage.as_ref(), &asset).await.unwrap();
        (state, asset, data_dir)
    }

    fn png() -> ReferenceImage {
        ReferenceImage {
            bytes: b"\x89PNG fake".to_vec(),
            filename: "barrel.png".into(),
        }
    }

    async fn wait_terminal(state: &AppState, job_id: Uuid) -> Job {
        for _ in 0..200 {
            let job = JobRepository::get(state.storage.as_ref(), job_id)
                .await
                .unwrap()
                .unwrap();
            if job.status.is_terminal() {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("job {job_id} did not finish");
    }

    #[tokio::test]
    async fn queued_generation_keeps_its_configured_worker() {
        let original_submits = Arc::new(AtomicUsize::new(0));
        let original = fake_geometry(Outcome::Completes, original_submits.clone()).await;
        let selected_submits = Arc::new(AtomicUsize::new(0));
        let selected = fake_geometry(Outcome::Completes, selected_submits.clone()).await;
        let (state, asset, data_dir) = setup(&original).await;

        let status = probe_worker_model(WorkerType::Geometry, &selected).await.unwrap();
        assert_eq!(status.model_name, "wushuang98/Direct3D-V3");
        assert_eq!(status.model_revision.as_deref(), Some("rev-test"));

        let lease = state.gpu_scheduler.try_acquire().unwrap().unwrap();
        let job = start_generation(
            &state,
            GenerateAssetRequest { asset_id: asset.id, images: vec![png()], seed: None },
        )
        .await
        .unwrap();
        SettingsRepository::set_setting(state.storage.as_ref(), "geometry_url", &selected)
            .await
            .unwrap();
        drop(lease);

        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        assert_eq!(original_submits.load(Ordering::SeqCst), 1);
        assert_eq!(selected_submits.load(Ordering::SeqCst), 0);
        assert_eq!(worker_bridge(&state).await.base_url(WorkerType::Geometry), selected);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_generation_creates_version_with_provenance() {
        let submits = Arc::new(AtomicUsize::new(0));
        let url = fake_geometry(Outcome::Completes, submits.clone()).await;
        let (state, asset, data_dir) = setup(&url).await;

        let job = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![png()],
                seed: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(job.asset_id, Some(asset.id));
        let generating = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        assert_eq!(generating.status, AssetStatus::Generating);

        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        assert_eq!(done.progress, 1.0);
        assert_eq!(done.worker_job_id.as_deref(), Some("w-1"));
        assert_eq!(submits.load(Ordering::SeqCst), 1);

        let asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        assert_eq!(asset.status, AssetStatus::Review);

        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        let v = &versions[0];
        assert_eq!(std::fs::read(&v.version.file_path).unwrap(), tiny_glb());
        // The raw Direct3D-V3 output is v1; the automatic repair is v2 and current
        #[cfg(unix)]
        {
            assert_eq!(versions.len(), 2);
            let repaired = &versions[1];
            assert_eq!(asset.current_version_id, Some(repaired.version.id));
            assert_eq!(repaired.version.source, VersionSource::Optimized);
            let pipeline = &repaired.provenance.as_ref().unwrap().processing_pipeline;
            assert!(pipeline.last().unwrap().starts_with("doctor.repair"), "{pipeline:?}");
            assert_eq!(repaired.provenance.as_ref().unwrap().seed, Some(7));
            // Both versions were inspected and the reports stored
            assert_eq!(versions[0].health_score, Some(100));
            assert_eq!(repaired.health_score, Some(100));
            let latest = doctor_service::latest_health_report(&state, asset.id).await.unwrap().unwrap();
            assert_eq!(latest.version_id, repaired.version.id);
        }
        let prov = v.provenance.as_ref().unwrap();
        assert_eq!(prov.seed, Some(7));
        assert_eq!(prov.model, "wushuang98/Direct3D-V3");
        assert_eq!(prov.model_version, "rev-test");
        assert_eq!(prov.generator, "direct3d-v3");
        assert_eq!(prov.generation_parameters["worker_parameters"]["resolution"], 512);
        assert!(std::path::Path::new(&prov.reference_images[0]).is_file());
        let refs = reference_service::list_references(&state, asset.id).await.unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].file_path, prov.reference_images[0]);
        assert_eq!(
            prov.generation_parameters["reference_ids"][0].as_str(),
            Some(refs[0].id.to_string().as_str())
        );
        assert!(prov.processing_pipeline.iter().any(|s| s.starts_with("doctor.inspect")));

        let timing_path = data_dir.join("runtime-timings").join(format!("{}.json", job.id));
        let started = Instant::now();
        let data = loop {
            match tokio::fs::read(&timing_path).await {
                Ok(data) => break data,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound && started.elapsed() < Duration::from_secs(2) => {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                Err(error) => panic!("runtime timing report: {error}"),
            }
        };
        let timing: serde_json::Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(timing["status"], "ready");
        assert_eq!(timing["stages_ms"]["geometry.vecshape_load"], 18);
        assert!(timing["stages_ms"]["worker_release"].is_u64());

        // The GPU was given back
        assert!(state.gpu_scheduler.try_acquire().unwrap().is_some());
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn cancel_stops_the_worker_job_without_a_live_runner() {
        let deletes = Arc::new(AtomicUsize::new(0));
        let url = crate::test_support::fake_route_server(Arc::new({
            let deletes = deletes.clone();
            move |request: &str| {
                if request.starts_with("DELETE /jobs/orphan ") {
                    deletes.fetch_add(1, Ordering::SeqCst);
                }
                (200, "application/json", br#"{"status":"cancelled"}"#.to_vec())
            }
        }))
        .await;
        let (state, asset, data_dir) = setup(&url).await;
        // A job left running by a process that has exited: no runner polls it.
        let job = Job {
            id: Uuid::new_v4(),
            project_id: asset.project_id,
            asset_id: Some(asset.id),
            job_type: JobType::Generate3D,
            status: JobStatus::GeneratingGeometry,
            progress: 0.4,
            error: None,
            created_at: Utc::now(),
            started_at: Some(Utc::now()),
            completed_at: None,
            worker_job_id: Some("orphan".into()),
            heartbeat_at: Some(Utc::now()),
        };
        JobRepository::save(state.storage.as_ref(), &job).await.unwrap();

        let cancelled = cancel_generation(&state, job.id).await.unwrap();
        assert_eq!(cancelled.status, JobStatus::Cancelled);
        let started = Instant::now();
        while deletes.load(Ordering::SeqCst) == 0 && started.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(deletes.load(Ordering::SeqCst), 1);
        // A 3D job first owns an image-worker id. Cancel that endpoint with its raw id.
        let image_deletes = Arc::new(AtomicUsize::new(0));
        let captured = image_deletes.clone();
        let image_url = crate::test_support::fake_route_server(Arc::new(move |request: &str| {
            if request.starts_with("DELETE /jobs/relief ") {
                captured.fetch_add(1, Ordering::SeqCst);
            }
            (200, "application/json", br#"{"status":"cancelled"}"#.to_vec())
        })).await;
        SettingsRepository::set_setting(state.storage.as_ref(), "image_gen_url", &image_url).await.unwrap();
        let editing = Job { id: Uuid::new_v4(), worker_job_id: Some("image:relief".into()), ..job };
        JobRepository::save(state.storage.as_ref(), &editing).await.unwrap();
        assert_eq!(cancel_generation(&state, editing.id).await.unwrap().status, JobStatus::Cancelled);
        tokio::time::timeout(Duration::from_secs(5), async {
            while image_deletes.load(Ordering::SeqCst) == 0 { tokio::time::sleep(Duration::from_millis(20)).await; }
        }).await.unwrap();
        assert_eq!(image_deletes.load(Ordering::SeqCst), 1);
        assert_eq!(deletes.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_worker_failure_fails_job_and_restores_asset() {
        let url = fake_geometry(Outcome::Fails, Arc::new(AtomicUsize::new(0))).await;
        let (state, asset, data_dir) = setup(&url).await;
        let job = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![png()],
                seed: Some(3),
            },
        )
        .await
        .unwrap();

        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Failed);
        assert!(done.error.as_deref().unwrap().contains("CUDA_OOM"));
        // The uploaded image stays as an approved reference, so the asset is ready to retry
        let asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        assert_eq!(asset.status, AssetStatus::ReadyToGenerate);
        assert!(asset_service::list_asset_versions(&state, asset.id).await.unwrap().is_empty());
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_unreachable_worker_fails_with_instructions() {
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        let job = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![png()],
                seed: None,
            },
        )
        .await
        .unwrap();
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Failed);
        assert!(done.error.as_deref().unwrap().contains("not reachable"), "{:?}", done.error);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_requires_reference_image_and_single_active_job() {
        let submits = Arc::new(AtomicUsize::new(0));
        let url = fake_geometry(Outcome::Completes, submits.clone()).await;
        let (state, asset, data_dir) = setup(&url).await;

        let err = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![],
                seed: None,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("no approved reference image"), "{err}");

        // Two callers on the same asset must reserve only one job and register only one upload.
        let lease = state.gpu_scheduler.try_acquire().unwrap().unwrap();
        let req = GenerateAssetRequest { asset_id: asset.id, images: vec![png()], seed: None };
        let (a, b) = tokio::join!(start_generation(&state, req.clone()), start_generation(&state, req));
        let (first, error) = match (a, b) {
            (Ok(first), Err(error)) | (Err(error), Ok(first)) => (first, error),
            other => panic!("expected exactly one accepted submission: {other:?}"),
        };
        assert!(error.to_string().contains("already has a generation"));
        assert_eq!(reference_service::list_references_raw(&state, asset.id).await.unwrap().len(), 1);

        // Cancel while waiting for the GPU: nothing reaches the worker, asset is restored
        cancel_generation(&state, first.id).await.unwrap();
        tokio::time::sleep(Duration::from_millis(2500)).await;
        drop(lease);
        let done = wait_terminal(&state, first.id).await;
        assert_eq!(done.status, JobStatus::Cancelled);
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(submits.load(Ordering::SeqCst), 0);
        let asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        assert_eq!(asset.status, AssetStatus::ReadyToGenerate);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn clay_requires_an_explicit_worker_capability_and_restores_the_asset() {
        let submits = Arc::new(AtomicUsize::new(0));
        let url = fake_geometry(Outcome::Completes, submits.clone()).await;
        let (state, asset, data_dir) = setup(&url).await;
        let job = start_generation_with_surface(&state, GenerateAssetRequest {
            asset_id: asset.id, images: vec![png()], seed: Some(0),
        }, GeometryMode::Single, None, SurfaceReference::FluxWhiteClay).await.unwrap();
        let failure = wait_terminal(&state, job.id).await;
        assert_eq!(failure.status, JobStatus::Failed);
        assert!(failure.error.unwrap().contains("white-clay"));
        assert_eq!(submits.load(Ordering::SeqCst), 0);
        assert_eq!(AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap().status, AssetStatus::ReadyToGenerate);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_without_images_uses_approved_references() {
        let submits = Arc::new(AtomicUsize::new(0));
        let url = fake_geometry(Outcome::Completes, submits.clone()).await;
        let (state, asset, data_dir) = setup(&url).await;
        let uploaded = reference_service::add_uploaded_references(&state, &asset, &[png()])
            .await
            .unwrap();

        let job = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![],
                seed: None,
            },
        )
        .await
        .unwrap();
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        assert_eq!(submits.load(Ordering::SeqCst), 1);

        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        let prov = versions[0].provenance.as_ref().unwrap();
        assert_eq!(prov.reference_images, vec![uploaded[0].file_path.clone()]);
        let asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        assert_eq!(asset.status, AssetStatus::Review);
        // No new reference was created for this run
        assert_eq!(reference_service::list_references(&state, asset.id).await.unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_provenance_records_spec_revision() {
        let url = fake_geometry(Outcome::Completes, Arc::new(AtomicUsize::new(0))).await;
        let (state, asset, data_dir) = setup(&url).await;
        let spec = crate::services::reference_service::tests_support_spec(asset.id);
        AssetSpecRepository::save_spec(state.storage.as_ref(), &spec).await.unwrap();
        AssetSpecRepository::save_spec(state.storage.as_ref(), &spec).await.unwrap();
        let job = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![png()],
                seed: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(wait_terminal(&state, job.id).await.status, JobStatus::Ready);
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        let prov = versions[0].provenance.as_ref().unwrap();
        assert_eq!(prov.asset_spec_version, 2);
        assert_eq!(prov.prompt, spec.description);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_auto_repair_can_be_turned_off() {
        let url = fake_geometry(Outcome::Completes, Arc::new(AtomicUsize::new(0))).await;
        let (state, asset, data_dir) = setup(&url).await;
        SettingsRepository::set_setting(state.storage.as_ref(), "auto_repair", "false")
            .await
            .unwrap();
        let job = start_generation(
            &state,
            GenerateAssetRequest {
                asset_id: asset.id,
                images: vec![png()],
                seed: None,
            },
        )
        .await
        .unwrap();
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        assert_eq!(versions.len(), 1);
        let pipeline = &versions[0].provenance.as_ref().unwrap().processing_pipeline;
        assert!(!pipeline.iter().any(|s| s.starts_with("doctor.repair")), "{pipeline:?}");
        let _ = std::fs::remove_dir_all(data_dir);
    }
}
