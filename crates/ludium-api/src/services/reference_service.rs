//! Reference images for image-to-3D (PRD §17: Asset Spec -> reference -> approve -> 3D).
//!
//! `start_reference_generation` creates a `GenerateReference` job: a background runner waits
//! for the GPU, unloads the LLM, asks the image worker for a batch of candidates compiled from
//! the asset spec and Art Style Guide, and stores them as `Candidate` references. A person or
//! agent then approves one (the asset moves to `ReadyToGenerate`) and `asset.generate` uses the
//! approved references. Uploaded images are stored as approved references right away.

use crate::AppState;
use crate::providers::{DockerBridge, ImageGenerateRequest, WorkerType, http_endpoint};
use crate::services::generation_service::{
    self, RunError, ReferenceImage, finish_job, heartbeat, is_cancelled, set_asset_status,
    update_job, wait_for_gpu, with_configured_workers,
};
use crate::services::{planner_service, style_service};
use chrono::Utc;
use ludium_core::{
    domain::{
        asset::{Asset, AssetStatus},
        asset_version::VersionSource,
        asset_spec::{AssetSpec, GenerationMode, GeometrySpec, GeometryTarget, TextureSpec, VisualSpec},
        job::{Job, JobStatus, JobType},
        reference::{AssetReference, ReferenceSource, ReferenceStatus, ReferenceView},
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetSpecRepository, AssetVersionRepository, JobRepository, ProvenanceRepository,
        ReferenceRepository, SettingsRepository,
    },
};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use uuid::Uuid;
use super::{gpu_runtime, runtime_timing::{RuntimeTiming, record_elapsed}};

pub const DEFAULT_REFERENCE_COUNT: u32 = 4;
pub const MAX_REFERENCE_COUNT: u32 = 4;
const POLL_INTERVAL: Duration = Duration::from_secs(2);
const MAX_GENERATION_TIME: Duration = Duration::from_secs(20 * 60);
const VIEW_IMAGE_LIMIT: u64 = 20 * 1024 * 1024;
const VIEW_PROMPT_LIMIT: usize = 1000;
const GUIDE_MESH_LIMIT: u64 = 32 * 1024 * 1024;
const VIEW_ANCHOR_PREFIX: &str = "Six views conditioned on reference ";

struct ViewReplacement {
    view: ReferenceView,
    target: Box<AssetReference>,
    edit_prompts: Option<ReferencePrompts>,
}

enum ImageRequest {
    Candidates { prompts: ReferencePrompts, count: u32 },
    Views {
        anchor_id: Uuid,
        image: Vec<u8>,
        replacement: Option<ViewReplacement>,
    },
}

#[derive(Debug, Clone)]
pub struct GenerateReferencesRequest {
    pub asset_id: Uuid,
    /// Candidates to generate (default 4)
    pub count: Option<u32>,
    pub seed: Option<i64>,
    /// Replaces the prompt compiled from the asset spec and Art Style Guide
    pub prompt: Option<String>,
    pub negative_prompt: Option<String>,
}

/// Prompts for generating a concept or applying edits to a view.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReferencePrompts {
    pub prompt: String,
    pub negative_prompt: String,
}

/// Prompts compiled from the asset's spec (or its name, without one) and the Art Style Guide.
pub async fn reference_prompts(state: &AppState, asset: &Asset) -> Result<ReferencePrompts> {
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset.id)
        .await?
        .unwrap_or_else(|| spec_from_name(asset));
    let style = style_service::get_style(state, asset.project_id).await?;
    let compiled =
        planner_service::compile_prompt(&spec, &style, planner_service::PromptTarget::ReferenceImage);
    Ok(ReferencePrompts {
        prompt: compiled.reference_image_prompt,
        negative_prompt: compiled.negative_prompt,
    })
}

/// A minimal spec for tests of other modules.
#[cfg(test)]
pub(crate) fn tests_support_spec(asset_id: Uuid) -> AssetSpec {
    let mut spec = spec_from_name_parts(asset_id, "A sturdy oak barrel with iron bands", "");
    spec.id = Uuid::new_v4();
    spec
}

fn spec_from_name(asset: &Asset) -> AssetSpec {
    spec_from_name_parts(asset.id, &asset.name, &asset.style)
}

fn spec_from_name_parts(asset_id: Uuid, description: &str, style: &str) -> AssetSpec {
    AssetSpec {
        id: Uuid::nil(),
        asset_id,
        description: description.to_string(),
        visual: VisualSpec {
            style: style.to_string(),
            references: vec![],
        },
        geometry: GeometrySpec {
            target: GeometryTarget::GameReady,
            max_triangles: None,
            manifold_preferred: true,
        },
        dimensions: None,
        textures: TextureSpec {
            resolution: 1024,
            pbr: true,
        },
        engine_targets: vec![],
        preferred_generation_mode: GenerationMode::ImageTo3D,
        reference_image_ids: vec![],
    }
}

/// Validates the request, creates the job and starts the runner in the background.
pub async fn start_reference_generation(
    state: &AppState,
    req: GenerateReferencesRequest,
) -> Result<Job> {
    let count = req.count.unwrap_or(DEFAULT_REFERENCE_COUNT);
    if count == 0 || count > MAX_REFERENCE_COUNT {
        return Err(LudiumError::ValidationError(format!(
            "Generate between 1 and {MAX_REFERENCE_COUNT} reference images per job"
        )));
    }
    let asset = AssetRepository::get(state.storage.as_ref(), req.asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", req.asset_id)))?;

    let compiled = reference_prompts(state, &asset).await?;
    let prompts = ReferencePrompts {
        prompt: req.prompt.filter(|p| !p.trim().is_empty()).unwrap_or(compiled.prompt),
        negative_prompt: req.negative_prompt.unwrap_or(compiled.negative_prompt),
    };
    queue_reference_job(state, asset, ImageRequest::Candidates { prompts, count }, req.seed).await
}

/// Uses one existing reference as visual conditioning for all six cameras.
pub async fn start_reference_views(
    state: &AppState,
    asset_id: Uuid,
    reference_id: Uuid,
    seed: Option<i64>,
) -> Result<Job> {
    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let anchor = get_reference(state, reference_id).await?;
    if anchor.asset_id != asset.id || anchor.project_id != asset.project_id
        || anchor.status == ReferenceStatus::Rejected || anchor.view.is_some()
    {
        return Err(LudiumError::ValidationError(
            "Choose a single reference image belonging to this asset as the source for six views".into(),
        ));
    }
    let image = read_view_anchor(&anchor).await?;
    queue_reference_job(state, asset, ImageRequest::Views {
        anchor_id: anchor.id, image, replacement: None,
    }, seed).await
}

/// Regenerates one view from its concept, or edits the current image when prompted.
pub async fn start_reference_view_regeneration(
    state: &AppState,
    asset_id: Uuid,
    reference_id: Uuid,
    edit_prompts: Option<ReferencePrompts>,
) -> Result<Job> {
    let edit_prompts = edit_prompts
        .map(|prompts| ReferencePrompts {
            prompt: prompts.prompt.trim().to_owned(),
            negative_prompt: prompts.negative_prompt.trim().to_owned(),
        })
        .filter(|prompts| !prompts.prompt.is_empty() || !prompts.negative_prompt.is_empty());
    if let Some(prompts) = &edit_prompts
        && (prompts.prompt.chars().count() > VIEW_PROMPT_LIMIT
            || prompts.negative_prompt.chars().count() > VIEW_PROMPT_LIMIT)
    {
        return Err(LudiumError::ValidationError(format!(
            "Each view prompt must be at most {VIEW_PROMPT_LIMIT} characters"
        )));
    }

    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let target = get_reference(state, reference_id).await?;
    let (Some(view), Some(set_id)) = (target.view, target.job_id) else {
        return Err(LudiumError::ValidationError("Choose a camera view from a generated set".into()));
    };
    if target.asset_id != asset.id || target.project_id != asset.project_id {
        return Err(LudiumError::ValidationError("This camera view belongs to another asset".into()));
    }

    let original_anchor = target.prompt.strip_prefix(VIEW_ANCHOR_PREFIX)
        .and_then(|description| description.lines().next())
        .and_then(|id| Uuid::parse_str(id).ok());
    let (anchor_id, image) = if edit_prompts.is_some() {
        if !Path::new(&target.file_path).is_file() {
            return Err(LudiumError::NotFound(format!(
                "The current {view} image is missing. Regenerate the standard view first."
            )));
        }
        (original_anchor.unwrap_or(target.id), read_view_anchor(&target).await?)
    } else {
        let references = list_references(state, asset.id).await?;
        let anchor = references.iter().find(|reference| {
            Some(reference.id) == original_anchor
                && reference.view.is_none()
                && Path::new(&reference.file_path).is_file()
        }).or_else(|| references.iter().find(|reference| {
            reference.job_id == Some(set_id)
                && reference.view == Some(ReferenceView::Front)
                && Path::new(&reference.file_path).is_file()
        })).ok_or_else(|| LudiumError::NotFound("The original concept and front view are unavailable".into()))?;
        (anchor.id, read_view_anchor(anchor).await?)
    };
    queue_reference_job(
        state,
        asset,
        ImageRequest::Views {
            anchor_id,
            image,
            replacement: Some(ViewReplacement { view, target: Box::new(target), edit_prompts }),
        },
        None,
    ).await
}

async fn read_view_anchor(anchor: &AssetReference) -> Result<Vec<u8>> {
    let len = tokio::fs::metadata(&anchor.file_path).await?.len();
    if !(1..=VIEW_IMAGE_LIMIT).contains(&len) {
        return Err(LudiumError::ValidationError("The source image must be between 1 byte and 20 MiB".into()));
    }
    Ok(tokio::fs::read(&anchor.file_path).await?)
}

async fn queue_reference_job(
    state: &AppState,
    asset: Asset,
    request: ImageRequest,
    seed: Option<i64>,
) -> Result<Job> {
    let jobs = generation_service::list_jobs_checked(state, asset.project_id).await?;
    if let Some(active) = jobs.iter().find(|j| {
        j.asset_id == Some(asset.id)
            && j.job_type == JobType::GenerateReference
            && !j.status.is_terminal()
    }) {
        return Err(LudiumError::InvalidState(format!(
            "Asset '{}' already has reference images being generated (job {})",
            asset.name, active.id
        )));
    }

    let mut runner_state = with_configured_workers(state).await;
    if let ImageRequest::Views { replacement, .. } = &request
        && replacement.as_ref().is_none_or(|view| view.edit_prompts.is_none())
    {
        let endpoint = SettingsRepository::get_setting(state.storage.as_ref(), "multi_view_url").await?;
        if let Some(endpoint) = endpoint.filter(|url| !url.trim().is_empty()) {
            let mut config = runner_state.docker_bridge.config.clone();
            config.image_gen_url = http_endpoint(&endpoint)?.as_str().trim_end_matches('/').to_owned();
            runner_state.docker_bridge = std::sync::Arc::new(DockerBridge::new(config));
        }
    }
    let now = Utc::now();
    let job = Job {
        id: Uuid::new_v4(),
        project_id: asset.project_id,
        asset_id: Some(asset.id),
        job_type: JobType::GenerateReference,
        status: JobStatus::Queued,
        progress: 0.0,
        error: None,
        created_at: now,
        started_at: None,
        completed_at: None,
        worker_job_id: None,
        heartbeat_at: Some(now),
    };
    JobRepository::save(state.storage.as_ref(), &job).await?;

    let job_id = job.id;
    tokio::spawn(async move {
        let operation = match &request {
            ImageRequest::Candidates { .. } => "image",
            ImageRequest::Views { replacement: None, .. } => "image_views",
            ImageRequest::Views { .. } => "image_view_retry",
        };
        let timing = RuntimeTiming::new(job_id, operation);
        let outcome = timing.scope(drive_reference_job(&runner_state, job_id, &asset, request, seed)).await;
        timing.finish(&runner_state.data_dir, outcome.as_ref().map_or_else(RunError::timing_status, |_| "ready")).await;
        let (status, error) = match outcome {
            Ok(()) => return,
            Err(RunError::Cancelled) => (JobStatus::Cancelled, "Cancelled by user".to_string()),
            Err(RunError::Failed(msg)) => (JobStatus::Failed, msg),
        };
        tracing::warn!("Reference job {job_id} ended as {status}: {error}");
        if let Err(e) = finish_job(&runner_state, job_id, status, Some(error)).await {
            tracing::error!("Failed to record outcome of job {job_id}: {e}");
        }
    });

    Ok(job)
}

struct ImageWorkerOutput {
    images: Vec<Vec<u8>>,
    seeds: Vec<i64>,
    model: String,
    model_revision: String,
    views: Vec<ReferenceView>,
    guided: bool,
}

async fn drive_reference_job(
    state: &AppState,
    job_id: Uuid,
    asset: &Asset,
    request: ImageRequest,
    seed: Option<i64>,
) -> std::result::Result<(), RunError> {
    // 1. Wait for the GPU, then run the image model exclusively (the LLM is unloaded meanwhile)
    let lease = wait_for_gpu(state, job_id).await?;
    let released_previous = gpu_runtime::prepare_generation(state).await?;
    let required_mb = state.gpu_scheduler.config().await.default_image_vram_mb;
    let (mut prompt, negative_prompt, replacement) = match &request {
        ImageRequest::Candidates { prompts, .. } => (prompts.prompt.clone(), prompts.negative_prompt.clone(), None),
        ImageRequest::Views { anchor_id, replacement, .. } => {
            let mut prompt = format!("{VIEW_ANCHOR_PREFIX}{anchor_id}");
            let mut negative_prompt = String::new();
            if let Some(edits) = replacement.as_ref().and_then(|view| view.edit_prompts.as_ref()) {
                prompt.push_str("\nFLUX edit of the previous view image.");
                if !edits.prompt.is_empty() {
                    prompt.push('\n');
                    prompt.push_str(&edits.prompt);
                }
                negative_prompt.clone_from(&edits.negative_prompt);
            }
            (prompt, negative_prompt, replacement.as_ref().map(|view| view.target.clone()))
        }
    };
    let worker_result = state
        .gpu_scheduler
        .run_exclusive_gpu(&lease, required_mb, released_previous, async {
            Ok(run_on_image_worker(state, job_id, asset, request, seed).await)
        })
        .await;
    drop(lease);
    let output = worker_result??;
    let postprocess = Instant::now();
    if output.guided {
        prompt.push_str("\nOrthographic cameras follow one geometry guide. FLUX refines the material colors.");
    }

    // 2. Store the candidates in the project's references folder
    heartbeat(state, job_id, JobStatus::Processing, 0.95).await?;
    let dir = references_dir(state, asset);
    tokio::fs::create_dir_all(&dir).await.map_err(LudiumError::from)?;
    let mut references = Vec::with_capacity(output.images.len());
    for (i, bytes) in output.images.iter().enumerate() {
        let view = output.views.get(i).copied();
        let suffix = view.map_or_else(|| (i + 1).to_string(), |view| view.to_string());
        let path = dir.join(format!("gen_{}_{suffix}.png", job_id.simple()));
        if let Err(error) = tokio::fs::write(&path, bytes).await {
            unlink_references(&references).await;
            let _ = tokio::fs::remove_file(&path).await;
            return Err(LudiumError::from(error).into());
        }
        references.push(AssetReference {
            id: Uuid::new_v4(),
            asset_id: asset.id,
            project_id: asset.project_id,
            file_path: path.to_string_lossy().into_owned(),
            source: ReferenceSource::Generated,
            status: ReferenceStatus::Candidate,
            prompt: prompt.clone(),
            negative_prompt: negative_prompt.clone(),
            seed: output.seeds.get(i).copied(),
            model: output.model.clone(),
            model_version: output.model_revision.clone(),
            job_id: Some(job_id),
            view,
            created_at: Utc::now(),
        });
    }
    if let Some(target) = replacement {
        let updated = &mut references[0];
        updated.id = target.id;
        // Keep the previous file available to any 3D job that already took a snapshot.
        let outcome = ReferenceRepository::replace_reference_view(
            state.storage.as_ref(), &target.file_path, updated, job_id,
        ).await;
        if !matches!(outcome, Ok(true)) {
            unlink_references(&references).await;
            outcome?;
            return if is_cancelled(state, job_id).await? {
                Err(RunError::Cancelled)
            } else {
                Err(RunError::Failed("The view changed while it was being regenerated".into()))
            };
        }
    } else if !output.views.is_empty() {
        if let Err(error) = ReferenceRepository::save_reference_set(state.storage.as_ref(), &references).await {
            unlink_references(&references).await;
            return Err(error.into());
        }
    } else {
        for reference in references {
            ReferenceRepository::save_reference(state.storage.as_ref(), &reference).await?;
        }
    }

    super::generation_service::finish_ready(state, job_id).await?;
    record_elapsed("postprocess", postprocess);
    Ok(())
}

async fn unlink_references(references: &[AssetReference]) {
    for reference in references {
        let _ = tokio::fs::remove_file(&reference.file_path).await;
    }
}

async fn render_camera_guides(
    state: &AppState,
    job_id: Uuid,
    asset: &Asset,
    anchor_id: Uuid,
    set_id: Uuid,
    image: Vec<u8>,
    seed: Option<i64>,
) -> std::result::Result<Vec<u8>, RunError> {
    // Keep the original pose and geometry when editing an individual view later.
    let guide_dir = references_dir(state, asset).join("camera-guides");
    let cached = guide_dir.join(format!("{set_id}.zip"));
    match tokio::fs::read(&cached).await {
        Ok(bundle) => return Ok(bundle),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(LudiumError::from(error).into()),
    }

    let versions = AssetVersionRepository::list_for_asset(state.storage.as_ref(), asset.id).await?;
    let provenance = ProvenanceRepository::list_for_asset(state.storage.as_ref(), asset.id).await?;
    let reference_id = anchor_id.to_string();
    let matching_mesh = versions.iter().rev().find(|version| {
        version.file_format.eq_ignore_ascii_case("glb")
            && matches!(version.source, VersionSource::Generated | VersionSource::Regenerated)
            && provenance.get(&version.id).is_some_and(|record| {
                record.generation_parameters["reference_ids"].as_array().is_some_and(|ids| {
                    ids.iter().any(|id| id.as_str() == Some(reference_id.as_str()))
                })
            })
    });
    let mesh = match matching_mesh {
        Some(version) if std::fs::metadata(&version.file_path)
            .is_ok_and(|file| file.is_file() && file.len() <= GUIDE_MESH_LIMIT) => {
            tokio::fs::read(&version.file_path).await.map_err(LudiumError::from)?
        }
        _ => generation_service::coarse_view_mesh(state, job_id, image.clone(), seed).await?,
    };
    heartbeat(state, job_id, JobStatus::Processing, 0.39).await?;
    let bundle = state.docker_bridge.geometry_render_view_guides(mesh, image).await?;
    tokio::fs::create_dir_all(&guide_dir).await.map_err(LudiumError::from)?;
    let temporary = guide_dir.join(format!(".{job_id}.partial"));
    if let Err(error) = async {
        tokio::fs::write(&temporary, &bundle).await?;
        tokio::fs::rename(&temporary, &cached).await
    }.await {
        let _ = tokio::fs::remove_file(&temporary).await;
        return Err(LudiumError::from(error).into());
    }
    Ok(bundle)
}

async fn run_on_image_worker(
    state: &AppState,
    job_id: Uuid,
    asset: &Asset,
    request: ImageRequest,
    seed: Option<i64>,
) -> std::result::Result<ImageWorkerOutput, RunError> {
    let bridge = &state.docker_bridge;
    let worker_url = bridge.config.image_gen_url.clone();
    let views_requested = matches!(request, ImageRequest::Views { .. });
    let (selected_view, wants_edit) = match &request {
        ImageRequest::Views { replacement: Some(replacement), .. } => {
            (Some(replacement.view), replacement.edit_prompts.is_some())
        }
        _ => (None, false),
    };
    let worker = if views_requested { "Six-view worker" } else { "Image worker" };
    let started = Instant::now();
    let worker_status = bridge
        .get_worker_status(WorkerType::ImageGen)
        .await
        .map_err(|e| {
            RunError::Failed(format!(
                "{worker} is not reachable at {worker_url} ({e}). Start the local FLUX worker with \
                 docker compose -f docker/docker-compose.yml up -d flux2_klein"
            ))
        })?;
    record_elapsed("image.status_request", started);

    if is_cancelled(state, job_id).await? {
        return Err(RunError::Cancelled);
    }
    if wants_edit && worker_status["supports_view_edits"].as_bool() != Some(true) {
        return Err(RunError::Failed(
            "Editing a view with prompts requires an updated FLUX.2 Klein reference image worker".into(),
        ));
    }
    let guided = views_requested && !wants_edit
        && worker_status["supports_guided_views"].as_bool() == Some(true);
    let start_progress = if guided { 0.42 } else { 0.05 };
    enum Submission {
        Candidates(ImageGenerateRequest),
        Views(Vec<u8>),
        EditView { image: Vec<u8>, view: ReferenceView, prompts: ReferencePrompts },
    }
    let submission = match request {
        ImageRequest::Candidates { prompts, count } => Submission::Candidates(ImageGenerateRequest {
                prompt: prompts.prompt,
                negative_prompt: prompts.negative_prompt,
                num_images: count,
                seed,
                width: None,
                height: None,
                num_steps: None,
                guidance_scale: None,
            }),
        ImageRequest::Views {
            image,
            replacement: Some(ViewReplacement { view, edit_prompts: Some(prompts), .. }),
            ..
        } => Submission::EditView { image, view, prompts },
        ImageRequest::Views { anchor_id, image, replacement } => {
            let payload = if guided {
                let started = Instant::now();
                let set_id = replacement.as_ref().and_then(|view| view.target.job_id).unwrap_or(job_id);
                let result = render_camera_guides(state, job_id, asset, anchor_id, set_id, image, seed).await;
                record_elapsed("camera_guides", started);
                result?
            } else {
                image
            };
            if is_cancelled(state, job_id).await? {
                return Err(RunError::Cancelled);
            }
            Submission::Views(payload)
        }
    };

    gpu_runtime::run_worker(state, WorkerType::ImageGen, async {
        let dispatched = Instant::now();
        let submitted = match submission {
            Submission::Candidates(request) => bridge.image_generate(&request).await?,
            Submission::Views(payload) => bridge.image_generate_views(payload, seed, selected_view, guided).await?,
            Submission::EditView { image, view, prompts } => {
                bridge.image_edit_view(image, view, prompts.prompt, prompts.negative_prompt).await?
            }
        };
        record_elapsed("image.submit", dispatched);
        let worker_job_id = submitted.job_id.clone();
        update_job(state, job_id, |job| {
            job.worker_job_id = Some(worker_job_id.clone());
        })
        .await?;

        let started = Instant::now();
        let finished = loop {
            if is_cancelled(state, job_id).await? {
                let _ = bridge.cancel_job(WorkerType::ImageGen, &worker_job_id).await;
                return Err(RunError::Cancelled);
            }
            if started.elapsed() > MAX_GENERATION_TIME {
                let _ = bridge.cancel_job(WorkerType::ImageGen, &worker_job_id).await;
                return Err(RunError::Failed(format!(
                    "Reference generation exceeded {} minutes",
                    MAX_GENERATION_TIME.as_secs() / 60
                )));
            }
            let w = bridge
                .get_job_status(WorkerType::ImageGen, &worker_job_id)
                .await?;
            if matches!(w.status.as_str(), "completed" | "cancelled" | "failed") {
                record_elapsed("image.worker_wait", started);
                if let Some(timing) = RuntimeTiming::current() {
                    timing.record_worker("image", dispatched, &w.timings_ms);
                    timing.detail("image.result_count", w.result_count.to_string());
                    if let Some(runtime) = w.generation_parameters["runtime"].as_str() {
                        timing.detail("image.runtime", runtime);
                    }
                    if let Some(seed) = w.seeds.first() {
                        timing.detail("image.seed", seed.to_string());
                    }
                    if let Some(model) = w.model_name.as_ref().or(submitted.model_name.as_ref()) {
                        timing.detail("image.model", model);
                    }
                    if let Some(revision) = w.model_revision.as_ref().or(submitted.model_revision.as_ref()) {
                        timing.detail("image.revision", revision);
                    }
                }
            }
            match w.status.as_str() {
                "queued" => heartbeat(state, job_id, JobStatus::Queued, if guided { start_progress } else { 0.02 }).await?,
                "downloading_model" => {
                    heartbeat(state, job_id, JobStatus::DownloadingModel, start_progress).await?
                }
                "running" => {
                    heartbeat(
                        state,
                        job_id,
                        JobStatus::GeneratingReference,
                        start_progress + w.progress.clamp(0.0, 1.0) * (0.90 - start_progress),
                    )
                    .await?
                }
                "completed" => break w,
                "cancelled" => return Err(RunError::Cancelled),
                "failed" => {
                    return Err(RunError::Failed(format!(
                        "Image generation failed: {}",
                        w.error.unwrap_or_else(|| "unknown error".into())
                    )));
                }
                other => {
                    return Err(RunError::Failed(format!(
                        "Image worker reported unknown job status '{other}'"
                    )));
                }
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        };

        if wants_edit && finished.generation_parameters["view_edit"].as_bool() != Some(true) {
            return Err(RunError::Failed("The image worker did not apply the requested view edit".into()));
        }
        if guided && finished.generation_parameters["camera_guides"].as_str() != Some("orthographic_mesh") {
            return Err(RunError::Failed("The image worker did not use the requested camera guides".into()));
        }
        if finished.result_count == 0 {
            return Err(RunError::Failed("Image worker completed without images".into()));
        }
        let full_set = finished.result_count as usize == ReferenceView::ORDER.len()
            && is_complete_view_list(&finished.views);
        let indices = if let Some(view) = selected_view {
            if finished.result_count == 1 && finished.views == [view] {
                0..1
            } else if full_set && !wants_edit {
                // Older workers ignore the view query parameter and return all six cameras.
                let index = finished.views.iter().position(|label| *label == view)
                    .expect("complete view set") as u32;
                index..index + 1
            } else {
                return Err(RunError::Failed(format!("The worker did not return the requested {view} view")));
            }
        } else if views_requested && !full_set {
            return Err(RunError::Failed(
                "The six-view worker must return front, back, left, right, top and bottom exactly once".into(),
            ));
        } else {
            0..finished.result_count
        };
        let mut images = Vec::with_capacity(indices.len());
        let mut seeds = Vec::with_capacity(indices.len());
        let mut views = Vec::with_capacity(indices.len());
        let started = Instant::now();
        for index in indices {
            let bytes = bridge.download_image_result(&worker_job_id, index).await?;
            if !bytes.starts_with(b"\x89PNG") {
                return Err(RunError::Failed(format!(
                    "Image worker returned a file that is not a PNG (image {})",
                    index + 1
                )));
            }
            images.push(bytes);
            if let Some(seed) = finished.seeds.get(index as usize) {
                seeds.push(*seed);
            }
            if views_requested {
                views.push(finished.views[index as usize]);
            }
        }
        record_elapsed("image.download", started);
        Ok(ImageWorkerOutput {
            images,
            seeds,
            model: finished.model_name.unwrap_or_else(|| "unknown".into()),
            model_revision: finished.model_revision.unwrap_or_else(|| "unknown".into()),
            views,
            guided,
        })
    })
    .await
}

fn is_complete_view_list(views: &[ReferenceView]) -> bool {
    views.len() == ReferenceView::ORDER.len()
        && ReferenceView::ORDER.iter().all(|role| views.contains(role))
}

// ---------------- Review ----------------

pub async fn list_references(state: &AppState, asset_id: Uuid) -> Result<Vec<AssetReference>> {
    ReferenceRepository::list_references_for_asset(state.storage.as_ref(), asset_id).await
}

/// Number of approved images still on disk. Unlike [`approved_references`], an incomplete
/// six-view set does not fail, so status bookkeeping and listings keep working.
pub async fn approved_image_count(state: &AppState, asset_id: Uuid) -> Result<usize> {
    Ok(list_references(state, asset_id)
        .await?
        .iter()
        .filter(|r| r.status == ReferenceStatus::Approved && Path::new(&r.file_path).is_file())
        .count())
}

/// Lists usable approved references for status checks and reference-set management.
pub async fn approved_references(state: &AppState, asset_id: Uuid) -> Result<Vec<AssetReference>> {
    let approved: Vec<_> = list_references(state, asset_id)
        .await?
        .into_iter()
        .filter(|r| r.status == ReferenceStatus::Approved)
        .collect();
    if let Some(selected) = approved.iter().find(|reference| reference.view.is_some()) {
        let job_id = selected.job_id;
        let views: Vec<_> = approved.into_iter().filter(|reference| reference.view.is_some()).collect();
        if job_id.is_none() || views.iter().any(|reference| reference.job_id != job_id) {
            return Err(LudiumError::InvalidState("Select one complete set of six views for 3D generation".into()));
        }
        return ordered_view_set(views);
    }
    Ok(approved.into_iter().filter(|r| Path::new(&r.file_path).is_file()).collect())
}

/// Resolves the approved image used by the single-image 3D worker.
pub(crate) async fn geometry_reference(state: &AppState, asset_id: Uuid) -> Result<Option<AssetReference>> {
    let references = list_references(state, asset_id).await?;
    Ok(references.into_iter()
        .filter(|reference| reference.status == ReferenceStatus::Approved)
        .filter(|reference| matches!(reference.view, None | Some(ReferenceView::Front)))
        .filter(|reference| Path::new(&reference.file_path).is_file())
        .min_by_key(|reference| reference.view.is_none()))
}

fn ordered_view_set(mut views: Vec<AssetReference>) -> Result<Vec<AssetReference>> {
    let labels: Vec<_> = views.iter().filter_map(|reference| reference.view).collect();
    if !is_complete_view_list(&labels) || views.iter().any(|r| !Path::new(&r.file_path).is_file()) {
        return Err(LudiumError::ValidationError(
            "All six view images must be present. Generate or select a complete set".into(),
        ));
    }
    views.sort_by_key(|reference| ReferenceView::ORDER.iter().position(|view| Some(*view) == reference.view));
    Ok(views)
}

/// Approve one entire six-view set instead of mixing cameras from different generation jobs.
pub async fn approve_reference_views(state: &AppState, asset_id: Uuid, job_id: Uuid) -> Result<Vec<AssetReference>> {
    let views = list_references(state, asset_id).await?.into_iter()
        .filter(|reference| reference.job_id == Some(job_id) && reference.view.is_some())
        .collect();
    ordered_view_set(views)?;
    let approved = ReferenceRepository::approve_reference_set(state.storage.as_ref(), asset_id, job_id).await?;
    promote_asset(state, asset_id).await?;
    ordered_view_set(approved)
}

async fn get_reference(state: &AppState, id: Uuid) -> Result<AssetReference> {
    ReferenceRepository::get_reference(state.storage.as_ref(), id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Reference image {id} not found")))
}

/// Approves a reference for image-to-3D.
///
/// Generated candidates come from different seeds, so they show different designs: approving
/// one makes it the only approved reference (the others go back to candidates). Uploaded
/// references are views the user chose and stay approved together.
pub async fn approve_reference(state: &AppState, id: Uuid) -> Result<AssetReference> {
    let mut reference = get_reference(state, id).await?;
    if reference.view.is_some() {
        return Err(LudiumError::ValidationError("Approve this set as six views together".into()));
    }
    for mut other in list_references(state, reference.asset_id).await? {
        if other.id != id && other.status == ReferenceStatus::Approved
            && (reference.source == ReferenceSource::Generated || other.view.is_some())
        {
            other.status = ReferenceStatus::Candidate;
            ReferenceRepository::save_reference(state.storage.as_ref(), &other).await?;
        }
    }
    reference.status = ReferenceStatus::Approved;
    ReferenceRepository::save_reference(state.storage.as_ref(), &reference).await?;
    promote_asset(state, reference.asset_id).await?;
    Ok(reference)
}

pub async fn reject_reference(state: &AppState, id: Uuid) -> Result<AssetReference> {
    let mut reference = get_reference(state, id).await?;
    check_can_remove_reference(&reference)?;
    reference.status = ReferenceStatus::Rejected;
    ReferenceRepository::save_reference(state.storage.as_ref(), &reference).await?;
    demote_asset_if_unreferenced(state, reference.asset_id).await?;
    Ok(reference)
}

/// Removes the reference and its file. Versions generated from it keep their provenance
/// (which records the path), but the file is gone.
pub async fn delete_reference(state: &AppState, id: Uuid) -> Result<()> {
    let reference = get_reference(state, id).await?;
    check_can_remove_reference(&reference)?;
    ReferenceRepository::delete_reference(state.storage.as_ref(), id).await?;
    if let Err(e) = tokio::fs::remove_file(&reference.file_path).await
        && e.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!("Could not remove reference file {}: {e}", reference.file_path);
    }
    demote_asset_if_unreferenced(state, reference.asset_id).await
}

fn check_can_remove_reference(reference: &AssetReference) -> Result<()> {
    if reference.view.is_some() && reference.status == ReferenceStatus::Approved {
        return Err(LudiumError::InvalidState("Select another reference or set before removing an active view".into()));
    }
    Ok(())
}

/// Stores user-provided images as approved references of `asset`.
pub async fn add_uploaded_references(
    state: &AppState,
    asset: &Asset,
    images: &[ReferenceImage],
) -> Result<Vec<AssetReference>> {
    let dir = references_dir(state, asset);
    tokio::fs::create_dir_all(&dir).await?;
    let mut saved = Vec::with_capacity(images.len());
    for (i, img) in images.iter().enumerate() {
        if img.bytes.is_empty() {
            return Err(LudiumError::ValidationError(format!(
                "Reference image #{} is empty",
                i + 1
            )));
        }
        let ext = Path::new(&img.filename)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp"))
            .unwrap_or_else(|| "png".into());
        let id = Uuid::new_v4();
        let path = dir.join(format!("upload_{}.{ext}", id.simple()));
        tokio::fs::write(&path, &img.bytes).await?;
        let reference = AssetReference {
            id,
            asset_id: asset.id,
            project_id: asset.project_id,
            file_path: path.to_string_lossy().into_owned(),
            source: ReferenceSource::Uploaded,
            status: ReferenceStatus::Approved,
            prompt: String::new(),
            negative_prompt: String::new(),
            seed: None,
            model: String::new(),
            model_version: String::new(),
            job_id: None,
            view: None,
            created_at: Utc::now(),
        };
        ReferenceRepository::save_reference(state.storage.as_ref(), &reference).await?;
        saved.push(reference);
    }
    if !saved.is_empty() {
        promote_asset(state, asset.id).await?;
    }
    Ok(saved)
}

/// The image file of a reference with its MIME type.
pub async fn read_reference_image(state: &AppState, id: Uuid) -> Result<(Vec<u8>, &'static str)> {
    let reference = get_reference(state, id).await?;
    let bytes = tokio::fs::read(&reference.file_path).await.map_err(|e| {
        LudiumError::NotFound(format!("Reference file {} is missing: {e}", reference.file_path))
    })?;
    let mime = match Path::new(&reference.file_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        _ => "image/png",
    };
    Ok((bytes, mime))
}

fn references_dir(state: &AppState, asset: &Asset) -> PathBuf {
    state
        .project_dir(asset.project_id)
        .join("references")
        .join(asset.id.to_string())
}

/// An approved reference is all generation needs: Planned / NeedsSpec / SpecReady -> ReadyToGenerate.
async fn promote_asset(state: &AppState, asset_id: Uuid) -> Result<()> {
    if let Some(asset) = AssetRepository::get(state.storage.as_ref(), asset_id).await?
        && matches!(
            asset.status,
            AssetStatus::Planned | AssetStatus::NeedsSpec | AssetStatus::SpecReady
        )
    {
        set_asset_status(state, asset_id, AssetStatus::ReadyToGenerate).await?;
    }
    Ok(())
}

/// ReadyToGenerate without an approved reference falls back to SpecReady (or Planned).
async fn demote_asset_if_unreferenced(state: &AppState, asset_id: Uuid) -> Result<()> {
    let Some(asset) = AssetRepository::get(state.storage.as_ref(), asset_id).await? else {
        return Ok(());
    };
    if asset.status != AssetStatus::ReadyToGenerate
        || approved_image_count(state, asset_id).await? > 0
    {
        return Ok(());
    }
    let has_spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset_id)
        .await?
        .is_some();
    let status = if has_spec {
        AssetStatus::SpecReady
    } else {
        AssetStatus::Planned
    };
    set_asset_status(state, asset_id, status).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::{asset_service, gpu_scheduler::VramMetrics, project_service};
    use crate::test_support::{FakeResponse, fake_route_server};
    use ludium_core::domain::{
        asset::{AssetCategory, AssetType},
        project::{GameEngine, ProjectStage},
    };
    use ludium_core::storage::{repository::SettingsRepository, sqlite::SqliteStorage};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    enum Outcome {
        Completes,
        Fails,
    }

    /// Fake image worker; `submits` counts POST /generate calls
    async fn fake_image_worker(outcome: Outcome, submits: Arc<AtomicUsize>) -> String {
        let polls = Arc::new(AtomicUsize::new(0));
        fake_route_server(Arc::new(move |line: &str| -> FakeResponse {
            let json = "application/json";
            if line.starts_with("GET /status") {
                (200, json, br#"{"model_name":"sdxl-test","model_revision":"c0ffee","model_loaded":false}"#.to_vec())
            } else if line.starts_with("POST /model/unload") {
                (200, json, br#"{"model_loaded":false}"#.to_vec())
            } else if line.starts_with("POST /generate") {
                submits.fetch_add(1, Ordering::SeqCst);
                (200, json, br#"{"job_id":"img-1","status":"queued","progress":0.0,"seed":10,"seeds":[10,11]}"#.to_vec())
            } else if line.starts_with("GET /jobs/img-1/result/") {
                let index = line.split('/').nth(4).unwrap_or("0").split([' ', '\r', '\n']).next().unwrap_or("0").to_string();
                let mut png = b"\x89PNG-".to_vec();
                png.extend_from_slice(index.as_bytes());
                (200, "image/png", png)
            } else if line.starts_with("GET /jobs/img-1") {
                let n = polls.fetch_add(1, Ordering::SeqCst);
                let body = match (outcome, n) {
                    (_, 0) => r#"{"job_id":"img-1","status":"running","progress":0.5,"seeds":[10,11]}"#,
                    (Outcome::Completes, _) => r#"{"job_id":"img-1","status":"completed","progress":1.0,"seed":10,"seeds":[10,11],"result_count":2,"model_name":"sdxl-test","model_revision":"c0ffee"}"#,
                    (Outcome::Fails, _) => r#"{"job_id":"img-1","status":"failed","progress":0.3,"error":"CUDA_OOM: out of memory"}"#,
                };
                (200, json, body.as_bytes().to_vec())
            } else if line.starts_with("DELETE /jobs/") {
                (200, json, br#"{"status":"cancelled"}"#.to_vec())
            } else {
                (404, json, br#"{"detail":"not found"}"#.to_vec())
            }
        }))
        .await
    }

    async fn setup(image_url: &str) -> (AppState, Asset, PathBuf) {
        let data_dir = std::env::temp_dir().join(format!("ludium-ref-test-{}", Uuid::new_v4()));
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let mut state = AppState::new(Arc::new(storage)).with_data_dir(data_dir.clone());
        state.llm_provider = Arc::new(crate::providers::MockLLMProvider::default());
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
        SettingsRepository::set_setting(state.storage.as_ref(), "image_gen_url", image_url)
            .await
            .unwrap();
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

    async fn wait_terminal(state: &AppState, job_id: Uuid) -> Job {
        for _ in 0..200 {
            let job = JobRepository::get(state.storage.as_ref(), job_id).await.unwrap().unwrap();
            if job.status.is_terminal() {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("job {job_id} did not finish");
    }

    fn request(asset_id: Uuid) -> GenerateReferencesRequest {
        GenerateReferencesRequest {
            asset_id,
            count: Some(2),
            seed: Some(10),
            prompt: None,
            negative_prompt: None,
        }
    }

    async fn status_of(state: &AppState, id: Uuid) -> AssetStatus {
        AssetRepository::get(state.storage.as_ref(), id).await.unwrap().unwrap().status
    }

    #[tokio::test]
    async fn missing_view_file_does_not_block_reference_review() {
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        std::fs::create_dir_all(&data_dir).unwrap();
        let reference = |view: Option<ReferenceView>, job_id: Option<Uuid>, name: &str| {
            let path = data_dir.join(name);
            std::fs::write(&path, b"\x89PNG").unwrap();
            AssetReference {
                id: Uuid::new_v4(),
                asset_id: asset.id,
                project_id: asset.project_id,
                file_path: path.to_string_lossy().into_owned(),
                source: ReferenceSource::Generated,
                status: ReferenceStatus::Candidate,
                prompt: String::new(),
                negative_prompt: String::new(),
                seed: None,
                model: "flux-test".into(),
                model_version: "rev".into(),
                job_id,
                view,
                created_at: Utc::now(),
            }
        };
        let set_id = Uuid::new_v4();
        let views: Vec<_> = ReferenceView::ORDER
            .into_iter()
            .map(|view| reference(Some(view), Some(set_id), &format!("{view}.png")))
            .collect();
        ReferenceRepository::save_reference_set(state.storage.as_ref(), &views).await.unwrap();
        approve_reference_views(&state, asset.id, set_id).await.unwrap();
        let candidate = reference(None, None, "candidate.png");
        ReferenceRepository::save_reference(state.storage.as_ref(), &candidate).await.unwrap();

        std::fs::remove_file(&views[1].file_path).unwrap();
        assert!(approved_references(&state, asset.id).await.is_err());
        let rejected = reject_reference(&state, candidate.id).await.unwrap();
        assert_eq!(rejected.status, ReferenceStatus::Rejected);
        assert_eq!(approved_image_count(&state, asset.id).await.unwrap(), 5);
        assert_eq!(status_of(&state, asset.id).await, AssetStatus::ReadyToGenerate);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_six_views_keep_camera_labels_and_approval() {
        let edits_supported = Arc::new(AtomicBool::new(false));
        let worker_edits_supported = edits_supported.clone();
        let url = fake_route_server(Arc::new(move |line: &str| -> FakeResponse {
            if line.starts_with("GET /status") {
                let edits = worker_edits_supported.load(Ordering::SeqCst);
                let body = serde_json::json!({
                    "model_name": "flux-test",
                    "supports_views": true,
                    "supports_guided_views": edits,
                    "supports_view_edits": edits,
                    "model_loaded": false
                });
                (200, "application/json", body.to_string().into_bytes())
            } else if line.starts_with("POST /model/unload") {
                (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
            } else if line.starts_with("POST /generate/views/edit ") {
                let expected_parts = [
                    "name=\"image\"; filename=\"view.png\"",
                    "PNG-new-top",
                    "name=\"view\"\r\n\r\ntop\r\n",
                    "name=\"prompt\"\r\n\r\nЗелёная глазурь, камера на 20° выше\r\n",
                    "name=\"negative_prompt\"\r\n\r\nЛоготипы\r\n",
                ];
                if expected_parts.iter().all(|part| line.contains(*part)) {
                    (200, "application/json", br#"{"job_id":"edit","status":"queued","progress":0.0}"#.to_vec())
                } else {
                    (422, "application/json", br#"{"detail":"Expected current top image and both trimmed prompts"}"#.to_vec())
                }
            } else if line.starts_with("GET /jobs/edit/result/0 ") {
                (200, "image/png", b"\x89PNG-edited-top".to_vec())
            } else if line.starts_with("GET /jobs/edit ") {
                (200, "application/json", br#"{"job_id":"edit","status":"completed","progress":1.0,"result_count":1,"model_name":"flux-test","views":["top"],"generation_parameters":{"view_edit":true}}"#.to_vec())
            } else if line.starts_with("POST /generate/views?view=top ") && line.ends_with("anchor") {
                (200, "application/json", br#"{"job_id":"retry","status":"queued","progress":0.0}"#.to_vec())
            } else if line.starts_with("POST /generate/views?view=bottom ") {
                (200, "application/json", br#"{"job_id":"invalid","status":"queued","progress":0.0}"#.to_vec())
            } else if line.starts_with("GET /jobs/retry/result/0 ") {
                (200, "image/png", b"\x89PNG-new-top".to_vec())
            } else if line.starts_with("GET /jobs/retry ") {
                (200, "application/json", br#"{"job_id":"retry","status":"completed","progress":1.0,"result_count":1,"model_name":"flux-test","views":["top"],"seeds":[35]}"#.to_vec())
            } else if line.starts_with("GET /jobs/invalid ") {
                (200, "application/json", br#"{"job_id":"invalid","status":"completed","progress":1.0,"result_count":1,"views":["top"]}"#.to_vec())
            } else if line.starts_with("POST /generate/views") {
                (200, "application/json", br#"{"job_id":"views","status":"queued","progress":0.0}"#.to_vec())
            } else if line.starts_with("GET /jobs/views/result/") {
                let index = line.split('/').nth(4).unwrap().split_whitespace().next().unwrap();
                let mut bytes = b"\x89PNG-".to_vec();
                bytes.extend_from_slice(index.as_bytes());
                (200, "image/png", bytes)
            } else {
                (200, "application/json", br#"{"job_id":"views","status":"completed","progress":1.0,"result_count":6,"model_name":"flux-test","views":["bottom","top","right","left","back","front"]}"#.to_vec())
            }
        })).await;
        let (state, asset, data_dir) = setup(&url).await;
        let anchors = add_uploaded_references(&state, &asset, &[
            ReferenceImage { bytes: b"anchor".to_vec(), filename: "anchor.png".into() },
        ]).await.unwrap();
        let job = start_reference_views(&state, asset.id, anchors[0].id, Some(11)).await.unwrap();
        let finished = wait_terminal(&state, job.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);
        assert_eq!(approved_references(&state, asset.id).await.unwrap().len(), 1);
        let views = approve_reference_views(&state, asset.id, job.id).await.unwrap();
        assert_eq!(views.iter().map(|view| view.view.unwrap()).collect::<Vec<_>>(), ReferenceView::ORDER);
        assert!(views.iter().all(|view| view.model == "flux-test"));
        assert_eq!(std::fs::read(&views[0].file_path).unwrap(), b"\x89PNG-5");
        assert_eq!(std::fs::read(&views[5].file_path).unwrap(), b"\x89PNG-0");
        assert_eq!(approved_references(&state, asset.id).await.unwrap().len(), 6);
        let geometry_input = geometry_reference(&state, asset.id).await.unwrap().unwrap();
        assert_eq!(geometry_input.view, Some(ReferenceView::Front));
        assert!(approve_reference(&state, views[0].id).await.is_err());

        let blank = ReferencePrompts { prompt: " ".into(), negative_prompt: "\n".into() };
        let retry = start_reference_view_regeneration(&state, asset.id, views[4].id, Some(blank)).await.unwrap();
        let finished = wait_terminal(&state, retry.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);
        let replaced = approved_references(&state, asset.id).await.unwrap();
        assert_eq!(replaced.len(), 6);
        for (old, new) in views.iter().zip(&replaced) {
            assert_eq!(old.id, new.id);
            assert_eq!(old.job_id, new.job_id);
            assert_eq!(old.view, new.view);
            if old.view != Some(ReferenceView::Top) {
                assert_eq!(old.file_path, new.file_path);
            }
        }
        assert_eq!(replaced[4].seed, Some(35));
        assert_eq!(std::fs::read(&replaced[4].file_path).unwrap(), b"\x89PNG-new-top");

        let retry = start_reference_view_regeneration(&state, asset.id, views[5].id, None).await.unwrap();
        let finished = wait_terminal(&state, retry.id).await;
        assert_eq!(finished.status, JobStatus::Failed);
        assert_eq!(get_reference(&state, views[5].id).await.unwrap().file_path, views[5].file_path);

        let prompts = ReferencePrompts {
            prompt: " Зелёная глазурь, камера на 20° выше ".into(),
            negative_prompt: " Логотипы ".into(),
        };
        let edit = start_reference_view_regeneration(&state, asset.id, views[4].id, Some(prompts.clone()))
            .await.unwrap();
        let finished = wait_terminal(&state, edit.id).await;
        assert_eq!(finished.status, JobStatus::Failed);
        assert!(finished.error.unwrap().contains("requires an updated FLUX.2 Klein"));
        assert_eq!(get_reference(&state, views[4].id).await.unwrap().file_path, replaced[4].file_path);

        edits_supported.store(true, Ordering::SeqCst);
        SettingsRepository::set_setting(state.storage.as_ref(), "multi_view_url", "http://127.0.0.1:9")
            .await.unwrap();
        let edit = start_reference_view_regeneration(&state, asset.id, views[4].id, Some(prompts))
            .await.unwrap();
        let finished = wait_terminal(&state, edit.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);
        let edited = approved_references(&state, asset.id).await.unwrap();
        assert_eq!(edited.len(), 6);
        for (index, (old, new)) in replaced.iter().zip(&edited).enumerate() {
            assert_eq!(new.id, old.id);
            assert_eq!(new.job_id, old.job_id);
            if index != 4 {
                assert_eq!(new.file_path, old.file_path);
            }
        }
        assert_eq!(std::fs::read(&edited[4].file_path).unwrap(), b"\x89PNG-edited-top");
        assert!(edited[4].prompt.starts_with(&format!("{VIEW_ANCHOR_PREFIX}{}\n", anchors[0].id)));
        assert!(edited[4].prompt.ends_with("Зелёная глазурь, камера на 20° выше"));
        assert_eq!(edited[4].negative_prompt, "Логотипы");
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_generates_candidates_with_provenance() {
        let submits = Arc::new(AtomicUsize::new(0));
        let url = fake_image_worker(Outcome::Completes, submits.clone()).await;
        let (state, asset, data_dir) = setup(&url).await;

        let job = start_reference_generation(&state, request(asset.id)).await.unwrap();
        assert_eq!(job.job_type, JobType::GenerateReference);
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        assert_eq!(done.worker_job_id.as_deref(), Some("img-1"));
        assert_eq!(submits.load(Ordering::SeqCst), 1);

        let refs = list_references(&state, asset.id).await.unwrap();
        assert_eq!(refs.len(), 2);
        assert!(refs.iter().all(|r| r.status == ReferenceStatus::Candidate
            && r.source == ReferenceSource::Generated
            && r.model == "sdxl-test"
            && r.model_version == "c0ffee"
            && r.job_id == Some(job.id)
            && r.prompt.contains("Wooden Barrel")));
        assert_eq!(refs.iter().map(|r| r.seed).collect::<Vec<_>>(), vec![Some(10), Some(11)]);
        assert_eq!(std::fs::read(&refs[1].file_path).unwrap(), b"\x89PNG-1");
        // Candidates alone do not change the asset; the GPU was given back
        assert_eq!(status_of(&state, asset.id).await, AssetStatus::SpecReady);
        assert!(state.gpu_scheduler.try_acquire().unwrap().is_some());
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_approve_is_exclusive_for_generated_and_drives_status() {
        let url = fake_image_worker(Outcome::Completes, Arc::new(AtomicUsize::new(0))).await;
        let (state, asset, data_dir) = setup(&url).await;
        let job = start_reference_generation(&state, request(asset.id)).await.unwrap();
        wait_terminal(&state, job.id).await;
        let refs = list_references(&state, asset.id).await.unwrap();

        approve_reference(&state, refs[0].id).await.unwrap();
        assert_eq!(status_of(&state, asset.id).await, AssetStatus::ReadyToGenerate);
        approve_reference(&state, refs[1].id).await.unwrap();
        let approved = approved_references(&state, asset.id).await.unwrap();
        assert_eq!(approved.iter().map(|r| r.id).collect::<Vec<_>>(), vec![refs[1].id]);

        // Rejecting the only approved reference takes the asset out of ReadyToGenerate
        // (to Planned here: the test asset has no saved spec)
        reject_reference(&state, refs[1].id).await.unwrap();
        assert_eq!(status_of(&state, asset.id).await, AssetStatus::Planned);

        // Deleting removes the file too
        delete_reference(&state, refs[0].id).await.unwrap();
        assert!(!Path::new(&refs[0].file_path).exists());
        assert_eq!(list_references(&state, asset.id).await.unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_uploads_are_approved_together() {
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        let images = vec![
            ReferenceImage { bytes: b"\x89PNG front".to_vec(), filename: "front.png".into() },
            ReferenceImage { bytes: b"jpeg side".to_vec(), filename: "side.JPG".into() },
        ];
        let saved = add_uploaded_references(&state, &asset, &images).await.unwrap();
        assert_eq!(saved.len(), 2);
        assert!(saved[1].file_path.ends_with(".jpg"));
        assert_eq!(approved_references(&state, asset.id).await.unwrap().len(), 2);
        assert_eq!(status_of(&state, asset.id).await, AssetStatus::ReadyToGenerate);
        let (bytes, mime) = read_reference_image(&state, saved[1].id).await.unwrap();
        assert_eq!((bytes.as_slice(), mime), (b"jpeg side".as_slice(), "image/jpeg"));

        let empty = add_uploaded_references(
            &state,
            &asset,
            &[ReferenceImage { bytes: vec![], filename: "x.png".into() }],
        )
        .await;
        assert!(empty.unwrap_err().to_string().contains("empty"));
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_worker_failure_fails_job_without_references() {
        let url = fake_image_worker(Outcome::Fails, Arc::new(AtomicUsize::new(0))).await;
        let (state, asset, data_dir) = setup(&url).await;
        let job = start_reference_generation(&state, request(asset.id)).await.unwrap();
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Failed);
        assert!(done.error.unwrap().contains("CUDA_OOM"));
        assert!(list_references(&state, asset.id).await.unwrap().is_empty());
        assert_eq!(status_of(&state, asset.id).await, AssetStatus::SpecReady);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_unreachable_worker_and_validation() {
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        let mut bad = request(asset.id);
        bad.count = Some(0);
        assert!(start_reference_generation(&state, bad).await.is_err());
        bad = request(asset.id);
        bad.count = Some(MAX_REFERENCE_COUNT + 1);
        assert!(start_reference_generation(&state, bad).await.is_err());

        let job = start_reference_generation(&state, request(asset.id)).await.unwrap();
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Failed);
        let err = done.error.unwrap();
        assert!(err.contains("not reachable") && err.contains("flux2_klein"), "{err}");
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_cancel_while_waiting_for_gpu_and_single_active_job() {
        let submits = Arc::new(AtomicUsize::new(0));
        let url = fake_image_worker(Outcome::Completes, submits.clone()).await;
        let (state, asset, data_dir) = setup(&url).await;

        let lease = state.gpu_scheduler.try_acquire().unwrap().unwrap();
        let first = start_reference_generation(&state, request(asset.id)).await.unwrap();
        let second = start_reference_generation(&state, request(asset.id)).await;
        assert!(second.unwrap_err().to_string().contains("already has reference images"));

        generation_service::cancel_generation(&state, first.id).await.unwrap();
        tokio::time::sleep(Duration::from_millis(1500)).await;
        drop(lease);
        let done = wait_terminal(&state, first.id).await;
        assert_eq!(done.status, JobStatus::Cancelled);
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(submits.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn test_prompt_comes_from_spec_and_style() {
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        let mut style = style_service::get_style(&state, asset.project_id).await.unwrap();
        style.style_description = "hand-painted dark fantasy".into();
        style.avoid = "photorealism".into();
        ludium_core::storage::repository::ArtStyleRepository::save(state.storage.as_ref(), &style)
            .await
            .unwrap();
        let prompts = reference_prompts(&state, &asset).await.unwrap();
        assert!(prompts.prompt.contains("Wooden Barrel"));
        assert!(prompts.prompt.contains("hand-painted dark fantasy"));
        assert!(prompts.prompt.contains("seamless light gray"));
        assert!(prompts.negative_prompt.contains("contact sheet"));
        assert!(prompts.negative_prompt.contains("photorealism"));
        let _ = std::fs::remove_dir_all(data_dir);
    }
}
