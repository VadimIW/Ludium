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
    wait_for_gpu, with_configured_workers,
};
use crate::services::{object_view_snapshot::{self, ObjectViewSnapshot}, planner_service, style_service};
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
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use uuid::Uuid;
use super::{gpu_runtime, runtime_timing::{RuntimeTiming, record_elapsed}};

pub const DEFAULT_REFERENCE_COUNT: u32 = 4;
pub const MAX_REFERENCE_COUNT: u32 = 4;
const MAX_GENERATION_TIME: Duration = Duration::from_secs(20 * 60);
const VIEW_IMAGE_LIMIT: u64 = 20 * 1024 * 1024;
const VIEW_PROMPT_LIMIT: usize = 1000;
const GUIDE_MESH_LIMIT: u64 = 32 * 1024 * 1024;
const VIEW_ANCHOR_PREFIX: &str = "Six views conditioned on reference ";
const FRONT_ANCHOR_PREFIX: &str = "Prepared orthographic front anchor from concept reference ";
const VERIFIED_FRONT_ANCHOR_MARKER: &str = "Verified front anchor: ";
const DEFAULT_INDEPENDENT_VIEW_URL: &str = "http://127.0.0.1:8004";
const BOTTOM_GUIDE_ROTATION_MARKER: &str = ".guide-bottom-r180-v1-";
const CRM_MODEL_NAME: &str = "Zhengyi/CRM";
const DIRECT_FLUX_MARKER: &str = "Direct FLUX views from concept.";
const RELATIVE_VIEW_MARKER: &str = "Reference-relative only; the facade orientation is not geometrically calibrated.";

struct ViewReplacement {
    view: ReferenceView,
    target: Box<AssetReference>,
    edit_prompts: Option<ReferencePrompts>,
}

struct ObjectCameraRequest {
    concept_id: Uuid,
    image: Vec<u8>,
    landmarks: String,
    automatic_front: bool,
    source_pose: String,
    camera_seed: Option<i64>,
    replacement: Option<Box<AssetReference>>,
    legacy_projection: Option<serde_json::Value>,
}

enum ImageRequest {
    Candidates { prompts: ReferencePrompts, count: u32 },
    ObjectViews(ObjectCameraRequest),
    ReplayObjectView { snapshot: Box<ObjectViewSnapshot>, target: Box<AssetReference>, view: ReferenceView },
    FrontAnchor {
        image: Vec<u8>,
        prompts: ReferencePrompts,
        metadata_prompt: String,
    },
    Views {
        mode: ViewGenerationMode,
        anchor_id: Uuid,
        image: Vec<u8>,
        replacement: Option<ViewReplacement>,
        view_prompt: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewGenerationMode {
    Guided,
    Predicted,
    Flux,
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

fn front_anchor_prompts(front_landmark: &str) -> ReferencePrompts {
    ReferencePrompts {
        prompt: format!(
            "Create a strict frontal orthographic projection of the same object. Front landmark: {front_landmark}. Preserve physical proportions, recognizable details, materials, and color palette. Rotate the object so the camera is level and perpendicular to the facade or indicated front feature. Change the projection as needed to remove visible side walls and roof surfaces seen from above. Show the entire object centered on a plain neutral studio background."
        ),
        negative_prompt: "perspective, three-quarter angle, visible side wall, view from above, visible roof from above, tilted horizon, cropped object, close-up, multiple objects, scenery, background props".into(),
    }
}

fn front_anchor_metadata_prompt(source_reference_id: Uuid, front_landmark: &str) -> String {
    format!("{FRONT_ANCHOR_PREFIX}{source_reference_id}\nFront landmark: {front_landmark}")
}

fn prepared_front_source_id(reference: &AssetReference) -> Option<Uuid> {
    reference
        .prompt
        .lines()
        .next()?
        .strip_prefix(FRONT_ANCHOR_PREFIX)?
        .parse()
        .ok()
}

fn is_prepared_front_anchor(reference: &AssetReference) -> bool {
    prepared_front_source_id(reference).is_some()
}

fn predicted_view_prompt(anchor: &AssetReference) -> String {
    let mut prompt = format!("{VIEW_ANCHOR_PREFIX}{}", anchor.id);
    if let Some(source_id) = (anchor.status == ReferenceStatus::Approved)
        .then(|| prepared_front_source_id(anchor))
        .flatten()
    {
        prompt.push_str(&format!("\n{VERIFIED_FRONT_ANCHOR_MARKER}{}", anchor.id));
        prompt.push_str(&format!("\nPrepared from concept reference: {source_id}"));
        if let Some(landmark) = anchor.prompt.lines().find(|line| line.starts_with("Front landmark:")) {
            prompt.push('\n');
            prompt.push_str(landmark);
        }
    } else {
        prompt.push('\n');
        prompt.push_str(RELATIVE_VIEW_MARKER);
    }
    prompt
}

pub(crate) fn verified_front_anchor_from_set(references: &[AssetReference]) -> Option<Uuid> {
    let first = references.first()?;
    if references.len() != ReferenceView::ORDER.len()
        || first.job_id.is_none()
        || !is_complete_view_list(&references.iter().filter_map(|reference| reference.view).collect::<Vec<_>>())
        || references.iter().any(|reference| reference.status != ReferenceStatus::Approved)
        || references.iter().any(|reference| {
            reference.asset_id != first.asset_id
                || reference.project_id != first.project_id
                || reference.job_id != first.job_id
        })
    {
        return None;
    }
    let anchors: Vec<_> = references
        .iter()
        .map(|reference| {
            reference.prompt.lines().find_map(|line| {
                line.strip_prefix(VERIFIED_FRONT_ANCHOR_MARKER)
                    .and_then(|id| Uuid::parse_str(id.trim()).ok())
            })
        })
        .collect();
    let Some(anchor) = anchors.first().copied().flatten() else {
        return None;
    };
    anchors.iter().all(|candidate| *candidate == Some(anchor)).then_some(anchor)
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
        mode: ViewGenerationMode::Guided,
        anchor_id: anchor.id,
        image,
        replacement: None,
        view_prompt: None,
    }, seed).await
}

/// Prepares a separate frontal reference from one concept image.
pub async fn start_front_reference(
    state: &AppState,
    asset_id: Uuid,
    reference_id: Uuid,
    front_landmark: String,
    seed: Option<i64>,
) -> Result<Job> {
    let front_landmark = front_landmark.trim();
    if front_landmark.is_empty() {
        return Err(LudiumError::ValidationError("Describe the front landmark or facade first".into()));
    }
    if seed.is_some_and(|seed| !(0..=u32::MAX as i64).contains(&seed)) {
        return Err(LudiumError::ValidationError("Seed must be between 0 and 4294967295".into()));
    }

    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let source = get_reference(state, reference_id).await?;
    if source.asset_id != asset.id
        || source.project_id != asset.project_id
        || source.status == ReferenceStatus::Rejected
        || source.view.is_some()
    {
        return Err(LudiumError::ValidationError(
            "Choose a non-rejected concept reference belonging to this asset".into(),
        ));
    }
    let image = read_view_anchor(&source).await?;
    let prompts = front_anchor_prompts(front_landmark);
    if prompts.prompt.chars().count() > VIEW_PROMPT_LIMIT {
        return Err(LudiumError::ValidationError(format!(
            "The front landmark must fit within a {VIEW_PROMPT_LIMIT}-character view prompt"
        )));
    }
    queue_reference_job(
        state,
        asset,
        ImageRequest::FrontAnchor {
            image,
            prompts,
            metadata_prompt: front_anchor_metadata_prompt(source.id, front_landmark),
        },
        seed,
    )
    .await
}

/// Generates six independent views directly from the selected concept image.
/// This mode never renders or reads camera guides from an existing mesh.
pub async fn start_predicted_reference_views(
    state: &AppState,
    asset_id: Uuid,
    reference_id: Uuid,
    seed: Option<i64>,
) -> Result<Job> {
    start_unguided_views(state, asset_id, reference_id, seed, ViewGenerationMode::Predicted).await
}

/// Request the six directions from the image worker without a proxy or a CRM stage.
pub async fn start_flux_reference_views(
    state: &AppState,
    asset_id: Uuid,
    reference_id: Uuid,
    seed: Option<i64>,
) -> Result<Job> {
    start_unguided_views(state, asset_id, reference_id, seed, ViewGenerationMode::Flux).await
}

fn direct_flux_prompt(anchor_id: Uuid) -> String {
    format!("{VIEW_ANCHOR_PREFIX}{anchor_id}\n{DIRECT_FLUX_MARKER}")
}

fn is_direct_flux_view(reference: &AssetReference) -> bool {
    // Older direct FLUX sets were made through the independent worker override.
    let recipe = reference.prompt.lines().nth(1);
    recipe == Some(DIRECT_FLUX_MARKER)
        || (recipe == Some(RELATIVE_VIEW_MARKER)
            && reference.model.starts_with("black-forest-labs/FLUX.2"))
}

async fn start_unguided_views(
    state: &AppState,
    asset_id: Uuid,
    reference_id: Uuid,
    seed: Option<i64>,
    mode: ViewGenerationMode,
) -> Result<Job> {
    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let anchor = get_reference(state, reference_id).await?;
    if anchor.asset_id != asset.id
        || anchor.project_id != asset.project_id
        || anchor.status == ReferenceStatus::Rejected
        || anchor.view.is_some()
    {
        return Err(LudiumError::ValidationError(
            "Choose one non-rejected concept image belonging to this asset as the source for predicted views".into(),
        ));
    }
    let image = read_view_anchor(&anchor).await?;
    queue_reference_job(
        state,
        asset,
        ImageRequest::Views {
            mode,
            anchor_id: anchor.id,
            image,
            replacement: None,
            view_prompt: Some(if mode == ViewGenerationMode::Flux {
                direct_flux_prompt(anchor.id)
            } else {
                predicted_view_prompt(&anchor)
            }),
        },
        seed,
    )
    .await
}

/// Reuse the full original concept for every object-facing camera.
pub async fn start_object_reference_views(
    state: &AppState, asset_id: Uuid, concept_id: Uuid, landmarks: Option<String>, source_pose: Option<String>, seed: Option<i64>, camera_seed: Option<i64>,
) -> Result<Job> {
    let asset = AssetRepository::get(state.storage.as_ref(), asset_id).await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let concept = get_reference(state, concept_id).await?;
    if concept.asset_id != asset.id || concept.project_id != asset.project_id || concept.view.is_some()
        || concept.status == ReferenceStatus::Rejected || is_prepared_front_anchor(&concept) {
        return Err(LudiumError::ValidationError("Choose the original concept for this asset".into()));
    }
    let supplied_landmark = landmarks.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let automatic_front = supplied_landmark.is_none();
    let landmarks = match supplied_landmark {
        Some(text) if text.chars().count() <= 1000 => text.to_string(),
        Some(_) => return Err(LudiumError::ValidationError("Use up to 1000 characters for the object landmarks".into())),
        None => {
            let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset_id).await?;
            let description = spec.as_ref().map(|s| s.description.as_str()).unwrap_or(asset.name.as_str());
            let orientation = if asset.asset_type == ludium_core::domain::asset::AssetType::Building {
                "Use the public-facing elevation. Face the primary entrance or open service counter when visible. Preserve the details on adjacent walls."
            } else {
                "The principal functional or display face is the front."
            };
            format!("{orientation} {}", description.chars().take(850).collect::<String>())
        }
    };
    let image = read_view_anchor(&concept).await?;
    let pose = source_pose.as_deref().unwrap_or("auto");
    let source_pose = match pose {
        "auto" if concept.prompt.to_lowercase().contains("three-quarter") => "three_quarter",
        "auto" | "three_quarter" | "front_left" | "front_right" | "straight_on" => pose,
        _ => return Err(LudiumError::ValidationError("Unknown source concept camera pose".into())),
    }.to_owned();
    if seed.into_iter().chain(camera_seed).any(|s| u32::try_from(s).is_err()) {
        return Err(LudiumError::ValidationError("Camera seeds must be unsigned 32-bit integers".into()));
    }
    queue_reference_job(state, asset, ImageRequest::ObjectViews(ObjectCameraRequest {
        concept_id, image, landmarks, automatic_front, source_pose, camera_seed, replacement: None, legacy_projection: None,
    }), seed).await
}

fn set_projection(members: &[AssetReference]) -> Result<Option<(&AssetReference, serde_json::Value)>> {
    let mut origin: Option<(&AssetReference, serde_json::Value)> = None;
    for member in members {
        let Some(line) = member.prompt.lines().find_map(|s| s.strip_prefix("Object camera projection: ")) else { continue };
        let projection: serde_json::Value = serde_json::from_str(line)
            .map_err(|_| LudiumError::InvalidState("The saved object camera record is damaged".into()))?;
        if let Some((_, old)) = &origin {
            for key in ["source_concept_id","concept_sha256","coarse_geometry_sha256","front_model","view_model","source_pose"] {
                if old[key] != projection[key] {
                    return Err(LudiumError::InvalidState("Camera records in this set disagree about the source geometry".into()));
                }
            }
        } else { origin=Some((member,projection)); }
    }
    Ok(origin)
}

fn object_set_prompt(concept_id: Uuid, landmark: &str) -> String {
    format!("{VIEW_ANCHOR_PREFIX}{concept_id}\nObject-axis views from original concept.\nFront landmark: {landmark}")
}

fn object_camera_instruction(role: ReferenceView) -> &'static str {
    match role {
        ReferenceView::Front => "Level orthographic elevation perpendicular to the front face.",
        ReferenceView::Back => "Level orthographic elevation perpendicular to the rear face.",
        ReferenceView::Left => "Level orthographic left profile. The front points to the right of the frame.",
        ReferenceView::Right => "Level orthographic right profile. The front points to the left of the frame.",
        ReferenceView::Top => "Orthographic view straight down. The front points to the bottom of the frame.",
        ReferenceView::Bottom => "Orthographic view straight up at the underside. The front points to the bottom of the frame.",
    }
}

/// Re-render a view using the immutable set recipe, or explicitly edit its appearance.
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

    let dir = references_dir(state, &asset);
    if edit_prompts.is_none()
        && let Some(snapshot) = object_view_snapshot::load(&dir, set_id).await?
    {
        return queue_reference_job(state, asset, ImageRequest::ReplayObjectView {
            snapshot:Box::new(snapshot), target:Box::new(target), view,
        }, None).await;
    }
    let members: Vec<_> = list_references_raw(state, asset.id).await?.into_iter()
        .filter(|r| r.job_id == Some(set_id) && r.project_id == asset.project_id && r.view.is_some()).collect();
    let object_origin = set_projection(&members)?;
    let basis_ref = object_origin.as_ref().map(|(r,_)| *r).unwrap_or(&target);
    let original_anchor = basis_ref.prompt.strip_prefix(VIEW_ANCHOR_PREFIX)
        .and_then(|description| description.lines().next())
        .and_then(|id| Uuid::parse_str(id).ok());
    if let Some((origin, projection)) = &object_origin && edit_prompts.is_none() {
        let concept_id = original_anchor.ok_or_else(|| LudiumError::InvalidState("The source concept is unavailable".into()))?;
        let concept = get_reference(state, concept_id).await?;
        if concept.asset_id != asset.id || concept.project_id != asset.project_id || concept.view.is_some() {
            return Err(LudiumError::InvalidState("The source concept does not belong to this set".into()));
        }
        let landmarks = origin.prompt.lines().find_map(|line| line.strip_prefix("Front landmark: "))
            .ok_or_else(|| LudiumError::InvalidState("This object camera set has no front landmark".into()))?.to_owned();
        let image = read_view_anchor(&concept).await?;
        use sha2::{Digest,Sha256};
        if projection["concept_sha256"] != format!("{:x}",Sha256::digest(&image)) {
            return Err(LudiumError::InvalidState("The original concept no longer matches this camera set".into()));
        }
        let source_pose = projection["source_pose"].as_str().unwrap_or("three_quarter").to_owned();
        let camera_seed = projection["view_model"]["seeds"][0].as_i64().ok_or_else(|| LudiumError::InvalidState("The original camera seed is unavailable".into()))?;
        let seed = projection["front_model"]["seeds"][0].as_i64().ok_or_else(|| LudiumError::InvalidState("The original front-guide seed is unavailable".into()))?;
        return queue_reference_job(state, asset, ImageRequest::ObjectViews(ObjectCameraRequest {
            concept_id, image, landmarks, source_pose, camera_seed:Some(camera_seed), replacement:Some(Box::new(target)),
            automatic_front: projection["front_landmark_source"] == "specification",
            legacy_projection:Some(projection.clone()),
        }), Some(seed)).await;
    }
    if edit_prompts.is_none() && members.iter().any(|r| r.model=="Ludium/ObjectViews") {
        return Err(LudiumError::InvalidState("The original camera scene for this set is unavailable".into()));
    }
    let predicted = edit_prompts.is_none() && members.iter().any(|r| r.model == CRM_MODEL_NAME);
    let direct_flux = !predicted && members.iter().any(is_direct_flux_view);
    let retry_seed = if edit_prompts.is_some() {
        None
    } else if direct_flux {
        members.iter().find(|r| is_direct_flux_view(r) && !r.prompt.contains("\nFLUX edit of the previous view image."))
            .and_then(|r| r.seed).or(target.seed)
    } else if predicted {
        members.iter().find(|r| r.model==CRM_MODEL_NAME).and_then(|r| r.seed)
    } else {
        None
    };
    let (anchor_id, image) = if edit_prompts.is_some() {
        if !Path::new(&target.file_path).is_file() {
            return Err(LudiumError::NotFound(format!(
                "The current {view} image is missing. Regenerate the standard view first."
            )));
        }
        (original_anchor.unwrap_or(target.id), read_view_anchor(&normalized_reference_for_output(&target)).await?)
    } else {
        let references = list_references_raw(state, asset.id).await?;
        let anchor = references.iter().find(|reference| {
            Some(reference.id) == original_anchor
                && reference.view.is_none()
                && Path::new(&reference.file_path).is_file()
        }).or_else(|| references.iter().find(|reference| !direct_flux && {
            reference.job_id == Some(set_id)
                && reference.view == Some(ReferenceView::Front)
                && Path::new(&reference.file_path).is_file()
        })).ok_or_else(|| LudiumError::NotFound("The original concept and front view are unavailable".into()))?;
        (anchor.id, read_view_anchor(anchor).await?)
    };
    let view_prompt = object_origin.map(|(origin,projection)| {
        let landmark = origin.prompt.lines().find(|line| line.starts_with("Front landmark: ")).unwrap_or("");
        format!("{VIEW_ANCHOR_PREFIX}{anchor_id}\nObject-axis views from original concept.\n{landmark}\nObject camera projection: {projection}")
    })
        .or_else(|| direct_flux.then(|| direct_flux_prompt(anchor_id)))
        .or_else(|| predicted.then(|| members.iter().find(|r| r.model==CRM_MODEL_NAME).unwrap().prompt.clone()));
    queue_reference_job(
        state,
        asset,
        ImageRequest::Views {
            mode: if predicted { ViewGenerationMode::Predicted }
                else if direct_flux { ViewGenerationMode::Flux }
                else { ViewGenerationMode::Guided },
            anchor_id,
            image,
            replacement: Some(ViewReplacement { view, target: Box::new(target), edit_prompts }),
            view_prompt,
        },
        retry_seed,
    ).await
}

async fn read_view_anchor(anchor: &AssetReference) -> Result<Vec<u8>> {
    let len = tokio::fs::metadata(&anchor.file_path).await?.len();
    if !(1..=VIEW_IMAGE_LIMIT).contains(&len) {
        return Err(LudiumError::ValidationError("The source image must be between 1 byte and 20 MiB".into()));
    }
    Ok(tokio::fs::read(&anchor.file_path).await?)
}

fn choose_independent_view_url(setting: Option<&str>, environment: Option<&str>) -> String {
    setting
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .or_else(|| environment.map(str::trim).filter(|url| !url.is_empty()))
        .unwrap_or(DEFAULT_INDEPENDENT_VIEW_URL)
        .to_owned()
}

pub(super) async fn configured_independent_view_url(state: &AppState) -> Result<String> {
    let setting = SettingsRepository::get_setting(state.storage.as_ref(), "independent_view_url").await?;
    let environment = std::env::var("LUDIUM_INDEPENDENT_VIEWS_URL").ok();
    let endpoint = choose_independent_view_url(setting.as_deref(), environment.as_deref());
    Ok(http_endpoint(&endpoint)?.as_str().trim_end_matches('/').to_owned())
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
    let view_endpoint = match &request {
        ImageRequest::Views {
            mode: ViewGenerationMode::Predicted,
            ..
        } => Some(configured_independent_view_url(state).await?),
        ImageRequest::Views {
            mode: ViewGenerationMode::Guided,
            replacement,
            ..
        } if replacement.as_ref().is_none_or(|view| view.edit_prompts.is_none()) => {
            SettingsRepository::get_setting(state.storage.as_ref(), "multi_view_url")
                .await?
                .filter(|url| !url.trim().is_empty())
                .map(|endpoint| http_endpoint(&endpoint))
                .transpose()?
                .map(|endpoint| endpoint.as_str().trim_end_matches('/').to_owned())
        }
        _ => None,
    };
    if let Some(endpoint) = view_endpoint {
        let mut config = runner_state.docker_bridge.config.clone();
        config.image_gen_url = endpoint;
        runner_state.docker_bridge = std::sync::Arc::new(DockerBridge::new(config));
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
            ImageRequest::ReplayObjectView { .. } => "image_object_view_replay",
            ImageRequest::ObjectViews(_) => "image_object_views",
            ImageRequest::Candidates { .. } => "image",
            ImageRequest::FrontAnchor { .. } => "image_front_anchor",
            ImageRequest::Views { mode: ViewGenerationMode::Predicted, .. } => "image_views_predicted",
            ImageRequest::Views { mode: ViewGenerationMode::Flux, .. } => "image_views_flux",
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
    projection: Option<serde_json::Value>,
}

async fn drive_reference_job(
    state: &AppState,
    job_id: Uuid,
    asset: &Asset,
    request: ImageRequest,
    seed: Option<i64>,
) -> std::result::Result<(), RunError> {
    let (mut prompt, negative_prompt, replacement) = match &request {
        ImageRequest::ReplayObjectView { snapshot, target, .. } => (
            object_set_prompt(snapshot.concept_id, &snapshot.landmark), String::new(), Some(target.clone())
        ),
        ImageRequest::ObjectViews(plan) => (
            object_set_prompt(plan.concept_id,&plan.landmarks),
            String::new(), plan.replacement.clone(),
        ),
        ImageRequest::Candidates { prompts, .. } => (prompts.prompt.clone(), prompts.negative_prompt.clone(), None),
        ImageRequest::FrontAnchor { metadata_prompt, prompts, .. } => (
            metadata_prompt.clone(),
            prompts.negative_prompt.clone(),
            None,
        ),
        ImageRequest::Views { anchor_id, replacement, view_prompt, .. } => {
            let mut prompt = view_prompt.clone().unwrap_or_else(|| format!("{VIEW_ANCHOR_PREFIX}{anchor_id}"));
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
    let output = if let ImageRequest::ReplayObjectView { snapshot, view, .. } = request {
        heartbeat(state, job_id, JobStatus::Processing, 0.3).await?;
        let stage_seed = snapshot.projection["view_model"]["seeds"][0].as_i64();
        let png=state.docker_bridge.geometry_render_object_view(snapshot.scene, view).await?;
        if is_cancelled(state, job_id).await? { return Err(RunError::Cancelled); }
        ImageWorkerOutput { images:vec![png], views:vec![view], seeds:stage_seed.into_iter().collect(),
            model:"Ludium/ObjectViews".into(), model_revision:"4".into(), guided:false, projection:Some(snapshot.projection) }
    } else {
        let lease = wait_for_gpu(state, job_id).await?;
        let released_previous = gpu_runtime::prepare_generation(state).await?;
        let required_mb = state.gpu_scheduler.config().await.default_image_vram_mb;
        state
        .gpu_scheduler
        .run_exclusive_gpu(&lease, required_mb, released_previous, async {
            let result = match request {
                ImageRequest::ObjectViews(plan) => run_object_views(state, job_id, asset,plan,seed).await,
                _ => run_on_image_worker(state, job_id, asset, request, seed).await,
            };
            Ok(result)
        })
        .await??
    };
    let postprocess = Instant::now();
    if let Some(projection) = &output.projection {
        prompt.push_str(&format!("\nObject camera projection: {projection}"));
    }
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
        let view_metadata = match view {
            Some(role) if prompt.contains("\nObject camera projection: ") =>
                format!("{prompt}\nCamera instruction: {}", object_camera_instruction(role)),
            _ => prompt.clone(),
        };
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
            prompt: view_metadata,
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
    let mut source_ids = std::collections::HashSet::from([anchor_id.to_string()]);
    if set_id != job_id {
        // A mesh generated from the six views records their IDs, not necessarily
        // the earlier concept ID. This is also true of its retopology/paint descendants.
        let members = list_references_raw(state, asset.id).await?;
        source_ids.extend(members.into_iter()
            .filter(|r| r.job_id == Some(set_id) && r.view.is_some())
            .map(|r| r.id.to_string()));
    }
    let matches_source = |version: &ludium_core::domain::asset_version::AssetVersion| {
        version.file_format.eq_ignore_ascii_case("glb") && provenance.get(&version.id).is_some_and(|record| {
            record.generation_parameters["reference_ids"].as_array().is_some_and(|ids| {
                ids.iter().filter_map(|id| id.as_str()).any(|id| source_ids.contains(id))
            })
        }) && std::fs::metadata(&version.file_path)
            .is_ok_and(|f| f.is_file() && f.len() > 0 && f.len() <= GUIDE_MESH_LIMIT)
    };
    let matching_mesh = versions.iter().find(|v| Some(v.id) == asset.current_version_id && matches_source(v))
        .or_else(|| versions.iter().rev().find(|v|
            matches!(v.source, VersionSource::Generated | VersionSource::Regenerated) && matches_source(v)));
    let mesh = match matching_mesh {
        Some(version) => {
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

async fn run_object_views(
    state: &AppState, job_id: Uuid, asset: &Asset, plan: ObjectCameraRequest, seed: Option<i64>,
) -> std::result::Result<ImageWorkerOutput, RunError> {
    let ObjectCameraRequest {concept_id,image:concept,landmarks,automatic_front,source_pose,camera_seed,replacement,legacy_projection}=plan;
    let set_id=replacement.as_ref().and_then(|r| r.job_id).unwrap_or(job_id);
    let legacy=legacy_projection.as_ref();
    // The front image establishes the object axes. It is internal to this job and
    // never competes with the selected concept in the project's reference gallery.
    let front = run_on_image_worker(state, job_id, asset, ImageRequest::FrontAnchor {
        image: concept.clone(), prompts: front_anchor_prompts(&landmarks), metadata_prompt: String::new(),
    }, seed).await?;
    let front_image = front.images.into_iter().next().ok_or_else(|| RunError::Failed("Missing frontal guide".into()))?;
    let mut crm_state = state.clone();
    let mut config = state.docker_bridge.config.clone();
    config.image_gen_url = configured_independent_view_url(state).await?;
    crm_state.docker_bridge = std::sync::Arc::new(DockerBridge::new(config));
    let predicted = run_on_image_worker(&crm_state, job_id, asset, ImageRequest::Views {
        mode: ViewGenerationMode::Predicted, anchor_id: concept_id, image: front_image.clone(),
        replacement: None, view_prompt: None,
    }, camera_seed.or(seed)).await?;
    if predicted.model != "Zhengyi/CRM" {
        return Err(RunError::Failed("Object camera projection requires the six CRM camera conventions".into()));
    }
    if is_cancelled(state, job_id).await? { return Err(RunError::Cancelled); }
    heartbeat(state, job_id, JobStatus::Processing, 0.94).await?;
    let structure_kind = match legacy {
        Some(old) if old["structure"]["kind"] != "observed_gabled_facades" => "generic",
        Some(_) => "building",
        None if asset.asset_type == ludium_core::domain::asset::AssetType::Building => "building",
        None => "generic",
    };
    let (mut images,mut projection, scene) = state.docker_bridge.geometry_project_object_views(
        concept, front_image, predicted.views.into_iter().zip(predicted.images).collect(), &source_pose, structure_kind,
        legacy.is_some_and(|p| p["projection_revision"]!="4"), automatic_front,
        legacy.is_none_or(|p| p["opening_recovery_revision"] == 1),
    ).await?;
    if let Some(old) = legacy {
        let same_geometry = projection["coarse_geometry_sha256"] == old["coarse_geometry_sha256"]
            && projection["structure"]["surface_mesh_sha256"] == old["structure"]["surface_mesh_sha256"];
        if !same_geometry || projection["camera_basis"] != old["camera_basis"] {
            return Err(RunError::Failed("The reconstructed scene does not match the other five cameras. The previous view has been retained.".into()));
        }
    }
    projection["front_model"] = serde_json::json!({"model":front.model,"revision":front.model_revision,"seeds":front.seeds});
    projection["source_concept_id"] = serde_json::json!(concept_id);
    projection["front_landmark_source"] = serde_json::json!(if automatic_front { "specification" } else if legacy.is_some() { "previous_set" } else { "override" });
    projection["view_model"] = serde_json::json!({"model":predicted.model,"revision":predicted.model_revision,"seeds":predicted.seeds});
    object_view_snapshot::save(&references_dir(state,asset),set_id,&ObjectViewSnapshot{
        concept_id, landmark:landmarks, projection:projection.clone(), scene,
    }).await?;
    let (views,seeds) = if let Some(view)=replacement.and_then(|r| r.view) {
        let index = ReferenceView::ORDER.iter().position(|v| *v == view).expect("known camera");
        images=vec![images.swap_remove(index)];
        (vec![view],predicted.seeds.get(index).copied().into_iter().collect())
    } else { (ReferenceView::ORDER.to_vec(), predicted.seeds) };
    Ok(ImageWorkerOutput { images, views, seeds,
        model: "Ludium/ObjectViews".into(), model_revision: "4".into(), guided:false, projection:Some(projection) })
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
    let front_anchor = matches!(request, ImageRequest::FrontAnchor { .. });
    let flux_views = matches!(&request, ImageRequest::Views { mode: ViewGenerationMode::Flux, .. });
    let predicted_views = matches!(
        &request,
        ImageRequest::Views {
            mode: ViewGenerationMode::Predicted | ViewGenerationMode::Flux,
            ..
        }
    );
    let (selected_view, wants_edit) = match &request {
        ImageRequest::FrontAnchor { .. } => (Some(ReferenceView::Front), true),
        ImageRequest::Views { replacement: Some(replacement), .. } => {
            (Some(replacement.view), replacement.edit_prompts.is_some())
        }
        _ => (None, false),
    };
    let worker = if front_anchor {
        "Front-anchor image worker"
    } else if predicted_views {
        "Independent six-view worker"
    } else if views_requested {
        "Six-view worker"
    } else {
        "Image worker"
    };
    let started = Instant::now();
    let worker_status = bridge
        .get_worker_status(WorkerType::ImageGen)
        .await
        .map_err(|e| {
            if predicted_views && !flux_views {
                RunError::Failed(format!(
                    "Independent six-view worker is not reachable at {worker_url} ({e}). Configure `independent_view_url`, `LUDIUM_INDEPENDENT_VIEWS_URL`, or start the CRM Stage1 worker."
                ))
            } else {
                RunError::Failed(format!(
                    "{worker} is not reachable at {worker_url} ({e}). Start the local FLUX worker with \
                     docker compose -f docker/docker-compose.yml up -d flux2_klein"
                ))
            }
        })?;
    record_elapsed("image.status_request", started);

    if is_cancelled(state, job_id).await? {
        return Err(RunError::Cancelled);
    }
    if flux_views && !worker_status["model_name"].as_str().is_some_and(|m| m.starts_with("black-forest-labs/FLUX.2")) {
        return Err(RunError::Failed("Direct FLUX views require a FLUX.2 reference image worker".into()));
    }
    if predicted_views && worker_status["supports_views"].as_bool() != Some(true) {
        return Err(RunError::Failed(format!(
            "Predicted-view mode requires an independent worker at {worker_url} that advertises supports_views=true; refusing front-only or mesh-guided fallback"
        )));
    }
    if wants_edit && worker_status["supports_view_edits"].as_bool() != Some(true) {
        return Err(RunError::Failed(
            "Editing a view with prompts requires an updated FLUX.2 Klein reference image worker".into(),
        ));
    }
    let guided = views_requested && !predicted_views && !wants_edit
        && worker_status["supports_guided_views"].as_bool() == Some(true);
    let polar_material_guides = guided
        && worker_status["supports_polar_material_guides"].as_bool() == Some(true)
        && (selected_view.is_none()
            || matches!(selected_view, Some(ReferenceView::Top | ReferenceView::Bottom)));
    if !guided && !predicted_views && !wants_edit && matches!(selected_view, Some(ReferenceView::Top | ReferenceView::Bottom)) {
        return Err(RunError::Failed(
            "An exact top or bottom reference needs an image worker with orthographic mesh guides. Select the local FLUX worker in Settings.".into(),
        ));
    }
    let start_progress = if guided { 0.42 } else { 0.05 };
    enum Submission {
        Candidates(ImageGenerateRequest),
        Views {
            payload: Vec<u8>,
            reference: Option<Vec<u8>>,
        },
        EditView { image: Vec<u8>, view: ReferenceView, prompts: ReferencePrompts, seed: Option<i64> },
    }
    let submission = match request {
        ImageRequest::ObjectViews(_) | ImageRequest::ReplayObjectView { .. } => return Err(RunError::Failed("Object cameras require the calibrated scene renderer".into())),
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
        ImageRequest::FrontAnchor { image, prompts, .. } => Submission::EditView {
            image,
            view: ReferenceView::Front,
            prompts,
            seed,
        },
        ImageRequest::Views {
            mode: _,
            image,
            replacement: Some(ViewReplacement { view, edit_prompts: Some(prompts), .. }),
            ..
        } => Submission::EditView { image, view, prompts, seed },
        ImageRequest::Views { mode: _, anchor_id, image, replacement, .. } => {
            let reference = polar_material_guides.then(|| image.clone());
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
            Submission::Views { payload, reference }
        }
    };

    gpu_runtime::run_worker(state, WorkerType::ImageGen, async {
        let dispatched = Instant::now();
        let submitted = match submission {
            Submission::Candidates(request) => bridge.image_generate(&request).await?,
            Submission::Views { payload, reference } => {
                bridge
                    .image_generate_views(payload, seed, selected_view, guided, reference)
                    .await?
            }
            Submission::EditView { image, view, prompts, seed } => {
                bridge.image_edit_view(image, view, prompts.prompt, prompts.negative_prompt, seed).await?
            }
        };
        record_elapsed("image.submit", dispatched);
        let worker_job_id = submitted.job_id.clone();
        let finished = super::worker_job::await_completion(state, job_id, &submitted, super::worker_job::WorkerStage {
            worker: WorkerType::ImageGen, label: "image", progress: start_progress..0.90,
            queued: if guided { start_progress } else { 0.02 }, timeout: MAX_GENERATION_TIME,
        }, dispatched).await?;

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
            let actual_seed = finished.seeds.get(index as usize).copied().or_else(|| {
                if index == 0 {
                    finished.seed.or(submitted.seed)
                } else {
                    None
                }
            });
            if let Some(seed) = actual_seed {
                seeds.push(seed);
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
            projection: None,
        })
    })
    .await
}

fn is_complete_view_list(views: &[ReferenceView]) -> bool {
    views.len() == ReferenceView::ORDER.len()
        && ReferenceView::ORDER.iter().all(|role| views.contains(role))
}

// ---------------- Review ----------------

/// Reads the persisted rows without applying presentation-only image transforms.
/// Mutations and compare-and-swap paths must use this helper (or `get_reference`)
/// so the database's original file path remains the source of truth.
pub(crate) async fn list_references_raw(state: &AppState, asset_id: Uuid) -> Result<Vec<AssetReference>> {
    ReferenceRepository::list_references_for_asset(state.storage.as_ref(), asset_id).await
}

/// Returns a presentation copy of a reference. Raw rows stay unchanged in storage.
pub(crate) fn normalized_reference_for_output(reference: &AssetReference) -> AssetReference {
    if reference.source != ReferenceSource::Generated
        || reference.model != CRM_MODEL_NAME
        || reference.view != Some(ReferenceView::Bottom)
        || reference.file_path.contains(BOTTOM_GUIDE_ROTATION_MARKER)
    {
        return reference.clone();
    }

    match guide_basis_bottom_path(reference) {
        Ok(path) => {
            let mut output = reference.clone();
            output.file_path = path.to_string_lossy().into_owned();
            output
        }
        Err(error) => {
            tracing::warn!(
                reference_id = %reference.id,
                path = %reference.file_path,
                %error,
                "Could not normalize CRM bottom reference; returning the original path"
            );
            reference.clone()
        }
    }
}

fn guide_basis_bottom_path(reference: &AssetReference) -> std::result::Result<PathBuf, String> {
    let raw_path = Path::new(&reference.file_path);
    let raw_bytes = std::fs::read(raw_path).map_err(|error| error.to_string())?;
    let content_hash = format!("{:x}", Sha256::digest(&raw_bytes));
    let stem = raw_path.file_stem().and_then(|value| value.to_str()).unwrap_or("reference");
    let derived_path = raw_path.with_file_name(format!(
        "{stem}{BOTTOM_GUIDE_ROTATION_MARKER}{content_hash}.png"
    ));

    if derived_path.is_file() {
        return Ok(derived_path);
    }

    let rotated = rotate_png_180(&raw_bytes)?;
    write_derived_png_atomically(&derived_path, &rotated)?;
    Ok(derived_path)
}

fn rotate_png_180(input: &[u8]) -> std::result::Result<Vec<u8>, String> {
    let mut decoder = png::Decoder::new(Cursor::new(input));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
    let mut decoded = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut decoded).map_err(|error| error.to_string())?;
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("palette PNG was not expanded".into()),
    };
    let bytes_per_sample = match info.bit_depth {
        png::BitDepth::Eight => 1,
        png::BitDepth::Sixteen => 2,
        _ => return Err(format!("unsupported expanded PNG bit depth: {:?}", info.bit_depth)),
    };
    let bytes_per_pixel = channels * bytes_per_sample;
    let expected_len = (info.width as usize)
        .checked_mul(info.height as usize)
        .and_then(|pixels| pixels.checked_mul(bytes_per_pixel))
        .ok_or_else(|| "PNG dimensions overflow the address space".to_owned())?;
    let source = &decoded[..info.buffer_size()];
    if source.len() != expected_len {
        return Err("unexpected decoded PNG buffer size".into());
    }

    let mut rotated = vec![0; expected_len];
    for y in 0..info.height as usize {
        for x in 0..info.width as usize {
            let source_offset = (y * info.width as usize + x) * bytes_per_pixel;
            let target_offset = ((info.height as usize - 1 - y) * info.width as usize
                + (info.width as usize - 1 - x))
                * bytes_per_pixel;
            rotated[target_offset..target_offset + bytes_per_pixel]
                .copy_from_slice(&source[source_offset..source_offset + bytes_per_pixel]);
        }
    }

    let mut output = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut output, info.width, info.height);
        encoder.set_color(info.color_type);
        encoder.set_depth(info.bit_depth);
        let mut writer = encoder.write_header().map_err(|error| error.to_string())?;
        writer.write_image_data(&rotated).map_err(|error| error.to_string())?;
    }
    Ok(output)
}

fn write_derived_png_atomically(path: &Path, bytes: &[u8]) -> std::result::Result<(), String> {
    let directory = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;
    if path.is_file() {
        return Ok(());
    }

    let mut temporary = tempfile::NamedTempFile::new_in(directory).map_err(|error| error.to_string())?;
    temporary.write_all(bytes).map_err(|error| error.to_string())?;
    temporary.as_file().sync_all().map_err(|error| error.to_string())?;
    match temporary.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == std::io::ErrorKind::AlreadyExists && path.is_file() => Ok(()),
        Err(error) => Err(error.error.to_string()),
    }
}

pub async fn list_references(state: &AppState, asset_id: Uuid) -> Result<Vec<AssetReference>> {
    Ok(list_references_raw(state, asset_id)
        .await?
        .iter()
        .map(normalized_reference_for_output)
        .collect())
}

/// Number of approved images still on disk. Unlike [`approved_references`], an incomplete
/// six-view set does not fail, so status bookkeeping and listings keep working.
pub async fn approved_image_count(state: &AppState, asset_id: Uuid) -> Result<usize> {
    Ok(list_references_raw(state, asset_id)
        .await?
        .iter()
        .filter(|r| r.status == ReferenceStatus::Approved && Path::new(&r.file_path).is_file())
        .count())
}

/// Lists usable approved references for status checks and reference-set management.
pub async fn approved_references(state: &AppState, asset_id: Uuid) -> Result<Vec<AssetReference>> {
    let approved: Vec<_> = list_references_raw(state, asset_id)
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
        return Ok(ordered_view_set(views)?
            .iter()
            .map(normalized_reference_for_output)
            .collect());
    }
    Ok(approved.into_iter()
        .filter(|reference| Path::new(&reference.file_path).is_file())
        .map(|reference| normalized_reference_for_output(&reference))
        .collect())
}

pub(crate) async fn approved_view_set(
    state: &AppState,
    asset_id: Uuid,
    job_id: Uuid,
) -> Result<Vec<AssetReference>> {
    let views = list_references_raw(state, asset_id)
        .await?
        .into_iter()
        .filter(|reference| {
            reference.asset_id == asset_id
                && reference.job_id == Some(job_id)
                && reference.view.is_some()
                && reference.status == ReferenceStatus::Approved
        })
        .collect();
    Ok(ordered_view_set(views)?
        .iter()
        .map(normalized_reference_for_output)
        .collect())
}

/// Resolves the approved image used by the single-image 3D worker.
pub(crate) async fn geometry_reference(state: &AppState, asset_id: Uuid) -> Result<Option<AssetReference>> {
    let references = list_references_raw(state, asset_id).await?;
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
    let views = list_references_raw(state, asset_id).await?.into_iter()
        .filter(|reference| reference.job_id == Some(job_id) && reference.view.is_some())
        .collect();
    ordered_view_set(views)?;
    let approved = ReferenceRepository::approve_reference_set(state.storage.as_ref(), asset_id, job_id).await?;
    promote_asset(state, asset_id).await?;
    Ok(ordered_view_set(approved)?
        .iter()
        .map(normalized_reference_for_output)
        .collect())
}

async fn get_reference(state: &AppState, id: Uuid) -> Result<AssetReference> {
    ReferenceRepository::get_reference(state.storage.as_ref(), id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Reference image {id} not found")))
}

fn source_for_view_set(
    references: &[AssetReference],
    job_id: Uuid,
    asset_id: Uuid,
    project_id: Uuid,
) -> Option<Uuid> {
    let views: Vec<_> = references
        .iter()
        .filter(|reference| reference.job_id == Some(job_id) && reference.view.is_some())
        .collect();
    let roles = views
        .iter()
        .filter_map(|reference| reference.view)
        .collect::<Vec<_>>();
    if !is_complete_view_list(&roles) || views.len() != ReferenceView::ORDER.len() {
        return None;
    }
    let front = views.iter().find(|reference| reference.view == Some(ReferenceView::Front))?;
    let anchor_id = front
        .prompt
        .lines()
        .next()?
        .strip_prefix(VIEW_ANCHOR_PREFIX)?
        .parse::<Uuid>()
        .ok()?;
    let anchor = references.iter().find(|reference| reference.id == anchor_id)?;
    if anchor.asset_id != asset_id
        || anchor.project_id != project_id
        || anchor.status == ReferenceStatus::Rejected
        || anchor.view.is_some()
    {
        return None;
    }

    let source_id = if anchor.prompt.lines().next().is_some_and(|line| {
        line.starts_with(FRONT_ANCHOR_PREFIX)
    }) {
        prepared_front_source_id(anchor)?
    } else {
        anchor.id
    };
    let source = references.iter().find(|reference| reference.id == source_id)?;
    if source.asset_id != asset_id
        || source.project_id != project_id
        || source.status == ReferenceStatus::Rejected
        || source.view.is_some()
        || is_prepared_front_anchor(source)
    {
        return None;
    }
    Some(source.id)
}

/// Only the complete approved set belonging to this exact concept can guide a repaint.
pub(crate) fn paint_view_set<'a>(
    refs: &'a [AssetReference],
    concept: &AssetReference,
) -> Vec<&'a AssetReference> {
    let views: Vec<_> = refs
        .iter()
        .filter(|r| r.status == ReferenceStatus::Approved && r.view.is_some())
        .collect();
    let Some(job) = views.first().and_then(|v| v.job_id) else {
        return Vec::new();
    };
    if views.len() != ReferenceView::ORDER.len()
        || views.iter().any(|v| v.job_id != Some(job) || !Path::new(&v.file_path).is_file())
        || source_for_view_set(refs, job, concept.asset_id, concept.project_id) != Some(concept.id)
    {
        return Vec::new();
    }
    views
}

/// Selects a concept image for image-to-3D.
///
/// Other generated concepts are demoted. A six-view set is demoted only when its saved
/// source metadata explicitly points to a different concept. Uploaded references stay usable.
pub async fn approve_reference(state: &AppState, id: Uuid) -> Result<AssetReference> {
    let reference = get_reference(state, id).await?;
    if reference.view.is_some() {
        return Err(LudiumError::ValidationError("Approve this set as six views together".into()));
    }
    if is_prepared_front_anchor(&reference) {
        return Err(LudiumError::ValidationError(
            "A prepared front anchor is technical. Approve its original concept instead".into(),
        ));
    }

    let references = list_references_raw(state, reference.asset_id).await?;
    let mut view_sets_to_clear = Vec::new();
    for candidate in &references {
        let Some(job_id) = candidate.job_id.filter(|_| candidate.view.is_some()) else {
            continue;
        };
        if candidate.source == ReferenceSource::Generated
            && !view_sets_to_clear.contains(&job_id)
            && source_for_view_set(
                &references,
                job_id,
                reference.asset_id,
                reference.project_id,
            ).is_some_and(|source_id| source_id != reference.id)
        {
            view_sets_to_clear.push(job_id);
        }
    }
    let approved = ReferenceRepository::approve_reference(
        state.storage.as_ref(),
        id,
        &view_sets_to_clear,
    )
    .await?;
    promote_asset(state, approved.asset_id).await?;
    Ok(normalized_reference_for_output(&approved))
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
    generation_service::validate_reference_images(images)?;
    let dir = references_dir(state, asset);
    tokio::fs::create_dir_all(&dir).await?;
    let mut saved = Vec::with_capacity(images.len());
    for img in images {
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
    let reference = normalized_reference_for_output(&get_reference(state, id).await?);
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

    #[tokio::test]
    async fn crm_bottom_is_rotated_once_in_a_stable_derived_png() {
        let directory = tempfile::tempdir().unwrap();
        let (state, asset, _) = setup("http://127.0.0.1:1").await;
        let raw_path = directory.path().join("crm-bottom.png");
        let source_pixels: [[u8; 3]; 6] = [
            [255, 0, 0], [0, 255, 0], [0, 0, 255],
            [255, 255, 0], [255, 0, 255], [0, 255, 255],
        ];
        let mut raw_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut raw_bytes, 3, 2);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&source_pixels.concat()).unwrap();
        }
        std::fs::write(&raw_path, &raw_bytes).unwrap();
        let reference = AssetReference {
            id: Uuid::new_v4(),
            asset_id: asset.id,
            project_id: asset.project_id,
            file_path: raw_path.to_string_lossy().into_owned(),
            source: ReferenceSource::Generated,
            status: ReferenceStatus::Candidate,
            prompt: "CRM camera render".into(),
            negative_prompt: String::new(),
            seed: Some(11),
            model: CRM_MODEL_NAME.into(),
            model_version: "test".into(),
            job_id: None,
            view: Some(ReferenceView::Bottom),
            created_at: Utc::now(),
        };

        let first = normalized_reference_for_output(&reference);
        ReferenceRepository::save_reference(state.storage.as_ref(), &reference).await.unwrap();
        let (preview, mime) = read_reference_image(&state, reference.id).await.unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(preview, std::fs::read(&first.file_path).unwrap());
        assert_ne!(first.file_path, reference.file_path);
        assert!(first.file_path.contains(BOTTOM_GUIDE_ROTATION_MARKER));
        assert_eq!(std::fs::read(&raw_path).unwrap(), raw_bytes, "raw PNG must not be modified");
        let first_bytes = std::fs::read(&first.file_path).unwrap();
        let second = normalized_reference_for_output(&reference);
        let repeated = normalized_reference_for_output(&first);
        assert_eq!(second.file_path, first.file_path);
        assert_eq!(repeated.file_path, first.file_path, "derived paths must not be rotated twice");
        assert_eq!(std::fs::read(&first.file_path).unwrap(), first_bytes);

        let decoder = png::Decoder::new(Cursor::new(first_bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut decoded).unwrap();
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        let expected: Vec<u8> = [source_pixels[5], source_pixels[4], source_pixels[3],
            source_pixels[2], source_pixels[1], source_pixels[0]].concat();
        assert_eq!(&decoded[..info.buffer_size()], expected.as_slice());

        let mut flux_reference = reference.clone();
        flux_reference.model = "black-forest-labs/FLUX.2-klein-4B".into();
        assert_eq!(normalized_reference_for_output(&flux_reference).file_path, reference.file_path);
        let mut uploaded_reference = reference.clone();
        uploaded_reference.source = ReferenceSource::Uploaded;
        assert_eq!(normalized_reference_for_output(&uploaded_reference).file_path, reference.file_path);
        let mut front_reference = reference.clone();
        front_reference.view = Some(ReferenceView::Front);
        assert_eq!(normalized_reference_for_output(&front_reference).file_path, reference.file_path);
    }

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

    #[test]
    fn independent_view_endpoint_prefers_setting_then_environment_then_local_crm() {
        assert_eq!(
            choose_independent_view_url(Some(" http://settings:8004/ "), Some("http://env:8004")),
            "http://settings:8004/"
        );
        assert_eq!(
            choose_independent_view_url(Some("  "), Some("http://env:8004")),
            "http://env:8004"
        );
        assert_eq!(choose_independent_view_url(None, Some(" ")), DEFAULT_INDEPENDENT_VIEW_URL);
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
        let guided_supported = Arc::new(AtomicBool::new(false));
        let worker_guided_supported = guided_supported.clone();
        let url = fake_route_server(Arc::new(move |line: &str| -> FakeResponse {
            if line.starts_with("GET /status") {
                let edits = worker_edits_supported.load(Ordering::SeqCst);
                let guided = worker_guided_supported.load(Ordering::SeqCst);
                let body = serde_json::json!({
                    "model_name": "flux-test",
                    "supports_views": true,
                    "supports_guided_views": guided,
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
            } else if line.starts_with("POST /generate/views?view=top ") {
                (200, "application/json", br#"{"job_id":"retry","status":"queued","progress":0.0}"#.to_vec())
            } else if line.starts_with("POST /generate/views?view=bottom ") {
                (200, "application/json", br#"{"job_id":"invalid","status":"queued","progress":0.0}"#.to_vec())
            } else if line.starts_with("GET /jobs/retry/result/0 ") {
                (200, "image/png", b"\x89PNG-new-top".to_vec())
            } else if line.starts_with("GET /jobs/retry ") {
                (200, "application/json", br#"{"job_id":"retry","status":"completed","progress":1.0,"result_count":1,"model_name":"flux-test","views":["top"],"seeds":[35],"generation_parameters":{"camera_guides":"orthographic_mesh"}}"#.to_vec())
            } else if line.starts_with("GET /jobs/invalid ") {
                (200, "application/json", br#"{"job_id":"invalid","status":"completed","progress":1.0,"result_count":1,"views":["top"],"generation_parameters":{"camera_guides":"orthographic_mesh"}}"#.to_vec())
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
        let geometry_guide_calls = Arc::new(AtomicUsize::new(0));
        let worker_geometry_guide_calls = geometry_guide_calls.clone();
        let geometry_url = fake_route_server(Arc::new(move |line: &str| -> FakeResponse {
            if line.starts_with("POST /render/view-guides ") {
                worker_geometry_guide_calls.fetch_add(1, Ordering::SeqCst);
                (200, "application/zip", b"PK\x03\x04guided".to_vec())
            } else {
                (404, "application/json", br#"{"detail":"unexpected geometry request"}"#.to_vec())
            }
        })).await;
        let (state, asset, data_dir) = setup(&url).await;
        SettingsRepository::set_setting(state.storage.as_ref(), "geometry_url", &geometry_url)
            .await
            .unwrap();
        let anchors = add_uploaded_references(&state, &asset, &[
            ReferenceImage { bytes: b"anchor".to_vec(), filename: "anchor.png".into() },
        ]).await.unwrap();
        let job = start_reference_views(&state, asset.id, anchors[0].id, Some(11)).await.unwrap();
        let finished = wait_terminal(&state, job.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);
        assert_eq!(approved_references(&state, asset.id).await.unwrap().len(), 1);
        let views = approve_reference_views(&state, asset.id, job.id).await.unwrap();
        assert_eq!(views.iter().map(|view| view.view.unwrap()).collect::<Vec<_>>(), ReferenceView::ORDER);
        let selected = approved_view_set(&state, asset.id, job.id).await.unwrap();
        assert_eq!(selected.iter().map(|view| view.view.unwrap()).collect::<Vec<_>>(), ReferenceView::ORDER);
        assert!(approved_view_set(&state, asset.id, Uuid::new_v4()).await.is_err());
        assert!(views.iter().all(|view| view.model == "flux-test"));
        assert_eq!(std::fs::read(&views[0].file_path).unwrap(), b"\x89PNG-5");
        assert_eq!(std::fs::read(&views[5].file_path).unwrap(), b"\x89PNG-0");
        assert_eq!(approved_references(&state, asset.id).await.unwrap().len(), 6);
        let geometry_input = geometry_reference(&state, asset.id).await.unwrap().unwrap();
        assert_eq!(geometry_input.view, Some(ReferenceView::Front));
        assert!(approve_reference(&state, views[0].id).await.is_err());

        let guide_mesh_path = data_dir.join("concept-guide.glb");
        std::fs::write(&guide_mesh_path, b"glTF guide mesh").unwrap();
        asset_service::add_asset_version(
            &state,
            asset.id,
            VersionSource::Generated,
            guide_mesh_path.to_string_lossy().into_owned(),
            "glb".into(),
            Some(ludium_core::domain::asset_version::Provenance {
                id: Uuid::new_v4(),
                version_id: Uuid::nil(),
                generator: "test".into(),
                model: "test".into(),
                model_version: "test".into(),
                seed: Some(11),
                prompt: "test guide".into(),
                asset_spec_version: 1,
                reference_images: vec![anchors[0].id.to_string()],
                generation_parameters: serde_json::json!({
                    "reference_ids": [anchors[0].id.to_string()]
                }),
                processing_pipeline: vec![],
                created_at: Utc::now(),
            }),
        )
        .await
        .unwrap();
        guided_supported.store(true, Ordering::SeqCst);

        let blank = ReferencePrompts { prompt: " ".into(), negative_prompt: "\n".into() };
        let retry = start_reference_view_regeneration(&state, asset.id, views[4].id, Some(blank)).await.unwrap();
        let finished = wait_terminal(&state, retry.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);
        assert!(geometry_guide_calls.load(Ordering::SeqCst) > 0);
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
    async fn direct_flux_and_its_replay_keep_the_same_concept_worker_and_seed() {
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let url = fake_route_server(Arc::new(move |request: &str| -> FakeResponse {
            if request.starts_with("GET /status") {
                (200, "application/json", br#"{"model_name":"black-forest-labs/FLUX.2-klein-4B","supports_views":true,"supports_guided_views":true,"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /model/unload") {
                (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /generate/views") {
                recorded.lock().unwrap().push(request.to_string());
                (200, "application/json", br#"{"job_id":"direct","status":"queued","progress":0.0}"#.to_vec())
            } else if request.starts_with("GET /jobs/direct/result/") {
                (200, "image/png", b"\x89PNG-generated".to_vec())
            } else if request.starts_with("GET /jobs/direct ") {
                (200, "application/json", br#"{"job_id":"direct","status":"completed","progress":1.0,"result_count":6,"model_name":"black-forest-labs/FLUX.2-klein-4B","model_revision":"fixture","views":["front","back","left","right","top","bottom"],"seeds":[17,17,17,17,17,17]}"#.to_vec())
            } else {
                (404, "application/json", b"{}".to_vec())
            }
        })).await;
        let (state, asset, data_dir) = setup(&url).await;
        for key in ["independent_view_url", "geometry_url", "multi_view_url"] {
            SettingsRepository::set_setting(state.storage.as_ref(), key, "http://127.0.0.1:9").await.unwrap();
        }
        let anchor = add_uploaded_references(&state, &asset, &[
            ReferenceImage { bytes: b"ORIGINAL-CONCEPT".to_vec(), filename: "concept.png".into() }
        ]).await.unwrap().remove(0);
        let job = start_flux_reference_views(&state, asset.id, anchor.id, Some(17)).await.unwrap();
        let done = wait_terminal(&state, job.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        let refs = list_references(&state, asset.id).await.unwrap();
        let bottom = refs.iter().find(|r| r.view == Some(ReferenceView::Bottom)).unwrap();
        assert!(is_direct_flux_view(bottom));
        let retry = start_reference_view_regeneration(&state, asset.id, bottom.id, None).await.unwrap();
        let done = wait_terminal(&state, retry.id).await;
        assert_eq!(done.status, JobStatus::Ready, "{:?}", done.error);
        let refreshed = get_reference(&state, bottom.id).await.unwrap();
        assert_eq!(refreshed.job_id, Some(job.id));
        assert_eq!(refreshed.view, bottom.view);
        assert!(is_direct_flux_view(&refreshed));
        let sent = requests.lock().unwrap();
        assert_eq!(sent.len(), 2);
        assert!(sent.iter().all(|q| q.contains("seed=17") && q.contains("ORIGINAL-CONCEPT")));
        assert!(sent[1].contains("view=bottom"));
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn predicted_views_use_only_the_concept_image_and_skip_mesh_guides() {
        let submits = Arc::new(AtomicUsize::new(0));
        let concept_only_payload = Arc::new(AtomicBool::new(false));
        let worker_submits = submits.clone();
        let worker_payload = concept_only_payload.clone();
        let url = fake_route_server(Arc::new(move |request: &str| -> FakeResponse {
            if request.starts_with("GET /status") {
                (200, "application/json", br#"{"model_name":"crm-test","model_revision":"crm-rev","supports_views":true,"supports_guided_views":true,"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /model/unload") {
                (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /generate/views") {
                worker_submits.fetch_add(1, Ordering::SeqCst);
                let body = request.split("\r\n\r\n").nth(1).unwrap_or_default();
                worker_payload.store(
                    request.to_ascii_lowercase().contains("content-type: application/octet-stream")
                        && body.contains("CONCEPT-PNG")
                        && !request.contains("guides.zip"),
                    Ordering::SeqCst,
                );
                (200, "application/json", br#"{"job_id":"predicted","status":"queued","progress":0.0}"#.to_vec())
            } else if request.starts_with("GET /jobs/predicted/result/") {
                let index = request.split('/').nth(4).unwrap().split_whitespace().next().unwrap();
                let mut png = b"\x89PNG-".to_vec();
                png.extend_from_slice(index.as_bytes());
                (200, "image/png", png)
            } else if request.starts_with("GET /jobs/predicted ") {
                (200, "application/json", br#"{"job_id":"predicted","status":"completed","progress":1.0,"result_count":6,"model_name":"crm-test","model_revision":"crm-rev","views":["front","back","left","right","top","bottom"],"seeds":[17,17,17,17,17,17]}"#.to_vec())
            } else {
                (404, "application/json", br#"{"detail":"unexpected request"}"#.to_vec())
            }
        })).await;
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        SettingsRepository::set_setting(state.storage.as_ref(), "independent_view_url", &url)
            .await
            .unwrap();
        SettingsRepository::set_setting(state.storage.as_ref(), "geometry_url", "http://127.0.0.1:9")
            .await
            .unwrap();
        let anchor = add_uploaded_references(
            &state,
            &asset,
            &[ReferenceImage { bytes: b"CONCEPT-PNG".to_vec(), filename: "concept.png".into() }],
        )
        .await
        .unwrap()
        .remove(0);

        let job = start_predicted_reference_views(&state, asset.id, anchor.id, Some(17)).await.unwrap();
        let finished = wait_terminal(&state, job.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);
        assert_eq!(submits.load(Ordering::SeqCst), 1);
        assert!(concept_only_payload.load(Ordering::SeqCst));

        let generated = list_references(&state, asset.id)
            .await
            .unwrap()
            .into_iter()
            .filter(|reference| reference.job_id == Some(job.id))
            .collect::<Vec<_>>();
        let ordered = ordered_view_set(generated).unwrap();
        assert_eq!(ordered.len(), ReferenceView::ORDER.len());
        assert_eq!(ordered.iter().map(|reference| reference.view.unwrap()).collect::<Vec<_>>(), ReferenceView::ORDER);
        assert!(ordered.iter().all(|reference| reference.prompt.contains(
            "Reference-relative only; the facade orientation is not geometrically calibrated."
        )));
        assert_eq!(verified_front_anchor_from_set(&ordered), None);
        assert!(ordered.iter().all(|reference| reference.status == ReferenceStatus::Candidate
            && reference.source == ReferenceSource::Generated
            && reference.job_id == Some(job.id)
            && reference.model == "crm-test"
            && reference.seed == Some(17)));
        assert_eq!(std::fs::read(&ordered[0].file_path).unwrap(), b"\x89PNG-0");
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn front_anchor_is_a_separate_flux_front_candidate_with_worker_seed() {
        let captured_request = Arc::new(std::sync::Mutex::new(None::<String>));
        let worker_request = captured_request.clone();
        let image_url = fake_route_server(Arc::new(move |request: &str| -> FakeResponse {
            if request.starts_with("GET /status") {
                (200, "application/json", br#"{"model_name":"flux-front-test","model_revision":"front-rev","supports_view_edits":true,"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /model/unload") {
                (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /generate/views/edit ") {
                *worker_request.lock().unwrap() = Some(request.to_owned());
                (200, "application/json", br#"{"job_id":"front-anchor","status":"queued","progress":0.0,"seed":29}"#.to_vec())
            } else if request.starts_with("GET /jobs/front-anchor/result/0 ") {
                (200, "image/png", b"\x89PNG-front-anchor".to_vec())
            } else if request.starts_with("GET /jobs/front-anchor ") {
                (200, "application/json", br#"{"job_id":"front-anchor","status":"completed","progress":1.0,"result_count":1,"seed":29,"model_name":"flux-front-test","model_revision":"front-rev","views":["front"],"generation_parameters":{"view_edit":true}}"#.to_vec())
            } else {
                (404, "application/json", br#"{"detail":"unexpected request"}"#.to_vec())
            }
        })).await;
        let (state, asset, data_dir) = setup(&image_url).await;
        SettingsRepository::set_setting(state.storage.as_ref(), "geometry_url", "http://127.0.0.1:9")
            .await
            .unwrap();
        let source = add_uploaded_references(
            &state,
            &asset,
            &[ReferenceImage { bytes: b"CONCEPT-PNG-IDENTITY".to_vec(), filename: "concept.png".into() }],
        )
        .await
        .unwrap()
        .remove(0);
        let source_before = get_reference(&state, source.id).await.unwrap();

        let job = start_front_reference(
            &state,
            asset.id,
            source.id,
            "bell and arched entry".into(),
            Some(29),
        )
        .await
        .unwrap();
        let finished = wait_terminal(&state, job.id).await;
        assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);

        let request = captured_request.lock().unwrap().clone().expect("front edit request");
        assert!(request.starts_with("POST /generate/views/edit "));
        assert!(request.contains("name=\"image\"; filename=\"view.png\""));
        assert!(request.contains("CONCEPT-PNG-IDENTITY"));
        assert!(request.contains("name=\"view\"\r\n\r\nfront\r\n"));
        assert!(request.contains("name=\"seed\"\r\n\r\n29\r\n"));
        assert!(request.contains("Front landmark: bell and arched entry"));
        assert!(request.contains("same object"));
        assert!(request.contains("physical proportions"));
        assert!(request.contains("strict frontal orthographic projection"));
        assert!(request.contains("camera is level"));
        assert!(request.contains("perpendicular to the facade or indicated front feature"));
        assert!(request.contains("remove visible side walls and roof surfaces seen from above"));
        assert!(request.contains("plain neutral studio background"));
        assert!(request.contains("perspective, three-quarter angle, visible side wall"));
        assert!(!request.contains(&source.id.to_string()), "technical UUID should remain provenance metadata");

        let source_after = get_reference(&state, source.id).await.unwrap();
        assert_eq!(source_after.file_path, source_before.file_path);
        assert_eq!(source_after.prompt, source_before.prompt);
        assert_eq!(source_after.status, ReferenceStatus::Approved);
        assert!(Path::new(&source_after.file_path).is_file());

        let candidates = list_references(&state, asset.id)
            .await
            .unwrap()
            .into_iter()
            .filter(|reference| reference.job_id == Some(job.id))
            .collect::<Vec<_>>();
        assert_eq!(candidates.len(), 1);
        let candidate = &candidates[0];
        assert_ne!(candidate.id, source.id);
        assert_eq!(candidate.source, ReferenceSource::Generated);
        assert_eq!(candidate.status, ReferenceStatus::Candidate);
        assert_eq!(candidate.view, None);
        assert_eq!(candidate.job_id, Some(job.id));
        assert_eq!(candidate.seed, Some(29));
        assert_eq!(candidate.model, "flux-front-test");
        assert!(candidate.prompt.starts_with(FRONT_ANCHOR_PREFIX));
        assert!(candidate.prompt.contains(&source.id.to_string()));
        assert!(candidate.prompt.contains("Front landmark: bell and arched entry"));
        assert_eq!(std::fs::read(&candidate.file_path).unwrap(), b"\x89PNG-front-anchor");
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[test]
    fn verified_front_anchor_marker_requires_preparation_and_approval() {
        let asset_id = Uuid::new_v4();
        let project_id = Uuid::new_v4();
        let concept_id = Uuid::new_v4();
        let prepared = AssetReference {
            id: Uuid::new_v4(),
            asset_id,
            project_id,
            file_path: "prepared-front.png".into(),
            source: ReferenceSource::Generated,
            status: ReferenceStatus::Candidate,
            prompt: front_anchor_metadata_prompt(concept_id, "bell opening"),
            negative_prompt: String::new(),
            seed: Some(19),
            model: "FLUX.2 Klein".into(),
            model_version: "test".into(),
            job_id: Some(Uuid::new_v4()),
            view: None,
            created_at: Utc::now(),
        };

        let candidate_prompt = predicted_view_prompt(&prepared);
        assert!(candidate_prompt.contains("Reference-relative only"));
        assert!(!candidate_prompt.contains(VERIFIED_FRONT_ANCHOR_MARKER));
        assert!(is_prepared_front_anchor(&prepared));

        let mut approved_front = prepared.clone();
        approved_front.status = ReferenceStatus::Approved;
        let verified_prompt = predicted_view_prompt(&approved_front);
        assert!(verified_prompt.contains(&format!(
            "{VERIFIED_FRONT_ANCHOR_MARKER}{}",
            approved_front.id
        )));
        assert!(verified_prompt.contains(&format!("Prepared from concept reference: {concept_id}")));
        assert!(verified_prompt.contains("Front landmark: bell opening"));

        let set_id = Uuid::new_v4();
        let views: Vec<_> = ReferenceView::ORDER
            .into_iter()
            .map(|view| AssetReference {
                id: Uuid::new_v4(),
                asset_id,
                project_id,
                file_path: format!("{view}.png"),
                source: ReferenceSource::Generated,
                status: ReferenceStatus::Approved,
                prompt: verified_prompt.clone(),
                negative_prompt: String::new(),
                seed: Some(19),
                model: "CRM".into(),
                model_version: "test".into(),
                job_id: Some(set_id),
                view: Some(view),
                created_at: Utc::now(),
            })
            .collect();
        assert_eq!(verified_front_anchor_from_set(&views), Some(approved_front.id));

        let mut unapproved = views.clone();
        unapproved[0].status = ReferenceStatus::Candidate;
        assert_eq!(verified_front_anchor_from_set(&unapproved), None);
        let mut reference_relative = views;
        reference_relative[0].prompt = format!("{VIEW_ANCHOR_PREFIX}{}\nReference-relative only", approved_front.id);
        assert_eq!(verified_front_anchor_from_set(&reference_relative), None);
    }

    #[test]
    fn a_replaced_left_slot_inherits_the_object_camera_record_from_its_siblings() {
        let concept = Uuid::new_v4();
        let set = Uuid::new_v4();
        let projection = serde_json::json!({
            "source_concept_id":concept,"source_pose":"three_quarter","concept_sha256":"original",
            "coarse_geometry_sha256":"same-mesh","front_model":{"seeds":[7]},"view_model":{"seeds":[11]}
        });
        let original = AssetReference {
            id:Uuid::new_v4(),asset_id:Uuid::new_v4(),project_id:Uuid::new_v4(),file_path:"front.png".into(),
            source:ReferenceSource::Generated,status:ReferenceStatus::Approved,
            prompt:format!("{}\nObject camera projection: {projection}",object_set_prompt(concept,"Public entrance")),
            negative_prompt:String::new(),seed:Some(11),model:"Ludium/ObjectViews".into(),
            model_version:"3".into(),job_id:Some(set),view:Some(ReferenceView::Front),created_at:Utc::now(),
        };
        let mut replaced = original.clone();
        replaced.id=Uuid::new_v4();
        replaced.view=Some(ReferenceView::Left);
        replaced.model="FLUX".into();
        replaced.seed=Some(992);
        replaced.prompt=format!("{VIEW_ANCHOR_PREFIX}{concept}\nOrthographic cameras follow one geometry guide.");
        let members=[replaced,original];
        let (sibling, saved)=set_projection(&members).unwrap().unwrap();
        assert_eq!(sibling.view,Some(ReferenceView::Front));
        assert_eq!(saved,projection);
        let mut inconsistent=members[1].clone();
        let mut other=projection.clone();
        other["coarse_geometry_sha256"]=serde_json::json!("another mesh");
        inconsistent.prompt=format!("{VIEW_ANCHOR_PREFIX}{concept}\nObject camera projection: {other}");
        assert!(set_projection(&[members[1].clone(),inconsistent]).is_err());
    }

    #[tokio::test]
    async fn predicted_views_fail_if_the_worker_does_not_advertise_six_views() {
        let submits = Arc::new(AtomicUsize::new(0));
        let worker_submits = submits.clone();
        let url = fake_route_server(Arc::new(move |request: &str| -> FakeResponse {
            if request.starts_with("GET /status") {
                (200, "application/json", br#"{"model_name":"single-view","supports_views":false,"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /model/unload") {
                (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
            } else if request.starts_with("POST /generate") {
                worker_submits.fetch_add(1, Ordering::SeqCst);
                (200, "application/json", br#"{"job_id":"unexpected","status":"queued","progress":0.0}"#.to_vec())
            } else {
                (404, "application/json", br#"{"detail":"unexpected request"}"#.to_vec())
            }
        })).await;
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        SettingsRepository::set_setting(state.storage.as_ref(), "independent_view_url", &url)
            .await
            .unwrap();
        let anchor = add_uploaded_references(
            &state,
            &asset,
            &[ReferenceImage { bytes: b"CONCEPT-PNG".to_vec(), filename: "concept.png".into() }],
        )
        .await
        .unwrap()
        .remove(0);

        let job = start_predicted_reference_views(&state, asset.id, anchor.id, Some(17)).await.unwrap();
        let finished = wait_terminal(&state, job.id).await;
        assert_eq!(finished.status, JobStatus::Failed);
        assert!(finished.error.unwrap().contains("supports_views=true"));
        assert_eq!(submits.load(Ordering::SeqCst), 0);
        assert!(list_references(&state, asset.id).await.unwrap().iter().all(|reference| reference.job_id != Some(job.id)));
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
    async fn test_selecting_concepts_preserves_only_their_approved_view_sets() {
        let (state, asset, data_dir) = setup("http://127.0.0.1:9").await;
        std::fs::create_dir_all(&data_dir).unwrap();
        let now = Utc::now();
        let concept_a_id = Uuid::new_v4();
        let concept_b_id = Uuid::new_v4();
        let anchor_a_id = Uuid::new_v4();
        let set_a_job_id = Uuid::new_v4();
        let make_reference = |id, prompt: String, status, view, job_id| {
            let file_path = data_dir.join(format!("{id}.png"));
            std::fs::write(&file_path, b"test PNG").unwrap();
            AssetReference {
                id,
                asset_id: asset.id,
                project_id: asset.project_id,
                file_path: file_path.to_string_lossy().into_owned(),
                source: ReferenceSource::Generated,
                status,
                prompt,
                negative_prompt: String::new(),
                seed: Some(11),
                model: "crm-test".into(),
                model_version: "crm-revision".into(),
                job_id,
                view,
                created_at: now,
            }
        };
        let concept_a = make_reference(
            concept_a_id,
            "Kiosk concept A".into(),
            ReferenceStatus::Candidate,
            None,
            Some(Uuid::new_v4()),
        );
        let concept_b = make_reference(
            concept_b_id,
            "Kiosk concept B".into(),
            ReferenceStatus::Approved,
            None,
            Some(Uuid::new_v4()),
        );
        let prepared_anchor = make_reference(
            anchor_a_id,
            front_anchor_metadata_prompt(concept_a_id, "closed service window"),
            ReferenceStatus::Candidate,
            None,
            Some(Uuid::new_v4()),
        );
        for reference in [&concept_a, &concept_b, &prepared_anchor] {
            ReferenceRepository::save_reference(state.storage.as_ref(), reference)
                .await
                .unwrap();
        }

        let set_a: Vec<_> = ReferenceView::ORDER
            .into_iter()
            .map(|view| {
                make_reference(
                    Uuid::new_v4(),
                    format!("{VIEW_ANCHOR_PREFIX}{anchor_a_id}\nCRM-specific {view} body"),
                    ReferenceStatus::Candidate,
                    Some(view),
                    Some(set_a_job_id),
                )
            })
            .collect();
        ReferenceRepository::save_reference_set(state.storage.as_ref(), &set_a)
            .await
            .unwrap();
        ReferenceRepository::approve_reference_set(state.storage.as_ref(), asset.id, set_a_job_id)
            .await
            .unwrap();

        // The technical image is resolved through its provenance and can never
        // displace the concept from which this six-view set was generated.
        let selected_a = approve_reference(&state, concept_a_id).await.unwrap();
        assert_eq!(selected_a.status, ReferenceStatus::Approved);
        assert!(approve_reference(&state, anchor_a_id).await.is_err());
        assert_eq!(
            ReferenceRepository::get_reference(state.storage.as_ref(), concept_a_id)
                .await
                .unwrap()
                .unwrap()
                .status,
            ReferenceStatus::Approved
        );
        assert_eq!(
            ReferenceRepository::get_reference(state.storage.as_ref(), anchor_a_id)
                .await
                .unwrap()
                .unwrap()
                .status,
            ReferenceStatus::Candidate
        );
        assert!(ReferenceRepository::list_references_for_asset(state.storage.as_ref(), asset.id)
            .await
            .unwrap()
            .into_iter()
            .filter(|reference| reference.job_id == Some(set_a_job_id))
            .all(|reference| reference.status == ReferenceStatus::Approved));

        // Selecting another design clears the previous source's set instead of
        // silently presenting those six images as views of concept B.
        approve_reference(&state, concept_b_id).await.unwrap();
        let stored = ReferenceRepository::list_references_for_asset(state.storage.as_ref(), asset.id)
            .await
            .unwrap();
        assert_eq!(
            stored.iter().find(|reference| reference.id == concept_b_id).unwrap().status,
            ReferenceStatus::Approved
        );
        assert_eq!(
            stored.iter().find(|reference| reference.id == concept_a_id).unwrap().status,
            ReferenceStatus::Candidate
        );
        assert!(stored
            .iter()
            .filter(|reference| reference.job_id == Some(set_a_job_id))
            .all(|reference| reference.status == ReferenceStatus::Candidate));
        assert_eq!(
            approved_references(&state, asset.id)
                .await
                .unwrap()
                .iter()
                .map(|reference| reference.id)
                .collect::<Vec<_>>(),
            vec![concept_b_id]
        );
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
