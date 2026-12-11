use base64::prelude::*;
use ludium_api::{
    app_state::AppState,
    providers::{WorkerHealth, WorkerType},
    services::{
        asset_service, doctor_service, gdd_service, generation_service, job_service,
        llm_service::{self, ChatAiRequest, ChatAiResponse},
        planner_service::{self, AssetPlanItem, CompiledPrompts, PromptTarget, ReuseSuggestion},
        project_service, reference_service,
        style_service::{self, UpdateStyleRequest},
    },
};
use ludium_core::{
    domain::{
        art_style::ArtStyleGuide,
        asset::{Asset, AssetCategory, AssetSource, AssetStatus, AssetType},
        asset_spec::AssetSpec,
        conversation::ConversationMessage,
        gdd::{GameDesignDocument, GddSection, SectionStatus},
        health::AssetHealthReport,
        job::{Job, JobType},
        project::{GameEngine, Project, ProjectStage, UpdateProjectRequest},
        reference::AssetReference,
    },
};
use std::path::PathBuf;
use std::str::FromStr;
use tauri::{Emitter, Manager, State};
use uuid::Uuid;


fn parse_worker_type(worker: &str) -> Result<WorkerType, String> {
    match worker.to_lowercase().as_str() {
        "geometry" | "direct3d" | "direct3d-v3" => Ok(WorkerType::Geometry),
        "stable_fast_3d" | "sf3d" | "stablefast3d" => Ok(WorkerType::StableFast3D),
        "image_gen" | "imagegen" | "image" => Ok(WorkerType::ImageGen),
        other => Err(format!("Unknown worker type: {}", other)),
    }
}

/// Parses an optional enum argument. Unrecognized values are rejected instead of being
/// silently replaced by a default or dropped.
fn parse_enum<T: FromStr>(field: &str, value: Option<&str>) -> Result<Option<T>, String> {
    value
        .filter(|v| !v.is_empty())
        .map(|v| T::from_str(v).map_err(|_| format!("Invalid {field}: '{v}'")))
        .transpose()
}

fn sanitize_filename(filename: Option<String>) -> String {
    const RESERVED_DOS_NAMES: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];

    filename
        .and_then(|f| {
            // Last component of a Windows or POSIX path, whatever OS this runs on
            f.rsplit(['/', '\\'])
                .next()
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        })
        .filter(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty()
                || trimmed.contains("..")
                || trimmed.contains('\0')
                || trimmed.contains(':')
            {
                return false;
            }
            let stem = trimmed.split('.').next().unwrap_or("").to_uppercase();
            !RESERVED_DOS_NAMES.contains(&stem.as_str())
        })
        .unwrap_or_else(|| "input.png".to_string())
}

// ---------------- Project Commands ----------------

#[tauri::command]
pub async fn create_project(
    state: State<'_, AppState>,
    name: String,
    description: String,
    engine: Option<String>,
    stage: Option<String>,
) -> Result<Project, String> {
    let eng = parse_enum::<GameEngine>("engine", engine.as_deref())?
        .unwrap_or(GameEngine::Godot);

    let stg = parse_enum::<ProjectStage>("stage", stage.as_deref())?
        .unwrap_or(ProjectStage::Prototype);

    let project = project_service::create_project(&state, name, description, eng, stg)
        .await
        .map_err(|e| e.to_string())?;

    state.set_current_project(project.id).await;

    // Automatically create a starter GDD for this project
    let _ = gdd_service::create_default_gdd(&state, project.id, &project.name).await;

    Ok(project)
}

#[tauri::command]
pub async fn get_project(
    state: State<'_, AppState>,
    id: String,
) -> Result<Option<Project>, String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    project_service::get_project(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_projects(state: State<'_, AppState>) -> Result<Vec<Project>, String> {
    project_service::list_projects(&state)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn update_project(
    state: State<'_, AppState>,
    id: String,
    name: Option<String>,
    description: Option<String>,
    stage: Option<String>,
    engine: Option<String>,
    project_path: Option<String>,
    assets_path: Option<String>,
) -> Result<Project, String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    let req = UpdateProjectRequest {
        name,
        description,
        stage: parse_enum::<ProjectStage>("stage", stage.as_deref())?,
        engine: parse_enum::<GameEngine>("engine", engine.as_deref())?,
        project_path: project_path.map(|p| {
            if p.is_empty() {
                None
            } else {
                Some(PathBuf::from(p))
            }
        }),
        assets_path: assets_path.map(|p| {
            if p.is_empty() {
                None
            } else {
                Some(PathBuf::from(p))
            }
        }),
    };
    project_service::update_project(&state, uuid, req)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_current_project(state: State<'_, AppState>, id: String) -> Result<(), String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    state.set_current_project(uuid).await;
    Ok(())
}

#[tauri::command]
pub async fn get_current_project_id(state: State<'_, AppState>) -> Result<Option<String>, String> {
    let opt = state.current_project_id().await;
    Ok(opt.map(|u| u.to_string()))
}

// ---------------- GDD Commands ----------------

#[tauri::command]
pub async fn get_design(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<Option<GameDesignDocument>, String> {
    let uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    gdd_service::get_design(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_design(
    state: State<'_, AppState>,
    gdd: GameDesignDocument,
) -> Result<(), String> {
    gdd_service::save_design(&state, &gdd)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn create_default_gdd(
    state: State<'_, AppState>,
    project_id: String,
    title: String,
) -> Result<GameDesignDocument, String> {
    let uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    gdd_service::create_default_gdd(&state, uuid, &title)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn update_design(
    state: State<'_, AppState>,
    project_id: String,
    section_id: String,
    title: Option<String>,
    content: Option<String>,
    status: Option<String>,
) -> Result<GddSection, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let sec_uuid = Uuid::parse_str(&section_id).map_err(|e| e.to_string())?;
    let st = parse_enum::<SectionStatus>("status", status.as_deref())?;
    gdd_service::update_section(&state, proj_uuid, sec_uuid, title, content, st)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- Asset Commands ----------------

#[tauri::command]
pub async fn list_assets(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<Vec<Asset>, String> {
    let uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    asset_service::list_assets(&state, uuid, None)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_asset(state: State<'_, AppState>, id: String) -> Result<Option<Asset>, String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    asset_service::get_asset(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn create_asset(
    state: State<'_, AppState>,
    project_id: String,
    name: String,
    asset_type: Option<String>,
    category: Option<String>,
) -> Result<Asset, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let at = parse_enum::<AssetType>("asset_type", asset_type.as_deref())?
        .unwrap_or(AssetType::Prop);

    let cat = parse_enum::<AssetCategory>("category", category.as_deref())?
        .unwrap_or(AssetCategory::Props);

    asset_service::create_asset(&state, proj_uuid, name, at, cat)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_asset(state: State<'_, AppState>, id: String) -> Result<(), String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    asset_service::delete_asset(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn search_assets(
    state: State<'_, AppState>,
    project_id: String,
    query: String,
) -> Result<Vec<Asset>, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    asset_service::search_assets(&state, proj_uuid, query)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn update_asset(
    state: State<'_, AppState>,
    id: String,
    name: Option<String>,
    asset_type: Option<String>,
    category: Option<String>,
    status: Option<String>,
    source: Option<String>,
    reusable: Option<bool>,
    style: Option<String>,
) -> Result<Asset, String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    let req = asset_service::UpdateAssetRequest {
        name,
        asset_type: parse_enum::<AssetType>("asset_type", asset_type.as_deref())?,
        category: parse_enum::<AssetCategory>("category", category.as_deref())?,
        status: parse_enum::<AssetStatus>("status", status.as_deref())?,
        source: parse_enum::<AssetSource>("source", source.as_deref())?,
        reusable,
        style,
    };
    asset_service::update_asset(&state, uuid, req)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- Job Commands ----------------

#[tauri::command]
pub async fn list_jobs(state: State<'_, AppState>, project_id: String) -> Result<Vec<Job>, String> {
    let uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    job_service::list_jobs(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_job(state: State<'_, AppState>, id: String) -> Result<Option<Job>, String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    job_service::get_job(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn create_job(
    state: State<'_, AppState>,
    project_id: String,
    asset_id: Option<String>,
    job_type: Option<String>,
) -> Result<Job, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let asset_uuid = asset_id.and_then(|s| Uuid::parse_str(&s).ok());
    let jt = parse_enum::<JobType>("job_type", job_type.as_deref())?
        .unwrap_or(JobType::Generate3D);

    job_service::create_job(&state, proj_uuid, asset_uuid, jt)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn cancel_job(state: State<'_, AppState>, id: String) -> Result<Job, String> {
    let uuid = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    job_service::cancel_job(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- AI Worker / Docker Commands ----------------

#[tauri::command]
pub async fn check_worker_health(
    state: State<'_, AppState>,
    worker: String,
) -> Result<WorkerHealth, String> {
    let wt = parse_worker_type(&worker)?;
    // Honors the geometry_url / image_gen_url settings
    generation_service::worker_bridge(&state)
        .await
        .check_health(wt)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn probe_worker_model(
    worker: String,
    endpoint: String,
) -> Result<generation_service::WorkerModelStatus, String> {
    let multi_view = worker == "multi_view";
    let kind = if multi_view { WorkerType::ImageGen } else { parse_worker_type(&worker)? };
    let model = generation_service::probe_worker_model(kind, &endpoint).await.map_err(|e| e.to_string())?;
    if multi_view && !model.supports_views {
        return Err("The worker does not advertise six-view generation".into());
    }
    Ok(model)
}

#[tauri::command]
pub async fn list_llm_models(
    provider: String,
    endpoint: String,
    api_key: Option<String>,
) -> Result<Vec<String>, String> {
    ludium_api::services::llm_config::discover_models(&provider, &endpoint, api_key.as_deref())
        .await
        .map_err(|e| e.to_string())
}

fn decode_base64_image(data: &str) -> Result<Vec<u8>, String> {
    // Strip data URL prefix if present: "data:image/png;base64,..."
    let clean = match data.find(";base64,") {
        Some(idx) => &data[idx + 8..],
        None => data,
    };
    let encoded = clean.trim();
    let limit = generation_service::MAX_REFERENCE_BYTES;
    if encoded.len() > limit.div_ceil(3) * 4 {
        return Err("The reference image exceeds 20 MiB".into());
    }
    let decoded = BASE64_STANDARD.decode(encoded).map_err(|e| format!("Invalid base64 image data: {e}"))?;
    if decoded.is_empty() || decoded.len() > limit {
        return Err("A reference image must be between 1 byte and 20 MiB".into());
    }
    Ok(decoded)
}

/// Starts a 3D generation for an asset from one or more reference images (none: the asset's
/// approved references). The backend runs the whole pipeline (GPU lock, Direct3D-V3, download,
/// Asset Doctor, new version); poll `list_jobs`.
#[tauri::command]
pub async fn generate_asset(
    state: State<'_, AppState>,
    asset_id: String,
    images_base64: Vec<String>,
    filenames: Option<Vec<String>>,
    seed: Option<i64>,
    surface_reference: Option<generation_service::SurfaceReference>,
) -> Result<Job, String> {
    let asset_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    if images_base64.len() > generation_service::MAX_REFERENCE_IMAGES {
        return Err(format!("At most {} reference images are supported", generation_service::MAX_REFERENCE_IMAGES));
    }
    let filenames = filenames.unwrap_or_default();
    let images = images_base64
        .iter()
        .enumerate()
        .map(|(i, data)| {
            Ok(generation_service::ReferenceImage {
                bytes: decode_base64_image(data)?,
                filename: sanitize_filename(filenames.get(i).cloned()),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    generation_service::start_generation_with_surface(
        &state,
        generation_service::GenerateAssetRequest {
            asset_id: asset_uuid,
            images,
            seed,
        },
        generation_service::GeometryMode::Auto,
        None,
        surface_reference.unwrap_or_default(),
    )
    .await
    .map_err(|e| e.to_string())
}

// ---------------- Reference Image Commands ----------------

/// Starts generating candidate reference images for an asset; poll `list_jobs`, then
/// `list_asset_references`.
#[tauri::command]
pub async fn generate_asset_references(
    state: State<'_, AppState>,
    asset_id: String,
    count: Option<u32>,
    seed: Option<i64>,
    prompt: Option<String>,
    negative_prompt: Option<String>,
) -> Result<Job, String> {
    let asset_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    reference_service::start_reference_generation(
        &state,
        reference_service::GenerateReferencesRequest {
            asset_id: asset_uuid,
            count,
            seed,
            prompt,
            negative_prompt,
        },
    )
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn prepare_front_reference(
    state: State<'_, AppState>, asset_id: Uuid, reference_id: Uuid, front_landmark: String, seed: Option<i64>,
) -> Result<Job, String> {
    reference_service::start_front_reference(&state, asset_id, reference_id, front_landmark, seed)
        .await.map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn generate_reference_views(
    state: State<'_, AppState>,
    asset_id: Uuid,
    reference_id: Uuid,
    seed: Option<i64>,
    source: Option<String>,
    front_landmark: Option<String>,
    source_pose: Option<String>,
    camera_seed: Option<i64>,
) -> Result<Job, String> {
    match source.as_deref().unwrap_or("object") {
        "object" => reference_service::start_object_reference_views(&state, asset_id, reference_id, front_landmark, source_pose, seed, camera_seed).await,
        "predicted" => reference_service::start_predicted_reference_views(&state, asset_id, reference_id, seed).await,
        "flux" => reference_service::start_flux_reference_views(&state, asset_id, reference_id, seed).await,
        "guided" => reference_service::start_reference_views(&state, asset_id, reference_id, seed).await,
        _ => return Err("Six-view source must be object, guided, flux or predicted".into()),
    }.map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn approve_reference_views(
    state: State<'_, AppState>,
    asset_id: Uuid,
    job_id: Uuid,
) -> Result<Vec<AssetReference>, String> {
    reference_service::approve_reference_views(&state, asset_id, job_id)
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn regenerate_reference_view(
    state: State<'_, AppState>,
    asset_id: Uuid,
    reference_id: Uuid,
) -> Result<Job, String> {
    reference_service::start_reference_view_regeneration(&state, asset_id, reference_id, None)
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn edit_reference_view(
    state: State<'_, AppState>,
    asset_id: Uuid,
    reference_id: Uuid,
    prompts: reference_service::ReferencePrompts,
) -> Result<Job, String> {
    reference_service::start_reference_view_regeneration(&state, asset_id, reference_id, Some(prompts))
        .await
        .map_err(|error| error.to_string())
}

/// The prompts reference generation would use for this asset (spec + Art Style Guide).
#[tauri::command]
pub async fn get_reference_prompts(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<reference_service::ReferencePrompts, String> {
    let asset_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let asset = asset_service::get_asset(&state, asset_uuid)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Asset {asset_id} not found"))?;
    reference_service::reference_prompts(&state, &asset)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_asset_references(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<Vec<AssetReference>, String> {
    let asset_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    reference_service::list_references(&state, asset_uuid)
        .await
        .map_err(|e| e.to_string())
}

/// `decision`: "approve", "reject" or "delete". Returns the updated reference (None when deleted).
#[tauri::command]
pub async fn review_asset_reference(
    state: State<'_, AppState>,
    reference_id: String,
    decision: String,
) -> Result<Option<AssetReference>, String> {
    let id = Uuid::parse_str(&reference_id).map_err(|e| e.to_string())?;
    match decision.to_ascii_lowercase().as_str() {
        "approve" => reference_service::approve_reference(&state, id).await.map(Some),
        "reject" => reference_service::reject_reference(&state, id).await.map(Some),
        "delete" => reference_service::delete_reference(&state, id).await.map(|()| None),
        other => return Err(format!("Invalid decision '{other}': use approve, reject or delete")),
    }
    .map_err(|e| e.to_string())
}

/// Stores user-provided images as approved references of an asset.
#[tauri::command]
pub async fn upload_asset_references(
    state: State<'_, AppState>,
    asset_id: String,
    images_base64: Vec<String>,
    filenames: Option<Vec<String>>,
) -> Result<Vec<AssetReference>, String> {
    let asset_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let asset = asset_service::get_asset(&state, asset_uuid)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Asset {asset_id} not found"))?;
    let filenames = filenames.unwrap_or_default();
    let images = images_base64
        .iter()
        .enumerate()
        .map(|(i, data)| {
            Ok(generation_service::ReferenceImage {
                bytes: decode_base64_image(data)?,
                filename: sanitize_filename(filenames.get(i).cloned()),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    reference_service::add_uploaded_references(&state, &asset, &images)
        .await
        .map_err(|e| e.to_string())
}

/// A reference image as a data URL for display.
#[tauri::command]
pub async fn get_reference_image_data(
    state: State<'_, AppState>,
    reference_id: String,
) -> Result<String, String> {
    let id = Uuid::parse_str(&reference_id).map_err(|e| e.to_string())?;
    let (bytes, mime) = reference_service::read_reference_image(&state, id)
        .await
        .map_err(|e| e.to_string())?;
    Ok(format!("data:{mime};base64,{}", BASE64_STANDARD.encode(&bytes)))
}

// ---------------- Asset Doctor Commands ----------------

async fn resolve_asset_file_path(
    app_handle: &tauri::AppHandle,
    asset_id: &str,
    file_path: Option<String>,
) -> Option<PathBuf> {
    if let Some(p) = file_path {
        let pb = PathBuf::from(p);
        if tokio::fs::try_exists(&pb).await.unwrap_or(false) {
            return Some(pb);
        }
    }

    let app_data_dir = app_handle.path().app_data_dir().ok()?;
    let supported_exts = ["glb", "obj", "gltf", "fbx"];

    for ext in supported_exts {
        let direct = app_data_dir.join(format!("{}.{}", asset_id, ext));
        if tokio::fs::try_exists(&direct).await.unwrap_or(false) {
            return Some(direct);
        }
    }

    let projects_dir = app_data_dir.join("projects");
    if let Ok(mut entries) = tokio::fs::read_dir(projects_dir).await {
        while let Ok(Some(entry)) = entries.next_entry().await {
            for ext in supported_exts {
                let candidate = entry
                    .path()
                    .join("assets")
                    .join(format!("{}.{}", asset_id, ext));
                if tokio::fs::try_exists(&candidate).await.unwrap_or(false) {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

#[tauri::command]
pub async fn inspect_asset(
    app_handle: tauri::AppHandle,
    state: State<'_, AppState>,
    asset_id: String,
    file_path: Option<String>,
) -> Result<AssetHealthReport, String> {
    let uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let path = resolve_asset_file_path(&app_handle, &asset_id, file_path).await;

    doctor_service::inspect_asset(&state, uuid, path)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn repair_asset(
    app_handle: tauri::AppHandle,
    state: State<'_, AppState>,
    asset_id: String,
    file_path: Option<String>,
) -> Result<AssetHealthReport, String> {
    let uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let path = resolve_asset_file_path(&app_handle, &asset_id, file_path).await;

    doctor_service::repair_asset(&state, uuid, path)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- AI Interview & Chat Commands ----------------

#[tauri::command]
pub async fn chat_ai(
    state: State<'_, AppState>,
    project_id: String,
    message: String,
    provider: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    api_key: Option<String>,
) -> Result<ChatAiResponse, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let req = ChatAiRequest {
        project_id: proj_uuid,
        message,
        provider,
        model,
        base_url,
        api_key,
    };
    llm_service::chat_ai(&state, req)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_messages(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<Vec<ConversationMessage>, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    llm_service::list_messages(&state, proj_uuid)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- Style Commands ----------------

#[tauri::command]
pub async fn get_style(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<ArtStyleGuide, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    style_service::get_style(&state, proj_uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn update_style(
    state: State<'_, AppState>,
    project_id: String,
    style_description: Option<String>,
    geometry: Option<String>,
    textures: Option<String>,
    characters: Option<String>,
    environment: Option<String>,
    avoid: Option<String>,
) -> Result<ArtStyleGuide, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let req = UpdateStyleRequest {
        style_description,
        geometry,
        textures,
        characters,
        environment,
        avoid,
        reference_image_ids: None,
    };
    style_service::update_style(&state, proj_uuid, req)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- Asset Planner Commands ----------------

#[tauri::command]
pub async fn plan_assets_from_gdd(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<Vec<AssetPlanItem>, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    planner_service::plan_assets_from_gdd(&state, proj_uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn compile_asset_prompt(
    state: State<'_, AppState>,
    project_id: String,
    spec: AssetSpec,
    target: Option<String>,
) -> Result<CompiledPrompts, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let style = style_service::get_style(&state, proj_uuid)
        .await
        .map_err(|e| e.to_string())?;

    let pt = match target.as_deref() {
        Some("geometry") => PromptTarget::Geometry,
        Some("sf3d") => PromptTarget::StableFast3D,
        Some("reference") => PromptTarget::ReferenceImage,
        _ => PromptTarget::All,
    };

    Ok(planner_service::compile_prompt(&spec, &style, pt))
}

#[tauri::command]
pub async fn generate_asset_spec(
    state: State<'_, AppState>,
    project_id: String,
    title: String,
    category: Option<String>,
    asset_id: Option<String>,
) -> Result<AssetSpec, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let a_uuid = asset_id.and_then(|s| Uuid::parse_str(&s).ok());
    let cat = parse_enum::<AssetCategory>("category", category.as_deref())?
        .unwrap_or(AssetCategory::Props);

    planner_service::generate_asset_spec(&state, proj_uuid, a_uuid, &title, cat)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_manual_asset_spec(
    state: State<'_, AppState>,
    asset_id: Uuid,
    input: planner_service::ManualAssetSpec,
) -> Result<planner_service::SavedAssetSpec, String> {
    planner_service::save_manual_asset_spec(&state, asset_id, input)
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn detect_asset_reuse(
    state: State<'_, AppState>,
    project_id: String,
    proposed_names: Vec<String>,
) -> Result<Vec<ReuseSuggestion>, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    planner_service::detect_asset_reuse(&state, proj_uuid, proposed_names)
        .await
        .map_err(|e| e.to_string())
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct GpuStatusResponse {
    pub state: String,
    pub metrics: ludium_api::services::gpu_scheduler::VramMetrics,
    pub active_profile: ludium_api::services::runtime_manager::AiProfile,
}

#[tauri::command]
pub async fn get_runtime_health(
    state: State<'_, AppState>,
) -> Result<ludium_api::services::runtime_manager::RuntimeHealthReport, String> {
    let bridge = generation_service::worker_bridge(&state).await;
    let geometry = ludium_api::providers::GeometryProvider::new(bridge.clone());
    let image_gen = ludium_api::providers::ImageGenProvider::new(bridge);
    let llm = ludium_api::services::llm_config::resolve_llm(&state).await;
    let report = state
        .runtime_manager
        .run_runtime_health_check(&state, &llm, &geometry, &image_gen)
        .await;
    Ok(report)
}

#[tauri::command]
pub async fn get_gpu_status(state: State<'_, AppState>) -> Result<GpuStatusResponse, String> {
    let state_enum = state.gpu_scheduler.current_state().await;
    let metrics = state.gpu_scheduler.query_actual_vram().await;
    let profile = state.runtime_manager.active_profile().await;

    Ok(GpuStatusResponse {
        state: format!("{:?}", state_enum),
        metrics,
        active_profile: profile,
    })
}

#[tauri::command]
pub async fn get_ai_memory(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<ludium_api::services::context_manager::AiMemoryUsage, String> {
    let uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    llm_service::get_ai_memory_usage(&state, uuid)
        .await
        .map_err(|e| e.to_string())
}

/// Selects an LLM or generation mode through the same GPU lease as normal jobs.
#[tauri::command]
pub async fn swap_model(state: State<'_, AppState>, target: String) -> Result<String, String> {
    use ludium_api::services::{gpu_runtime, llm_config};
    match target.to_lowercase().as_str() {
        "llm" | "qwen" => {
            let llm = llm_config::resolve_llm(&state).await;
            llm_config::run_llm(&state, &llm, llm.provider.load_model(&llm.model))
                .await
                .map_err(|e| e.to_string())?;
            Ok(format!("Loaded LLM: {}", llm.model))
        }
        "geometry" | "3d" => {
            gpu_runtime::stop_local_runtime(&state).await.map_err(|e| e.to_string())?;
            Ok("Ready for 3D generation. Direct3D-V3 loads with the next job.".into())
        }
        "image" | "flux" => {
            gpu_runtime::stop_local_runtime(&state).await.map_err(|e| e.to_string())?;
            Ok("Ready for image generation. FLUX loads with the next job.".into())
        }
        other => Err(format!(
            "Unknown swap target: {other}. Expected 'llm', 'image' or 'geometry'."
        )),
    }
}

// ---------------- Boost Extended Commands ----------------

#[tauri::command]
pub async fn export_asset(
    state: State<'_, AppState>,
    asset_id: String,
    target_engine: Option<String>,
    format: Option<String>,
    destination_dir: Option<String>,
    include_lods: Option<bool>,
) -> Result<doctor_service::ExportAssetResult, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let eng = parse_enum::<GameEngine>("target_engine", target_engine.as_deref())?;
    let dest = destination_dir.map(PathBuf::from);

    doctor_service::export_asset_files(&state, a_uuid, eng, format, dest, include_lods.unwrap_or(false))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn mesh_paint(state: State<'_, AppState>, request: ludium_api::services::mesh_paint::PaintCommand) -> Result<serde_json::Value,String> {
    ludium_api::services::mesh_paint::run(&state,request).await.map_err(|e|e.to_string())
}

#[tauri::command]
pub async fn mesh_paint_artifact(state: State<'_,AppState>,asset_id:Uuid,version_id:Uuid,session_id:Uuid,kind:String,view:Option<String>) -> Result<tauri::ipc::Response,String>{
    ludium_api::services::mesh_paint::artifact(&state,asset_id,version_id,session_id,&kind,view.as_deref()).await
        .map(tauri::ipc::Response::new).map_err(|e|e.to_string())
}

#[tauri::command]
pub async fn optimize_mesh(
    state: State<'_, AppState>,
    asset_id: Uuid,
    operation: doctor_service::MeshOptimization,
) -> Result<doctor_service::MeshOptimizationResult, String> {
    doctor_service::optimize_mesh(&state, asset_id, operation)
        .await
        .map_err(|error| error.to_string())
}

/// Builds convex collision hulls for the asset's current version.
#[tauri::command]
pub async fn generate_collision(
    state: State<'_, AppState>,
    asset_id: Uuid,
    method: Option<doctor_service::CollisionMethod>,
    max_hulls: Option<u32>,
) -> Result<doctor_service::CollisionInfo, String> {
    doctor_service::generate_collision(&state, asset_id, method, max_hulls)
        .await
        .map_err(|error| error.to_string())
}

/// The stored collision of the current version (or `version_id`), if any.
#[tauri::command]
pub async fn get_collision(
    state: State<'_, AppState>,
    asset_id: Uuid,
    version_id: Option<Uuid>,
) -> Result<Option<doctor_service::CollisionInfo>, String> {
    doctor_service::get_collision(&state, asset_id, version_id)
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn delete_collision(
    state: State<'_, AppState>,
    asset_id: Uuid,
    version_id: Option<Uuid>,
) -> Result<bool, String> {
    doctor_service::delete_collision(&state, asset_id, version_id)
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn decimate_asset(
    state: State<'_, AppState>,
    asset_id: String,
    ratio: Option<f32>,
    target_faces: Option<u64>,
    file_path: Option<String>,
) -> Result<doctor_service::DecimateResult, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let path = file_path.map(PathBuf::from);

    doctor_service::decimate_asset(&state, a_uuid, ratio, target_faces, path)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn generate_lods(
    state: State<'_, AppState>,
    asset_id: String,
    file_path: Option<String>,
) -> Result<doctor_service::LodGenerationResult, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let path = file_path.map(PathBuf::from);

    doctor_service::generate_lods(&state, a_uuid, path)
        .await
        .map_err(|e| e.to_string())
}

/// Gaps stored by the last GDD critique.
#[tauri::command]
pub async fn list_design_gaps(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<Vec<ludium_core::domain::gdd::DesignGap>, String> {
    let id = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    gdd_service::list_design_gaps(&state, id)
        .await
        .map_err(|e| e.to_string())
}

// ---------------- Project Memory ----------------

#[tauri::command]
pub async fn list_decisions(
    state: State<'_, AppState>,
    project_id: String,
) -> Result<Vec<ludium_core::domain::project_memory::Decision>, String> {
    let id = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    ludium_api::services::memory_service::list_decisions(&state, id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn record_decision(
    state: State<'_, AppState>,
    project_id: String,
    title: String,
    rationale: String,
    alternatives: Option<Vec<String>>,
    impact: Option<String>,
) -> Result<ludium_core::domain::project_memory::Decision, String> {
    let id = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    ludium_api::services::memory_service::record_decision(
        &state,
        id,
        &title,
        &rationale,
        alternatives.unwrap_or_default(),
        impact,
    )
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_decision(state: State<'_, AppState>, id: String) -> Result<(), String> {
    let id = Uuid::parse_str(&id).map_err(|e| e.to_string())?;
    ludium_api::services::memory_service::delete_decision(&state, id)
        .await
        .map_err(|e| e.to_string())
}

/// The stored Asset Doctor report of the asset's current version (None if never inspected).
#[tauri::command]
pub async fn get_asset_health(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<Option<AssetHealthReport>, String> {
    let id = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    doctor_service::latest_health_report(&state, id)
        .await
        .map_err(|e| e.to_string())
}

/// Every saved version of an asset's specification, oldest first.
#[tauri::command]
pub async fn list_spec_revisions(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<Vec<ludium_core::domain::asset_spec::AssetSpecRevision>, String> {
    let id = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    planner_service::list_spec_revisions(&state, id)
        .await
        .map_err(|e| e.to_string())
}

/// LODs stored for an asset version (empty until generate_lods ran for it).
#[tauri::command]
pub async fn list_version_lods(
    state: State<'_, AppState>,
    version_id: String,
) -> Result<Vec<ludium_core::domain::asset_version::AssetLod>, String> {
    let id = Uuid::parse_str(&version_id).map_err(|e| e.to_string())?;
    doctor_service::list_version_lods(&state, id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn scan_project_assets(
    state: State<'_, AppState>,
    project_id: Option<String>,
    custom_path: Option<String>,
) -> Result<Vec<Asset>, String> {
    let proj_uuid = match project_id {
        Some(ref pid) => Uuid::parse_str(pid).map_err(|e| e.to_string())?,
        None => state
            .current_project_id()
            .await
            .ok_or_else(|| "No active project".to_string())?,
    };
    let path = custom_path.map(PathBuf::from);

    asset_service::scan_and_import_project_assets(&state, proj_uuid, path)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_asset_versions(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<Vec<asset_service::AssetVersionWithProvenance>, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    asset_service::list_asset_versions(&state, a_uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_current_asset_version(
    state: State<'_, AppState>,
    asset_id: String,
    version_id: String,
) -> Result<Asset, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    let v_uuid = Uuid::parse_str(&version_id).map_err(|e| e.to_string())?;
    asset_service::set_current_version(&state, a_uuid, v_uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_asset_spec(
    state: State<'_, AppState>,
    asset_id: String,
) -> Result<Option<AssetSpec>, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    planner_service::get_asset_spec(&state, a_uuid)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn create_asset_variation(
    state: State<'_, AppState>,
    asset_id: String,
    prompt: String,
    seed: Option<i64>,
    worker: Option<String>,
) -> Result<Job, String> {
    let a_uuid = Uuid::parse_str(&asset_id).map_err(|e| e.to_string())?;
    asset_service::create_asset_variation(&state, a_uuid, prompt, seed, worker)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn audit_gdd(
    state: State<'_, AppState>,
    project_id: Option<String>,
) -> Result<gdd_service::GddAuditReport, String> {
    let proj_uuid = match project_id {
        Some(ref pid) => Uuid::parse_str(pid).map_err(|e| e.to_string())?,
        None => state
            .current_project_id()
            .await
            .ok_or_else(|| "No active project".to_string())?,
    };

    gdd_service::audit_gdd(&state, proj_uuid)
        .await
        .map_err(|e| e.to_string())
}

/// Returns the model file's raw bytes (an `ArrayBuffer` in the webview; empty when the asset
/// has no model). Binary IPC avoids base64-encoding multi-megabyte GLBs into a JSON string,
/// which made every transfer a third larger and cost an encode plus a decode on each side.
#[tauri::command]
pub async fn get_asset_model_data(
    app_handle: tauri::AppHandle,
    state: State<'_, AppState>,
    asset_id: Option<String>,
    job_id: Option<String>,
    file_path: Option<String>,
) -> Result<tauri::ipc::Response, String> {
    // 1. Explicit path
    if let Some(fp) = file_path
        && let Ok(bytes) = tokio::fs::read(&fp).await
    {
        return Ok(tauri::ipc::Response::new(bytes));
    }

    // 2. The asset's current version, then app_data_dir/projects/*/assets/{asset_id or job_id}.glb
    let app_data_dir = app_handle
        .path()
        .app_data_dir()
        .unwrap_or_else(|_| PathBuf::from("."));

    for id in [asset_id, job_id].into_iter().flatten() {
        if let Ok(uuid) = Uuid::parse_str(&id) {
            let resolved = doctor_service::resolve_asset_path(&state, uuid, None).await;
            if let Ok(bytes) = tokio::fs::read(&resolved).await {
                return Ok(tauri::ipc::Response::new(bytes));
            }
        }

        let projects_dir = app_data_dir.join("projects");
        if let Ok(mut entries) = tokio::fs::read_dir(&projects_dir).await {
            while let Ok(Some(entry)) = entries.next_entry().await {
                let p = entry.path().join("assets").join(format!("{id}.glb"));
                if let Ok(bytes) = tokio::fs::read(&p).await {
                    return Ok(tauri::ipc::Response::new(bytes));
                }
            }
        }
    }

    Ok(tauri::ipc::Response::new(Vec::<u8>::new()))
}

#[tauri::command]
pub async fn get_app_settings(
    state: State<'_, AppState>,
) -> Result<std::collections::HashMap<String, String>, String> {
    use ludium_core::storage::repository::SettingsRepository;
    SettingsRepository::get_all_settings(state.storage.as_ref())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_app_settings(
    state: State<'_, AppState>,
    settings: std::collections::HashMap<String, String>,
) -> Result<(), String> {
    use ludium_core::storage::repository::SettingsRepository;
    for (key, label) in [
        ("geometry_url", "Direct3D-V3"),
        ("image_gen_url", "Reference image worker"),
        ("multi_view_url", "Six-view worker"),
    ] {
        if let Some(endpoint) = settings.get(key).filter(|url| !url.trim().is_empty()) {
            ludium_api::providers::http_endpoint(endpoint).map_err(|error| format!("{label} — {error}"))?;
        }
    }
    SettingsRepository::set_settings(state.storage.as_ref(), &settings)
        .await
        .map_err(|e| e.to_string())?;
    state.gpu_scheduler.update_from_settings(state.storage.as_ref()).await;
    Ok(())
}

#[tauri::command]
pub async fn chat_ai_stream(
    app_handle: tauri::AppHandle,
    state: State<'_, AppState>,
    project_id: String,
    message: String,
) -> Result<ChatAiResponse, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    let req = ChatAiRequest {
        project_id: proj_uuid,
        message,
        provider: None,
        model: None,
        base_url: None,
        api_key: None,
    };

    // Forward answer tokens to the UI as the model generates them
    let emit = |token: &str| {
        let _ = app_handle.emit(
            "llm:token",
            serde_json::json!({
                "conversation_id": project_id,
                "token": token,
                "is_finished": false,
                "isFinished": false,
            }),
        );
    };
    // Tool runs as they happen, so the UI can show what the assistant is doing
    let emit_tool = |run: &ludium_api::services::assistant_tools::ToolRun| {
        let _ = app_handle.emit(
            "llm:tool",
            serde_json::json!({
                "conversation_id": project_id,
                "tool": run.tool,
                "summary": run.summary,
                "success": run.success,
            }),
        );
    };
    let response = llm_service::chat_ai_with_events(&state, req, Some(&emit), Some(&emit_tool))
        .await
        .map_err(|e| e.to_string())?;
    let _ = app_handle.emit(
        "llm:token",
        serde_json::json!({
            "conversation_id": project_id,
            "token": "",
            "is_finished": true,
            "isFinished": true,
        }),
    );

    Ok(response)
}

/// Adds the accepted asset-plan items to the registry (status Planned).
#[tauri::command]
pub async fn apply_asset_plan(
    state: State<'_, AppState>,
    project_id: String,
    items: Vec<AssetPlanItem>,
) -> Result<Vec<Asset>, String> {
    let proj_uuid = Uuid::parse_str(&project_id).map_err(|e| e.to_string())?;
    planner_service::apply_asset_plan(&state, proj_uuid, items)
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]

mod tests {
    use super::*;

    #[test]
    fn test_parse_worker_type() {
        assert_eq!(parse_worker_type("geometry").unwrap(), WorkerType::Geometry);
        assert_eq!(parse_worker_type("Direct3D-V3").unwrap(), WorkerType::Geometry);
        assert_eq!(parse_worker_type("sf3d").unwrap(), WorkerType::StableFast3D);
        assert_eq!(
            parse_worker_type("stable_fast_3d").unwrap(),
            WorkerType::StableFast3D
        );
        assert_eq!(
            parse_worker_type("stablefast3d").unwrap(),
            WorkerType::StableFast3D
        );
        assert!(parse_worker_type("unknown_worker").is_err());
    }

    #[test]
    fn test_parse_enum_rejects_unknown_values() {
        assert_eq!(
            parse_enum::<AssetStatus>("status", Some("Approved")).unwrap(),
            Some(AssetStatus::Approved)
        );
        assert_eq!(parse_enum::<AssetStatus>("status", None).unwrap(), None);
        assert_eq!(parse_enum::<AssetStatus>("status", Some("")).unwrap(), None);
        let err = parse_enum::<AssetStatus>("status", Some("MeshGenerated")).unwrap_err();
        assert!(err.contains("MeshGenerated"));
    }

    #[test]
    fn test_clean_base64_data_url_strip() {
        let raw_data = "data:image/png;base64,aGVsbG8gd29ybGQ=";
        let clean = if let Some(idx) = raw_data.find(";base64,") {
            &raw_data[idx + 8..]
        } else {
            raw_data
        };
        assert_eq!(clean, "aGVsbG8gd29ybGQ=");
        let decoded = BASE64_STANDARD.decode(clean.trim()).unwrap();
        assert_eq!(String::from_utf8(decoded).unwrap(), "hello world");
    }

    #[test]
    fn test_sanitize_filename() {
        assert_eq!(sanitize_filename(Some("hero.png".into())), "hero.png");
        assert_eq!(
            sanitize_filename(Some("path/to/texture.jpg".into())),
            "texture.jpg"
        );
        assert_eq!(
            sanitize_filename(Some(r"C:\Windows\System32\cmd.exe".into())),
            "cmd.exe"
        );
        assert_eq!(sanitize_filename(Some("CON.png".into())), "input.png");
        assert_eq!(sanitize_filename(Some("NUL".into())), "input.png");
        assert_eq!(
            sanitize_filename(Some("file.png:stream".into())),
            "input.png"
        );
        assert_eq!(
            sanitize_filename(Some("../../../etc/passwd".into())),
            "passwd"
        );
        assert_eq!(sanitize_filename(None), "input.png");
    }
}
