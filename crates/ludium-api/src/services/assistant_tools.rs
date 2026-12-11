//! Tools of the built-in assistant (PRD §37 "Orchestration": the LLM decides, Ludium acts).
//!
//! A short, curated set, so a small local model chooses well: asset registry, specs, reference
//! images, 3D generation, inspection, jobs and project decisions. Assets can be named instead of
//! given by id. Every run is stored in project memory (`tool_executions`).

use crate::AppState;
use crate::providers::{ToolCall, ToolSpec};
use crate::services::{
    asset_service, doctor_service, generation_service, memory_service, planner_service,
    reference_service,
};
use chrono::Utc;
use ludium_core::{
    domain::{
        asset::{Asset, AssetCategory, AssetType},
        project_memory::ToolExecution,
    },
    error::{LudiumError, Result},
    storage::repository::{JobRepository, ProjectMemoryRepository},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::str::FromStr;
use std::time::Instant;
use uuid::Uuid;

/// What a tool run produced, as shown to the user and stored in the conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolRun {
    pub tool: String,
    pub arguments: Value,
    pub success: bool,
    /// One line for the user ("Created asset 'Barrel'")
    pub summary: String,
    /// Sent back to the model
    pub result: Value,
}

fn asset_param() -> Value {
    json!({ "type": "string", "description": "Asset name (as in list_assets) or asset id" })
}

pub fn tool_specs() -> Vec<ToolSpec> {
    let spec = |name: &str, description: &str, parameters: Value| ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters,
    };
    vec![
        spec(
            "list_assets",
            "List the project's assets with id, type, category, status, approved reference images and whether a 3D model exists.",
            json!({ "type": "object", "properties": {
                "status": { "type": "string", "description": "Only assets with this status, e.g. Planned, SpecReady, ReadyToGenerate, Review, Approved" }
            } }),
        ),
        spec(
            "create_asset",
            "Add a planned asset to the registry. Check list_assets first: reuse or vary an existing asset instead of duplicating it.",
            json!({ "type": "object", "properties": {
                "name": { "type": "string", "description": "Short asset name, e.g. 'Wooden Barrel'" },
                "asset_type": { "type": "string", "enum": ["Model3D", "Character", "Environment", "Prop", "Weapon", "Vehicle", "Building"] },
                "category": { "type": "string", "enum": ["Environment", "Characters", "Props", "Weapons", "Vehicles", "Buildings"] }
            }, "required": ["name"] }),
        ),
        spec(
            "write_asset_spec",
            "Write (or rewrite) an asset's specification from the design and Art Style Guide: description, triangle budget, size, textures.",
            json!({ "type": "object", "properties": { "asset": asset_param() }, "required": ["asset"] }),
        ),
        spec(
            "generate_reference_images",
            "Start generating candidate reference images for an asset on the local GPU. Only when the user asks for it. The user then approves one in Asset Studio.",
            json!({ "type": "object", "properties": {
                "asset": asset_param(),
                "count": { "type": "integer", "minimum": 1, "maximum": reference_service::MAX_REFERENCE_COUNT }
            }, "required": ["asset"] }),
        ),
        spec(
            "generate_3d_model",
            "Start generating the 3D model of an asset from its approved reference image on the local GPU (several minutes). Only when the user asks for it.",
            json!({ "type": "object", "properties": { "asset": asset_param() }, "required": ["asset"] }),
        ),
        spec(
            "inspect_asset",
            "Run the Asset Doctor on an asset's current 3D model: health score and geometry, normals, UV and material checks.",
            json!({ "type": "object", "properties": { "asset": asset_param() }, "required": ["asset"] }),
        ),
        spec(
            "repair_asset",
            "Run Asset Doctor when the user requests repair. It verifies the output, saves a valid repair as a new version, and reports remaining defects or why the source was retained.",
            json!({ "type": "object", "properties": { "asset": asset_param() }, "required": ["asset"] }),
        ),
        spec(
            "get_job",
            "Status and progress of a background job (reference images or 3D generation).",
            json!({ "type": "object", "properties": { "job_id": { "type": "string" } }, "required": ["job_id"] }),
        ),
        spec(
            "record_decision",
            "Record a design decision the user agreed on, so it is remembered in later conversations.",
            json!({ "type": "object", "properties": {
                "title": { "type": "string", "description": "The decision, e.g. 'No permadeath'" },
                "rationale": { "type": "string" },
                "alternatives": { "type": "array", "items": { "type": "string" }, "description": "Options that were rejected" },
                "impact": { "type": "string", "description": "What it changes (systems, assets, scope)" }
            }, "required": ["title", "rationale"] }),
        ),
    ]
}

/// Runs `call` for `project_id` and stores the execution in project memory.
pub async fn execute(state: &AppState, project_id: Uuid, call: &ToolCall) -> ToolRun {
    let started = Instant::now();
    let (success, summary, result) = match run(state, project_id, call).await {
        Ok((summary, result)) => (true, summary, result),
        Err(e) => {
            let message = e.to_string();
            (false, format!("{} failed: {message}", call.name), json!({ "error": message }))
        }
    };
    let execution = ToolExecution {
        id: Uuid::new_v4(),
        project_id,
        tool_name: call.name.clone(),
        arguments: call.arguments.clone(),
        result: Some(result.clone()),
        success,
        duration_ms: started.elapsed().as_millis() as u64,
        created_at: Utc::now(),
    };
    if let Err(e) =
        ProjectMemoryRepository::save_tool_execution(state.storage.as_ref(), &execution).await
    {
        tracing::warn!("Could not store execution of tool {}: {e}", call.name);
    }
    ToolRun {
        tool: call.name.clone(),
        arguments: call.arguments.clone(),
        success,
        summary,
        result,
    }
}

fn arg_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty())
}

fn required<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    arg_str(args, key)
        .ok_or_else(|| LudiumError::ValidationError(format!("Missing required argument '{key}'")))
}

/// An asset of the project by id or name (exact, then unique partial match, ignoring case).
async fn resolve_asset(state: &AppState, project_id: Uuid, key: &str) -> Result<Asset> {
    let assets = asset_service::list_assets(state, project_id, None).await?;
    if let Ok(id) = Uuid::parse_str(key)
        && let Some(a) = assets.iter().find(|a| a.id == id)
    {
        return Ok(a.clone());
    }
    let needle = key.to_lowercase();
    if let Some(a) = assets.iter().find(|a| a.name.to_lowercase() == needle) {
        return Ok(a.clone());
    }
    let partial: Vec<&Asset> =
        assets.iter().filter(|a| a.name.to_lowercase().contains(&needle)).collect();
    match partial.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(LudiumError::NotFound(format!(
            "No asset '{key}'. Assets: {}",
            assets.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", ")
        ))),
        many => Err(LudiumError::ValidationError(format!(
            "'{key}' matches several assets: {}",
            many.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", ")
        ))),
    }
}

async fn run(state: &AppState, project_id: Uuid, call: &ToolCall) -> Result<(String, Value)> {
    let args = &call.arguments;
    match call.name.as_str() {
        "list_assets" => {
            let status = arg_str(args, "status").map(str::to_lowercase);
            let mut items = Vec::new();
            for a in asset_service::list_assets(state, project_id, None).await? {
                if status.as_ref().is_some_and(|s| a.status.to_string().to_lowercase() != *s) {
                    continue;
                }
                let approved = reference_service::approved_image_count(state, a.id).await?;
                items.push(json!({
                    "id": a.id, "name": a.name, "type": a.asset_type, "category": a.category,
                    "status": a.status, "approved_reference_images": approved,
                    "has_3d_model": a.current_version_id.is_some(),
                }));
            }
            Ok((format!("Listed {} assets", items.len()), json!({ "assets": items })))
        }
        "create_asset" => {
            let name = required(args, "name")?;
            let existing = asset_service::list_assets(state, project_id, None).await?;
            if let Some(a) = existing.iter().find(|a| a.name.eq_ignore_ascii_case(name)) {
                return Err(LudiumError::InvalidState(format!(
                    "Asset '{}' already exists (id {}, status {})",
                    a.name, a.id, a.status
                )));
            }
            let asset_type = arg_str(args, "asset_type")
                .map(|t| AssetType::from_str(t).map_err(|_| LudiumError::ValidationError(format!("Unknown asset_type '{t}'"))))
                .transpose()?
                .unwrap_or(AssetType::Prop);
            let category = arg_str(args, "category")
                .map(|c| AssetCategory::from_str(c).map_err(|_| LudiumError::ValidationError(format!("Unknown category '{c}'"))))
                .transpose()?
                .unwrap_or(AssetCategory::Props);
            let asset =
                asset_service::create_asset(state, project_id, name.to_string(), asset_type, category)
                    .await?;
            Ok((
                format!("Created asset '{}'", asset.name),
                json!({ "id": asset.id, "name": asset.name, "status": asset.status }),
            ))
        }
        "write_asset_spec" => {
            let asset = resolve_asset(state, project_id, required(args, "asset")?).await?;
            let spec = planner_service::generate_asset_spec(
                state,
                project_id,
                Some(asset.id),
                &asset.name,
                asset.category,
            )
            .await?;
            Ok((
                format!("Wrote the specification of '{}'", asset.name),
                json!({
                    "asset": asset.name,
                    "description": spec.description,
                    "max_triangles": spec.geometry.max_triangles,
                    "texture_resolution": spec.textures.resolution,
                    "dimensions": spec.dimensions,
                }),
            ))
        }
        "generate_reference_images" => {
            let asset = resolve_asset(state, project_id, required(args, "asset")?).await?;
            let count = args.get("count").and_then(|v| v.as_u64()).map(|n| n.min(u32::MAX as u64) as u32);
            let job = reference_service::start_reference_generation(
                state,
                reference_service::GenerateReferencesRequest {
                    asset_id: asset.id,
                    count,
                    seed: None,
                    prompt: None,
                    negative_prompt: None,
                },
            )
            .await?;
            Ok((
                format!("Started reference images for '{}'", asset.name),
                json!({ "job_id": job.id, "status": job.status, "next": "The user reviews the candidates in Asset Studio and approves one." }),
            ))
        }
        "generate_3d_model" => {
            let asset = resolve_asset(state, project_id, required(args, "asset")?).await?;
            let job = generation_service::start_generation(
                state,
                generation_service::GenerateAssetRequest {
                    asset_id: asset.id,
                    images: vec![],
                    seed: None,
                },
            )
            .await?;
            Ok((
                format!("Started 3D generation of '{}'", asset.name),
                json!({ "job_id": job.id, "status": job.status }),
            ))
        }
        "inspect_asset" | "repair_asset" => {
            let asset = resolve_asset(state, project_id, required(args, "asset")?).await?;
            let (action, report) = if call.name == "repair_asset" {
                let report = doctor_service::repair_asset(state, asset.id, None).await?;
                let retained = report.metrics["repair_summary"]["source_retained"].as_bool() == Some(true);
                (if retained { "Kept the original" } else { "Repaired" }, report)
            } else {
                ("Inspected", doctor_service::inspect_asset(state, asset.id, None).await?)
            };
            Ok((
                format!("{action} '{}': health {}", asset.name, report.overall_score),
                json!({
                    "asset": asset.name,
                    "version_id": report.version_id,
                    "health_score": report.overall_score,
                    "geometry": report.geometry, "normals": report.normals,
                    "uv": report.uv, "materials": report.materials,
                    "transform": report.transform, "polycount": report.polycount,
                    "metrics": report.metrics,
                }),
            ))
        }
        "get_job" => {
            let id = Uuid::parse_str(required(args, "job_id")?)
                .map_err(|_| LudiumError::ValidationError("job_id is not a valid id".into()))?;
            generation_service::fail_stale_jobs(state).await?;
            let job = JobRepository::get(state.storage.as_ref(), id)
                .await?
                .filter(|j| j.project_id == project_id)
                .ok_or_else(|| LudiumError::NotFound(format!("Job {id} not found")))?;
            Ok((
                format!("Job {}: {} ({:.0}%)", job.job_type, job.status, job.progress * 100.0),
                json!({ "job_type": job.job_type, "status": job.status, "progress": job.progress, "error": job.error }),
            ))
        }
        "record_decision" => {
            let alternatives = args
                .get("alternatives")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let decision = memory_service::record_decision(
                state,
                project_id,
                required(args, "title")?,
                required(args, "rationale")?,
                alternatives,
                arg_str(args, "impact").map(String::from),
            )
            .await?;
            Ok((
                format!("Recorded decision: {}", decision.title),
                json!({ "id": decision.id, "title": decision.title }),
            ))
        }
        other => Err(LudiumError::ValidationError(format!("Unknown tool '{other}'"))),
    }
}
