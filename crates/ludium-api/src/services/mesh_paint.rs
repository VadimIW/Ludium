use crate::{
    AppState,
    providers::{DockerBridge, WorkerJobResponse, WorkerType},
    services::{
        asset_service, doctor_service, generation_service::with_configured_workers, gpu_runtime,
        reference_service,
    },
};
use ludium_core::{
    domain::{asset_version::AssetVersion, reference::ReferenceStatus},
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetSpecRepository, AssetVersionRepository, ProvenanceRepository,
    },
};
use reqwest::{
    RequestBuilder,
    multipart::{Form, Part},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    time::{Duration, Instant},
};
use uuid::Uuid;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Prepare,
    Latest,
    Get,
    Style,
    Accept,
    Exclude,
    Preview,
    Publish,
    Cancel,
}

#[derive(Debug, Deserialize)]
pub struct PaintCommand {
    pub action: Action,
    pub asset_id: Uuid,
    pub version_id: Uuid,
    pub session_id: Option<Uuid>,
    pub view: Option<String>,
    pub prompt: Option<String>,
    pub seed: Option<u32>,
    pub reference_id: Option<Uuid>,
    pub atlas_size: Option<u32>,
    pub preview_sha256: Option<String>,
    pub frame_sha256: Option<String>,
}

fn invalid(s: &str) -> LudiumError {
    LudiumError::ValidationError(s.to_owned())
}
fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

async fn response(request: RequestBuilder) -> Result<reqwest::Response> {
    let response = request
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| LudiumError::Provider(e.to_string()))?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        let message = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|v| v["detail"].as_str().map(str::to_string))
            .unwrap_or(body);
        return Err(LudiumError::Provider(format!(
            "Mesh painting ({status}): {message}"
        )));
    }
    Ok(response)
}

async fn json_response(request: RequestBuilder) -> Result<Value> {
    response(request)
        .await?
        .json()
        .await
        .map_err(|e| LudiumError::Parse(e.to_string()))
}

fn url(bridge: &DockerBridge, path: &str) -> Result<String> {
    // An isolated paint service can run the camera/UV operations on CPU while the
    // configured geometry and image-generation services are occupied.
    let override_url = std::env::var("LUDIUM_PAINT_URL").unwrap_or_default();
    let base = if override_url.trim().is_empty() {
        bridge.config.geometry_url.as_str()
    } else {
        override_url.trim()
    };
    let base = crate::providers::http_endpoint(base)?;
    Ok(format!(
        "{}/paint/{path}",
        base.as_str().trim_end_matches('/')
    ))
}

async fn mutate(bridge: &DockerBridge, id: Uuid, input: Value) -> Result<Value> {
    let url = url(bridge, &format!("{id}/action"))?;
    json_response(bridge.client_for(&url).post(&url).json(&input)).await
}

async fn session(bridge: &DockerBridge, id: Uuid, asset: Uuid, version: Uuid) -> Result<Value> {
    let url = url(bridge, &id.to_string())?;
    let m = json_response(bridge.client_for(&url).get(&url)).await?;
    if m["asset_id"] != asset.to_string()
        || m["mesh_version_id"] != version.to_string()
        || m["id"] != id.to_string()
    {
        return Err(invalid(
            "The paint session belongs to another asset version",
        ));
    }
    Ok(m)
}

async fn get_bytes(bridge: &DockerBridge, id: Uuid, kind: &str, view: &str) -> Result<Vec<u8>> {
    if !matches!(
        kind,
        "guide"
            | "mask"
            | "styled"
            | "textured"
            | "coverage"
            | "coverage_model"
            | "base_color"
            | "report"
            | "depth"
            | "prepared"
    ) {
        return Err(invalid("Unknown paint artifact"));
    }
    let url = url(bridge, &format!("{id}/artifact/{kind}"))?;
    let resp = response(bridge.client_for(&url).get(&url).query(&[("view", view)])).await?;
    resp.bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|e| LudiumError::Provider(e.to_string()))
}

pub async fn artifact(
    state: &AppState,
    asset: Uuid,
    version: Uuid,
    id: Uuid,
    kind: &str,
    view: Option<&str>,
) -> Result<Vec<u8>> {
    let state = with_configured_workers(state).await;
    session(&state.docker_bridge, id, asset, version).await?;
    get_bytes(&state.docker_bridge, id, kind, view.unwrap_or("")).await
}

async fn source(state: &AppState, asset_id: Uuid, version_id: Uuid) -> Result<AssetVersion> {
    AssetVersionRepository::get(state.storage.as_ref(), version_id)
        .await?
        .filter(|v| v.asset_id == asset_id)
        .ok_or_else(|| invalid("Choose a saved GLB version of this asset"))
}

async fn bounded_read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    if !(1..=limit).contains(&tokio::fs::metadata(path).await?.len()) {
        return Err(invalid("Paint input size is unsupported"));
    }
    Ok(tokio::fs::read(path).await?)
}

async fn prepare(state: &AppState, q: &PaintCommand, parent: &AssetVersion) -> Result<Value> {
    let asset = AssetRepository::get(state.storage.as_ref(), q.asset_id)
        .await?
        .ok_or_else(|| invalid("Asset missing"))?;
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset.id).await?;
    let refs = reference_service::list_references(state, asset.id).await?;
    let approved: Vec<_> = refs
        .iter()
        .filter(|r| r.status == ReferenceStatus::Approved && r.view.is_none())
        .collect();
    let reference = match q.reference_id {
        Some(id) => Some(
            *approved
                .iter()
                .find(|r| r.id == id)
                .ok_or_else(|| invalid("Choose an approved original concept"))?,
        ),
        None => approved.first().copied(),
    };
    let prompt = q
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            spec.as_ref()
                .map(|s| format!("{} {}", s.description, s.visual.style))
                .unwrap_or(asset.name)
        });
    if prompt.chars().count() > 1800 {
        return Err(invalid("Use at most 1800 characters for the appearance"));
    }
    let (reference_id, reference_sha, reference_image) = if let Some(r) = reference {
        let bytes = bounded_read(r.file_path.as_ref(), 20 << 20).await?;
        (r.id.to_string(), digest(&bytes), Some(bytes))
    } else {
        (String::new(), String::new(), None)
    };
    let size = q.atlas_size.unwrap_or(1024);
    if !matches!(size, 512 | 1024 | 2048) {
        return Err(invalid("Atlas size must be 512, 1024 or 2048"));
    }
    let glb = bounded_read(parent.file_path.as_ref(), 64 << 20).await?;
    let sha = digest(&glb);
    let budget = spec
        .as_ref()
        .and_then(|s| s.geometry.max_triangles)
        .unwrap_or(0);
    let id = q.session_id.unwrap_or_else(Uuid::new_v4);
    let mut form = Form::new()
        .part("mesh", Part::bytes(glb).file_name("source.glb"))
        .text("mesh_version_id", parent.id.to_string())
        .text("asset_id", q.asset_id.to_string())
        .text("atlas_size", size.to_string())
        .text("prompt", prompt)
        .text("triangle_budget", budget.to_string())
        .text("concept_id", reference_id)
        .text("concept_sha256", reference_sha);
    if let Some(image) = reference_image {
        form = form.part(
            "concept",
            Part::bytes(image).file_name("approved-reference"),
        );
    }
    let views = reference
        .map(|r| reference_service::paint_view_set(&refs, r))
        .unwrap_or_default();
    if let Some(job) = views.first().and_then(|r| r.job_id) {
        let mut metadata = serde_json::Map::new();
        for r in views {
            let role = r
                .view
                .ok_or_else(|| invalid("Missing reference camera"))?
                .to_string();
            let bytes = bounded_read(r.file_path.as_ref(), 20 << 20).await?;
            metadata.insert(role.clone(), json!({"id": r.id, "sha256": digest(&bytes)}));
            form = form.part("camera_references", Part::bytes(bytes).file_name(role));
        }
        form = form
            .text("view_set_id", job.to_string())
            .text("view_references", Value::Object(metadata).to_string())
            .text(
                "reuse_published",
                (cpu_only() && q.prompt.is_none()).to_string(),
            );
    }
    let endpoint = url(&state.docker_bridge, &format!("{id}/prepare"))?;
    let m = json_response(
        state
            .docker_bridge
            .client_for(&endpoint)
            .post(&endpoint)
            .multipart(form),
    )
    .await?;
    if m["source_glb_sha256"] != sha || m["mesh_version_id"] != parent.id.to_string() {
        return Err(invalid("Worker prepared a different version"));
    }
    Ok(m)
}

fn appearance_for_camera(appearance: &str, role: &str) -> String {
    let directions = [
        (
            "front",
            &["front", "frontal", "спереди", "фронтальной", "передней"][..],
        ),
        ("back", &["back", "rear", "сзади", "задней"][..]),
        ("left", &["left", "слева", "левой"][..]),
        ("right", &["right", "справа", "правой"][..]),
        ("top", &["top", "сверху", "верхней"][..]),
        ("bottom", &["bottom", "underside", "снизу", "нижней"][..]),
    ];
    appearance
        .split_terminator(['.', ';', '\n'])
        .filter(|sentence| {
            let lower = sentence.to_lowercase();
            let words: Vec<_> = lower.split(|c: char| !c.is_alphabetic()).collect();
            let mentioned: Vec<_> = directions
                .iter()
                .filter(|(_, names)| names.iter().any(|name| words.contains(name)))
                .map(|(r, _)| *r)
                .collect();
            mentioned.is_empty() || mentioned.contains(&role)
        })
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(". ")
}

async fn style(
    state: &AppState,
    q: &PaintCommand,
    id: Uuid,
    m: &Value,
    role: &str,
) -> Result<Value> {
    let bridge = &state.docker_bridge;
    if bridge.get_worker_status(WorkerType::ImageGen).await?["supports_raw_texture_views"] != true {
        return Err(invalid(
            "Update the FLUX worker to enable raw, reviewable mesh paint views",
        ));
    }
    let guide = get_bytes(bridge, id, "guide", role).await?;
    let mask = get_bytes(bridge, id, "mask", role).await?;
    let camera_ref = &m["view_references"][role];
    let reference = if let Some(rid) = camera_ref["id"].as_str() {
        let record = reference_service::list_references(state, q.asset_id)
            .await?
            .into_iter()
            .find(|r| {
                r.id.to_string() == rid
                    && r.status == ReferenceStatus::Approved
                    && r.view.is_some_and(|v| v.to_string() == role)
                    && r.job_id
                        .is_some_and(|job| m["view_set_id"] == job.to_string())
            })
            .ok_or_else(|| invalid("The approved view set changed. Prepare new paint cameras."))?;
        let bytes = bounded_read(record.file_path.as_ref(), 20 << 20).await?;
        if camera_ref["sha256"] != digest(&bytes) {
            return Err(invalid(
                "The approved camera image changed. Prepare new paint cameras.",
            ));
        }
        bytes
    } else if let Some(cid) = m["concept_id"].as_str() {
        let record = reference_service::list_references(state, q.asset_id)
            .await?
            .into_iter()
            .find(|r| r.id.to_string() == cid && r.view.is_none())
            .ok_or_else(|| invalid("The original style concept is unavailable"))?;
        let bytes = bounded_read(record.file_path.as_ref(), 20 << 20).await?;
        if m["concept_sha256"] != digest(&bytes) {
            return Err(invalid(
                "The style concept changed; start a new paint session",
            ));
        }
        bytes
    } else {
        guide.clone()
    };
    let appearance = q
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| m["prompt"].as_str().unwrap_or(""));
    if appearance.chars().count() > 1800 {
        return Err(invalid("Use up to 1800 characters for the appearance"));
    }
    let mut hint = None;
    let accepted = |id: &str| {
        m["views"].as_array().is_some_and(|v| {
            v.iter()
                .any(|r| r["id"] == id && r["style_status"] == "accepted")
        })
    };
    let pole = matches!(role, "top" | "bottom")
        && ["front", "right", "back", "left"]
            .iter()
            .any(|r| accepted(r));
    let side = matches!(role, "left" | "right") && accepted("front") && accepted("back");
    if (pole || side) && camera_ref.is_null() {
        let endpoint = url(bridge, &format!("{id}/material/{role}"))?;
        let resp = response(bridge.client_for(&endpoint).get(&endpoint)).await?;
        if resp.status() != reqwest::StatusCode::NO_CONTENT {
            if resp
                .headers()
                .get("x-ludium-source")
                .and_then(|v| v.to_str().ok())
                != m["source_glb_sha256"].as_str()
            {
                return Err(invalid(
                    "The material reference belongs to a different mesh",
                ));
            }
            hint = Some(
                resp.bytes()
                    .await
                    .map_err(|e| LudiumError::Provider(e.to_string()))?
                    .to_vec(),
            );
        }
    }
    let appearance = if q.prompt.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        appearance.to_owned()
    } else {
        appearance_for_camera(appearance, role)
    };
    let prompt = if !camera_ref.is_null() {
        format!(
            "Paint the {role} orthographic view of the existing mesh. Image one fixes the silhouette, geometry and framing. Image two is the approved {role} view of this object. Follow its material layout and every visible accent on this side, including small raised details. Preserve the geometry of image one. Use matte base colors without cast shadows or highlights. {appearance}"
        )
    } else if hint.is_some() {
        let style = if q.prompt.is_some() || side {
            appearance
        } else {
            // The approved surfaces already carry the common style. Repeating every
            // material in the asset spec can place a hidden grip or decal on a pole.
            "Use the same finish as the measured neighbouring surfaces.".to_owned()
        };
        format!(
            "Paint this exact {role} orthographic view of the existing mesh. Image one is the calibrated geometry. Image two shows the material colors at the same positions, estimated from the approved faces of this object. Follow those material regions across the entire silhouette, including thin ends. Preserve the width, height, background and position of every part. Render flat matte base color. {style}"
        )
    } else {
        format!(
            "Paint the {role} orthographic view of the existing mesh in the first image. Keep the exact silhouette, framing, proportions and orientation of that image. Apply only material colors and markings visible on THIS physical side. The concept supplies materials. Use matte base colors without background changes, cast shadows or highlights. {appearance}"
        )
    };
    let seed = q.seed.unwrap_or_else(|| Uuid::new_v4().as_u128() as u32);
    let lease = state
        .gpu_scheduler
        .try_acquire()?
        .ok_or_else(|| invalid("GPU is busy; the other painted views have been saved"))?;
    let released = gpu_runtime::prepare_generation(state).await?;
    let begin = mutate(
        bridge,
        id,
        json!({"op":"begin","view":role,"prompt":prompt,"seed":seed,"material_hint_sha256":hint.as_ref().map(|bytes|digest(bytes))}),
    )
    .await?;
    let view = begin["views"]
        .as_array()
        .and_then(|v| v.iter().find(|v| v["id"] == role))
        .ok_or_else(|| invalid("Invalid paint camera"))?;
    let attempt = view["active_attempt"]
        .as_str()
        .ok_or_else(|| invalid("Missing paint attempt"))?
        .to_owned();
    let action = async {
        let ep = format!("{}/generate/texture-view", bridge.config.image_gen_url);
        let mut form = Form::new()
            .part("image", Part::bytes(guide).file_name("guide.png"))
            .part("mask", Part::bytes(mask).file_name("mask.png"))
            .part("reference", Part::bytes(reference).file_name("style.png"))
            .text("prompt", prompt)
            .text("seed", seed.to_string())
            .text("raw_style", "true")
            .text("mesh_camera", role.to_owned());
        if !camera_ref.is_null() {
            form = form.text("reference_camera", role.to_owned());
        }
        if let Some(hint) = hint {
            form = form.part(
                "material_hint",
                Part::bytes(hint).file_name("material-neighbours.png"),
            );
        }
        let j: WorkerJobResponse = response(bridge.client_for(&ep).post(&ep).multipart(form))
            .await?
            .json()
            .await
            .map_err(|e| LudiumError::Parse(e.to_string()))?;
        let job = Uuid::parse_str(&j.job_id)
            .map_err(|_| invalid("Invalid FLUX job"))?
            .to_string();
        let result = async {
            let started = Instant::now();
            let mut peak = 0;
            loop {
                let info = bridge.get_job_status(WorkerType::ImageGen, &job).await?;
                let metrics = state.gpu_scheduler.query_actual_vram().await;
                if metrics.is_hardware_reported {
                    peak = peak.max(metrics.used_mb);
                }
                if info.status == "completed" {
                    if info.generation_parameters["raw_style"] != true
                        || info.generation_parameters["mesh_camera"] != role
                    {
                        return Err(invalid("FLUX did not return a raw styled frame"));
                    }
                    let png = bridge.download_image_result(&job, 0).await?;
                    let form = Form::new()
                        .text("view", role.to_owned())
                        .text("attempt", attempt.clone())
                        .text(
                            "model",
                            info.model_name
                                .ok_or_else(|| invalid("FLUX did not identify its model"))?,
                        )
                        .text(
                            "revision",
                            info.model_revision.ok_or_else(|| {
                                invalid("FLUX did not identify its model revision")
                            })?,
                        )
                        .text("worker_job", job.clone())
                        .text("vram_mb", peak.to_string())
                        .part("image", Part::bytes(png).file_name("styled.png"));
                    let dst = url(bridge, &format!("{id}/result"))?;
                    break json_response(bridge.client_for(&dst).post(&dst).multipart(form)).await;
                }
                if matches!(info.status.as_str(), "cancelled" | "failed")
                    || started.elapsed() > Duration::from_secs(1200)
                {
                    return Err(LudiumError::Provider(
                        info.error
                            .unwrap_or_else(|| format!("FLUX {}", info.status)),
                    ));
                }
                let current = session(bridge, id, q.asset_id, q.version_id).await?;
                if current["status"] == "cancelled"
                    || !current["views"]
                        .as_array()
                        .is_some_and(|v| v.iter().any(|r| r["active_attempt"] == attempt))
                {
                    return Err(invalid("Paint attempt cancelled or superseded"));
                }
                tokio::time::sleep(Duration::from_millis(650)).await;
            }
        }
        .await;
        if result.is_err() {
            let _ = bridge.cancel_job(WorkerType::ImageGen, &job).await;
        }
        result
    };
    let required = state.gpu_scheduler.config().await.default_image_vram_mb;
    let result = state
        .gpu_scheduler
        .run_exclusive_gpu(
            &lease,
            required,
            released,
            gpu_runtime::run_worker(state, WorkerType::ImageGen, action),
        )
        .await;
    if let Err(e) = &result {
        let _ = mutate(
            bridge,
            id,
            json!({"op":"failed","view":role,"attempt":attempt,"reason":e.to_string()}),
        )
        .await;
    }
    result
}

async fn publish(
    state: &AppState,
    q: &PaintCommand,
    parent: &AssetVersion,
    id: Uuid,
    m: &Value,
) -> Result<Value> {
    let bridge = &state.docker_bridge;
    let hash = q
        .preview_sha256
        .as_deref()
        .ok_or_else(|| invalid("Confirm the specific preview before publication"))?;
    if m["report"]["textured_glb_sha256"] != hash {
        return Err(invalid("Preview changed; review it again"));
    }
    // Recover a commit that succeeded before its final worker acknowledgement.
    for v in asset_service::list_asset_versions(state, q.asset_id).await? {
        let step = v
            .provenance
            .as_ref()
            .and_then(|p| p.generation_parameters["processing_steps"].as_array())
            .and_then(|s| s.last());
        if step.is_some_and(|s| {
            s["details"]["paint_session_id"] == id.to_string()
                && s["details"]["textured_glb_sha256"] == hash
        }) {
            return mutate(
                bridge,
                id,
                json!({"op":"published","sha":hash,"version_id":v.version_id}),
            )
            .await;
        }
    }
    let token = Uuid::new_v4();
    mutate(bridge, id, json!({"op":"freeze","sha":hash,"token":token})).await?;
    let folder = state
        .project_dir(
            AssetRepository::get(state.storage.as_ref(), q.asset_id)
                .await?
                .ok_or_else(|| invalid("Asset missing"))?
                .project_id,
        )
        .join("processed")
        .join(q.asset_id.to_string());
    let output = folder.join(format!("paint_{}.glb", Uuid::new_v4().simple()));
    let commit = async {
        let data = get_bytes(bridge, id, "textured", "").await?;
        if digest(&data) != hash {
            return Err(invalid("Painted GLB fingerprint differs from preview"));
        }
        tokio::fs::create_dir_all(&folder).await?;
        tokio::fs::write(&output, data).await?;
        let prev = ProvenanceRepository::get_for_version(state.storage.as_ref(), parent.id).await?;
        let last = prev
            .as_ref()
            .and_then(|p| p.generation_parameters["processing_steps"].as_array())
            .and_then(|s| s.last());
        let same_layout = m["report"]["image_only_repaint"] == true
            && last.is_some_and(|s| {
                s["details"]["textured_glb_sha256"] == m["source_glb_sha256"]
                    && s["details"]["geometry_sha256"] == m["geometry_sha256"]
                    && s["details"]["uv_sha256"] == m["uv_sha256"]
            });
        let mut health = doctor_service::inspect_paint_result(
            state,
            q.asset_id,
            parent.id,
            &output,
            same_layout,
            cpu_only(),
        )
        .await?;
        if digest(&bounded_read(parent.file_path.as_ref(), 64 << 20).await?)
            != m["source_glb_sha256"]
        {
            return Err(invalid(
                "The source changed during inspection. Prepare a new session.",
            ));
        }
        let mut details = m["report"].clone();
        details["paint_session_id"] = json!(id);
        details["concept_id"] = m["concept_id"].clone();
        details["view_set_id"] = m["view_set_id"].clone();
        details["view_references"] = m["view_references"].clone();
        details["cameras"] = m["views"].clone();
        details["timings_s"] = m["timings_s"].clone();
        asset_service::record_optimization(
            state,
            parent,
            &output,
            "doctor.paint_mesh".into(),
            details,
            &mut health,
        )
        .await
    }
    .await;
    let version = match commit {
        Ok(v) => v,
        Err(e) => {
            let _ = tokio::fs::remove_file(&output).await;
            let _ = mutate(bridge, id, json!({"op":"unfreeze","token":token})).await;
            return Err(e);
        }
    };
    mutate(
        bridge,
        id,
        json!({"op":"published","sha":hash,"version_id":version.id}),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn side_specific_appearance_stays_on_its_named_camera() {
        let appearance = "Blue steel. A gold emblem on the front face. The back is plain iron. A brown wooden shaft.";
        let front = appearance_for_camera(appearance, "front");
        let back = appearance_for_camera(appearance, "back");
        let right = appearance_for_camera(appearance, "right");
        assert!(front.contains("gold emblem") && !front.contains("plain iron"));
        assert!(back.contains("plain iron") && !back.contains("gold emblem"));
        assert!(right.contains("wooden shaft") && !right.contains("gold emblem"));
    }
}

fn cpu_only() -> bool {
    std::env::var("LUDIUM_PAINT_CPU_ONLY").as_deref() == Ok("1")
}

pub async fn run(state: &AppState, q: PaintCommand) -> Result<Value> {
    if cpu_only() && matches!(q.action, Action::Style) {
        return Err(invalid(
            "This process uses reviewed paint frames in CPU-only mode",
        ));
    }
    let state = with_configured_workers(state).await;
    let parent = source(&state, q.asset_id, q.version_id).await?;
    let bridge = &state.docker_bridge;
    if matches!(q.action, Action::Prepare) {
        return prepare(&state, &q, &parent).await;
    }
    if matches!(q.action, Action::Latest) {
        let ep = url(bridge, "latest")?;
        let latest = json_response(
            bridge
                .client_for(&ep)
                .get(&ep)
                .query(&[("asset_id", q.asset_id), ("mesh_version_id", q.version_id)]),
        )
        .await?;
        if latest.is_null()
            && let Some(p) =
                ProvenanceRepository::get_for_version(state.storage.as_ref(), parent.id).await?
        {
            let step = p.generation_parameters["processing_steps"]
                .as_array()
                .and_then(|s| s.last());
            if let Some(step) = step
                && step["step"] == "doctor.paint_mesh"
            {
                let id = step["details"]["paint_session_id"]
                    .as_str()
                    .and_then(|s| Uuid::parse_str(s).ok());
                let version = step["parent_version_id"]
                    .as_str()
                    .and_then(|s| Uuid::parse_str(s).ok());
                if let (Some(id), Some(version)) = (id, version) {
                    return session(bridge, id, q.asset_id, version).await;
                }
            }
        }
        return Ok(latest);
    }
    let id = q
        .session_id
        .ok_or_else(|| invalid("Select a paint session"))?;
    let m = session(bridge, id, q.asset_id, q.version_id).await?;
    if matches!(q.action, Action::Get) {
        return Ok(m);
    }
    let role = q.view.as_deref().unwrap_or("");
    if matches!(q.action, Action::Style | Action::Accept | Action::Exclude)
        && !matches!(role, "front" | "right" | "back" | "left" | "top" | "bottom")
    {
        return Err(invalid("Choose one of the six mesh cameras"));
    }
    if !matches!(q.action, Action::Cancel)
        && m["source_glb_sha256"]
            != digest(&bounded_read(parent.file_path.as_ref(), 64 << 20).await?)
    {
        return Err(invalid(
            "Source GLB changed. Prepare new cameras for the current geometry.",
        ));
    }
    match q.action {
        Action::Style => style(&state, &q, id, &m, role).await,
        Action::Accept => {
            mutate(
                bridge,
                id,
                json!({"op":"accept","view":role,"frame_sha256":q.frame_sha256}),
            )
            .await
        }
        Action::Exclude => mutate(bridge, id, json!({"op":"exclude","view":role})).await,
        Action::Preview => mutate(bridge, id, json!({"op":"project"})).await,
        Action::Publish => publish(&state, &q, &parent, id, &m).await,
        Action::Cancel => mutate(bridge, id, json!({"op":"cancel"})).await,
        _ => unreachable!(),
    }
}
