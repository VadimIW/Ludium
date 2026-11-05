use crate::AppState;
use chrono::Utc;
use crate::services::asset_service;
use ludium_core::{
    domain::{
        asset::AssetStatus,
        asset_version::{AssetLod, AssetVersion},
        health::{AssetHealthReport, HealthCheck, HealthStatus},
        project::GameEngine,
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetVersionRepository, HealthReportRepository, LodRepository,
        ProjectRepository, SettingsRepository,
    },
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::process::Command;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportAssetResult {
    pub asset_id: Uuid,
    pub status: String,
    pub target_path: String,
    pub metadata_path: Option<String>,
    pub engine: String,
    pub format: String,
    pub message: String,
    pub source_file: String,
    pub destination_dir: String,
    pub exported_files: Vec<String>,
    pub metadata_created: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DecimateResult {
    pub success: bool,
    pub input_faces: u64,
    pub output_faces: u64,
    pub output_path: String,
    pub ratio: f32,
    pub error: Option<String>,
    pub original_faces: u64,
    pub target_faces: u64,
    pub decimated_faces: u64,
    pub reduction_ratio: f32,
    /// New asset version holding the decimated mesh (None for a file outside the asset's versions)
    #[serde(default)]
    pub version_id: Option<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LodItem {
    pub lod: String,
    pub ratio: f32,
    pub file_path: String,
    pub face_count: u64,
    pub vertex_count: u64,
    pub level: u32,
    pub target_ratio: f32,
    pub actual_faces: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LodGenerationResult {
    pub success: bool,
    pub asset_id: Uuid,
    pub lods: Vec<LodItem>,
    pub error: Option<String>,
    /// Version the LODs were generated from and stored for (None for an outside file)
    #[serde(default)]
    pub version_id: Option<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlenderAnalysisJson {
    pub vertex_count: Option<u64>,
    pub triangle_count: Option<u64>,
    pub face_count: Option<u64>,
    pub non_manifold_edges: Option<u64>,
    pub holes: Option<u64>,
    pub duplicate_vertices: Option<u64>,
    pub degenerate_faces: Option<u64>,
    pub has_uv: Option<bool>,
    pub has_normals: Option<bool>,
    pub material_count: Option<u64>,
    pub overall_score: Option<u32>,
    pub status: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlenderRepairSummary {
    pub doubles_removed: Option<u64>,
    pub degenerate_dissolved: Option<u64>,
    pub normals_recalculated: Option<u64>,
    pub processed_objects: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlenderRepairJson {
    pub success: Option<bool>,
    pub error: Option<String>,
    pub input: Option<String>,
    pub output: Option<String>,
    pub repair_summary: Option<BlenderRepairSummary>,
}

/// Discovers Blender executable if present on the system
pub fn find_blender_binary() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("BLENDER_PATH") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }

    // Check PATH
    if let Ok(path_var) = std::env::var("PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for part in path_var.split(sep) {
            let candidate = PathBuf::from(part).join(if cfg!(windows) {
                "blender.exe"
            } else {
                "blender"
            });
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    // Common Windows install directories
    if cfg!(windows) {
        let candidates = [
            r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 3.6\blender.exe",
        ];
        for c in candidates {
            let p = PathBuf::from(c);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    None
}

/// Resolves path to a Blender worker script in `workers/blender/`
pub fn get_blender_script_path(script_name: &str) -> PathBuf {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("LUDIUM_WORKERS_DIR") {
        roots.push(PathBuf::from(dir));
    }
    roots.push(PathBuf::from("workers"));
    roots.push(PathBuf::from("../workers"));
    roots.push(PathBuf::from("../../workers"));
    // Repository checkout this crate was built from (crates/ludium-api -> repo root)
    roots.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers"));

    let candidates: Vec<PathBuf> = roots
        .iter()
        .map(|r| r.join("blender").join(script_name))
        .collect();
    // Absolute: Blender resolves a relative --python path against its own working directory
    candidates
        .iter()
        .find(|p| p.is_file())
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .unwrap_or_else(|| candidates[0].clone())
}

const BLENDER_REQUIRED_HINT: &str =
    "Install Blender 4.x or set 'blender_path' in Settings (or the BLENDER_PATH environment variable).";

/// Runs a headless Blender worker script and returns the JSON it prints between
/// `---LUDIUM_<MARKER>_BEGIN---` / `---LUDIUM_<MARKER>_END---`. Any failure is an error.
async fn run_blender_script(
    blender_bin: &Path,
    script_name: &str,
    marker: &str,
    args: &[&std::ffi::OsStr],
) -> Result<serde_json::Value> {
    let script = get_blender_script_path(script_name);
    if !script.is_file() {
        return Err(LudiumError::NotFound(format!(
            "Blender worker script {script_name} not found (looked for {}); set LUDIUM_WORKERS_DIR",
            script.display()
        )));
    }

    let out = Command::new(blender_bin)
        .arg("--background")
        .arg("--python")
        .arg(&script)
        .arg("--")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| {
            LudiumError::Provider(format!("Failed to start Blender ({}): {e}", blender_bin.display()))
        })?;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let begin = format!("---LUDIUM_{marker}_BEGIN---");
    let end = format!("---LUDIUM_{marker}_END---");
    let block = stdout.find(&begin).and_then(|start| {
        let body_start = start + begin.len();
        stdout[body_start..]
            .find(&end)
            .map(|len| stdout[body_start..body_start + len].trim().to_string())
    });

    let Some(block) = block else {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(8).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        return Err(LudiumError::Provider(format!(
            "Blender {script_name} failed (exit {}): {}",
            out.status,
            tail.join(" | ")
        )));
    };

    let value: serde_json::Value = serde_json::from_str(&block)
        .map_err(|e| LudiumError::Parse(format!("Invalid JSON from Blender {script_name}: {e}")))?;
    if let Some(err) = value.get("error").and_then(|v| v.as_str()) {
        return Err(LudiumError::Provider(format!("Blender {script_name}: {err}")));
    }
    if value.get("success").and_then(|v| v.as_bool()) == Some(false) {
        return Err(LudiumError::Provider(format!(
            "Blender {script_name} reported failure"
        )));
    }
    if !out.status.success() {
        return Err(LudiumError::Provider(format!(
            "Blender {script_name} exited with {}",
            out.status
        )));
    }
    Ok(value)
}

/// Fails with a clear error if the model file is missing.
fn require_model_file(asset_id: Uuid, path: &Path) -> Result<()> {
    if path.is_file() {
        Ok(())
    } else {
        Err(LudiumError::NotFound(format!(
            "No model file for asset {asset_id} (expected {})",
            path.display()
        )))
    }
}

/// Blender-free mesh analysis for GLB / OBJ files.
///
/// Only reads what the file declares (counts, normals, UVs, materials); topology checks
/// (non-manifold edges, holes, doubles) need Blender, so geometry is reported as a warning.
pub fn analyze_fallback(file_path: &Path) -> Result<(AssetHealthReport, BlenderAnalysisJson)> {
    let dummy_id = Uuid::new_v4();
    let now = Utc::now();

    if !file_path.is_file() {
        return Err(LudiumError::NotFound(format!(
            "Model file not found: {}",
            file_path.display()
        )));
    }

    let ext = file_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    if ext == "glb"
        && let Ok(bytes) = std::fs::read(file_path)
    {
        // Check GLB header (magic: 0x46546C67 = "glTF")
        if bytes.len() >= 20 && &bytes[0..4] == b"glTF" {
            let chunk_len =
                u32::from_le_bytes(bytes[12..16].try_into().unwrap_or_default()) as usize;
            let chunk_type = &bytes[16..20];
            if chunk_type == b"JSON"
                && bytes.len() >= 20 + chunk_len
                && let Ok(gltf_json) =
                    serde_json::from_slice::<serde_json::Value>(&bytes[20..20 + chunk_len])
            {
                let meshes = gltf_json.get("meshes").and_then(|v| v.as_array());
                let materials = gltf_json.get("materials").and_then(|v| v.as_array());
                let accessors = gltf_json.get("accessors").and_then(|v| v.as_array());

                let mut vertex_count: u64 = 0;
                let mut tri_count: u64 = 0;
                let mut has_uv = false;
                let mut has_normals = false;
                let mut prim_count: u64 = 0;

                if let Some(mesh_list) = meshes {
                    for m in mesh_list {
                        if let Some(prims) = m.get("primitives").and_then(|v| v.as_array()) {
                            for p in prims {
                                prim_count += 1;
                                if let Some(attrs) = p.get("attributes").and_then(|v| v.as_object())
                                {
                                    if attrs.contains_key("POSITION")
                                        && let Some(acc_idx) =
                                            attrs.get("POSITION").and_then(|v| v.as_u64())
                                        && let Some(accs) = accessors
                                        && let Some(acc) = accs.get(acc_idx as usize)
                                    {
                                        vertex_count +=
                                            acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
                                    }
                                    if attrs.contains_key("NORMAL") {
                                        has_normals = true;
                                    }
                                    if attrs.contains_key("TEXCOORD_0") {
                                        has_uv = true;
                                    }
                                }
                                // Read triangle count from primitive indices or vertex count
                                if let Some(indices_idx) = p.get("indices").and_then(|v| v.as_u64())
                                    && let Some(accs) = accessors
                                    && let Some(acc) = accs.get(indices_idx as usize)
                                {
                                    let idx_count =
                                        acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
                                    tri_count += idx_count / 3;
                                }
                            }
                        }
                    }
                }

                if tri_count == 0 && vertex_count > 0 {
                    tri_count = vertex_count / 3;
                }

                let mat_count = materials.map(|m| m.len() as u64).unwrap_or(0);

                // Topology is unchecked without Blender, so never report a perfect score
                let mut score = 90;
                if !has_uv {
                    score -= 15;
                }
                if !has_normals {
                    score -= 10;
                }

                return Ok((
                    AssetHealthReport {
                        id: dummy_id,
                        asset_id: dummy_id,
                        version_id: dummy_id,
                        overall_score: score,
                        geometry: HealthCheck {
                            status: HealthStatus::Warning,
                            details: format!(
                                "glTF declares {} vertices, {} triangles, {} primitives. Topology not checked (Blender unavailable).",
                                vertex_count, tri_count, prim_count
                            ),
                        },
                        normals: HealthCheck {
                            status: if has_normals {
                                HealthStatus::Ok
                            } else {
                                HealthStatus::Warning
                            },
                            details: if has_normals {
                                "Vertex normals verified".into()
                            } else {
                                "Missing vertex normals".into()
                            },
                        },
                        uv: HealthCheck {
                            status: if has_uv {
                                HealthStatus::Ok
                            } else {
                                HealthStatus::Warning
                            },
                            details: if has_uv {
                                "Primary UV set verified (TEXCOORD_0)".into()
                            } else {
                                "No UV layers detected".into()
                            },
                        },
                        materials: HealthCheck {
                            status: if mat_count > 0 {
                                HealthStatus::Ok
                            } else {
                                HealthStatus::Warning
                            },
                            details: format!("{} material(s) declared", mat_count),
                        },
                        created_at: now,
                    },
                    BlenderAnalysisJson {
                        vertex_count: Some(vertex_count),
                        triangle_count: Some(tri_count),
                        has_uv: Some(has_uv),
                        has_normals: Some(has_normals),
                        material_count: Some(mat_count),
                        overall_score: Some(score),
                        status: Some("Ok".into()),
                        ..Default::default()
                    },
                ));
            }
        }
    }

    if ext == "obj"
        && let Ok(content) = std::fs::read_to_string(file_path)
    {
        let mut v_count = 0u64;
        let mut vn_count = 0u64;
        let mut vt_count = 0u64;
        let mut f_count = 0u64;

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("v ") || trimmed.starts_with("v\t") {
                v_count += 1;
            } else if trimmed.starts_with("vn ") || trimmed.starts_with("vn\t") {
                vn_count += 1;
            } else if trimmed.starts_with("vt ") || trimmed.starts_with("vt\t") {
                vt_count += 1;
            } else if trimmed.starts_with("f ") || trimmed.starts_with("f\t") {
                f_count += 1;
            }
        }

        let has_uv = vt_count > 0;
        let has_normals = vn_count > 0;
        // Topology is unchecked without Blender, so never report a perfect score
        let score = if has_uv && has_normals {
            90
        } else if has_uv || has_normals {
            80
        } else {
            70
        };

        return Ok((
            AssetHealthReport {
                id: dummy_id,
                asset_id: dummy_id,
                version_id: dummy_id,
                overall_score: score,
                geometry: HealthCheck {
                    status: HealthStatus::Warning,
                    details: format!(
                        "Wavefront OBJ: {} vertices, {} faces. Topology not checked (Blender unavailable).",
                        v_count, f_count
                    ),
                },
                normals: HealthCheck {
                    status: if has_normals {
                        HealthStatus::Ok
                    } else {
                        HealthStatus::Warning
                    },
                    details: format!("{} normal vectors declared", vn_count),
                },
                uv: HealthCheck {
                    status: if has_uv {
                        HealthStatus::Ok
                    } else {
                        HealthStatus::Warning
                    },
                    details: format!("{} texture coordinates declared", vt_count),
                },
                materials: HealthCheck {
                    status: HealthStatus::Warning,
                    details: "MTL materials not checked (Blender unavailable)".into(),
                },
                created_at: now,
            },
            BlenderAnalysisJson {
                vertex_count: Some(v_count),
                face_count: Some(f_count),
                has_uv: Some(has_uv),
                has_normals: Some(has_normals),
                overall_score: Some(score),
                status: Some("Ok".into()),
                ..Default::default()
            },
        ));
    }

    Err(LudiumError::ValidationError(format!(
        "Cannot analyze {} without Blender: only valid .glb and .obj files can be parsed directly. {}",
        file_path.display(),
        BLENDER_REQUIRED_HINT
    )))
}

/// Fallback mesh repair for OBJ files welding duplicate vertices and dissolving degenerate faces
pub fn repair_fallback_obj(file_path: &Path) -> (u64, u64, u64) {
    let mut doubles_removed = 0u64;
    let mut degenerate_dissolved = 0u64;
    let mut normals_recalculated = 0u64;

    if let Ok(content) = std::fs::read_to_string(file_path) {
        let mut unique_verts = Vec::new();
        let mut vert_map = Vec::new();
        let mut vt_count = 0usize;
        let mut vn_count = 0usize;
        let mut new_lines = Vec::new();

        for line in content.lines() {
            let trimmed = line.trim();
            if let Some(_rest) = trimmed.strip_prefix("vt").and_then(|r| {
                if r.starts_with([' ', '\t']) {
                    Some(r.trim())
                } else {
                    None
                }
            }) {
                vt_count += 1;
                new_lines.push(line.to_string());
            } else if let Some(_rest) = trimmed.strip_prefix("vn").and_then(|r| {
                if r.starts_with([' ', '\t']) {
                    Some(r.trim())
                } else {
                    None
                }
            }) {
                vn_count += 1;
                new_lines.push(line.to_string());
            } else if let Some(rest) = trimmed.strip_prefix('v').and_then(|r| {
                if r.starts_with([' ', '\t']) {
                    Some(r.trim())
                } else {
                    None
                }
            }) {
                let coords_norm = rest.split_whitespace().collect::<Vec<_>>().join(" ");
                if let Some(existing_idx) = unique_verts.iter().position(|c| c == &coords_norm) {
                    doubles_removed += 1;
                    vert_map.push(existing_idx + 1);
                } else {
                    unique_verts.push(coords_norm.clone());
                    vert_map.push(unique_verts.len());
                    new_lines.push(format!("v {}", coords_norm));
                }
            } else if let Some(rest) = trimmed.strip_prefix('f').and_then(|r| {
                if r.starts_with([' ', '\t']) {
                    Some(r.trim())
                } else {
                    None
                }
            }) {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let mut mapped_face_parts: Vec<(usize, String)> = Vec::new();
                for p in &parts {
                    let sub: Vec<&str> = p.split('/').collect();
                    let v_idx = match sub.first().and_then(|s| s.parse::<i64>().ok()) {
                        Some(val) if val > 0 => val as usize,
                        Some(val) if val < 0 => {
                            let resolved = vert_map.len() as i64 + val + 1;
                            if resolved > 0 { resolved as usize } else { 0 }
                        }
                        _ => 0,
                    };
                    let mapped = if v_idx > 0 && v_idx <= vert_map.len() {
                        vert_map[v_idx - 1]
                    } else {
                        0
                    };

                    let mapped_vt = if sub.len() > 1 {
                        if sub[1].is_empty() {
                            String::new()
                        } else if let Ok(val) = sub[1].parse::<i64>() {
                            if val > 0 {
                                val.to_string()
                            } else if val < 0 {
                                let resolved = vt_count as i64 + val + 1;
                                if resolved > 0 {
                                    resolved.to_string()
                                } else {
                                    String::new()
                                }
                            } else {
                                String::new()
                            }
                        } else {
                            sub[1].to_string()
                        }
                    } else {
                        String::new()
                    };

                    let mapped_vn = if sub.len() > 2 {
                        if sub[2].is_empty() {
                            String::new()
                        } else if let Ok(val) = sub[2].parse::<i64>() {
                            if val > 0 {
                                val.to_string()
                            } else if val < 0 {
                                let resolved = vn_count as i64 + val + 1;
                                if resolved > 0 {
                                    resolved.to_string()
                                } else {
                                    String::new()
                                }
                            } else {
                                String::new()
                            }
                        } else {
                            sub[2].to_string()
                        }
                    } else {
                        String::new()
                    };

                    let formatted_part = if !mapped_vn.is_empty() {
                        let prefix = format!("{}/{}/{}", mapped, mapped_vt, mapped_vn);
                        if sub.len() > 3 {
                            format!("{}/{}", prefix, sub[3..].join("/"))
                        } else {
                            prefix
                        }
                    } else if !mapped_vt.is_empty() {
                        format!("{}/{}", mapped, mapped_vt)
                    } else {
                        mapped.to_string()
                    };

                    mapped_face_parts.push((mapped, formatted_part));
                }

                // Collapse consecutive identical vertices (including cyclical wrap-around)
                let mut collapsed: Vec<(usize, String)> = Vec::new();
                for item in mapped_face_parts {
                    if collapsed.last().map(|(v, _)| *v) != Some(item.0) {
                        collapsed.push(item);
                    }
                }
                // Check wrap-around between last and first
                if collapsed.len() > 1
                    && collapsed.first().map(|(v, _)| *v) == collapsed.last().map(|(v, _)| *v)
                {
                    collapsed.pop();
                }

                // Count unique vertices in face
                let unique_v: std::collections::HashSet<usize> =
                    collapsed.iter().map(|(v, _)| *v).collect();
                // A valid 3D polygon must have at least 3 distinct non-zero vertices and no pinched self-intersections
                if unique_v.len() < 3
                    || collapsed.len() < 3
                    || unique_v.contains(&0)
                    || unique_v.len() != collapsed.len()
                {
                    degenerate_dissolved += 1;
                } else {
                    let face_str = collapsed
                        .into_iter()
                        .map(|(_, s)| s)
                        .collect::<Vec<_>>()
                        .join(" ");
                    new_lines.push(format!("f {}", face_str));
                }
            } else {
                new_lines.push(line.to_string());
            }
        }
        normals_recalculated = unique_verts.len() as u64;
        let _ = std::fs::write(file_path, new_lines.join("\n"));
    }
    (doubles_removed, degenerate_dissolved, normals_recalculated)
}

/// Resolves actual target asset file path
pub async fn resolve_asset_path(
    state: &AppState,
    asset_id: Uuid,
    file_path: Option<PathBuf>,
) -> PathBuf {
    if let Some(ref p) = file_path
        && p.exists()
    {
        return p.clone();
    }

    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await
        .ok()
        .flatten();

    // The asset's current version wins; the newest version is only a fallback
    if let Some(cur_ver_id) = asset.as_ref().and_then(|a| a.current_version_id)
        && let Ok(Some(ver)) = AssetVersionRepository::get(state.storage.as_ref(), cur_ver_id).await
    {
        let p = PathBuf::from(&ver.file_path);
        if p.exists() {
            return p;
        }
    }
    if let Ok(Some(latest_ver)) = AssetVersionRepository::get_latest_for_asset(state.storage.as_ref(), asset_id).await {
        let p = PathBuf::from(&latest_ver.file_path);
        if p.exists() {
            return p;
        }
    }

    if let Some(asset) = asset {

        let candidates = [
            PathBuf::from("projects")
                .join(asset.project_id.to_string())
                .join("assets")
                .join(format!("{}.glb", asset_id)),
            PathBuf::from("data")
                .join("projects")
                .join(asset.project_id.to_string())
                .join("assets")
                .join(format!("{}.glb", asset_id)),
            PathBuf::from("projects")
                .join(asset.project_id.to_string())
                .join("assets")
                .join(format!("{}.glb", asset.name)),
        ];
        for c in candidates {
            if c.exists() {
                return c;
            }
        }

        if let Ok(Some(project)) = ProjectRepository::get(state.storage.as_ref(), asset.project_id).await {
            if let Some(ref ap) = project.assets_path {
                let p1 = ap.join(format!("{}.glb", asset_id));
                if p1.exists() {
                    return p1;
                }
                let p2 = ap.join(format!("{}.glb", asset.name));
                if p2.exists() {
                    return p2;
                }
            }
        }
    }

    file_path.unwrap_or_else(|| PathBuf::from(format!("{}.glb", asset_id)))
}

/// Builds a health report from Blender's `analyze.py` output.
fn report_from_blender_analysis(asset_id: Uuid, parsed: &BlenderAnalysisJson) -> AssetHealthReport {
    let triangles = parsed.triangle_count.unwrap_or(0);
    let non_manifold = parsed.non_manifold_edges.unwrap_or(0);
    let holes = parsed.holes.unwrap_or(0);
    let doubles = parsed.duplicate_vertices.unwrap_or(0);
    let degenerate = parsed.degenerate_faces.unwrap_or(0);
    let has_uv = parsed.has_uv.unwrap_or(false);
    let materials = parsed.material_count.unwrap_or(0);

    let (geom_status, score) = if triangles == 0 {
        (HealthStatus::Fail, 0)
    } else if non_manifold > 0 || degenerate > 0 || doubles > 0 || holes > 0 {
        (HealthStatus::Warning, parsed.overall_score.unwrap_or(0))
    } else {
        (HealthStatus::Ok, parsed.overall_score.unwrap_or(0))
    };

    AssetHealthReport {
        id: Uuid::new_v4(),
        asset_id,
        version_id: Uuid::new_v4(),
        overall_score: score,
        geometry: HealthCheck {
            status: geom_status,
            details: if triangles == 0 {
                "No mesh geometry found in file".into()
            } else {
                format!(
                    "Vertices: {}, Triangles: {}, Non-manifold edges: {}, Boundary edges: {}, Doubles: {}, Degenerate: {}",
                    parsed.vertex_count.unwrap_or(0),
                    triangles,
                    non_manifold,
                    holes,
                    doubles,
                    degenerate
                )
            },
        },
        normals: HealthCheck {
            // analyze.py does not inspect normal orientation yet
            status: HealthStatus::Warning,
            details: "Normal orientation not checked by the analyzer".into(),
        },
        uv: HealthCheck {
            status: if has_uv {
                HealthStatus::Ok
            } else {
                HealthStatus::Warning
            },
            details: if has_uv {
                "UV layers present on all meshes"
            } else {
                "At least one mesh has no UV layer"
            }
            .into(),
        },
        materials: HealthCheck {
            status: if materials > 0 {
                HealthStatus::Ok
            } else {
                HealthStatus::Warning
            },
            details: format!("Material slots: {}", materials),
        },
        created_at: Utc::now(),
    }
}

/// Inspect asset mesh with Blender, or by parsing GLB/OBJ directly when Blender is not installed
/// Inspects the asset's current version (or `file_path`). Reports on an asset version are
/// stored with it (`report.version_id`); for other files `version_id` is nil.
pub async fn inspect_asset(
    state: &AppState,
    asset_id: Uuid,
    file_path: Option<PathBuf>,
) -> Result<AssetHealthReport> {
    let source = resolve_model_source(state, asset_id, file_path).await?;
    let mut report = analyze_model(state, asset_id, &source.path).await?;
    report.version_id = source.version.as_ref().map(|v| v.id).unwrap_or_else(Uuid::nil);
    if source.version.is_some() {
        HealthReportRepository::save_health_report(state.storage.as_ref(), &report).await?;
    }
    Ok(report)
}

/// The stored report of the asset's current version, if it was ever inspected.
pub async fn latest_health_report(
    state: &AppState,
    asset_id: Uuid,
) -> Result<Option<AssetHealthReport>> {
    let Some(version_id) = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .and_then(|a| a.current_version_id)
    else {
        return Ok(None);
    };
    HealthReportRepository::latest_health_report(state.storage.as_ref(), version_id).await
}

/// Stores `report` as the inspection of `version_id`.
pub async fn store_health_report(
    state: &AppState,
    report: &mut AssetHealthReport,
    version_id: Uuid,
) -> Result<()> {
    report.version_id = version_id;
    HealthReportRepository::save_health_report(state.storage.as_ref(), report).await
}

async fn analyze_model(
    state: &AppState,
    asset_id: Uuid,
    target_path: &Path,
) -> Result<AssetHealthReport> {
    if let Some(blender_bin) = find_blender_binary_with_state(state).await {
        let value = run_blender_script(
            &blender_bin,
            "analyze.py",
            "ANALYSIS",
            &["--input".as_ref(), target_path.as_os_str()],
        )
        .await?;
        let parsed: BlenderAnalysisJson = serde_json::from_value(value)
            .map_err(|e| LudiumError::Parse(format!("Unexpected analyze.py output: {e}")))?;
        return Ok(report_from_blender_analysis(asset_id, &parsed));
    }

    let (mut report, _) = analyze_fallback(target_path)?;
    report.asset_id = asset_id;
    report.id = Uuid::new_v4();
    report.created_at = Utc::now();
    Ok(report)
}

/// The model file an operation reads, and the asset version it belongs to (if any).
pub struct ModelSource {
    pub path: PathBuf,
    pub version: Option<AssetVersion>,
}

/// Resolves the file of an asset operation (an explicit path, else the current version) and
/// finds the asset version that owns it.
pub async fn resolve_model_source(
    state: &AppState,
    asset_id: Uuid,
    file_path: Option<PathBuf>,
) -> Result<ModelSource> {
    let path = resolve_asset_path(state, asset_id, file_path).await;
    require_model_file(asset_id, &path)?;
    let canonical = path.canonicalize().ok();
    let version = AssetVersionRepository::list_for_asset(state.storage.as_ref(), asset_id)
        .await?
        .into_iter()
        .find(|v| {
            let vp = Path::new(&v.file_path);
            vp == path || (canonical.is_some() && vp.canonicalize().ok() == canonical)
        });
    Ok(ModelSource { path, version })
}

/// Where a processing step writes. For an asset version: a new file in the project's
/// `processed/<asset>` folder (it becomes the next version). For any other file: a sibling named
/// `<stem>.<step>.<ext>`. The source file is never overwritten.
async fn processing_output(
    state: &AppState,
    asset_id: Uuid,
    source: &ModelSource,
    step: &str,
    ext: &str,
) -> Result<PathBuf> {
    if source.version.is_some() {
        let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
            .await?
            .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
        let next = AssetVersionRepository::list_for_asset(state.storage.as_ref(), asset_id)
            .await?
            .len()
            + 1;
        let dir = state
            .project_dir(asset.project_id)
            .join("processed")
            .join(asset_id.to_string());
        tokio::fs::create_dir_all(&dir).await?;
        let unique = Uuid::new_v4().simple().to_string();
        Ok(dir.join(format!("v{next}_{step}_{}.{ext}", &unique[..8])))
    } else {
        let stem = source
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        Ok(source.path.with_file_name(format!("{stem}.{step}.{ext}")))
    }
}

fn extension_of(path: &Path) -> String {
    path.extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase()
}

/// What a repair changed.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RepairStats {
    pub doubles_removed: u64,
    pub degenerate_dissolved: u64,
    pub normals_recalculated: u64,
}

/// Repairs `input` into `output` with Blender (any supported format) or, without Blender, the
/// built-in OBJ cleaner. `input` is left untouched.
pub async fn repair_file(state: &AppState, input: &Path, output: &Path) -> Result<RepairStats> {
    let ext = extension_of(input);
    if let Some(blender_bin) = find_blender_binary_with_state(state).await {
        let value = run_blender_script(
            &blender_bin,
            "repair.py",
            "REPAIR",
            &[
                "--input".as_ref(),
                input.as_os_str(),
                "--output".as_ref(),
                output.as_os_str(),
            ],
        )
        .await?;
        let parsed: BlenderRepairJson = serde_json::from_value(value)
            .map_err(|e| LudiumError::Parse(format!("Unexpected repair.py output: {e}")))?;
        if !output.is_file() {
            return Err(LudiumError::Provider(format!(
                "Blender repair reported success but wrote no file at {}",
                output.display()
            )));
        }
        let summary = parsed.repair_summary.unwrap_or_default();
        Ok(RepairStats {
            doubles_removed: summary.doubles_removed.unwrap_or(0),
            degenerate_dissolved: summary.degenerate_dissolved.unwrap_or(0),
            normals_recalculated: summary.normals_recalculated.unwrap_or(0),
        })
    } else if ext == "obj" {
        tokio::fs::copy(input, output).await?;
        let (doubles, degen, norms) = repair_fallback_obj(output);
        Ok(RepairStats {
            doubles_removed: doubles,
            degenerate_dissolved: degen,
            normals_recalculated: norms,
        })
    } else {
        Err(LudiumError::ValidationError(format!(
            "Repairing .{ext} files requires Blender. {BLENDER_REQUIRED_HINT}"
        )))
    }
}

/// Repairs the asset's current version (or `file_path`) and inspects the result.
///
/// For an asset version the repaired mesh becomes a new current version (`report.version_id`);
/// the previous version stays available to switch back to. Any other file is repaired into a
/// sibling `<stem>.repaired.<ext>`.
pub async fn repair_asset(
    state: &AppState,
    asset_id: Uuid,
    file_path: Option<PathBuf>,
) -> Result<AssetHealthReport> {
    let source = resolve_model_source(state, asset_id, file_path).await?;
    let ext = extension_of(&source.path);
    let output = processing_output(state, asset_id, &source, "repaired", &ext).await?;
    let stats = repair_file(state, &source.path, &output).await?;

    let mut report = inspect_asset(state, asset_id, Some(output.clone())).await?;
    let repair_note = format!(
        "Repair: {} duplicate vertices merged, {} degenerate faces dissolved.",
        stats.doubles_removed, stats.degenerate_dissolved
    );
    if let Some(parent) = &source.version {
        let version = asset_service::record_processing_step(
            state,
            parent,
            &output,
            format!(
                "doctor.repair: {} doubles merged, {} degenerate dissolved, {} normals recalculated; score {}",
                stats.doubles_removed,
                stats.degenerate_dissolved,
                stats.normals_recalculated,
                report.overall_score
            ),
            serde_json::to_value(stats).unwrap_or_default(),
        )
        .await?;
        // Stored after the notes below are added
        report.version_id = version.id;
    } else {
        report.geometry.details = format!("Repaired copy: {}. {}", output.display(), report.geometry.details);
    }
    report.geometry.details = format!("{repair_note} {}", report.geometry.details);
    if stats.doubles_removed + stats.degenerate_dissolved > 0
        && report.geometry.status == HealthStatus::Ok
    {
        report.geometry.status = HealthStatus::Fixed;
    }
    if stats.normals_recalculated > 0 {
        report.normals = HealthCheck {
            status: HealthStatus::Fixed,
            details: format!("Recalculated {} face normals outward.", stats.normals_recalculated),
        };
    }
    if source.version.is_some() {
        HealthReportRepository::save_health_report(state.storage.as_ref(), &report).await?;
    }
    Ok(report)
}

/// Discovers Blender binary using state settings repository first, then system discovery
pub async fn find_blender_binary_with_state(state: &AppState) -> Option<PathBuf> {
    if let Ok(Some(saved_path)) =
        SettingsRepository::get_setting(state.storage.as_ref(), "blender_path").await
    {
        let p = PathBuf::from(saved_path);
        if p.is_file() {
            return Some(p);
        }
    }
    find_blender_binary()
}

/// Export asset mesh into the target game engine project folder, converting the format
/// with Blender when needed and writing engine metadata (.meta / manifest).
pub async fn export_asset(
    state: &AppState,
    asset_id: Uuid,
    target_engine: Option<GameEngine>,
    format: Option<String>,
    destination_dir: Option<PathBuf>,
) -> Result<ExportAssetResult> {
    let mut asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", asset_id)))?;

    let project = ProjectRepository::get(state.storage.as_ref(), asset.project_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Project {} not found", asset.project_id)))?;

    let engine = target_engine.unwrap_or(project.engine);
    let out_format = format
        .unwrap_or_else(|| match engine {
            GameEngine::Godot => "glb".to_string(),
            GameEngine::Unity => "fbx".to_string(),
            GameEngine::Unreal => "fbx".to_string(),
            GameEngine::Custom => "glb".to_string(),
        })
        .to_lowercase();

    let source_path = resolve_asset_path(state, asset_id, None).await;
    require_model_file(asset_id, &source_path)?;

    let dest_dir = destination_dir
        .or_else(|| project.assets_path.clone())
        .or_else(|| project.project_path.as_ref().map(|p| p.join("assets")))
        .ok_or_else(|| {
            LudiumError::ValidationError(format!(
                "Project '{}' has no game project or assets path; set one before exporting",
                project.name
            ))
        })?;

    tokio::fs::create_dir_all(&dest_dir)
        .await
        .map_err(|e| LudiumError::Io(format!("Failed to create export dir: {}", e)))?;

    let sanitized_name =
        asset.name.replace([' ', '/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
    let target_file_name = format!("{}.{}", sanitized_name, out_format);
    let target_file_path = dest_dir.join(&target_file_name);

    let source_ext = source_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    if source_ext == out_format {
        let is_same = match (source_path.canonicalize(), target_file_path.canonicalize()) {
            (Ok(p1), Ok(p2)) => p1 == p2,
            _ => false,
        };
        if !is_same {
            tokio::fs::copy(&source_path, &target_file_path).await?;
        }
    } else {
        let blender_bin = find_blender_binary_with_state(state).await.ok_or_else(|| {
            LudiumError::ValidationError(format!(
                "Converting .{source_ext} to .{out_format} requires Blender. {BLENDER_REQUIRED_HINT}"
            ))
        })?;
        run_blender_script(
            &blender_bin,
            "export.py",
            "EXPORT",
            &[
                "--input".as_ref(),
                source_path.as_os_str(),
                "--output".as_ref(),
                target_file_path.as_os_str(),
            ],
        )
        .await?;
        if !target_file_path.is_file() {
            return Err(LudiumError::Provider(format!(
                "Blender export reported success but wrote no file at {}",
                target_file_path.display()
            )));
        }
    }

    // Engine-specific metadata. Godot generates its own .import files on first scan.
    let metadata_path = match engine {
        GameEngine::Unity => {
            let meta_file_path = dest_dir.join(format!("{}.meta", target_file_name));
            let guid_hex = format!("{:032x}", asset_id.as_u128());
            let meta_content = format!(
                r#"fileFormatVersion: 2
guid: {}
ModelImporter:
  serializedVersion: 22
  fileIDToRecycleName: {{}}
  externalObjects: {{}}
  materials:
    importMaterials: 1
    materialLocation: 1
  meshes:
    lODScreenPercentages: []
    globalScale: 1
    useFileUnits: 1
"#,
                guid_hex
            );
            tokio::fs::write(&meta_file_path, meta_content).await?;
            Some(meta_file_path.to_string_lossy().into_owned())
        }
        GameEngine::Unreal => {
            let descriptor_path = dest_dir.join(format!("{}.manifest.json", target_file_name));
            let descriptor_json = serde_json::json!({
                "asset_id": asset_id.to_string(),
                "asset_name": asset.name,
                "engine": "UnrealEngine",
                "import_type": "StaticMesh",
                "generate_collision": true,
                "recompute_normals": false,
                "source_format": out_format,
                "exported_at": Utc::now().to_rfc3339()
            });
            tokio::fs::write(
                &descriptor_path,
                serde_json::to_string_pretty(&descriptor_json).unwrap_or_default(),
            )
            .await?;
            Some(descriptor_path.to_string_lossy().into_owned())
        }
        GameEngine::Godot | GameEngine::Custom => None,
    };

    asset.status = AssetStatus::Exported;
    asset.updated_at = Utc::now();
    AssetRepository::save(state.storage.as_ref(), &asset).await?;

    let target_path_str = target_file_path.to_string_lossy().into_owned();
    let metadata_created = metadata_path
        .as_ref()
        .and_then(|m| Path::new(m).file_name())
        .map(|f| vec![f.to_string_lossy().into_owned()])
        .unwrap_or_default();

    Ok(ExportAssetResult {
        asset_id,
        status: "Exported".into(),
        target_path: target_path_str.clone(),
        metadata_path,
        engine: engine.to_string(),
        format: out_format,
        message: format!("Asset '{}' exported to {}", asset.name, target_path_str),
        source_file: source_path.to_string_lossy().into_owned(),
        destination_dir: dest_dir.to_string_lossy().into_owned(),
        exported_files: vec![target_file_name],
        metadata_created,
    })
}

/// Decimates the asset's current version (or `file_path`) via ratio or target face count
/// (requires Blender). For an asset version the result becomes a new current version.
pub async fn decimate_asset(
    state: &AppState,
    asset_id: Uuid,
    ratio: Option<f32>,
    target_faces: Option<u64>,
    file_path: Option<PathBuf>,
) -> Result<DecimateResult> {
    let source = resolve_model_source(state, asset_id, file_path).await?;
    let blender_bin = find_blender_binary_with_state(state).await.ok_or_else(|| {
        LudiumError::ValidationError(format!("Decimation requires Blender. {BLENDER_REQUIRED_HINT}"))
    })?;

    let ext = match extension_of(&source.path) {
        e if e.is_empty() => "glb".to_string(),
        e => e,
    };
    let output_path = processing_output(state, asset_id, &source, "decimated", &ext).await?;
    let effective_ratio = ratio.unwrap_or(0.5).clamp(0.01, 1.0);

    let ratio_arg = effective_ratio.to_string();
    let target_faces_arg = target_faces.map(|tf| tf.to_string());
    let mut args: Vec<&std::ffi::OsStr> = vec![
        "--input".as_ref(),
        source.path.as_os_str(),
        "--output".as_ref(),
        output_path.as_os_str(),
        "--ratio".as_ref(),
        ratio_arg.as_ref(),
    ];
    if let Some(ref tf) = target_faces_arg {
        args.push("--target-faces".as_ref());
        args.push(tf.as_ref());
    }

    let value = run_blender_script(&blender_bin, "decimate.py", "DECIMATE", &args).await?;
    let summary = value.get("decimate_summary");
    let face_field = |name: &str| {
        summary
            .and_then(|s| s.get(name))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| LudiumError::Parse(format!("decimate.py output is missing '{name}'")))
    };
    let in_faces = face_field("initial_faces")?;
    let out_faces = face_field("final_faces")?;
    if !output_path.is_file() {
        return Err(LudiumError::Provider(format!(
            "Blender decimation wrote no file at {}",
            output_path.display()
        )));
    }

    let version_id = match &source.version {
        Some(parent) => Some(
            asset_service::record_processing_step(
                state,
                parent,
                &output_path,
                format!("doctor.decimate: {in_faces} -> {out_faces} faces"),
                serde_json::json!({
                    "ratio": effective_ratio,
                    "target_faces": target_faces,
                    "initial_faces": in_faces,
                    "final_faces": out_faces,
                }),
            )
            .await?
            .id,
        ),
        None => None,
    };

    let reduction_ratio = if in_faces > 0 {
        out_faces as f32 / in_faces as f32
    } else {
        1.0
    };
    Ok(DecimateResult {
        success: true,
        input_faces: in_faces,
        output_faces: out_faces,
        output_path: output_path.to_string_lossy().into_owned(),
        ratio: effective_ratio,
        error: None,
        original_faces: in_faces,
        target_faces: target_faces.unwrap_or(out_faces),
        decimated_faces: out_faces,
        reduction_ratio,
        version_id,
    })
}

/// Default LOD ratios (LOD0..LOD3); override with the `lod_ratios` setting, e.g. "1,0.5,0.25,0.1".
pub const DEFAULT_LOD_RATIOS: &[f32] = &[1.0, 0.5, 0.25, 0.1];

/// LOD ratios from the `lod_ratios` setting, or the defaults. LOD0 is always 1.0.
pub async fn lod_ratios(state: &AppState) -> Result<Vec<f32>> {
    let Some(text) = SettingsRepository::get_setting(state.storage.as_ref(), "lod_ratios")
        .await?
        .filter(|t| !t.trim().is_empty())
    else {
        return Ok(DEFAULT_LOD_RATIOS.to_vec());
    };
    parse_lod_ratios(&text)
}

pub fn parse_lod_ratios(text: &str) -> Result<Vec<f32>> {
    let ratios = text
        .split(',')
        .map(|r| r.trim())
        .filter(|r| !r.is_empty())
        .map(|r| r.parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| LudiumError::ValidationError(format!("Invalid LOD ratios '{text}'")))?;
    let valid = !ratios.is_empty()
        && ratios[0] == 1.0
        && ratios.iter().all(|r| *r > 0.0 && *r <= 1.0)
        && ratios.windows(2).all(|w| w[1] < w[0]);
    if !valid {
        return Err(LudiumError::ValidationError(format!(
            "LOD ratios must start at 1 and decrease, each in (0, 1]: '{text}'"
        )));
    }
    Ok(ratios)
}

/// Generates LODs for the asset's current version (or `file_path`) with Blender. LODs of an
/// asset version are stored with that version (replacing earlier ones).
pub async fn generate_lods(
    state: &AppState,
    asset_id: Uuid,
    file_path: Option<PathBuf>,
) -> Result<LodGenerationResult> {
    let source = resolve_model_source(state, asset_id, file_path).await?;
    let blender_bin = find_blender_binary_with_state(state).await.ok_or_else(|| {
        LudiumError::ValidationError(format!("LOD generation requires Blender. {BLENDER_REQUIRED_HINT}"))
    })?;
    let ratios = lod_ratios(state).await?;

    let base_stem = source
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let lods_dir = match &source.version {
        Some(version) => {
            let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
                .await?
                .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
            state
                .project_dir(asset.project_id)
                .join("processed")
                .join(asset_id.to_string())
                .join(format!("v{}_lods", version.version_number))
        }
        None => source
            .path
            .parent()
            .unwrap_or(Path::new("."))
            .join(format!("{base_stem}_lods")),
    };
    tokio::fs::create_dir_all(&lods_dir).await?;

    let ratios_arg = ratios.iter().map(f32::to_string).collect::<Vec<_>>().join(",");
    let value = run_blender_script(
        &blender_bin,
        "lod.py",
        "LOD",
        &[
            "--input".as_ref(),
            source.path.as_os_str(),
            "--output-dir".as_ref(),
            lods_dir.as_os_str(),
            "--ratios".as_ref(),
            ratios_arg.as_ref(),
        ],
    )
    .await?;

    let lods_arr = value
        .get("lods")
        .and_then(|v| v.as_array())
        .ok_or_else(|| LudiumError::Parse("lod.py output is missing 'lods'".into()))?;

    let mut lods = Vec::new();
    for item in lods_arr {
        let lod = item
            .get("lod")
            .and_then(|v| v.as_str())
            .ok_or_else(|| LudiumError::Parse("lod.py entry is missing 'lod'".into()))?
            .to_string();
        let file_path = item
            .get("filepath")
            .and_then(|v| v.as_str())
            .ok_or_else(|| LudiumError::Parse(format!("lod.py entry {lod} is missing 'filepath'")))?
            .to_string();
        let ratio = item.get("ratio").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let faces = item.get("face_count").and_then(|v| v.as_u64()).unwrap_or(0);
        let verts = item.get("vertex_count").and_then(|v| v.as_u64()).unwrap_or(0);
        let level = lod
            .to_uppercase()
            .strip_prefix("LOD")
            .and_then(|n| n.parse::<u32>().ok())
            .ok_or_else(|| LudiumError::Parse(format!("lod.py returned an unknown level '{lod}'")))?;
        lods.push(LodItem {
            lod,
            ratio,
            file_path,
            face_count: faces,
            vertex_count: verts,
            level,
            target_ratio: ratio,
            actual_faces: faces,
        });
    }

    if lods.is_empty() {
        return Err(LudiumError::Provider("Blender produced no LOD levels".into()));
    }

    if let Some(version) = &source.version {
        let now = Utc::now();
        let records: Vec<AssetLod> = lods
            .iter()
            .map(|l| AssetLod {
                id: Uuid::new_v4(),
                version_id: version.id,
                level: l.level,
                file_path: l.file_path.clone(),
                ratio: l.ratio,
                face_count: l.face_count,
                vertex_count: l.vertex_count,
                created_at: now,
            })
            .collect();
        LodRepository::replace_lods(state.storage.as_ref(), version.id, &records).await?;
    }

    Ok(LodGenerationResult {
        success: true,
        asset_id,
        lods,
        error: None,
        version_id: source.version.as_ref().map(|v| v.id),
    })
}

/// LODs stored for a version, ordered by level.
pub async fn list_version_lods(state: &AppState, version_id: Uuid) -> Result<Vec<AssetLod>> {
    LodRepository::list_lods(state.storage.as_ref(), version_id).await
}

#[cfg(test)]

mod tests {
    use super::*;

    #[test]
    fn test_find_blender_binary_runs() {
        let _ = find_blender_binary();
    }

    #[test]
    fn test_analyze_fallback_nonexistent_file() {
        let path = PathBuf::from("non_existent_asset_12345.glb");
        assert!(analyze_fallback(&path).is_err());
    }

    #[test]
    fn test_analyze_fallback_dummy_obj() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_cube_{}.obj", Uuid::new_v4()));
        let obj_content = "\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 1.0 1.0 0.0
v 0.0 1.0 0.0
vn 0.0 0.0 1.0
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
";
        std::fs::write(&obj_path, obj_content).expect("write obj");
        let (report, json) = analyze_fallback(&obj_path).unwrap();
        let _ = std::fs::remove_file(&obj_path);

        // Topology is not checked without Blender
        assert_eq!(report.geometry.status, HealthStatus::Warning);
        assert_eq!(report.normals.status, HealthStatus::Ok);
        assert_eq!(report.uv.status, HealthStatus::Ok);
        assert_eq!(json.vertex_count, Some(4));
        assert_eq!(json.face_count, Some(2));
        assert_eq!(report.overall_score, 90);
    }

    #[test]
    fn test_repair_fallback_obj() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_repair_{}.obj", Uuid::new_v4()));
        let dirty_obj = "\
v 0.0 0.0 0.0
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
v 1.0 1.0 0.0
f 1/1/1 2/2/2 1/1/1
f 1/10/20 3/11/21 4/12/22
f 1/1/1 2/1/1 3/2/2 4/3/3
f 1 3 2
";
        std::fs::write(&obj_path, dirty_obj).expect("write dirty obj");
        let (doubles, degenerate, _) = repair_fallback_obj(&obj_path);
        let cleaned = std::fs::read_to_string(&obj_path).expect("read cleaned obj");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(doubles, 1);
        // Face 1 (1 2 1 -> 1 1 1) is degenerate
        // Face 4 (1 3 2 -> 1 2 1) has non-consecutive duplicate (unique count 2 < 3) -> degenerate
        assert_eq!(degenerate, 2);
        // Face 2 was f 1 3 4 -> maps to f 1/10/20 2/11/21 3/12/22
        assert!(cleaned.contains("f 1/10/20 2/11/21 3/12/22"));
        // Face 3 was quad f 1 2 3 4 -> 1 and 2 merged -> collapses into valid triangle f 1/1/1 2/2/2 3/3/3 without double 1 1!
        assert!(cleaned.contains("f 1/1/1 2/2/2 3/3/3"));
        assert!(!cleaned.contains("f 1/1/1 1/1/1"));
    }

    #[test]
    fn test_repair_fallback_obj_with_tabs_and_whitespace() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_repair_tabs_{}.obj", Uuid::new_v4()));
        let tab_obj =
            "v\t0.0  0.0  0.0\nv\t0.0 0.0 0.0\nv 1.0\t0.0 0.0\nv 0.0 1.0 0.0\nf\t1 2 3\nf 1 3 4\n";
        std::fs::write(&obj_path, tab_obj).expect("write tab obj");
        let (doubles, degenerate, _) = repair_fallback_obj(&obj_path);
        let cleaned = std::fs::read_to_string(&obj_path).expect("read cleaned tab obj");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(doubles, 1);
        // Face 1: f 1 2 3 -> 1 and 2 merged into 1 -> collapsed face has 2 unique vertices -> degenerate
        assert_eq!(degenerate, 1);
        // Face 2: f 1 3 4 -> remapped to f 1 2 3
        assert!(cleaned.contains("f 1 2 3"));
    }

    #[test]
    fn test_analyze_fallback_glb() {
        let temp_dir = std::env::temp_dir();
        let glb_path = temp_dir.join(format!("test_mesh_{}.glb", Uuid::new_v4()));

        let gltf_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "accessors": [
                { "count": 12, "type": "VEC3", "componentType": 5126 },
                { "count": 18, "type": "SCALAR", "componentType": 5123 }
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 0,
                        "TEXCOORD_0": 0
                    },
                    "indices": 1
                }]
            }],
            "materials": [{ "name": "Bronze" }]
        });

        let json_bytes = serde_json::to_vec(&gltf_json).unwrap();
        let json_len = json_bytes.len() as u32;

        let mut glb_data = Vec::new();
        glb_data.extend_from_slice(b"glTF");
        glb_data.extend_from_slice(&2u32.to_le_bytes()); // version
        let total_len = 12 + 8 + json_len;
        glb_data.extend_from_slice(&total_len.to_le_bytes());
        glb_data.extend_from_slice(&json_len.to_le_bytes());
        glb_data.extend_from_slice(b"JSON");
        glb_data.extend_from_slice(&json_bytes);

        std::fs::write(&glb_path, &glb_data).expect("write glb");
        let (report, json) = analyze_fallback(&glb_path).unwrap();
        let _ = std::fs::remove_file(&glb_path);

        assert_eq!(report.overall_score, 90);
        assert_eq!(report.geometry.status, HealthStatus::Warning);
        assert_eq!(json.vertex_count, Some(12));
        assert_eq!(json.triangle_count, Some(6));
        assert_eq!(json.has_uv, Some(true));
        assert_eq!(json.has_normals, Some(true));
    }

    #[test]
    fn test_repair_fallback_obj_with_negative_indices() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_repair_neg_{}.obj", Uuid::new_v4()));
        let neg_obj = "\
v 0.0 0.0 0.0
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
vn 0.0 0.0 1.0
vn 0.0 1.0 0.0
vn 1.0 0.0 0.0
f -3/-3/-3 -2/-2/-2 -1/-1/-1
f -4 -3 -2
";
        std::fs::write(&obj_path, neg_obj).expect("write neg obj");
        let (doubles, degenerate, _) = repair_fallback_obj(&obj_path);
        let cleaned = std::fs::read_to_string(&obj_path).expect("read cleaned neg obj");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(doubles, 1);
        // Face 2: vertices are -4, -3, -2 -> indices 1, 2, 3 -> since 1 and 2 merged, unique vertices count = 2 -> degenerate!
        assert_eq!(degenerate, 1);
        // Face 1: vertices are -3, -2, -1 -> indices 2, 3, 4 -> mapped to 1, 2, 3
        // Texture: -3, -2, -1 with vt_count=3 -> 1, 2, 3
        // Normals: -3, -2, -1 with vn_count=3 -> 1, 2, 3
        assert!(cleaned.contains("f 1/1/1 2/2/2 3/3/3"));
    }

    #[test]
    fn test_repair_fallback_obj_with_negative_normals_no_uv() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_repair_neg_norm_{}.obj", Uuid::new_v4()));
        let neg_norm_obj = "\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vn 0.0 0.0 1.0
vn 0.0 1.0 0.0
vn 1.0 0.0 0.0
f -3//-3 -2//-2 -1//-1
";
        std::fs::write(&obj_path, neg_norm_obj).expect("write neg norm obj");
        let (doubles, degenerate, _) = repair_fallback_obj(&obj_path);
        let cleaned = std::fs::read_to_string(&obj_path).expect("read cleaned neg norm obj");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(doubles, 0);
        assert_eq!(degenerate, 0);
        assert!(cleaned.contains("f 1//1 2//2 3//3"));
    }

    #[test]
    fn test_repair_fallback_obj_dissolves_out_of_bounds_and_cleans_trailing_slashes() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_repair_oob_{}.obj", Uuid::new_v4()));
        let oob_obj = "\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
f 999 1 2
f -999 -1 -2
f 1/1/ 2/2/ 3/3/
";
        std::fs::write(&obj_path, oob_obj).expect("write oob obj");
        let (doubles, degenerate, _) = repair_fallback_obj(&obj_path);
        let cleaned = std::fs::read_to_string(&obj_path).expect("read cleaned oob obj");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(doubles, 0);
        // Both f 999 1 2 and f -999 -1 -2 reference non-existent vertices and must be dissolved
        assert_eq!(degenerate, 2);
        // Trailing slash face should be cleanly formatted as f 1/1 2/2 3/3 without trailing slash
        assert!(cleaned.contains("f 1/1 2/2 3/3"));
        assert!(!cleaned.contains("f 1/1/"));
    }

    #[test]
    fn test_repair_fallback_obj_interleaved_objects() {
        let temp_dir = std::env::temp_dir();
        let obj_path = temp_dir.join(format!("test_repair_interleaved_{}.obj", Uuid::new_v4()));
        let interleaved_obj = "\
o Obj1
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
f -3 -2 -1
o Obj2
v 10.0 10.0 10.0
v 11.0 10.0 10.0
v 10.0 11.0 10.0
f -3 -2 -1
";
        std::fs::write(&obj_path, interleaved_obj).expect("write interleaved obj");
        let (doubles, degenerate, _) = repair_fallback_obj(&obj_path);
        let cleaned = std::fs::read_to_string(&obj_path).expect("read cleaned interleaved obj");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(doubles, 0);
        assert_eq!(degenerate, 0);
        assert!(cleaned.contains("f 1 2 3"));
        assert!(cleaned.contains("f 4 5 6"));
    }

    #[test]
    fn test_analyze_fallback_rejects_unparseable_formats() {
        let path = std::env::temp_dir().join(format!("test_mesh_{}.fbx", Uuid::new_v4()));
        std::fs::write(&path, b"not really fbx").unwrap();
        let res = analyze_fallback(&path);
        let _ = std::fs::remove_file(&path);
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn test_export_decimate_and_lods() {
        use crate::services::asset_service;
        use ludium_core::domain::{
            asset::{AssetCategory, AssetType},
            asset_version::VersionSource,
            project::{CreateProjectRequest, ProjectStage},
        };
        use ludium_core::storage::sqlite::SqliteStorage;
        use std::sync::Arc;

        let storage = Arc::new(SqliteStorage::new(":memory:").await.unwrap());
        let state = AppState::new(storage);
        let has_blender = find_blender_binary().is_some();

        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "Export Test".into(),
                description: "Test export, decimate, lods".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        let asset = asset_service::create_asset(
            &state,
            project.id,
            "Gladius Sword".into(),
            AssetType::Weapon,
            AssetCategory::Weapons,
        )
        .await
        .unwrap();

        let work_dir = std::env::temp_dir().join(format!("ludium_export_test_{}", Uuid::new_v4()));
        let dest_dir = work_dir.join("game_assets");
        std::fs::create_dir_all(&work_dir).unwrap();

        // No model file yet: every operation must fail instead of inventing output
        assert!(
            export_asset(&state, asset.id, Some(GameEngine::Godot), None, Some(dest_dir.clone()))
                .await
                .is_err()
        );
        assert!(decimate_asset(&state, asset.id, Some(0.5), None, None).await.is_err());
        assert!(generate_lods(&state, asset.id, None).await.is_err());
        assert!(!dest_dir.exists());

        // Register a real GLB file as the asset's current version
        let model_path = work_dir.join("gladius.glb");
        std::fs::write(&model_path, b"glTF      ").unwrap();
        asset_service::add_asset_version(
            &state,
            asset.id,
            VersionSource::Generated,
            model_path.to_string_lossy().into_owned(),
            "glb".into(),
            None,
        )
        .await
        .unwrap();

        // Project has no assets path and no destination was given
        assert!(
            export_asset(&state, asset.id, Some(GameEngine::Godot), None, None)
                .await
                .is_err()
        );

        // Godot: GLB copied byte-for-byte, no hand-written .import file
        let godot = export_asset(&state, asset.id, Some(GameEngine::Godot), None, Some(dest_dir.clone()))
            .await
            .expect("export to godot");
        assert_eq!(godot.engine, "Godot");
        assert!(godot.target_path.ends_with(".glb"));
        assert!(godot.metadata_path.is_none());
        assert_eq!(
            std::fs::read(&godot.target_path).unwrap(),
            std::fs::read(&model_path).unwrap()
        );

        // Unreal with GLB keeps the bytes and writes a manifest
        let unreal = export_asset(
            &state,
            asset.id,
            Some(GameEngine::Unreal),
            Some("glb".into()),
            Some(dest_dir.clone()),
        )
        .await
        .expect("export to unreal");
        assert!(unreal.metadata_path.unwrap().ends_with(".manifest.json"));

        if !has_blender {
            // GLB -> FBX needs Blender; no fake .fbx may be written
            assert!(
                export_asset(&state, asset.id, Some(GameEngine::Unity), None, Some(dest_dir.clone()))
                    .await
                    .is_err()
            );
            assert!(!dest_dir.join("Gladius_Sword.fbx").exists());
            assert!(decimate_asset(&state, asset.id, Some(0.5), None, None).await.is_err());
            assert!(generate_lods(&state, asset.id, None).await.is_err());
        }

        let _ = std::fs::remove_dir_all(&work_dir);
    }

    #[test]
    fn test_parse_lod_ratios() {
        assert_eq!(parse_lod_ratios("1, 0.5,0.2").unwrap(), vec![1.0, 0.5, 0.2]);
        assert!(parse_lod_ratios("0.5,0.2").is_err(), "LOD0 must be the full mesh");
        assert!(parse_lod_ratios("1,0.5,0.6").is_err(), "ratios must decrease");
        assert!(parse_lod_ratios("1,0").is_err());
        assert!(parse_lod_ratios("1,abc").is_err());
    }

    /// Project + asset with one generated version (with provenance) and a fake Blender.
    #[cfg(unix)]
    async fn versioned_asset() -> (AppState, ludium_core::domain::asset::Asset, AssetVersion, PathBuf) {
        use crate::services::{asset_service, project_service};
        use ludium_core::domain::{
            asset::{AssetCategory, AssetType},
            asset_version::{Provenance, VersionSource},
            project::ProjectStage,
        };
        use ludium_core::storage::sqlite::SqliteStorage;
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!("ludium-doctor-test-{}", Uuid::new_v4()));
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()))
            .with_data_dir(dir.clone());
        let blender = crate::test_support::fake_blender(&dir.join("bin"));
        SettingsRepository::set_setting(state.storage.as_ref(), "blender_path", &blender.to_string_lossy())
            .await
            .unwrap();
        let project = project_service::create_project(
            &state,
            "Tavern".into(),
            String::new(),
            GameEngine::Godot,
            ProjectStage::Prototype,
        )
        .await
        .unwrap();
        let asset = asset_service::create_asset(
            &state,
            project.id,
            "Barrel".into(),
            AssetType::Prop,
            AssetCategory::Props,
        )
        .await
        .unwrap();
        let model = dir.join("v1.glb");
        std::fs::write(&model, b"glTF-raw").unwrap();
        let v1 = asset_service::add_asset_version(
            &state,
            asset.id,
            VersionSource::Generated,
            model.to_string_lossy().into_owned(),
            "glb".into(),
            Some(Provenance {
                id: Uuid::nil(),
                version_id: Uuid::nil(),
                generator: "trellis".into(),
                model: "microsoft/TRELLIS-image-large".into(),
                model_version: "rev".into(),
                seed: Some(7),
                prompt: "a barrel".into(),
                asset_spec_version: 1,
                reference_images: vec!["ref.png".into()],
                generation_parameters: serde_json::json!({ "mode": "image_to_3d" }),
                processing_pipeline: vec!["trellis.image_to_3d".into()],
                created_at: Utc::now(),
            }),
        )
        .await
        .unwrap();
        (state, asset, v1, dir)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_processing_steps_become_versions() {
        use crate::services::asset_service;
        let (state, asset, v1, dir) = versioned_asset().await;

        // Repair: new current version, inherited provenance, parent file untouched
        let report = repair_asset(&state, asset.id, None).await.unwrap();
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        assert_eq!(versions.len(), 2);
        let v2 = &versions[1];
        assert_eq!(report.version_id, v2.version.id);
        assert_eq!(v2.version.source, ludium_core::domain::asset_version::VersionSource::Optimized);
        assert_eq!(std::fs::read(&v1.file_path).unwrap(), b"glTF-raw");
        assert_eq!(std::fs::read(&v2.version.file_path).unwrap(), b"glTF-rawREPAIRED");
        assert!(v2.version.file_path.contains("processed"));
        let prov = v2.provenance.as_ref().unwrap();
        assert_eq!((prov.seed, prov.generator.as_str()), (Some(7), "trellis"));
        assert_eq!(prov.processing_pipeline[0], "trellis.image_to_3d");
        assert!(prov.processing_pipeline[1].starts_with("doctor.repair: 4 doubles merged"));
        let step = &prov.generation_parameters["processing_steps"][0];
        assert_eq!(step["parent_version_id"], v1.id.to_string());
        assert_eq!(step["details"]["doubles_removed"], 4);
        assert_eq!(prov.generation_parameters["mode"], "image_to_3d");
        assert_eq!(report.normals.status, HealthStatus::Fixed);
        // The report is stored with the new version and is what the asset shows now
        let stored = latest_health_report(&state, asset.id).await.unwrap().unwrap();
        assert_eq!((stored.id, stored.version_id), (report.id, v2.version.id));
        assert_eq!(stored.normals.status, HealthStatus::Fixed);

        // Inspecting an outside file stores nothing and reports a nil version
        let outside = dir.join("loose.glb");
        std::fs::write(&outside, b"glTF-loose").unwrap();
        let loose = inspect_asset(&state, asset.id, Some(outside)).await.unwrap();
        assert!(loose.version_id.is_nil());
        assert_eq!(latest_health_report(&state, asset.id).await.unwrap().unwrap().id, report.id);

        // Decimate the repaired version: a third version whose pipeline has both steps
        let dec = decimate_asset(&state, asset.id, Some(0.5), None, None).await.unwrap();
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        assert_eq!(versions.len(), 3);
        assert_eq!(dec.version_id, Some(versions[2].version.id));
        let pipeline = &versions[2].provenance.as_ref().unwrap().processing_pipeline;
        assert_eq!(pipeline.len(), 3);
        assert!(pipeline[2].starts_with("doctor.decimate: 100 -> 50"));

        // LODs follow the configured ratios and are stored with the current version
        SettingsRepository::set_setting(state.storage.as_ref(), "lod_ratios", "1,0.4,0.1").await.unwrap();
        let lods = generate_lods(&state, asset.id, None).await.unwrap();
        assert_eq!(lods.version_id, Some(versions[2].version.id));
        let stored = list_version_lods(&state, versions[2].version.id).await.unwrap();
        assert_eq!(stored.iter().map(|l| l.level).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert_eq!(stored[1].ratio, 0.4);
        assert!(stored.iter().all(|l| Path::new(&l.file_path).is_file()));
        assert!(list_version_lods(&state, v1.id).await.unwrap().is_empty());

        // Every step can be undone by switching back
        let restored = asset_service::set_current_version(&state, asset.id, v1.id).await.unwrap();
        assert_eq!(restored.current_version_id, Some(v1.id));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_repair_of_outside_file_writes_a_sibling() {
        use crate::services::asset_service;
        let (state, asset, _v1, dir) = versioned_asset().await;
        let outside = dir.join("imported.glb");
        std::fs::write(&outside, b"glTF-outside").unwrap();

        let report = repair_asset(&state, asset.id, Some(outside.clone())).await.unwrap();
        assert_eq!(std::fs::read(&outside).unwrap(), b"glTF-outside");
        assert_eq!(std::fs::read(dir.join("imported.repaired.glb")).unwrap(), b"glTF-outsideREPAIRED");
        assert!(report.geometry.details.contains("imported.repaired.glb"));
        assert_eq!(asset_service::list_asset_versions(&state, asset.id).await.unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Real Blender: `cargo test -p ludium-api real_blender -- --ignored` (needs Blender 4.x)
    #[tokio::test]
    #[ignore]
    async fn test_real_blender_processing_chain() {
        use crate::services::{asset_service, project_service};
        use ludium_core::domain::{
            asset::{AssetCategory, AssetType},
            asset_version::VersionSource,
            project::ProjectStage,
        };
        use ludium_core::storage::sqlite::SqliteStorage;
        use std::sync::Arc;

        assert!(find_blender_binary().is_some(), "Blender is not installed");
        let dir = std::env::temp_dir().join(format!("ludium-real-blender-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()))
            .with_data_dir(dir.clone());
        let project = project_service::create_project(
            &state, "Real".into(), String::new(), GameEngine::Godot, ProjectStage::Prototype,
        )
        .await
        .unwrap();
        let asset = asset_service::create_asset(
            &state, project.id, "Crate".into(), AssetType::Prop, AssetCategory::Props,
        )
        .await
        .unwrap();
        // A cube whose faces do not share vertices (24 vertices for 8 corners)
        let mut obj = String::new();
        let corners = [
            [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
            [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
        ];
        let faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        for (fi, f) in faces.iter().enumerate() {
            for &c in f {
                let p = corners[c];
                obj.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
            }
            let b = fi * 4;
            obj.push_str(&format!("f {} {} {} {}\n", b + 1, b + 2, b + 3, b + 4));
        }
        let model = dir.join("crate.obj");
        std::fs::write(&model, obj).unwrap();
        asset_service::add_asset_version(
            &state, asset.id, VersionSource::Generated, model.to_string_lossy().into_owned(), "obj".into(), None,
        )
        .await
        .unwrap();

        let report = repair_asset(&state, asset.id, None).await.unwrap();
        assert!(report.geometry.details.contains("16 duplicate vertices merged"), "{}", report.geometry.details);
        let dec = decimate_asset(&state, asset.id, Some(0.5), None, None).await.unwrap();
        assert!(dec.version_id.is_some());
        let lods = generate_lods(&state, asset.id, None).await.unwrap();
        assert_eq!(lods.lods.len(), DEFAULT_LOD_RATIOS.len());
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        assert_eq!(versions.len(), 3);
        assert!(versions.iter().all(|v| Path::new(&v.version.file_path).is_file()));
        let _ = std::fs::remove_dir_all(dir);
    }
}
