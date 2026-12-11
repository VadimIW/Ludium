use crate::AppState;
use chrono::Utc;
use crate::services::asset_service;
use crate::services::doctor_checks::{self, DoctorBudget, MeshMetrics};
use ludium_core::{
    domain::{
        asset::AssetStatus,
        asset_version::{AssetLod, AssetVersion},
        health::{AssetHealthReport, HealthCheck, HealthStatus},
        project::GameEngine,
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetSpecRepository, AssetVersionRepository, HealthReportRepository,
        LodRepository, ProjectRepository, SettingsRepository,
    },
};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use uuid::Uuid;

#[path = "doctor_optimization.rs"]
mod optimization;
#[path = "doctor_generated.rs"]
mod generated;
pub(crate) use generated::{generated_budget, prepare_generated_mesh};
pub use optimization::{MeshOptimization, MeshOptimizationResult, ScaleAxis, optimize_mesh, scale_target};
#[path = "doctor_lod_export.rs"]
mod lod_export;
pub use lod_export::ExportedLod;
#[path = "doctor_collision.rs"]
mod collision;
pub use collision::{
    CollisionInfo, CollisionMethod, ExportedCollision, delete_collision, generate_collision,
    get_collision,
};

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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exported_lods: Vec<ExportedLod>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exported_textures: Vec<String>,
    /// Collision hulls exported with the model (built with asset.collision)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collision: Option<ExportedCollision>,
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

/// What `analyze.py` (or the Blender-free parser) measured.
pub type BlenderAnalysisJson = MeshMetrics;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlenderRepairSummary {
    pub doubles_removed: Option<u64>,
    pub degenerate_dissolved: Option<u64>,
    pub normals_recalculated: Option<u64>,
    pub processed_objects: Option<u64>,
    pub loose_removed: Option<u64>,
    pub transforms_applied: Option<u64>,
    pub uv_unwrapped: Option<u64>,
    pub custom_normals_cleared: Option<u64>,
    pub pivot_offset_removed: Option<f64>,
    pub extra_faces_removed: Option<u64>,
    pub boundary_loops_filled: Option<u64>,
    pub topology_edits_rejected: Option<u64>,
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
        // Steam installations can keep Blender on a different drive from the client.
        for folder in ["ProgramFiles(x86)", "ProgramFiles"].into_iter().filter_map(std::env::var_os) {
            let steam = PathBuf::from(folder).join("Steam");
            let manifest = std::fs::read_to_string(steam.join("steamapps/libraryfolders.vdf")).unwrap_or_default();
            let libraries = manifest.lines().filter_map(|line| {
                let path = line.trim().strip_prefix("\"path\"")?.trim();
                Some(PathBuf::from(path.strip_prefix('"')?.strip_suffix('"')?.replace(r"\\", r"\")))
            });
            for library in std::iter::once(steam).chain(libraries) {
                let binary = library.join("steamapps/common/Blender/blender.exe");
                if binary.is_file() {
                    return Some(binary);
                }
            }
        }
    }

    None
}

static BUNDLED_WORKERS: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Desktop supplies its installed resource directory. Standalone MCP also checks beside its binary.
pub fn set_bundled_workers_dir(dir: PathBuf) {
    let _ = BUNDLED_WORKERS.set(dir);
}

/// Resolves path to a Blender worker script in `workers/blender/`
pub fn get_blender_script_path(script_name: &str) -> PathBuf {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("LUDIUM_WORKERS_DIR") {
        roots.push(PathBuf::from(dir));
    }
    if let Some(dir) = BUNDLED_WORKERS.get() {
        roots.push(dir.clone());
    }
    if let Ok(exe) = std::env::current_exe() && let Some(parent) = exe.parent() {
        roots.push(parent.join("workers"));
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
        .kill_on_drop(true)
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

/// Reads only the JSON chunk of a GLB: the 12-byte file header, the 8-byte chunk header and
/// the JSON itself. The binary chunk that follows (vertex buffers, baked textures) is usually
/// megabytes and is never needed to read the declared counts.
fn read_glb_json(file_path: &Path) -> Option<serde_json::Value> {
    use std::io::Read;
    let mut file = std::fs::File::open(file_path).ok()?;
    let mut header = [0u8; 20];
    file.read_exact(&mut header).ok()?;
    // Magic "glTF", then the first chunk must be the JSON chunk
    if &header[0..4] != b"glTF" || &header[16..20] != b"JSON" {
        return None;
    }
    let chunk_len = u32::from_le_bytes(header[12..16].try_into().ok()?) as u64;
    if 20 + chunk_len > file.metadata().ok()?.len() {
        return None;
    }
    let mut json = vec![0u8; chunk_len as usize];
    file.read_exact(&mut json).ok()?;
    serde_json::from_slice(&json).ok()
}

/// Blender-free measurements of a GLB or OBJ file: counts and which attributes exist.
/// Topology, transforms and textures need Blender and stay unmeasured.
pub fn fallback_metrics(file_path: &Path) -> Result<MeshMetrics> {
    if !file_path.is_file() {
        return Err(LudiumError::NotFound(format!(
            "Model file not found: {}",
            file_path.display()
        )));
    }
    let ext = extension_of(file_path);
    if ext == "glb"
        && let Some(gltf) = read_glb_json(file_path)
    {
        let accessors = gltf.get("accessors").and_then(|v| v.as_array());
        let count_of = |idx: Option<u64>| {
            idx.and_then(|i| accessors?.get(i as usize))
                .and_then(|a| a.get("count"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
        };
        let (mut vertices, mut triangles, mut prims) = (0u64, 0u64, 0u64);
        let (mut has_uv, mut has_normals) = (true, true);
        for mesh in gltf.get("meshes").and_then(|v| v.as_array()).into_iter().flatten() {
            for primitive in mesh.get("primitives").and_then(|v| v.as_array()).into_iter().flatten() {
                prims += 1;
                let attrs = primitive.get("attributes");
                let attr = |name: &str| attrs.and_then(|a| a.get(name)).and_then(|v| v.as_u64());
                let verts = count_of(attr("POSITION"));
                vertices += verts;
                has_normals &= attr("NORMAL").is_some();
                has_uv &= attr("TEXCOORD_0").is_some();
                triangles += match primitive.get("indices").and_then(|v| v.as_u64()) {
                    Some(i) => count_of(Some(i)) / 3,
                    None => verts / 3,
                };
            }
        }
        let materials = gltf
            .get("materials")
            .and_then(|v| v.as_array())
            .map(|m| m.len() as u64)
            .unwrap_or(0);
        return Ok(MeshMetrics {
            vertex_count: Some(vertices),
            triangle_count: Some(triangles),
            has_uv: Some(prims > 0 && has_uv),
            has_normals: Some(prims > 0 && has_normals),
            material_count: Some(materials),
            analyzer: Some("gltf".into()),
            ..Default::default()
        });
    }
    if ext == "obj"
        && let Ok(content) = std::fs::read_to_string(file_path)
    {
        let (mut v, mut vn, mut vt, mut triangles, mut faces) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("v") => v += 1,
                Some("vn") => vn += 1,
                Some("vt") => vt += 1,
                Some("f") => {
                    faces += 1;
                    triangles += (parts.count() as u64).saturating_sub(2);
                }
                _ => {}
            }
        }
        return Ok(MeshMetrics {
            vertex_count: Some(v),
            triangle_count: Some(triangles),
            face_count: Some(faces),
            has_uv: Some(vt > 0),
            has_normals: Some(vn > 0),
            analyzer: Some("obj".into()),
            ..Default::default()
        });
    }
    Err(LudiumError::ValidationError(format!(
        "Cannot analyze {} without Blender: only valid .glb and .obj files can be parsed directly. {}",
        file_path.display(),
        BLENDER_REQUIRED_HINT
    )))
}

/// Blender-free inspection of a GLB or OBJ file (no spec budget).
pub fn analyze_fallback(file_path: &Path) -> Result<(AssetHealthReport, MeshMetrics)> {
    let metrics = fallback_metrics(file_path)?;
    let report = doctor_checks::build_report(Uuid::nil(), &metrics, &DoctorBudget::default());
    Ok((report, metrics))
}

/// Fallback mesh repair for OBJ files welding duplicate vertices and dissolving degenerate faces
pub fn repair_fallback_obj(file_path: &Path) -> (u64, u64, u64) {
    let mut doubles_removed = 0u64;
    let mut degenerate_dissolved = 0u64;
    let mut normals_recalculated = 0u64;

    if let Ok(content) = std::fs::read_to_string(file_path) {
        // Vertex position -> 1-based index of its first occurrence (hash lookup instead of a
        // linear search per vertex, which made welding quadratic in the vertex count)
        let mut unique_verts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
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
                if let Some(&existing) = unique_verts.get(&coords_norm) {
                    doubles_removed += 1;
                    vert_map.push(existing);
                } else {
                    let index = unique_verts.len() + 1;
                    new_lines.push(format!("v {}", coords_norm));
                    unique_verts.insert(coords_norm, index);
                    vert_map.push(index);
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

/// What an inspection result depends on: the file (path, size, modification time) and the
/// analyzer that produced it (Blender binary, or the built-in parser when `None`).
#[derive(Clone, PartialEq, Eq, Hash)]
struct InspectionKey {
    path: PathBuf,
    len: u64,
    modified: Option<std::time::SystemTime>,
    blender: Option<PathBuf>,
}

impl InspectionKey {
    fn new(path: &Path, blender: Option<&Path>) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        Some(Self {
            path: path.to_path_buf(),
            len: meta.len(),
            modified: meta.modified().ok(),
            blender: blender.map(Path::to_path_buf),
        })
    }
}

/// Reuse measurements for an unchanged mesh. Reports are rebuilt with the current asset spec.
static INSPECTIONS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<InspectionKey, Arc<MeshMetrics>>>,
> = std::sync::LazyLock::new(Default::default);
const MAX_CACHED_INSPECTIONS: usize = 256;

fn cached_inspection(key: &InspectionKey) -> Option<Arc<MeshMetrics>> {
    let cache = INSPECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    cache.get(key).cloned()
}

fn cache_inspection(key: InspectionKey, metrics: Arc<MeshMetrics>) {
    let mut cache = INSPECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    if cache.len() >= MAX_CACHED_INSPECTIONS {
        cache.clear();
    }
    cache.insert(key, metrics);
}

/// Drops cached measurements of `path` (called after the file is rewritten in place).
fn invalidate_inspections(path: &Path) {
    let mut cache = INSPECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    cache.retain(|k, _| k.path != path);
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

pub(crate) async fn analyze_model(
    state: &AppState,
    asset_id: Uuid,
    target_path: &Path,
) -> Result<AssetHealthReport> {
    let blender = find_blender_binary_with_state(state).await;
    let key = InspectionKey::new(target_path, blender.as_deref());
    let metrics = if let Some(metrics) = key.as_ref().and_then(cached_inspection) {
        metrics
    } else {
        let metrics = Arc::new(measure_model(target_path, blender.as_deref()).await?);
        if let Some(key) = key {
            cache_inspection(key, Arc::clone(&metrics));
        }
        metrics
    };
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset_id).await?;
    let budget = DoctorBudget::from_spec(spec.as_ref());
    Ok(doctor_checks::build_report(asset_id, &metrics, &budget))
}

/// A same-size replacement of our own final Base Color PNG leaves every geometric,
/// UV and material-layout measurement intact. Rescore them against the current spec.
pub(crate) async fn inspect_paint_result(
    state: &AppState,
    asset_id: Uuid,
    parent: Uuid,
    output: &Path,
    image_only: bool,
    native_only: bool,
) -> Result<AssetHealthReport> {
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset_id).await?;
    let budget = DoctorBudget::from_spec(spec.as_ref());
    if image_only
        && let Some(previous) =
            HealthReportRepository::latest_health_report(state.storage.as_ref(), parent).await?
        && let Ok(metrics) = metrics_from_report(&previous)
    {
        let mut report = doctor_checks::build_report(asset_id, &metrics, &budget);
        report.metrics["unchanged_layout_inspection_version_id"] = serde_json::json!(parent);
        return Ok(report);
    }
    if native_only {
        let metrics = measure_model(output, None).await?;
        return Ok(doctor_checks::build_report(asset_id, &metrics, &budget));
    }
    analyze_model(state, asset_id, output).await
}

async fn measure_model(target_path: &Path, blender: Option<&Path>) -> Result<MeshMetrics> {
    if let Some(blender_bin) = blender {
        let value = run_blender_script(
            blender_bin,
            "analyze.py",
            "ANALYSIS",
            &["--input".as_ref(), target_path.as_os_str()],
        )
        .await?;
        let mut metrics: MeshMetrics = serde_json::from_value(value)
            .map_err(|error| LudiumError::Parse(format!("Unexpected analyze.py output: {error}")))?;
        metrics.analyzer.get_or_insert_with(|| "blender".into());
        return Ok(metrics);
    }

    let path = target_path.to_path_buf();
    tokio::task::spawn_blocking(move || fallback_metrics(&path))
        .await
        .map_err(|error| LudiumError::Provider(format!("Mesh analysis task failed: {error}")))?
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
    #[serde(default)]
    pub loose_removed: u64,
    #[serde(default)]
    pub transforms_applied: u64,
    #[serde(default)]
    pub uv_unwrapped: u64,
    #[serde(default)]
    pub pivot_offset_removed: f64,
    #[serde(default)]
    pub extra_faces_removed: u64,
    #[serde(default)]
    pub boundary_loops_filled: u64,
    #[serde(default)]
    pub topology_edits_rejected: u64,
    #[serde(default)]
    pub cleanup_attempts_rejected: u32,
    #[serde(default)]
    pub weld_distance: Option<f64>,
    #[serde(default)]
    pub source_retained: bool,
}

fn repair_script_args(input: &Path, output: &Path, manifold_preferred: Option<bool>) -> Vec<OsString> {
    let mut args = vec![
        "--input".into(),
        input.as_os_str().to_owned(),
        "--output".into(),
        output.as_os_str().to_owned(),
    ];
    if manifold_preferred == Some(true) {
        args.push("--closed-surface".into());
    }
    args
}

fn metrics_from_report(report: &AssetHealthReport) -> Result<MeshMetrics> {
    serde_json::from_value(report.metrics.clone())
        .map_err(|error| LudiumError::Parse(format!("Unexpected Asset Doctor metrics in report: {error}")))
}

fn local_topology_verified(before: &MeshMetrics, after: &MeshMetrics) -> bool {
    before.connected_components.is_some()
        && before.connected_components == after.connected_components
        && before.self_intersection_check_complete == Some(true)
        && after.self_intersection_check_complete == Some(true)
        && after.self_intersections == Some(0)
        && before.boundary_edges.zip(after.boundary_edges).is_some_and(|(b, a)| a <= b)
        && before.non_manifold_edges.zip(after.non_manifold_edges).is_some_and(|(b, a)| a <= b)
}

fn cleanup_regressed(before: &MeshMetrics, after: &MeshMetrics) -> bool {
    let increased = |old: Option<u64>, new: Option<u64>| {
        old.zip(new).is_some_and(|(old, new)| new > old)
    };
    before.connected_components.zip(after.connected_components).is_some_and(|(b, a)| a != b)
        || increased(before.boundary_edges, after.boundary_edges)
        || increased(before.non_manifold_edges, after.non_manifold_edges)
        || increased(before.degenerate_faces, after.degenerate_faces)
        || increased(before.inconsistent_normal_edges, after.inconsistent_normal_edges)
        || (before.self_intersection_check_complete == Some(true)
            && (after.self_intersection_check_complete != Some(true)
                || increased(before.self_intersections, after.self_intersections)))
}

async fn repair_and_measure(
    state: &AppState, asset_id: Uuid, input: &Path, output: &Path,
    closed: Option<bool>, weld_distance: Option<f64>,
) -> Result<(RepairStats, AssetHealthReport)> {
    let stats = repair_file_with_options(state, input, output, closed, weld_distance).await?;
    invalidate_inspections(output);
    let report = analyze_model(state, asset_id, output).await?;
    Ok((stats, report))
}

/// Repairs `input` into `output` with Blender (any supported format) or, without Blender, the
/// built-in OBJ cleaner. `input` is left untouched.
pub async fn repair_file(state: &AppState, input: &Path, output: &Path) -> Result<RepairStats> {
    repair_file_with_options(state, input, output, None, None).await
}

async fn repair_file_with_options(
    state: &AppState,
    input: &Path,
    output: &Path,
    manifold_preferred: Option<bool>,
    weld_distance: Option<f64>,
) -> Result<RepairStats> {
    let ext = extension_of(input);
    if let Some(blender_bin) = find_blender_binary_with_state(state).await {
        let mut owned_args = repair_script_args(input, output, manifold_preferred);
        if let Some(distance) = weld_distance {
            owned_args.extend(["--dist".into(), distance.to_string().into()]);
        }
        let args = owned_args.iter().map(OsString::as_os_str).collect::<Vec<_>>();
        let value = run_blender_script(
            &blender_bin,
            "repair.py",
            "REPAIR",
            &args,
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
            loose_removed: summary.loose_removed.unwrap_or(0),
            transforms_applied: summary.transforms_applied.unwrap_or(0),
            uv_unwrapped: summary.uv_unwrapped.unwrap_or(0),
            pivot_offset_removed: summary.pivot_offset_removed.unwrap_or(0.0),
            extra_faces_removed: summary.extra_faces_removed.unwrap_or(0),
            boundary_loops_filled: summary.boundary_loops_filled.unwrap_or(0),
            topology_edits_rejected: summary.topology_edits_rejected.unwrap_or(0),
            weld_distance: Some(weld_distance.unwrap_or(0.0001)),
            ..Default::default()
        })
    } else if ext == "obj" {
        tokio::fs::copy(input, output).await?;
        let path = output.to_path_buf();
        let (doubles, degen, norms) = tokio::task::spawn_blocking(move || repair_fallback_obj(&path))
            .await
            .map_err(|error| LudiumError::Provider(format!("Mesh repair task failed: {error}")))?;
        Ok(RepairStats {
            doubles_removed: doubles,
            degenerate_dissolved: degen,
            normals_recalculated: norms,
            ..Default::default()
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
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset_id).await?;
    let manifold_preferred = spec.as_ref().map(|spec| spec.geometry.manifold_preferred);
    let ext = extension_of(&source.path);
    let output = processing_output(state, asset_id, &source, "repaired", &ext).await?;
    let (mut stats, mut report) = repair_and_measure(
        state, asset_id, &source.path, &output, manifold_preferred, None,
    ).await?;
    let mut closed_surface_pass_rolled_back = false;
    let registered_glb = source.version.as_ref().filter(|_| ext == "glb");
    let local_edits = stats.extra_faces_removed + stats.boundary_loops_filled;
    if registered_glb.is_some() || local_edits > 0 {
        let mut original = analyze_model(state, asset_id, &source.path).await?;
        let original_metrics = metrics_from_report(&original)?;
        let repaired_metrics = metrics_from_report(&report)?;
        closed_surface_pass_rolled_back = local_edits > 0
            && !local_topology_verified(&original_metrics, &repaired_metrics);
        if closed_surface_pass_rolled_back || (registered_glb.is_some() && cleanup_regressed(&original_metrics, &repaired_metrics)) {
            // Tight clusters on generated meshes can fold over at the default welding radius.
            // Retry from the original, using the distance used by the welded topology inspector.
            let retry_closed = if closed_surface_pass_rolled_back { Some(false) } else { manifold_preferred };
            (stats, report) = repair_and_measure(
                state, asset_id, &source.path, &output, retry_closed, Some(0.00001),
            ).await?;
            stats.cleanup_attempts_rejected = 1;
            if closed_surface_pass_rolled_back {
                stats.topology_edits_rejected += local_edits;
            }
            if let Some(parent) = registered_glb {
                let retry = metrics_from_report(&report)?;
                let local_unverified = stats.extra_faces_removed + stats.boundary_loops_filled > 0
                    && !local_topology_verified(&original_metrics, &retry);
                if local_unverified || cleanup_regressed(&original_metrics, &retry) {
                    // This is a new, uniquely named output of this call. No version owns it.
                    tokio::fs::remove_file(&output).await?;
                    invalidate_inspections(&output);
                    let retained = RepairStats {
                        cleanup_attempts_rejected: 2,
                        topology_edits_rejected: stats.topology_edits_rejected
                            + stats.extra_faces_removed + stats.boundary_loops_filled,
                        source_retained: true,
                        ..Default::default()
                    };
                    original.metrics["repair_summary"] = serde_json::to_value(retained).unwrap_or_default();
                    original.geometry.details = format!(
                        "Kept the source mesh. Both cleanup attempts failed topology verification. {}",
                        original.geometry.details
                    );
                    store_health_report(state, &mut original, parent.id).await?;
                    return Ok(original);
                }
            }
        }
    }
    let mut changes = Vec::new();
    if stats.transforms_applied > 0 {
        changes.push("rotation/scale applied".to_string());
    }
    if stats.pivot_offset_removed > 0.0 {
        changes.push(format!("pivot moved {:.2} m to the bottom center", stats.pivot_offset_removed));
    }
    if stats.doubles_removed > 0 {
        changes.push(format!("{} vertices welded", stats.doubles_removed));
    }
    if stats.degenerate_dissolved > 0 {
        changes.push(format!("{} degenerate faces dissolved", stats.degenerate_dissolved));
    }
    if stats.loose_removed > 0 {
        changes.push(format!("{} loose vertices/edges removed", stats.loose_removed));
    }
    if stats.normals_recalculated > 0 {
        changes.push("winding made consistent and outward".to_string());
    }
    if stats.uv_unwrapped > 0 {
        changes.push("UVs unwrapped".to_string());
    }
    if stats.extra_faces_removed > 0 {
        changes.push(format!("{} extra faces removed", stats.extra_faces_removed));
    }
    if stats.boundary_loops_filled > 0 {
        changes.push(format!("{} boundary loops filled", stats.boundary_loops_filled));
    }
    if stats.topology_edits_rejected > 0 {
        changes.push(format!("{} topology edits rejected", stats.topology_edits_rejected));
    }
    if closed_surface_pass_rolled_back {
        changes.push("closed-surface pass rolled back after geometry verification".to_string());
    }
    if stats.cleanup_attempts_rejected > 0 {
        changes.push("retried from the source with a smaller weld distance".to_string());
    }
    let summary = if changes.is_empty() {
        "nothing to change".to_string()
    } else {
        changes.join(", ")
    };

    // A check that is fine now because of the repair is reported as Fixed
    let fixed = |check: &mut HealthCheck, repaired: bool, what: &str| {
        if repaired && check.status == HealthStatus::Ok {
            check.status = HealthStatus::Fixed;
            check.details = format!("Fixed: {what}. {}", check.details);
        }
    };
    fixed(
        &mut report.geometry,
        stats.topology_edits_rejected == 0 && (stats.doubles_removed > 0
            || stats.degenerate_dissolved > 0
            || stats.loose_removed > 0
            || stats.extra_faces_removed > 0
            || stats.boundary_loops_filled > 0),
        "geometry repair applied",
    );
    fixed(&mut report.normals, stats.normals_recalculated > 0, "winding recalculated");
    fixed(
        &mut report.transform,
        stats.transforms_applied > 0 || stats.pivot_offset_removed > 0.0,
        "transforms applied and pivot centered",
    );
    fixed(&mut report.uv, stats.uv_unwrapped > 0, "UVs unwrapped");
    if stats.topology_edits_rejected > 0 {
        if report.geometry.status == HealthStatus::Ok {
            report.geometry.status = HealthStatus::Warning;
        }
        report.geometry.details = format!(
            "{} proposed topology edits were rejected by repair validation. {}",
            stats.topology_edits_rejected,
            report.geometry.details
        );
    }
    if let Some(metrics) = report.metrics.as_object_mut() {
        metrics.insert(
            "repair_summary".into(),
            serde_json::to_value(stats).unwrap_or_default(),
        );
    }
    doctor_checks::rescore(&mut report);

    if let Some(parent) = &source.version {
        let version = asset_service::record_processing_step(
            state,
            parent,
            &output,
            format!("doctor.repair: {summary}; score {}", report.overall_score),
            serde_json::to_value(stats).unwrap_or_default(),
        )
        .await?;
        report.version_id = version.id;
    } else {
        report.geometry.details = format!("Repaired copy: {}. {}", output.display(), report.geometry.details);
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
    export_asset_files(state, asset_id, target_engine, format, destination_dir, false).await
}

pub async fn export_asset_files(
    state: &AppState,
    asset_id: Uuid,
    target_engine: Option<GameEngine>,
    format: Option<String>,
    destination_dir: Option<PathBuf>,
    include_lods: bool,
) -> Result<ExportAssetResult> {
    let mut asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", asset_id)))?;

    let project = ProjectRepository::get(state.storage.as_ref(), asset.project_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Project {} not found", asset.project_id)))?;

    // Export is the step after a human approved the model (PRD §46); re-exports stay allowed.
    if !matches!(asset.status, AssetStatus::Approved | AssetStatus::Exported) {
        return Err(LudiumError::InvalidState(format!(
            "Approve '{}' before exporting it (current status: {})",
            asset.name, asset.status
        )));
    }

    let engine = target_engine.unwrap_or(project.engine);
    let out_format = format
        .unwrap_or_else(|| match engine {
            GameEngine::Godot => "glb".to_string(),
            GameEngine::Unity => "fbx".to_string(),
            GameEngine::Unreal => "fbx".to_string(),
            GameEngine::Custom => "glb".to_string(),
        })
        .to_lowercase();
    if !matches!(out_format.as_str(), "glb" | "gltf" | "fbx" | "obj") {
        return Err(LudiumError::ValidationError(format!("Unsupported export format '{out_format}'")));
    }

    let resolve_destination = || {
        destination_dir
            .or_else(|| project.assets_path.clone())
            .or_else(|| project.project_path.as_ref().map(|p| p.join("assets")))
            .ok_or_else(|| {
                LudiumError::ValidationError(format!(
                    "Project '{}' has no game project or assets path; set one before exporting",
                    project.name
                ))
            })
    };

    let sanitized_name =
        asset.name.replace([' ', '/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
    if include_lods {
        let dest_dir = resolve_destination()?;
        return lod_export::export_lods(state, &asset, engine, &out_format, &dest_dir, &sanitized_name).await;
    }

    // The current version is what was reviewed and approved: never substitute another file
    // (an older version, or a stray assets/<id>.glb) when its own file is missing.
    let current = match asset.current_version_id {
        Some(id) => AssetVersionRepository::get(state.storage.as_ref(), id)
            .await?
            .filter(|version| version.asset_id == asset_id),
        None => None,
    };
    let source_path = match &current {
        Some(version) => PathBuf::from(&version.file_path),
        None => resolve_asset_path(state, asset_id, None).await,
    };
    require_model_file(asset_id, &source_path)?;
    let dest_dir = resolve_destination()?;
    tokio::fs::create_dir_all(&dest_dir).await?;
    let target_file_name = format!("{}.{}", sanitized_name, out_format);
    let target_file_path = dest_dir.join(&target_file_name);
    let stored_collision = match &current {
        Some(version) => collision::collision_for_export(state, asset_id, version.id).await,
        None => None,
    };
    let exported_collision = collision::write_model(
        state,
        &source_path,
        &dest_dir,
        &target_file_name,
        stored_collision.as_ref(),
        engine,
        &out_format,
        &sanitized_name,
        &format!("{sanitized_name}_collision.{out_format}"),
    )
    .await?;
    let embedded_collision = exported_collision.as_ref().is_some_and(|c| c.embedded_in.is_some());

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
                "generate_collision": !embedded_collision,
                "custom_collision": embedded_collision,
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
        message: match &exported_collision {
            Some(c) => format!(
                "Asset '{}' exported to {} with {} collision hull{}",
                asset.name,
                target_path_str,
                c.hulls,
                if c.hulls == 1 { "" } else { "s" }
            ),
            None => format!("Asset '{}' exported to {}", asset.name, target_path_str),
        },
        source_file: source_path.to_string_lossy().into_owned(),
        destination_dir: dest_dir.to_string_lossy().into_owned(),
        exported_files: std::iter::once(target_file_name)
            .chain(exported_collision.as_ref().and_then(|c| c.file.clone()))
            .collect(),
        metadata_created,
        exported_lods: vec![],
        exported_textures: vec![],
        collision: exported_collision,
    })
}

async fn export_model_file(state: &AppState, source: &Path, target: &Path) -> Result<()> {
    let source_ext = extension_of(source);
    let out_format = extension_of(target);
    if source_ext == out_format {
        let is_same = match (source.canonicalize(), target.canonicalize()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        if !is_same {
            tokio::fs::copy(source, target).await?;
        }
    } else {
        let blender = find_blender_binary_with_state(state).await.ok_or_else(|| {
            LudiumError::ValidationError(format!(
                "Converting .{source_ext} to .{out_format} requires Blender. {BLENDER_REQUIRED_HINT}"
            ))
        })?;
        run_blender_script(
            &blender, "export.py", "EXPORT",
            &["--input".as_ref(), source.as_os_str(), "--output".as_ref(), target.as_os_str()],
        ).await?;
        if !target.is_file() {
            return Err(LudiumError::Provider(format!(
                "Blender export reported success but wrote no file at {}", target.display()
            )));
        }
    }
    Ok(())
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
                .join(format!("v{}_lods_{}", version.version_number, Uuid::new_v4().simple()))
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
        require_model_file(asset_id, Path::new(&file_path))?;
        if level as usize != lods.len() || faces == 0 {
            return Err(LudiumError::Provider(format!("Blender produced an invalid LOD level {lod}")));
        }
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

    if lods.len() != ratios.len() {
        return Err(LudiumError::Provider("Blender produced an incomplete LOD set".into()));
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
    fn repair_script_requests_closed_surface_only_for_explicit_true() {
        let input = Path::new("bell.glb");
        let output = Path::new("bell.repaired.glb");
        let has_closed_surface = |preference| {
            repair_script_args(input, output, preference)
                .iter()
                .any(|arg| arg == std::ffi::OsStr::new("--closed-surface"))
        };

        assert!(has_closed_surface(Some(true)));
        assert!(!has_closed_surface(Some(false)));
        assert!(!has_closed_surface(None));
    }

    #[test]
    fn cleanup_preserves_measured_topology_even_without_a_hole_patch() {
        let before = MeshMetrics {
            connected_components: Some(1), self_intersections: Some(0),
            self_intersection_check_complete: Some(true), degenerate_faces: Some(12),
            ..Default::default()
        };
        let mut after = before.clone();
        after.degenerate_faces = Some(1);
        after.self_intersections = Some(2);
        assert!(cleanup_regressed(&before, &after));
        after.degenerate_faces = Some(4);
        after.self_intersections = Some(0);
        assert!(!cleanup_regressed(&before, &after));
        after.connected_components = Some(2);
        assert!(cleanup_regressed(&before, &after));
    }

    #[test]
    fn local_topology_requires_complete_checks_and_preserved_connectivity() {
        let before = MeshMetrics {
            connected_components: Some(1),
            self_intersections: Some(0),
            self_intersection_check_complete: Some(true),
            boundary_edges: Some(4),
            non_manifold_edges: Some(2),
            ..Default::default()
        };
        let mut after = before.clone();
        after.boundary_edges = Some(0);
        after.non_manifold_edges = Some(0);
        assert!(local_topology_verified(&before, &after));
        after.connected_components = Some(2);
        assert!(!local_topology_verified(&before, &after));
        assert!(!local_topology_verified(&after, &before));
        after.connected_components = Some(1);
        after.self_intersections = Some(1);
        assert!(!local_topology_verified(&before, &after));
        after.self_intersections = Some(0);
        after.self_intersection_check_complete = Some(false);
        assert!(!local_topology_verified(&before, &after));
        assert!(!local_topology_verified(&before, &MeshMetrics::default()));
    }

    #[test]
    fn repair_summary_accepts_new_counts_and_older_payloads() {
        let old: BlenderRepairSummary = serde_json::from_value(serde_json::json!({
            "doubles_removed": 3
        }))
        .unwrap();
        assert_eq!(old.doubles_removed, Some(3));
        assert_eq!(old.boundary_loops_filled, None);

        let current: BlenderRepairSummary = serde_json::from_value(serde_json::json!({
            "extra_faces_removed": 2,
            "boundary_loops_filled": 1,
            "topology_edits_rejected": 4
        }))
        .unwrap();
        assert_eq!(current.extra_faces_removed, Some(2));
        assert_eq!(current.boundary_loops_filled, Some(1));
        assert_eq!(current.topology_edits_rejected, Some(4));
    }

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

        // Topology, transforms and materials are not checked without Blender.
        assert_eq!(report.geometry.status, HealthStatus::NotChecked);
        assert!(report.geometry.details.contains("Blender is required before release"));
        assert_eq!(report.transform.status, HealthStatus::NotChecked);
        assert_eq!(report.normals.status, HealthStatus::Ok);
        assert_eq!(report.uv.status, HealthStatus::Ok);
        assert_eq!(json.vertex_count, Some(4));
        assert_eq!(json.face_count, Some(2));
        assert_eq!(json.triangle_count, Some(2));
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
        assert_eq!(report.geometry.status, HealthStatus::NotChecked);
        assert!(report.geometry.details.contains("Blender is required before release"));
        assert_eq!(json.analyzer.as_deref(), Some("gltf"));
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

    #[test]
    fn test_analyze_fallback_glb_reads_only_the_json_chunk() {
        let path = std::env::temp_dir().join(format!("test_bin_{}.glb", Uuid::new_v4()));
        let json = serde_json::to_vec(&serde_json::json!({
            "asset": { "version": "2.0" },
            "accessors": [{ "count": 3 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
        }))
        .unwrap();
        let bin = vec![0u8; 1 << 20]; // mesh buffers after the JSON chunk are never read
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((20 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        std::fs::write(&path, &glb).unwrap();
        let (_, parsed) = analyze_fallback(&path).unwrap();
        assert_eq!(parsed.vertex_count, Some(3));

        // A JSON chunk length past the end of the file is rejected, not over-read
        let mut truncated = glb[..20].to_vec();
        truncated[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, &truncated).unwrap();
        assert!(analyze_fallback(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_repair_fallback_obj_welds_large_meshes_quickly() {
        // 20k vertex lines, every position written twice: welding is a hash lookup per vertex
        let path = std::env::temp_dir().join(format!("test_large_{}.obj", Uuid::new_v4()));
        let mut obj = String::new();
        for _ in 0..2 {
            for i in 0..10_000 {
                obj.push_str(&format!("v {i} {} 0\n", i % 7));
            }
        }
        obj.push_str("f 1 2 3\nf 10001 10002 10003\n");
        std::fs::write(&path, obj).unwrap();

        let started = std::time::Instant::now();
        let (doubles, degenerate, unique) = repair_fallback_obj(&path);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!((doubles, degenerate, unique), (10_000, 0, 10_000));
        let cleaned = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        // The duplicate face now points at the first copies of its vertices
        assert_eq!(cleaned.matches("\nf 1 2 3").count(), 2);
    }

    #[tokio::test]
    async fn test_inspection_is_cached_until_the_file_changes() {
        use ludium_core::storage::sqlite::SqliteStorage;
        use std::sync::Arc;

        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()));
        if find_blender_binary_with_state(&state).await.is_some() {
            return; // exercises the built-in parser only
        }
        let path = std::env::temp_dir().join(format!("test_cache_{}.obj", Uuid::new_v4()));
        std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let asset = Uuid::new_v4();

        let first = inspect_asset(&state, asset, Some(path.clone())).await.unwrap();
        let key = InspectionKey::new(&path, None).unwrap();
        let cached = cached_inspection(&key).unwrap();
        let again = inspect_asset(&state, asset, Some(path.clone())).await.unwrap();
        assert_eq!(first.uv.status, again.uv.status);
        assert!(Arc::ptr_eq(&cached, &cached_inspection(&key).unwrap()));

        std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1 2 3\n").unwrap();
        let changed = inspect_asset(&state, asset, Some(path.clone())).await.unwrap();
        let changed_key = InspectionKey::new(&path, None).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(!Arc::ptr_eq(&cached, &cached_inspection(&changed_key).unwrap()));
        assert_eq!(changed.uv.status, HealthStatus::Ok);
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
        std::fs::write(&model_path, b"glTF\x02\x00\x00\x00\x0c\x00\x00\x00").unwrap();
        let version = asset_service::add_asset_version(
            &state,
            asset.id,
            VersionSource::Generated,
            model_path.to_string_lossy().into_owned(),
            "glb".into(),
            None,
        )
        .await
        .unwrap();

        // Export waits for a human approval
        let error = export_asset(&state, asset.id, Some(GameEngine::Godot), None, Some(dest_dir.clone()))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Approve"), "{error}");
        assert!(!dest_dir.exists());
        let mut approved = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        approved.status = AssetStatus::Approved;
        AssetRepository::save(state.storage.as_ref(), &approved).await.unwrap();

        let lod_export = || export_asset_files(
            &state, asset.id, Some(GameEngine::Godot), None, Some(dest_dir.clone()), true,
        );
        assert!(lod_export().await.is_err());
        assert!(!dest_dir.exists());
        let lods = [0, 1].map(|level| AssetLod {
            id: Uuid::new_v4(),
            version_id: version.id,
            level,
            file_path: model_path.to_string_lossy().into_owned(),
            ratio: 1.0 / (level + 1) as f32,
            face_count: 12 / (level + 1) as u64,
            vertex_count: 8,
            created_at: Utc::now(),
        });
        LodRepository::replace_lods(state.storage.as_ref(), version.id, &lods).await.unwrap();
        let bundle = lod_export().await.unwrap();
        assert_eq!(bundle.exported_files, ["Gladius_Sword_LOD0.glb", "Gladius_Sword_LOD1.glb"]);
        let manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(bundle.metadata_path.unwrap()).unwrap(),
        ).unwrap();
        assert_eq!(manifest["version_id"], version.id.to_string());
        assert_eq!(manifest["lods"][1]["face_count"], 6);
        assert_eq!(std::fs::read(bundle.target_path).unwrap(), std::fs::read(&model_path).unwrap());

        let other_version = asset_service::add_asset_version(
            &state, asset.id, VersionSource::Optimized,
            model_path.to_string_lossy().into_owned(), "glb".into(), None,
        ).await.unwrap();
        assert_ne!(other_version.id, version.id);
        assert!(lod_export().await.is_err(), "never export a previous version's levels");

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
        assert!(
            prov.processing_pipeline[1].starts_with("doctor.repair: rotation/scale applied, pivot moved 0.50 m"),
            "{}",
            prov.processing_pipeline[1]
        );
        assert!(prov.processing_pipeline[1].contains("4 vertices welded"));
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
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        let step = versions[1].provenance.as_ref().unwrap().processing_pipeline.last().unwrap().clone();
        assert!(step.contains("16 vertices welded"), "{step}");
        // Blender measured everything; the cube is clean after the repair
        assert_eq!(report.geometry.status, HealthStatus::Fixed, "{}", report.geometry.details);
        assert_eq!(report.uv.status, HealthStatus::Fixed, "{}", report.uv.details);
        assert_eq!(report.metrics["analyzer"], "blender");
        assert_eq!(report.metrics["holes"], 0);
        let dec = decimate_asset(&state, asset.id, Some(0.5), None, None).await.unwrap();
        assert!(dec.version_id.is_some());
        let lods = generate_lods(&state, asset.id, None).await.unwrap();
        assert_eq!(lods.lods.len(), DEFAULT_LOD_RATIOS.len());
        let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
        assert_eq!(versions.len(), 3);
        assert!(versions.iter().all(|v| Path::new(&v.version.file_path).is_file()));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Real Blender: every fixture of workers/blender/tests/make_fixtures.py gets the expected
    /// verdict, and repair fixes what it can.
    /// `cargo test -p ludium-api real_blender -- --ignored` (needs Blender 4.x)
    #[tokio::test]
    #[ignore]
    async fn test_real_blender_fixture_verdicts() {
        use crate::services::project_service;
        use ludium_core::domain::{
            asset::{AssetCategory, AssetType},
            project::ProjectStage,
        };
        use ludium_core::storage::sqlite::SqliteStorage;
        use std::sync::Arc;

        let blender = find_blender_binary().expect("Blender is not installed");
        let dir = std::env::temp_dir().join(format!("ludium-fixtures-{}", Uuid::new_v4()));
        let script = get_blender_script_path("tests/make_fixtures.py");
        let out = tokio::process::Command::new(&blender)
            .args(["--background", "--python"])
            .arg(&script)
            .arg("--")
            .arg(&dir)
            .output()
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&out.stdout).contains("FIXTURES_OK"), "{}", String::from_utf8_lossy(&out.stderr));

        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()))
            .with_data_dir(dir.join("data"));
        let project = project_service::create_project(
            &state, "Fixtures".into(), String::new(), GameEngine::Godot, ProjectStage::Prototype,
        )
        .await
        .unwrap();
        let asset = asset_service::create_asset(
            &state, project.id, "Fixture".into(), AssetType::Prop, AssetCategory::Props,
        )
        .await
        .unwrap();
        let inspect = |name: &str| {
            let path = dir.join(name);
            let state = &state;
            async move { inspect_asset(state, asset.id, Some(path)).await.unwrap() }
        };

        let clean = inspect("clean.glb").await;
        assert_eq!(clean.geometry.status, HealthStatus::Ok, "{}", clean.geometry.details);
        assert_eq!(clean.normals.status, HealthStatus::Ok, "{}", clean.normals.details);
        assert_eq!(clean.transform.status, HealthStatus::Ok, "{}", clean.transform.details);
        assert_eq!(clean.uv.status, HealthStatus::Ok, "{}", clean.uv.details);
        assert_eq!(clean.materials.status, HealthStatus::Warning, "no material on the plain cube");

        let hole = inspect("hole.glb").await;
        assert!(hole.geometry.details.contains("1 open boundary loop"), "{}", hole.geometry.details);
        assert_eq!(inspect("inverted.glb").await.normals.status, HealthStatus::Fail);
        let flipped = inspect("flipped_face.glb").await;
        assert_eq!(flipped.normals.status, HealthStatus::Warning);
        assert!(flipped.normals.details.contains("4 edges"), "{}", flipped.normals.details);
        let crossing = inspect("intersecting.glb").await;
        assert!(crossing.geometry.details.contains("self-intersecting"), "{}", crossing.geometry.details);
        let dupes = inspect("duplicates.obj").await;
        assert!(dupes.geometry.details.contains("2 duplicate vertices"), "{}", dupes.geometry.details);
        assert_eq!(dupes.uv.status, HealthStatus::Fail);
        let degenerate = inspect("degenerate.obj").await;
        assert!(degenerate.geometry.details.contains("1 zero-area faces"), "{}", degenerate.geometry.details);
        let scaled = inspect("scaled.glb").await;
        assert_eq!(scaled.transform.status, HealthStatus::Warning, "{}", scaled.transform.details);
        let textured = inspect("textured.glb").await;
        assert_eq!(textured.materials.status, HealthStatus::Ok, "{}", textured.materials.details);
        assert!(textured.materials.details.contains("512 px"));
        assert!(textured.uv.details.contains("px/m"));

        // Repair turns the defects into Fixed checks (outside files: repaired copy next to them)
        let repaired = repair_asset(&state, asset.id, Some(dir.join("inverted.glb"))).await.unwrap();
        assert_eq!(repaired.normals.status, HealthStatus::Fixed, "{}", repaired.normals.details);
        let repaired = repair_asset(&state, asset.id, Some(dir.join("scaled.glb"))).await.unwrap();
        assert_eq!(repaired.transform.status, HealthStatus::Fixed, "{}", repaired.transform.details);
        assert_eq!(inspect("parented.glb").await.transform.status, HealthStatus::Warning);
        let repaired = repair_asset(&state, asset.id, Some(dir.join("parented.glb"))).await.unwrap();
        assert_eq!(repaired.transform.status, HealthStatus::Fixed, "{}", repaired.transform.details);
        let repaired = repair_asset(&state, asset.id, Some(dir.join("duplicates.obj"))).await.unwrap();
        assert_eq!(repaired.uv.status, HealthStatus::Fixed, "{}", repaired.uv.details);
        assert!(repaired.overall_score > dupes.overall_score);

        assert_eq!(inspect("seamed.glb").await.metrics["closed"], true);
        let decimated = decimate_asset(&state, asset.id, Some(0.5), None, Some(dir.join("seamed.glb")))
            .await
            .unwrap();
        assert!(decimated.output_faces < decimated.input_faces);
        let reduced = inspect_asset(&state, asset.id, Some(decimated.output_path.into())).await.unwrap();
        assert_eq!(reduced.metrics["closed"], true, "{}", reduced.geometry.details);
        assert_eq!(reduced.metrics["has_uv"], true);

        let input = dir.join("textured.glb");
        let output = dir.join("textured.fbx");
        run_blender_script(
            &blender, "export.py", "EXPORT",
            &["--input".as_ref(), input.as_os_str(), "--output".as_ref(), output.as_os_str()],
        ).await.unwrap();
        // Keep the FBX in a separate directory so reimport cannot find the source PNG on disk.
        let fbx_dir = dir.join("fbx-only");
        std::fs::create_dir(&fbx_dir).unwrap();
        let fbx = fbx_dir.join("textured.fbx");
        std::fs::rename(output, &fbx).unwrap();
        let inspected = inspect_asset(&state, asset.id, Some(fbx)).await.unwrap();
        assert_eq!(inspected.metrics["max_texture_resolution"], 512, "{}", inspected.materials.details);
        let _ = std::fs::remove_dir_all(dir);
    }
}
