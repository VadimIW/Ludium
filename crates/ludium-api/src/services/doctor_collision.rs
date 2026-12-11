//! Collision for an asset version: convex hulls built by `collision.py` from the version's mesh.
//!
//! The hulls are stored beside the project data, at `collision/<asset>/<version>_<run>.glb`
//! with a `<version>.json` record that names the file, not inside the version file, so the
//! viewer, LODs and the Asset Doctor keep measuring only the render mesh. Export adds them under the engine's naming convention.
//! A new version (repair, scaling, retopology) needs its own collision.

use super::{
    BLENDER_REQUIRED_HINT, export_model_file, find_blender_binary_with_state, require_model_file,
    run_blender_script,
};
use crate::AppState;
use chrono::{DateTime, Utc};
use ludium_core::{
    domain::{asset::Asset, asset_version::AssetVersion, project::GameEngine},
    error::{LudiumError, Result},
    storage::repository::{AssetRepository, AssetVersionRepository},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use uuid::Uuid;

pub const DEFAULT_MAX_HULLS: u32 = 8;
pub const MAX_HULLS: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionMethod {
    /// One axis-aligned box
    Box,
    /// One convex hull of the whole model
    Convex,
    /// Several convex hulls that follow concave shapes
    #[default]
    Decomposed,
}

impl CollisionMethod {
    fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Convex => "convex",
            Self::Decomposed => "decomposed",
        }
    }
}

/// The stored collision of one version.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionInfo {
    pub asset_id: Uuid,
    pub version_id: Uuid,
    pub version_number: u32,
    pub file_path: String,
    /// The method actually used (a flat or unvoxelizable model falls back to a box or one hull)
    pub method: CollisionMethod,
    pub requested_method: CollisionMethod,
    pub hulls: u32,
    pub hull_vertices: Vec<u32>,
    pub created_at: DateTime<Utc>,
    /// Everything `collision.py` reported (volumes, voxel size, notes)
    pub details: Value,
}

/// How collision travels with an exported file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedCollision {
    pub hulls: u32,
    pub method: CollisionMethod,
    /// File that contains the hulls next to the render mesh
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedded_in: Option<String>,
    /// Separate collision file, for engines without a naming convention
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Names of the collision objects, or what to do with the separate file
    pub naming: String,
}

/// Engine naming convention the exporter applies to embedded hulls. OBJ carries no object
/// names engines read, and Unity has no import convention, so they get a separate file.
pub fn embedded_style(engine: GameEngine, format: &str) -> Option<&'static str> {
    match (engine, format) {
        (GameEngine::Unreal, "fbx" | "glb" | "gltf") => Some("unreal"),
        (GameEngine::Godot, "glb" | "gltf" | "fbx") => Some("godot"),
        _ => None,
    }
}

/// Object name of the render mesh in an export with embedded collision. Blender limits names
/// to 63 bytes and Unreal's `UCX_<name>_00` must match it exactly, so it is kept short.
pub fn render_mesh_name(sanitized_asset_name: &str) -> String {
    let mut name: String = sanitized_asset_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .collect();
    name.truncate(40);
    if name.is_empty() { "Model".into() } else { name }
}

pub fn naming_for(style: &str, name: &str) -> String {
    match style {
        "unreal" => format!("UCX_{name}_00, UCX_{name}_01, …"),
        _ => format!("{name}_col_00-convcolonly, …"),
    }
}

fn collision_dir(state: &AppState, asset: &Asset) -> PathBuf {
    state
        .project_dir(asset.project_id)
        .join("collision")
        .join(asset.id.to_string())
}

fn record_path(dir: &Path, version_id: Uuid) -> PathBuf {
    dir.join(format!("{version_id}.json"))
}

async fn current_version(state: &AppState, asset: &Asset) -> Result<AssetVersion> {
    let id = asset.current_version_id.ok_or_else(|| {
        LudiumError::InvalidState("Import or generate a model before building collision".into())
    })?;
    AssetVersionRepository::get(state.storage.as_ref(), id)
        .await?
        .filter(|v| v.asset_id == asset.id)
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} has no version {id}", asset.id)))
}

async fn load_asset(state: &AppState, asset_id: Uuid) -> Result<Asset> {
    AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))
}

fn as_u32_list(value: Option<&Value>) -> Vec<u32> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_u64).map(|n| n as u32).collect())
        .unwrap_or_default()
}

fn parse_method(value: Option<&Value>, fallback: CollisionMethod) -> CollisionMethod {
    value
        .cloned()
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or(fallback)
}

/// Builds collision for the asset's current version with Blender and stores it, replacing
/// any earlier collision of that version.
///
/// Every run writes its own `<version>_<run>.glb`, and the record (replaced atomically) names
/// the file it describes. Two runs on the same version therefore can never leave a record
/// that describes the other run's hulls: the last record written wins, with its own file.
pub async fn generate_collision(
    state: &AppState,
    asset_id: Uuid,
    method: Option<CollisionMethod>,
    max_hulls: Option<u32>,
) -> Result<CollisionInfo> {
    let method = method.unwrap_or_default();
    let max_hulls = max_hulls.unwrap_or(DEFAULT_MAX_HULLS);
    if !(1..=MAX_HULLS).contains(&max_hulls) {
        return Err(LudiumError::ValidationError(format!(
            "Maximum hulls must be between 1 and {MAX_HULLS}"
        )));
    }
    let asset = load_asset(state, asset_id).await?;
    let version = current_version(state, &asset).await?;
    let source = PathBuf::from(&version.file_path);
    require_model_file(asset_id, &source)?;
    let blender = find_blender_binary_with_state(state).await.ok_or_else(|| {
        LudiumError::ValidationError(format!("Collision requires Blender. {BLENDER_REQUIRED_HINT}"))
    })?;

    let dir = collision_dir(state, &asset);
    tokio::fs::create_dir_all(&dir).await?;
    let token = Uuid::new_v4().simple().to_string();
    let output = dir.join(format!("{}_{}.glb", version.id, &token[..8]));
    let max_arg = max_hulls.to_string();
    let result: Result<CollisionInfo> = async {
        let details = run_blender_script(
            &blender,
            "collision.py",
            "COLLISION",
            &[
                "--input".as_ref(),
                source.as_os_str(),
                "--output".as_ref(),
                output.as_os_str(),
                "--method".as_ref(),
                method.as_str().as_ref(),
                "--max-hulls".as_ref(),
                max_arg.as_ref(),
            ],
        )
        .await?;
        require_model_file(asset_id, &output)?;
        let hulls = details.get("hulls").and_then(Value::as_u64).unwrap_or(0) as u32;
        if hulls == 0 {
            return Err(LudiumError::Provider("Blender produced no collision hulls".into()));
        }
        let info = CollisionInfo {
            asset_id,
            version_id: version.id,
            version_number: version.version_number,
            file_path: output.to_string_lossy().into_owned(),
            method: parse_method(details.get("method"), method),
            requested_method: method,
            hulls,
            hull_vertices: as_u32_list(details.get("hull_vertices")),
            created_at: Utc::now(),
            details,
        };
        publish_record(&dir, &info).await?;
        Ok(info)
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&output).await;
    }
    result
}

/// Replaces a version's record atomically, then removes the hull file the old record named.
async fn publish_record(dir: &Path, info: &CollisionInfo) -> Result<()> {
    let previous = read_record(dir, info.version_id).await.ok().flatten();
    let record =
        serde_json::to_vec_pretty(info).map_err(|error| LudiumError::Parse(error.to_string()))?;
    let token = Uuid::new_v4().simple().to_string();
    let staged = dir.join(format!(".{}_{}.json", info.version_id, &token[..8]));
    tokio::fs::write(&staged, record).await?;
    if let Err(error) = tokio::fs::rename(&staged, record_path(dir, info.version_id)).await {
        let _ = tokio::fs::remove_file(&staged).await;
        return Err(error.into());
    }
    if let Some(previous) = previous
        && previous.file_path != info.file_path
        && in_dir(dir, Path::new(&previous.file_path))
    {
        let _ = tokio::fs::remove_file(&previous.file_path).await;
    }
    Ok(())
}

/// Hull files are only ever read or removed inside the asset's collision folder.
fn in_dir(dir: &Path, file: &Path) -> bool {
    file.parent() == Some(dir)
}

async fn read_record(dir: &Path, version_id: Uuid) -> Result<Option<CollisionInfo>> {
    let bytes = match tokio::fs::read(record_path(dir, version_id)).await {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| LudiumError::Parse(format!("Invalid collision record: {error}")))
}

/// The stored collision of a version (default: the current one), if its file still exists.
pub async fn get_collision(
    state: &AppState,
    asset_id: Uuid,
    version_id: Option<Uuid>,
) -> Result<Option<CollisionInfo>> {
    let asset = load_asset(state, asset_id).await?;
    let Some(version_id) = version_id.or(asset.current_version_id) else {
        return Ok(None);
    };
    let dir = collision_dir(state, &asset);
    let Some(info) = read_record(&dir, version_id).await? else {
        return Ok(None);
    };
    let file = Path::new(&info.file_path);
    if info.version_id != version_id || info.asset_id != asset_id || !in_dir(&dir, file) || !file.is_file() {
        return Ok(None);
    }
    Ok(Some(info))
}

/// Collision to export with a version. Collision is optional, so an unreadable record is
/// logged and the model is exported without it rather than failing the export.
pub(super) async fn collision_for_export(
    state: &AppState,
    asset_id: Uuid,
    version_id: Uuid,
) -> Option<CollisionInfo> {
    match get_collision(state, asset_id, Some(version_id)).await {
        Ok(info) => info,
        Err(error) => {
            tracing::warn!("Exporting asset {asset_id} without collision: {error}");
            None
        }
    }
}

/// Removes the stored collision of the current version (or `version_id`).
pub async fn delete_collision(state: &AppState, asset_id: Uuid, version_id: Option<Uuid>) -> Result<bool> {
    let asset = load_asset(state, asset_id).await?;
    let Some(version_id) = version_id.or(asset.current_version_id) else {
        return Ok(false);
    };
    let dir = collision_dir(state, &asset);
    let hulls = read_record(&dir, version_id)
        .await
        .ok()
        .flatten()
        .map(|info| PathBuf::from(info.file_path))
        .filter(|file| in_dir(&dir, file));
    let mut removed = false;
    for path in [Some(record_path(&dir, version_id)), hulls].into_iter().flatten() {
        match tokio::fs::remove_file(&path).await {
            Ok(()) => removed = true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(removed)
}

/// Writes `source` to `dest_dir/file_name` with the version's collision: embedded under the
/// engine's naming convention where there is one, otherwise as `separate_name` beside it.
#[allow(clippy::too_many_arguments)]
pub(super) async fn write_model(
    state: &AppState,
    source: &Path,
    dest_dir: &Path,
    file_name: &str,
    collision: Option<&CollisionInfo>,
    engine: GameEngine,
    format: &str,
    asset_name: &str,
    separate_name: &str,
) -> Result<Option<ExportedCollision>> {
    let target = dest_dir.join(file_name);
    let Some(collision) = collision else {
        export_model_file(state, source, &target).await?;
        return Ok(None);
    };
    let hulls = Path::new(&collision.file_path);
    require_model_file(collision.asset_id, hulls)?;
    if let Some(style) = embedded_style(engine, format) {
        let name = render_mesh_name(asset_name);
        let blender = find_blender_binary_with_state(state).await.ok_or_else(|| {
            LudiumError::ValidationError(format!(
                "Exporting collision requires Blender. {BLENDER_REQUIRED_HINT}"
            ))
        })?;
        run_blender_script(
            &blender,
            "export.py",
            "EXPORT",
            &[
                "--input".as_ref(),
                source.as_os_str(),
                "--output".as_ref(),
                target.as_os_str(),
                "--collision".as_ref(),
                hulls.as_os_str(),
                "--collision-style".as_ref(),
                style.as_ref(),
                "--name".as_ref(),
                name.as_ref(),
            ],
        )
        .await?;
        if !target.is_file() {
            return Err(LudiumError::Provider(format!(
                "Blender export reported success but wrote no file at {}",
                target.display()
            )));
        }
        return Ok(Some(ExportedCollision {
            hulls: collision.hulls,
            method: collision.method,
            embedded_in: Some(file_name.into()),
            file: None,
            naming: naming_for(style, &name),
        }));
    }
    export_model_file(state, source, &target).await?;
    export_model_file(state, hulls, &dest_dir.join(separate_name)).await?;
    Ok(Some(ExportedCollision {
        hulls: collision.hulls,
        method: collision.method,
        embedded_in: None,
        file: Some(separate_name.into()),
        naming: match engine {
            GameEngine::Unity => "Add a convex MeshCollider for each mesh in the collision file".into(),
            _ => "Each mesh in the collision file is one convex hull".into(),
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_with_a_naming_convention_embed_hulls() {
        assert_eq!(embedded_style(GameEngine::Unreal, "fbx"), Some("unreal"));
        assert_eq!(embedded_style(GameEngine::Godot, "glb"), Some("godot"));
        assert_eq!(embedded_style(GameEngine::Godot, "obj"), None);
        assert_eq!(embedded_style(GameEngine::Unity, "fbx"), None);
        assert_eq!(embedded_style(GameEngine::Custom, "glb"), None);
    }

    #[test]
    fn render_mesh_names_are_short_and_safe() {
        assert_eq!(render_mesh_name("Delivery_Crate"), "Delivery_Crate");
        assert_eq!(render_mesh_name("Кр.ate"), "ate");
        assert_eq!(render_mesh_name("..."), "Model");
        assert_eq!(render_mesh_name(&"a".repeat(80)).len(), 40);
        assert_eq!(naming_for("unreal", "Crate"), "UCX_Crate_00, UCX_Crate_01, …");
    }

    /// A project with one asset whose current version is a (dummy) GLB, plus a stored
    /// collision record for that version, written the way `generate_collision` does.
    async fn asset_with_collision() -> (AppState, Asset, PathBuf) {
        use crate::services::{asset_service, project_service};
        use ludium_core::domain::{
            asset::{AssetCategory, AssetType},
            asset_version::VersionSource,
            project::ProjectStage,
        };
        use ludium_core::storage::sqlite::SqliteStorage;
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!("ludium-collision-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()))
            .with_data_dir(dir.clone());
        let project = project_service::create_project(
            &state, "Collide".into(), String::new(), GameEngine::Custom, ProjectStage::Prototype,
        )
        .await
        .unwrap();
        let asset = asset_service::create_asset(
            &state, project.id, "Delivery Crate".into(), AssetType::Prop, AssetCategory::Props,
        )
        .await
        .unwrap();
        let model = dir.join("crate.glb");
        std::fs::write(&model, b"render mesh").unwrap();
        let version = asset_service::add_asset_version(
            &state, asset.id, VersionSource::Generated, model.to_string_lossy().into_owned(), "glb".into(), None,
        )
        .await
        .unwrap();
        let mut asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        asset.status = ludium_core::domain::asset::AssetStatus::Approved;
        AssetRepository::save(state.storage.as_ref(), &asset).await.unwrap();

        let store = collision_dir(&state, &asset);
        std::fs::create_dir_all(&store).unwrap();
        let hulls = store.join(format!("{}.glb", version.id));
        std::fs::write(&hulls, b"hulls").unwrap();
        let info = CollisionInfo {
            asset_id: asset.id,
            version_id: version.id,
            version_number: version.version_number,
            file_path: hulls.to_string_lossy().into_owned(),
            method: CollisionMethod::Decomposed,
            requested_method: CollisionMethod::Decomposed,
            hulls: 5,
            hull_vertices: vec![8, 8, 8, 8, 12],
            created_at: Utc::now(),
            details: serde_json::json!({}),
        };
        std::fs::write(record_path(&store, version.id), serde_json::to_vec(&info).unwrap()).unwrap();
        (state, asset, dir)
    }

    #[tokio::test]
    async fn stored_collision_belongs_to_one_version() {
        let (state, asset, dir) = asset_with_collision().await;
        let info = get_collision(&state, asset.id, None).await.unwrap().expect("collision");
        assert_eq!(info.hulls, 5);
        assert_eq!(Some(info.version_id), asset.current_version_id);
        // Another version has none
        assert!(get_collision(&state, asset.id, Some(Uuid::new_v4())).await.unwrap().is_none());
        // A record whose hull file is gone is ignored
        std::fs::remove_file(&info.file_path).unwrap();
        assert!(get_collision(&state, asset.id, None).await.unwrap().is_none());
        assert!(delete_collision(&state, asset.id, None).await.unwrap());
        assert!(!delete_collision(&state, asset.id, None).await.unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn export_without_a_naming_convention_writes_a_separate_collision_file() {
        let (state, asset, dir) = asset_with_collision().await;
        let out = dir.join("export");
        let result = super::super::export_asset_files(
            &state, asset.id, Some(GameEngine::Custom), Some("glb".into()), Some(out.clone()), false,
        )
        .await
        .unwrap();
        let collision = result.collision.expect("collision exported");
        assert_eq!(collision.hulls, 5);
        assert_eq!(collision.embedded_in, None);
        assert_eq!(collision.file.as_deref(), Some("Delivery_Crate_collision.glb"));
        assert_eq!(result.exported_files, vec!["Delivery_Crate.glb", "Delivery_Crate_collision.glb"]);
        assert_eq!(std::fs::read(out.join("Delivery_Crate_collision.glb")).unwrap(), b"hulls");
        assert_eq!(std::fs::read(out.join("Delivery_Crate.glb")).unwrap(), b"render mesh");
        assert!(result.message.contains("5 collision hulls"), "{}", result.message);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn export_never_substitutes_another_file_for_the_current_version() {
        let (state, asset, dir) = asset_with_collision().await;
        // An older version still exists on disk, the current version's file is gone
        let older = dir.join("older.glb");
        std::fs::write(&older, b"older mesh").unwrap();
        let current = AssetVersionRepository::get(state.storage.as_ref(), asset.current_version_id.unwrap())
            .await.unwrap().unwrap();
        crate::services::asset_service::add_asset_version(
            &state, asset.id, ludium_core::domain::asset_version::VersionSource::Generated,
            older.to_string_lossy().into_owned(), "glb".into(), None,
        ).await.unwrap();
        crate::services::asset_service::set_current_version(&state, asset.id, current.id).await.unwrap();
        std::fs::remove_file(&current.file_path).unwrap();
        let out = dir.join("export");
        let error = super::super::export_asset_files(
            &state, asset.id, Some(GameEngine::Unreal), Some("glb".into()), Some(out.clone()), false,
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("No model file"), "{error}");
        assert!(!out.join("Delivery_Crate.glb").exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn an_unreadable_collision_record_does_not_block_export() {
        let (state, asset, dir) = asset_with_collision().await;
        let version = asset.current_version_id.unwrap();
        std::fs::write(record_path(&collision_dir(&state, &asset), version), b"{ truncated").unwrap();
        assert!(get_collision(&state, asset.id, None).await.is_err());
        let out = dir.join("export");
        let result = super::super::export_asset_files(
            &state, asset.id, Some(GameEngine::Custom), Some("glb".into()), Some(out.clone()), false,
        )
        .await
        .unwrap();
        assert!(result.collision.is_none());
        assert_eq!(result.exported_files, vec!["Delivery_Crate.glb"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_new_record_names_its_own_hulls_and_replaces_the_old_file() {
        let (state, asset, dir) = asset_with_collision().await;
        let store = collision_dir(&state, &asset);
        let old = get_collision(&state, asset.id, None).await.unwrap().unwrap();
        let newer_file = store.join(format!("{}_run2.glb", old.version_id));
        std::fs::write(&newer_file, b"newer hulls").unwrap();
        let newer = CollisionInfo {
            file_path: newer_file.to_string_lossy().into_owned(),
            method: CollisionMethod::Box,
            hulls: 1,
            hull_vertices: vec![8],
            ..old.clone()
        };
        publish_record(&store, &newer).await.unwrap();
        let stored = get_collision(&state, asset.id, None).await.unwrap().unwrap();
        assert_eq!((stored.method, stored.hulls), (CollisionMethod::Box, 1));
        assert_eq!(stored.file_path, newer.file_path);
        assert!(!Path::new(&old.file_path).exists(), "the replaced hull file is removed");
        // A record pointing outside the collision folder is ignored, and never deleted
        let outside = dir.join("outside.glb");
        std::fs::write(&outside, b"keep me").unwrap();
        let foreign = CollisionInfo { file_path: outside.to_string_lossy().into_owned(), ..newer.clone() };
        std::fs::write(record_path(&store, foreign.version_id), serde_json::to_vec(&foreign).unwrap()).unwrap();
        assert!(get_collision(&state, asset.id, None).await.unwrap().is_none());
        assert!(delete_collision(&state, asset.id, None).await.unwrap());
        assert!(outside.exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn export_waits_for_approval() {
        let (state, mut asset, dir) = asset_with_collision().await;
        asset.status = ludium_core::domain::asset::AssetStatus::Review;
        AssetRepository::save(state.storage.as_ref(), &asset).await.unwrap();
        for include_lods in [false, true] {
            let error = super::super::export_asset_files(
                &state, asset.id, Some(GameEngine::Custom), Some("glb".into()), Some(dir.join("export")), include_lods,
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("Approve"), "{error}");
        }
        assert!(!dir.join("export").exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn collision_requires_a_model_and_a_sane_budget() {
        let (state, asset, dir) = asset_with_collision().await;
        let error = generate_collision(&state, asset.id, None, Some(0)).await.unwrap_err();
        assert!(error.to_string().contains("between 1 and 32"), "{error}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn collision_methods_use_snake_case() {
        let method: CollisionMethod = serde_json::from_str("\"decomposed\"").unwrap();
        assert_eq!(method, CollisionMethod::Decomposed);
        assert_eq!(serde_json::to_string(&CollisionMethod::Box).unwrap(), "\"box\"");
        assert_eq!(parse_method(Some(&serde_json::json!("convex")), CollisionMethod::Box), CollisionMethod::Convex);
        assert_eq!(parse_method(None, CollisionMethod::Box), CollisionMethod::Box);
    }
}
