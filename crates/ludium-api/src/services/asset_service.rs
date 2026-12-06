use crate::AppState;
use chrono::Utc;
use ludium_core::{
    domain::{
        asset::{Asset, AssetCategory, AssetSource, AssetStatus, AssetType},
        asset_version::{AssetVersion, Provenance, VersionSource},
        health::AssetHealthReport,
        job::Job,
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetVersionRepository, HealthReportRepository, ProjectRepository,
        ProvenanceRepository,
    },
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use uuid::Uuid;


pub async fn list_assets(
    state: &AppState,
    project_id: Uuid,
    _filters: Option<()>,
) -> Result<Vec<Asset>> {
    AssetRepository::list_for_project(state.storage.as_ref(), project_id).await
}

pub async fn get_asset(state: &AppState, id: Uuid) -> Result<Option<Asset>> {
    AssetRepository::get(state.storage.as_ref(), id).await
}

pub async fn create_asset(
    state: &AppState,
    project_id: Uuid,
    name: String,
    asset_type: AssetType,
    category: AssetCategory,
) -> Result<Asset> {
    let asset = Asset {
        id: Uuid::new_v4(),
        project_id,
        name,
        asset_type,
        category,
        status: AssetStatus::Planned,
        source: AssetSource::AiPlanned,
        reusable: false,
        style: "".into(),
        current_version_id: None,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    };
    AssetRepository::save(state.storage.as_ref(), &asset).await?;
    Ok(asset)
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct UpdateAssetRequest {
    pub name: Option<String>,
    pub asset_type: Option<AssetType>,
    pub category: Option<AssetCategory>,
    pub status: Option<AssetStatus>,
    pub source: Option<AssetSource>,
    pub reusable: Option<bool>,
    pub style: Option<String>,
}

pub async fn update_asset(state: &AppState, id: Uuid, req: UpdateAssetRequest) -> Result<Asset> {
    let mut asset = AssetRepository::get(state.storage.as_ref(), id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", id)))?;

    if let Some(n) = req.name {
        asset.name = n;
    }
    if let Some(at) = req.asset_type {
        asset.asset_type = at;
    }
    if let Some(c) = req.category {
        asset.category = c;
    }
    if let Some(s) = req.status {
        asset.status = s;
    }
    if let Some(src) = req.source {
        asset.source = src;
    }
    if let Some(r) = req.reusable {
        asset.reusable = r;
    }
    if let Some(st) = req.style {
        asset.style = st;
    }
    asset.updated_at = Utc::now();

    AssetRepository::save(state.storage.as_ref(), &asset).await?;
    Ok(asset)
}

pub async fn delete_asset(state: &AppState, id: Uuid) -> Result<()> {
    AssetRepository::delete(state.storage.as_ref(), id).await
}

pub async fn search_assets(
    state: &AppState,
    project_id: Uuid,
    query: String,
) -> Result<Vec<Asset>> {
    let all = AssetRepository::list_for_project(state.storage.as_ref(), project_id).await?;

    let q = query.to_lowercase();
    Ok(all
        .into_iter()
        .filter(|a| a.name.to_lowercase().contains(&q) || a.style.to_lowercase().contains(&q))
        .collect())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetVersionWithProvenance {
    pub version_id: Uuid,
    pub asset_id: Uuid,
    pub version_number: u32,
    pub file_path: String,
    pub file_format: String,
    pub source: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub worker: Option<String>,
    pub prompt: Option<String>,
    pub seed: Option<i64>,
    pub triangle_count: Option<u64>,
    pub vertex_count: Option<u64>,
    pub version: AssetVersion,
    pub provenance: Option<Provenance>,
    /// Score of the version's latest Asset Doctor inspection
    #[serde(default)]
    pub health_score: Option<u32>,
}

pub async fn list_asset_versions(
    state: &AppState,
    asset_id: Uuid,
) -> Result<Vec<AssetVersionWithProvenance>> {
    let versions =
        AssetVersionRepository::list_for_asset(state.storage.as_ref(), asset_id).await?;
    // One query for all provenance records instead of one per version
    let mut provenance =
        ProvenanceRepository::list_for_asset(state.storage.as_ref(), asset_id).await?;
    let mut result = Vec::with_capacity(versions.len());
    for v in versions {
        let prov = provenance.remove(&v.id);
        let health_score =
            HealthReportRepository::latest_health_report(state.storage.as_ref(), v.id)
                .await?
                .map(|r| r.overall_score);
        let worker = prov.as_ref().map(|p| p.generator.clone());
        let prompt = prov.as_ref().map(|p| p.prompt.clone());
        let seed = prov.as_ref().and_then(|p| p.seed);
        result.push(AssetVersionWithProvenance {
            version_id: v.id,
            asset_id: v.asset_id,
            version_number: v.version_number,
            file_path: v.file_path.clone(),
            file_format: v.file_format.clone(),
            source: v.source.to_string(),
            created_at: v.created_at,
            worker,
            prompt,
            seed,
            triangle_count: None,
            vertex_count: None,
            version: v,
            provenance: prov,
            health_score,
        });
    }
    Ok(result)
}

pub async fn add_asset_version(
    state: &AppState,
    asset_id: Uuid,
    source: VersionSource,
    file_path: String,
    file_format: String,
    provenance_data: Option<Provenance>,
) -> Result<AssetVersion> {
    let version = AssetVersion {
        id: Uuid::new_v4(),
        asset_id,
        version_number: 0,
        source,
        file_path,
        file_format,
        created_at: Utc::now(),
    };
    state.storage.append_asset_version(version, provenance_data, None, None).await
}

/// Records `output` (made from `parent` by a processing step such as repair or decimation) as
/// the asset's new current version, so every step can be inspected and undone (PRD §22, §28).
///
/// The new version inherits the parent's provenance (generator, model, seed, prompt, references)
/// with `step` appended to its processing pipeline; `details` and the parent id are kept under
/// `generation_parameters.processing_steps`.
pub async fn record_processing_step(
    state: &AppState,
    parent: &AssetVersion,
    output: &Path,
    step: String,
    details: serde_json::Value,
) -> Result<AssetVersion> {
    let (version, provenance) = processing_version(state, parent, output, step, details).await?;
    state.storage.append_asset_version(version, Some(provenance), None, None).await
}

/// Stores the optimization and its inspection only if the version used as input is still current.
pub async fn record_optimization(
    state: &AppState,
    parent: &AssetVersion,
    output: &Path,
    step: String,
    details: serde_json::Value,
    health: &mut AssetHealthReport,
) -> Result<AssetVersion> {
    let (version, provenance) = processing_version(state, parent, output, step, details).await?;
    state.storage.append_asset_version(version, Some(provenance), Some(health), Some(parent.id)).await
}

async fn processing_version(
    state: &AppState,
    parent: &AssetVersion,
    output: &Path,
    step: String,
    details: serde_json::Value,
) -> Result<(AssetVersion, Provenance)> {
    let mut prov = ProvenanceRepository::get_for_version(state.storage.as_ref(), parent.id)
        .await?
        .unwrap_or_else(|| Provenance {
            id: Uuid::nil(),
            version_id: Uuid::nil(),
            generator: "external".into(),
            model: String::new(),
            model_version: String::new(),
            seed: None,
            prompt: String::new(),
            asset_spec_version: 0,
            reference_images: vec![],
            generation_parameters: serde_json::json!({}),
            processing_pipeline: vec![],
            created_at: Utc::now(),
        });
    prov.processing_pipeline.push(step.clone());
    if !prov.generation_parameters.is_object() {
        prov.generation_parameters = serde_json::json!({});
    }
    let entry = serde_json::json!({
        "step": step,
        "parent_version_id": parent.id.to_string(),
        "parent_version_number": parent.version_number,
        "details": details,
    });
    match prov.generation_parameters.get_mut("processing_steps") {
        Some(serde_json::Value::Array(steps)) => steps.push(entry),
        _ => prov.generation_parameters["processing_steps"] = serde_json::json!([entry]),
    }
    let format = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_else(|| parent.file_format.clone());
    let version = AssetVersion {
        id: Uuid::new_v4(),
        asset_id: parent.asset_id,
        version_number: 0,
        source: VersionSource::Optimized,
        file_path: output.to_string_lossy().into_owned(),
        file_format: format,
        created_at: Utc::now(),
    };
    Ok((version, prov))
}

/// Makes an earlier (or later) version the asset's current one, e.g. to restore a previous model.
pub async fn set_current_version(state: &AppState, asset_id: Uuid, version_id: Uuid) -> Result<Asset> {
    let mut asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", asset_id)))?;
    let version = AssetVersionRepository::get(state.storage.as_ref(), version_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Version {} not found", version_id)))?;
    if version.asset_id != asset_id {
        return Err(LudiumError::ValidationError(format!(
            "Version {} belongs to another asset",
            version_id
        )));
    }
    if !Path::new(&version.file_path).is_file() {
        return Err(LudiumError::NotFound(format!(
            "File of version {} is missing: {}",
            version.version_number, version.file_path
        )));
    }
    asset.current_version_id = Some(version_id);
    asset.updated_at = Utc::now();
    AssetRepository::save(state.storage.as_ref(), &asset).await?;
    Ok(asset)
}

/// Variations of an existing asset.
///
/// Not implemented yet: a variation needs a real generation run (reference image -> 3D worker ->
/// downloaded file -> new version). Until the job runner exists this returns an error instead of
/// recording a version whose file was never produced.
pub async fn create_asset_variation(
    state: &AppState,
    asset_id: Uuid,
    _prompt: String,
    _seed: Option<i64>,
    _worker: Option<String>,
) -> Result<Job> {
    AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", asset_id)))?;

    Err(LudiumError::InvalidState(
        "Asset variations are not implemented yet. Generate a new version from a reference image instead."
            .into(),
    ))
}

fn infer_category_from_path_and_name(path: &Path) -> (AssetType, AssetCategory) {
    let path_str = path.to_string_lossy().to_lowercase();
    if path_str.contains("char")
        || path_str.contains("hero")
        || path_str.contains("npc")
        || path_str.contains("enemy")
    {
        (AssetType::Character, AssetCategory::Characters)
    } else if path_str.contains("weapon")
        || path_str.contains("sword")
        || path_str.contains("gun")
        || path_str.contains("shield")
        || path_str.contains("bow")
    {
        (AssetType::Weapon, AssetCategory::Weapons)
    } else if path_str.contains("building")
        || path_str.contains("house")
        || path_str.contains("tower")
        || path_str.contains("wall")
    {
        (AssetType::Building, AssetCategory::Buildings)
    } else if path_str.contains("vehicle")
        || path_str.contains("cart")
        || path_str.contains("ship")
        || path_str.contains("car")
    {
        (AssetType::Vehicle, AssetCategory::Vehicles)
    } else if path_str.contains("env")
        || path_str.contains("tree")
        || path_str.contains("rock")
        || path_str.contains("terrain")
    {
        (AssetType::Environment, AssetCategory::Environment)
    } else {
        (AssetType::Prop, AssetCategory::Props)
    }
}

pub async fn scan_and_import_project_assets(
    state: &AppState,
    project_id: Uuid,
    search_dir: Option<PathBuf>,
) -> Result<Vec<Asset>> {
    let project = ProjectRepository::get(state.storage.as_ref(), project_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Project {} not found", project_id)))?;

    let root_scan_dir = search_dir
        .or_else(|| project.assets_path.clone())
        .or_else(|| project.project_path.as_ref().map(|p| p.join("assets")))
        .unwrap_or_else(|| {
            PathBuf::from("projects")
                .join(project_id.to_string())
                .join("assets")
        });

    if !root_scan_dir.exists() {
        return Ok(Vec::new());
    }

    let existing_assets =
        AssetRepository::list_for_project(state.storage.as_ref(), project_id).await?;
    let mut existing_names: std::collections::HashSet<String> = existing_assets
        .iter()
        .map(|a| a.name.to_lowercase())
        .collect();

    let mut imported = Vec::new();
    let mut stack = vec![root_scan_dir];

    while let Some(current_dir) = stack.pop() {
        let mut entries = match tokio::fs::read_dir(&current_dir).await {
            Ok(e) => e,
            Err(_) => continue,
        };

        while let Ok(Some(entry)) = entries.next_entry().await {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_lowercase();
                if ["glb", "gltf", "fbx", "obj"].contains(&ext.as_str()) {
                    let stem = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("ImportedModel");
                    let clean_name = stem.replace(['_', '-'], " ");
                    let title_name = clean_name
                        .split_whitespace()
                        .map(|w| {
                            let mut c = w.chars();
                            match c.next() {
                                None => String::new(),
                                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ");

                    let name_key = title_name.to_lowercase();
                    if !existing_names.contains(&name_key) {
                        let (asset_type, category) = infer_category_from_path_and_name(&p);
                        let asset_id = Uuid::new_v4();
                        let version_id = Uuid::new_v4();
                        let now = Utc::now();

                        let asset = Asset {
                            id: asset_id,
                            project_id,
                            name: title_name,
                            asset_type,
                            category,
                            status: AssetStatus::Approved,
                            source: AssetSource::Imported,
                            reusable: true,
                            style: "Original Project Asset".into(),
                            current_version_id: Some(version_id),
                            created_at: now,
                            updated_at: now,
                        };
                        AssetRepository::save(state.storage.as_ref(), &asset).await?;

                        let version = AssetVersion {
                            id: version_id,
                            asset_id,
                            version_number: 1,
                            source: VersionSource::Generated,
                            file_path: p.to_string_lossy().into_owned(),
                            file_format: ext,
                            created_at: now,
                        };
                        AssetVersionRepository::create_version(state.storage.as_ref(), &version)
                            .await?;

                        imported.push(asset);
                        existing_names.insert(name_key);
                    }
                }
            }
        }
    }

    Ok(imported)
}

#[cfg(test)]

mod tests {
    use super::*;
    use ludium_core::{
        domain::project::{CreateProjectRequest, GameEngine, ProjectStage},
        storage::{repository::ProjectRepository, sqlite::SqliteStorage},
    };
    use std::sync::Arc;

    #[tokio::test]
    async fn test_asset_service_workflow() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "Asset Test Proj".into(),
                description: "Test".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        let asset = create_asset(
            &state,
            project.id,
            "Ancient Column".into(),
            AssetType::Prop,
            AssetCategory::Buildings,
        )
        .await
        .unwrap();

        assert_eq!(asset.name, "Ancient Column");
        assert_eq!(asset.status, AssetStatus::Planned);

        let list = list_assets(&state, project.id, None).await.unwrap();
        assert_eq!(list.len(), 1);

        let fetched = get_asset(&state, asset.id).await.unwrap().unwrap();
        assert_eq!(fetched.id, asset.id);

        let updated = update_asset(
            &state,
            asset.id,
            UpdateAssetRequest {
                name: Some("Corinthian Column".into()),
                status: Some(AssetStatus::Generated),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(updated.name, "Corinthian Column");
        assert_eq!(updated.status, AssetStatus::Generated);

        let searched = search_assets(&state, project.id, "Corinthian".into())
            .await
            .unwrap();
        assert_eq!(searched.len(), 1);

        delete_asset(&state, asset.id).await.unwrap();
        let empty_list = list_assets(&state, project.id, None).await.unwrap();
        assert!(empty_list.is_empty());

        // Test Asset Versions and Variation
        let new_asset = create_asset(
            &state,
            project.id,
            "Imperial Shield".into(),
            AssetType::Weapon,
            AssetCategory::Weapons,
        )
        .await
        .unwrap();

        let v1 = add_asset_version(
            &state,
            new_asset.id,
            VersionSource::Generated,
            "path/to/shield_v1.glb".into(),
            "glb".into(),
            Some(Provenance {
                id: Uuid::new_v4(),
                version_id: Uuid::new_v4(),
                generator: "trellis".into(),
                model: "microsoft/TRELLIS-image-large".into(),
                model_version: "v1".into(),
                seed: Some(101),
                prompt: "Imperial Roman Shield with eagle insignia".into(),
                asset_spec_version: 1,
                reference_images: vec![],
                generation_parameters: serde_json::json!({}),
                processing_pipeline: vec!["gen".into()],
                created_at: Utc::now(),
            }),
        )
        .await
        .unwrap();
        assert_eq!(v1.version_number, 1);

        let versions = list_asset_versions(&state, new_asset.id).await.unwrap();
        assert_eq!(versions.len(), 1);
        assert_eq!(versions[0].provenance.as_ref().unwrap().seed, Some(101));

        // Variations are not implemented yet: must fail without recording a phantom version
        let variation = create_asset_variation(
            &state,
            new_asset.id,
            "Imperial Shield with gold rim variation".into(),
            Some(202),
            Some("trellis".into()),
        )
        .await;
        assert!(variation.is_err());

        let versions_after_var = list_asset_versions(&state, new_asset.id).await.unwrap();
        assert_eq!(versions_after_var.len(), 1);

        // Test Scanner
        let temp_dir = std::env::temp_dir().join(format!("ludium_scan_test_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&temp_dir).await.unwrap();
        tokio::fs::write(temp_dir.join("centurion_armor.glb"), b"glTF dummy").await.unwrap();
        tokio::fs::write(temp_dir.join("roman_temple.obj"), b"v 0 0 0").await.unwrap();

        let scanned = scan_and_import_project_assets(&state, project.id, Some(temp_dir.clone()))
            .await
            .unwrap();
        assert_eq!(scanned.len(), 2);
        assert!(scanned.iter().any(|a| a.name.contains("Centurion Armor")));
        assert!(scanned.iter().any(|a| a.name.contains("Roman Temple")));

        // Re-scanning should detect duplicates and return 0 new assets
        let rescan = scan_and_import_project_assets(&state, project.id, Some(temp_dir.clone()))
            .await
            .unwrap();
        assert_eq!(rescan.len(), 0);

        let _ = tokio::fs::remove_dir_all(&temp_dir).await;
    }
}

