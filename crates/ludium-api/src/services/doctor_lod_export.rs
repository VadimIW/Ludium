use super::{
    ExportAssetResult, collision, export_model_file, extension_of, read_glb_json,
    require_model_file,
};
use crate::AppState;
use ludium_core::{
    domain::{asset::Asset, project::GameEngine},
    error::{LudiumError, Result},
    storage::repository::{AssetVersionRepository, LodRepository},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedLod {
    pub level: u32,
    pub ratio: f32,
    pub face_count: u64,
    pub vertex_count: u64,
    pub file: String,
}

#[derive(Default)]
struct TextureAssets {
    files: BTreeMap<u64, String>,
    materials: Vec<Value>,
}

/// FBX does not carry every glTF PBR binding. Save the original embedded images with
/// their channel mappings so an FBX consumer can recreate the material.
fn export_texture_assets(source: PathBuf, stage: PathBuf) -> Result<TextureAssets> {
    let mut assets = TextureAssets::default();
    if extension_of(&source) != "glb" {
        return Ok(assets);
    }
    let Some(document) = read_glb_json(&source) else {
        return Err(LudiumError::Parse(
            "Could not read the LOD0 GLB material data".into(),
        ));
    };
    let Some(materials) = document.get("materials").and_then(Value::as_array) else {
        return Ok(assets);
    };
    let mut reader = File::open(source)?;
    reader.seek(SeekFrom::Start(12))?;
    let json_length = read_glb_u32(&mut reader)?;
    let binary_header = 20 + json_length;
    reader.seek(SeekFrom::Start(binary_header))?;
    let binary_length = read_glb_u32(&mut reader)?;
    let bin_start = binary_header + 8;
    let mut header = [0; 4];
    reader.read_exact(&mut header)?;
    if &header != b"BIN\0" || bin_start + binary_length > reader.metadata()?.len() {
        return Err(LudiumError::Parse(
            "The LOD0 GLB has an invalid binary chunk".into(),
        ));
    }
    let bindings = [
        (
            "base_color",
            "/pbrMetallicRoughness/baseColorTexture/index",
            None,
        ),
        ("normal", "/normalTexture/index", None),
        ("ambient_occlusion", "/occlusionTexture/index", Some("R")),
        (
            "roughness",
            "/pbrMetallicRoughness/metallicRoughnessTexture/index",
            Some("G"),
        ),
        (
            "metallic",
            "/pbrMetallicRoughness/metallicRoughnessTexture/index",
            Some("B"),
        ),
        ("emissive", "/emissiveTexture/index", None),
    ];
    for (index, material) in materials.iter().enumerate() {
        let mut maps = BTreeMap::new();
        for (name, pointer, channel) in bindings {
            let Some(texture) = material.pointer(pointer).and_then(Value::as_u64) else {
                continue;
            };
            let Some(image_index) = document["textures"][texture as usize]["source"].as_u64()
            else {
                continue;
            };
            let image = &document["images"][image_index as usize];
            let extension = match image["mimeType"].as_str() {
                Some("image/png") => "png",
                Some("image/jpeg") => "jpg",
                _ => continue,
            };
            if let std::collections::btree_map::Entry::Vacant(slot) =
                assets.files.entry(image_index)
            {
                let view_index = image["bufferView"].as_u64().ok_or_else(|| {
                    LudiumError::Parse("An embedded GLB image has no buffer view".into())
                })?;
                let view = &document["bufferViews"][view_index as usize];
                let start = view["byteOffset"].as_u64().unwrap_or(0);
                let size = view["byteLength"].as_u64().unwrap_or(0);
                if view["buffer"].as_u64() != Some(0)
                    || size == 0
                    || start
                        .checked_add(size)
                        .is_none_or(|end| end > binary_length)
                {
                    return Err(LudiumError::Parse(
                        "A GLB texture buffer view is out of bounds".into(),
                    ));
                }
                let relative = format!("textures/image-{image_index}.{extension}");
                std::fs::create_dir_all(stage.join("textures"))?;
                reader.seek(SeekFrom::Start(bin_start + start))?;
                let mut file = File::create(stage.join(&relative))?;
                if std::io::copy(&mut (&mut reader).take(size), &mut file)? != size {
                    return Err(LudiumError::Parse(
                        "A GLB texture ended unexpectedly".into(),
                    ));
                }
                slot.insert(relative);
            }
            maps.insert(
                name,
                json!({ "file": assets.files[&image_index], "channel": channel }),
            );
        }
        if !maps.is_empty() {
            assets
                .materials
                .push(json!({ "index": index, "name": material["name"], "maps": maps }));
        }
    }
    Ok(assets)
}

fn read_glb_u32(reader: &mut File) -> Result<u64> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes).into())
}

/// Exports the stored levels of one version as a single portable bundle. A new complete
/// folder is published on success so a failed conversion or retry cannot mix two sets.
pub(super) async fn export_lods(
    state: &AppState,
    asset: &Asset,
    engine: GameEngine,
    format: &str,
    destination: &Path,
    name: &str,
) -> Result<ExportAssetResult> {
    if !matches!(format, "glb" | "fbx") {
        return Err(LudiumError::ValidationError(
            "LOD bundles support GLB or FBX".into(),
        ));
    }
    let version = match asset.current_version_id {
        Some(id) => AssetVersionRepository::get(state.storage.as_ref(), id).await?,
        None => None,
    }
    .filter(|version| version.asset_id == asset.id)
    .ok_or_else(|| {
        LudiumError::InvalidState("Select a model version before exporting LODs".into())
    })?;

    let levels = LodRepository::list_lods(state.storage.as_ref(), version.id).await?;
    if levels.is_empty() {
        return Err(LudiumError::InvalidState(
            "Generate LODs for the current version before exporting them".into(),
        ));
    }
    for (index, lod) in levels.iter().enumerate() {
        if lod.level as usize != index {
            return Err(LudiumError::InvalidState(
                "The stored LOD set is incomplete. Regenerate it before exporting".into(),
            ));
        }
        require_model_file(asset.id, Path::new(&lod.file_path))?;
    }
    let exported_lods: Vec<_> = levels
        .iter()
        .map(|lod| ExportedLod {
            level: lod.level,
            ratio: lod.ratio,
            face_count: lod.face_count,
            vertex_count: lod.vertex_count,
            file: format!("{name}_LOD{}.{format}", lod.level),
        })
        .collect();

    let token = Uuid::new_v4().simple().to_string();
    let bundle = destination.join(format!(
        "{name}_v{}_lods_{}",
        version.version_number,
        &token[..8]
    ));
    let stage = destination.join(format!(".ludium-{token}"));
    let manifest_name = "lods.json";
    let stored_collision = collision::collision_for_export(state, asset.id, version.id).await;
    tokio::fs::create_dir_all(destination).await?;
    tokio::fs::create_dir(&stage).await?;
    let written: Result<(TextureAssets, Option<collision::ExportedCollision>)> = async {
        let mut exported_collision = None;
        for (lod, export) in levels.iter().zip(&exported_lods) {
            if lod.level == 0 {
                // Engines read collision from the base mesh, so it travels with LOD0.
                exported_collision = collision::write_model(
                    state,
                    Path::new(&lod.file_path),
                    &stage,
                    &export.file,
                    stored_collision.as_ref(),
                    engine,
                    format,
                    name,
                    &format!("{name}_collision.{format}"),
                )
                .await?;
            } else {
                export_model_file(state, Path::new(&lod.file_path), &stage.join(&export.file))
                    .await?;
            }
        }
        let textures = if format == "fbx" {
            let lod0 = PathBuf::from(&levels[0].file_path);
            let texture_stage = stage.clone();
            tokio::task::spawn_blocking(move || export_texture_assets(lod0, texture_stage))
                .await
                .map_err(|error| {
                    LudiumError::Io(format!("Exporting texture files failed: {error}"))
                })??
        } else {
            TextureAssets::default()
        };
        let manifest = json!({
            "asset_id": asset.id,
            "asset_name": asset.name,
            "version_id": version.id,
            "version_number": version.version_number,
            "engine": engine,
            "format": format,
            "lods": exported_lods,
            "materials": textures.materials,
            "collision": exported_collision,
        });
        let manifest = serde_json::to_string_pretty(&manifest)
            .map_err(|error| LudiumError::Parse(error.to_string()))?;
        tokio::fs::write(stage.join(manifest_name), manifest).await?;
        tokio::fs::rename(&stage, &bundle).await?;
        Ok((textures, exported_collision))
    }
    .await;
    let (textures, exported_collision) = match written {
        Ok(written) => written,
        Err(error) => {
            // Only a unique staging directory created by this call is eligible for cleanup.
            if let (Ok(parent), Ok(staged)) = (destination.canonicalize(), stage.canonicalize())
                && staged.parent() == Some(parent.as_path())
                && staged.file_name() == stage.file_name()
            {
                let _ = tokio::fs::remove_dir_all(staged).await;
            }
            return Err(error);
        }
    };
    state
        .storage
        .mark_version_exported(asset.id, version.id)
        .await?;

    let files = exported_lods
        .iter()
        .map(|lod| lod.file.clone())
        .chain(exported_collision.as_ref().and_then(|c| c.file.clone()))
        .collect();
    Ok(ExportAssetResult {
        asset_id: asset.id,
        status: "Exported".into(),
        target_path: bundle
            .join(&exported_lods[0].file)
            .to_string_lossy()
            .into_owned(),
        metadata_path: Some(bundle.join(manifest_name).to_string_lossy().into_owned()),
        engine: engine.to_string(),
        format: format.into(),
        message: format!(
            "Exported {} LOD files for '{}'",
            exported_lods.len(),
            asset.name
        ),
        source_file: version.file_path,
        destination_dir: bundle.to_string_lossy().into_owned(),
        exported_files: files,
        metadata_created: vec![manifest_name.into()],
        exported_lods,
        exported_textures: textures.files.into_values().collect(),
        collision: exported_collision,
    })
}
