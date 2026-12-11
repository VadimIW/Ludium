use super::{
    BLENDER_REQUIRED_HINT, ModelSource, analyze_model, find_blender_binary_with_state,
    processing_output, require_model_file, run_blender_script,
};
use crate::{AppState, services::asset_service};
use ludium_core::{
    domain::{
        asset_spec::DimensionsSpec, asset_version::AssetVersion, health::AssetHealthReport,
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, AssetSpecRepository, AssetVersionRepository, ProvenanceRepository,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{ffi::OsStr, path::PathBuf};
use uuid::Uuid;

#[path = "doctor_texture.rs"]
mod texture;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum MeshOptimization {
    Retopology {
        target_triangles: Option<u32>,
    },
    Bake {
        source_version_id: Option<Uuid>,
        resolution: Option<u32>,
    },
    ResizeTextures {
        max_size: Option<u32>,
    },
    TextureWithFlux {
        prompt: Option<String>,
        reference_id: Option<Uuid>,
        resolution: Option<u32>,
        seed: Option<u32>,
    },
    /// Uniform scale about the pivot so one axis matches the spec's real-world dimensions.
    ScaleToSpec {
        axis: Option<ScaleAxis>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleAxis {
    Height,
    Width,
    Depth,
}

impl ScaleAxis {
    fn as_str(self) -> &'static str {
        match self {
            Self::Height => "height",
            Self::Width => "width",
            Self::Depth => "depth",
        }
    }
}

/// The axis and size in meters a model is scaled to: the requested axis, or the first of
/// height, width and depth that the spec sets. Height is the most reliable for generated
/// models because their footprint often includes a base or loose parts.
pub fn scale_target(dims: Option<&DimensionsSpec>, axis: Option<ScaleAxis>) -> Result<(ScaleAxis, f32)> {
    let value = |axis: ScaleAxis| {
        dims.and_then(|d| match axis {
            ScaleAxis::Height => d.height_m,
            ScaleAxis::Width => d.width_m,
            ScaleAxis::Depth => d.depth_m,
        })
        .filter(|v| v.is_finite() && *v > 0.0)
    };
    let (axis, meters) = match axis {
        Some(axis) => value(axis).map(|v| (axis, v)).ok_or_else(|| {
            LudiumError::ValidationError(format!(
                "The asset spec has no {} to scale to. Add it in the spec's real-world dimensions",
                axis.as_str()
            ))
        })?,
        None => [ScaleAxis::Height, ScaleAxis::Width, ScaleAxis::Depth]
            .into_iter()
            .find_map(|axis| value(axis).map(|v| (axis, v)))
            .ok_or_else(|| {
                LudiumError::ValidationError(
                    "Set the real-world height, width or depth in the asset spec before scaling".into(),
                )
            })?,
    };
    if !(0.001..=10_000.0).contains(&meters) {
        return Err(LudiumError::ValidationError(
            "Spec dimensions must be between 0.001 and 10000 meters".into(),
        ));
    }
    Ok((axis, meters))
}

#[derive(Debug, Serialize)]
pub struct MeshOptimizationResult {
    pub operation: &'static str,
    pub version_id: Uuid,
    pub file_path: PathBuf,
    pub changed: bool,
    pub health: AssetHealthReport,
    pub details: Value,
}

async fn load_version(state: &AppState, asset_id: Uuid, version_id: Uuid) -> Result<AssetVersion> {
    AssetVersionRepository::get(state.storage.as_ref(), version_id)
        .await?
        .filter(|v| v.asset_id == asset_id)
        .ok_or_else(|| {
            LudiumError::NotFound(format!("Asset {asset_id} has no version {version_id}"))
        })
}

async fn default_bake_source(state: &AppState, target: &AssetVersion) -> Result<Uuid> {
    ProvenanceRepository::get_for_version(state.storage.as_ref(), target.id)
        .await?
        .and_then(|prov| {
            let steps = prov
                .generation_parameters
                .get("processing_steps")?
                .as_array()?;
            // After a bake or resize, keep projecting from the same high-poly version.
            for entry in steps.iter().rev() {
                let Some(step) = entry.get("step").and_then(Value::as_str) else {
                    continue;
                };
                let id = if step == "doctor.bake" {
                    entry.pointer("/details/source_version_id")
                } else if step == "doctor.retopology" || step.starts_with("doctor.decimate:") {
                    entry.get("parent_version_id")
                } else {
                    continue;
                };
                if let Some(id) = id
                    .and_then(Value::as_str)
                    .and_then(|id| Uuid::parse_str(id).ok())
                {
                    return Some(id);
                }
            }
            None
        })
        .ok_or_else(|| {
            LudiumError::ValidationError(
                "Choose a high-poly source version, or run retopology or decimation first".into(),
            )
        })
}

/// Read a registered source version, process a fresh GLB, inspect it, and register it only
/// after both worker steps have succeeded. Source files are never written by the worker.
pub async fn optimize_mesh(
    state: &AppState,
    asset_id: Uuid,
    operation: MeshOptimization,
) -> Result<MeshOptimizationResult> {
    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let version_id = asset.current_version_id.ok_or_else(|| {
        LudiumError::InvalidState("Import or generate a model before optimizing it".into())
    })?;
    let parent = load_version(state, asset_id, version_id).await?;
    let source = ModelSource {
        path: PathBuf::from(&parent.file_path),
        version: Some(parent.clone()),
    };
    require_model_file(asset_id, &source.path)?;
    let spec = AssetSpecRepository::get_for_asset(state.storage.as_ref(), asset_id).await?;

    let mut paint = None;
    let mut scale = None;
    let (name, size, bake_source) = match operation {
        MeshOptimization::ScaleToSpec { axis } => {
            scale = Some(scale_target(spec.as_ref().and_then(|s| s.dimensions.as_ref()), axis)?);
            ("scale_to_spec", 0, None)
        }
        MeshOptimization::TextureWithFlux { prompt, reference_id, resolution, seed } => {
            let size = resolution.unwrap_or(1024);
            if !matches!(size, 512 | 1024) {
                return Err(LudiumError::ValidationError("FLUX texture size must be 512 or 1024 px".into()));
            }
            if super::extension_of(&source.path) != "glb" {
                return Err(LudiumError::ValidationError("Select a static GLB version to texture".into()));
            }
            paint = Some(texture::PaintRequest::resolve(state, &asset, spec.as_ref(), prompt, reference_id, seed).await?);
            ("texture_with_flux", size, None)
        }
        MeshOptimization::Retopology { target_triangles } => {
            let size = target_triangles
                .or_else(|| spec.as_ref().and_then(|s| s.geometry.max_triangles))
                .unwrap_or(4_000);
            if !(32..=200_000).contains(&size) {
                return Err(LudiumError::ValidationError(
                    "Target triangles must be between 32 and 200000".into(),
                ));
            }
            ("retopology", size, None)
        }
        MeshOptimization::Bake {
            source_version_id,
            resolution,
        } => {
            let size = resolution
                .or_else(|| spec.as_ref().map(|s| s.textures.resolution))
                .unwrap_or(1_024);
            if !(64..=4_096).contains(&size) || !size.is_power_of_two() {
                return Err(LudiumError::ValidationError(
                    "Bake resolution must be a power of two from 64 to 4096".into(),
                ));
            }
            let source_id = match source_version_id {
                Some(id) => id,
                None => default_bake_source(state, &parent).await?,
            };
            if source_id == parent.id {
                return Err(LudiumError::ValidationError(
                    "Choose a high-poly version different from the current target version".into(),
                ));
            }
            let high = load_version(state, asset_id, source_id).await?;
            require_model_file(asset_id, high.file_path.as_ref())?;
            ("bake", size, Some(high))
        }
        MeshOptimization::ResizeTextures { max_size } => {
            let size = max_size
                .or_else(|| spec.as_ref().map(|s| s.textures.resolution))
                .unwrap_or(512);
            if !(4..=8_192).contains(&size) {
                return Err(LudiumError::ValidationError(
                    "Maximum texture size must be between 4 and 8192".into(),
                ));
            }
            ("resize_textures", size, None)
        }
    };

    let blender = find_blender_binary_with_state(state).await.ok_or_else(|| {
        LudiumError::ValidationError(format!(
            "Mesh optimization requires Blender. {BLENDER_REQUIRED_HINT}"
        ))
    })?;
    let output = processing_output(state, asset_id, &source, name, "glb").await?;
    let size_arg = size.to_string();
    let mut args: Vec<&OsStr> = vec![
        name.as_ref(),
        "--input".as_ref(),
        source.path.as_os_str(),
        "--output".as_ref(),
        output.as_os_str(),
    ];
    let target_arg = scale.map(|(_, meters)| meters.to_string()).unwrap_or_default();
    if let Some((axis, _)) = scale {
        args.extend([
            OsStr::new("--axis"),
            OsStr::new(axis.as_str()),
            OsStr::new("--target-m"),
            OsStr::new(&target_arg),
        ]);
    } else {
        args.extend([OsStr::new("--size"), OsStr::new(&size_arg)]);
    }
    if let Some(high) = &bake_source {
        args.extend([OsStr::new("--source"), OsStr::new(&high.file_path)]);
    }

    let result: Result<MeshOptimizationResult> = async {
        let mut details = if let Some(request) = paint {
            request.run(state, &blender, &source.path, &output, size).await?
        } else {
            run_blender_script(&blender, "optimize.py", "OPTIMIZE", &args).await?
        };
        if let Some(high) = &bake_source {
            details["source_version_id"] = Value::String(high.id.to_string());
        }
        let changed = details
            .get("changed")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if !changed {
            let report = super::inspect_asset(state, asset_id, Some(source.path.clone())).await?;
            return Ok(MeshOptimizationResult {
                operation: name,
                version_id: parent.id,
                file_path: source.path.clone(),
                changed,
                health: report,
                details,
            });
        }
        require_model_file(asset_id, &output)?;
        let mut report = analyze_model(state, asset_id, &output).await?;
        let version = asset_service::record_optimization(
            state,
            &parent,
            &output,
            format!("doctor.{name}"),
            details.clone(),
            &mut report,
        )
        .await?;
        Ok(MeshOptimizationResult {
            operation: name,
            version_id: version.id,
            file_path: output.clone(),
            changed,
            health: report,
            details,
        })
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&output).await;
        if name == "retopology" {
            let _ = tokio::fs::remove_file(output.with_extension("blend")).await;
        }
    }
    result
}

#[cfg(test)]
mod scale_tests {
    use super::*;

    fn dims(height: Option<f32>, width: Option<f32>, depth: Option<f32>) -> DimensionsSpec {
        DimensionsSpec { height_m: height, width_m: width, depth_m: depth }
    }

    #[test]
    fn height_is_preferred_then_width_then_depth() {
        let all = dims(Some(1.8), Some(0.6), Some(0.4));
        assert_eq!(scale_target(Some(&all), None).unwrap(), (ScaleAxis::Height, 1.8));
        assert_eq!(scale_target(Some(&dims(None, Some(0.6), Some(0.4))), None).unwrap(), (ScaleAxis::Width, 0.6));
        assert_eq!(scale_target(Some(&all), Some(ScaleAxis::Depth)).unwrap(), (ScaleAxis::Depth, 0.4));
    }

    #[test]
    fn missing_or_invalid_dimensions_are_rejected() {
        assert!(scale_target(None, None).is_err());
        assert!(scale_target(Some(&dims(None, None, None)), None).is_err());
        assert!(scale_target(Some(&dims(Some(0.0), Some(f32::NAN), None)), None).is_err());
        assert!(scale_target(Some(&dims(Some(1.0), None, None)), Some(ScaleAxis::Width)).is_err());
        assert!(scale_target(Some(&dims(Some(20_000.0), None, None)), None).is_err());
    }

    #[test]
    fn scale_operation_parses_from_tool_input() {
        let operation: MeshOptimization =
            serde_json::from_value(serde_json::json!({"operation": "scale_to_spec", "axis": "width"})).unwrap();
        assert!(matches!(operation, MeshOptimization::ScaleToSpec { axis: Some(ScaleAxis::Width) }));
        let operation: MeshOptimization =
            serde_json::from_value(serde_json::json!({"operation": "scale_to_spec"})).unwrap();
        assert!(matches!(operation, MeshOptimization::ScaleToSpec { axis: None }));
    }
}
