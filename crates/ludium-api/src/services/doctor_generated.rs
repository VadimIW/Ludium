use super::{
    ModelSource, analyze_model, metrics_from_report, processing_output, run_blender_script,
};
use crate::{AppState, services::asset_service};
use ludium_core::domain::{
    asset_spec::{AssetSpec, GeometryTarget},
    asset_version::AssetVersion,
    health::AssetHealthReport,
};
use ludium_core::error::{LudiumError, Result};
use std::{ffi::OsString, path::Path};

#[derive(Clone, Copy)]
pub(crate) struct GeneratedBudget {
    triangles: u32,
    height: Option<f32>,
}

/// Rebuild only raw generated solids oversized for their explicitly requested game budget.
pub(crate) fn generated_budget(
    spec: Option<&AssetSpec>,
    triangles: Option<u64>,
) -> Option<GeneratedBudget> {
    let spec = spec?;
    let budget = spec.geometry.max_triangles?;
    if !spec.geometry.manifold_preferred
        || matches!(spec.geometry.target, GeometryTarget::HighPoly)
        || budget < 64
        || triangles? <= u64::from(budget)
    {
        return None;
    }
    Some(GeneratedBudget {
        triangles: budget,
        height: spec.dimensions.as_ref().and_then(|d| d.height_m),
    })
}

pub(crate) async fn prepare_generated_mesh(
    state: &AppState,
    blender: &Path,
    parent: &AssetVersion,
    budget: GeneratedBudget,
) -> Result<AssetHealthReport> {
    let source = ModelSource {
        path: parent.file_path.clone().into(),
        version: Some(parent.clone()),
    };
    let output =
        processing_output(state, parent.asset_id, &source, "geometry_budget", "glb").await?;
    let mut unpublished = tempfile::TempPath::try_from_path(output.clone())?;
    let mut args: Vec<OsString> = vec![
        "geometry_budget".into(),
        "--input".into(),
        source.path.into_os_string(),
        "--output".into(),
        output.as_os_str().to_owned(),
        "--size".into(),
        budget.triangles.to_string().into(),
        "--prepare-game".into(),
    ];
    if let Some(height) = budget.height {
        args.extend(["--target-m".into(), height.to_string().into()]);
    }
    let args: Vec<_> = args.iter().map(OsString::as_os_str).collect();
    let details = run_blender_script(blender, "optimize.py", "OPTIMIZE", &args).await?;
    let mut report = analyze_model(state, parent.asset_id, &output).await?;
    let metrics = metrics_from_report(&report)?;
    let height_matches = budget.height.is_none_or(|meters| {
        metrics.dimensions.as_ref().is_some_and(|d| {
            (d.z - f64::from(meters)).abs() <= (f64::from(meters) * 0.0001).max(0.00001)
        })
    });
    if !metrics
        .triangle_count
        .is_some_and(|n| n > 0 && n <= u64::from(budget.triangles))
        || metrics.non_manifold_edges != Some(0)
        || metrics.boundary_edges != Some(0)
        || metrics.degenerate_faces != Some(0)
        || metrics.self_intersection_check_complete != Some(true)
        || metrics.self_intersections != Some(0)
        || metrics.has_uv != Some(true)
        || !height_matches
    {
        return Err(LudiumError::InvalidState(format!(
            "Exported mesh failed the budget or geometry check: {}",
            report.geometry.details
        )));
    }
    report.metrics["geometry_budget"] = details.clone();
    let step = format!(
        "doctor.geometry_budget: {} triangles, verified topology, UV unwrapped",
        metrics.triangle_count.unwrap_or_default()
    );
    let version =
        asset_service::record_optimization(state, parent, &output, step, details, &mut report)
            .await?;
    unpublished.disable_cleanup(true);
    report.version_id = version.id;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::domain::asset_spec::{
        DimensionsSpec, GenerationMode, GeometrySpec, TextureSpec, VisualSpec,
    };
    use uuid::Uuid;

    #[test]
    fn game_budget_requires_an_oversized_solid_and_respects_the_card() {
        let mut spec = AssetSpec {
            id: Uuid::nil(),
            asset_id: Uuid::nil(),
            description: String::new(),
            visual: VisualSpec {
                style: String::new(),
                references: vec![],
            },
            geometry: GeometrySpec {
                target: GeometryTarget::GameReady,
                max_triangles: Some(2500),
                manifold_preferred: true,
            },
            dimensions: Some(DimensionsSpec {
                height_m: Some(0.07),
                width_m: None,
                depth_m: None,
            }),
            textures: TextureSpec {
                resolution: 1024,
                pbr: true,
            },
            engine_targets: vec![],
            preferred_generation_mode: GenerationMode::ImageTo3D,
            reference_image_ids: vec![],
        };
        let target = generated_budget(Some(&spec), Some(100000)).unwrap();
        assert_eq!((target.triangles, target.height), (2500, Some(0.07)));
        assert!(generated_budget(Some(&spec), Some(2500)).is_none());
        assert!(generated_budget(None, Some(100000)).is_none());
        spec.geometry.target = GeometryTarget::HighPoly;
        assert!(generated_budget(Some(&spec), Some(100000)).is_none());
        spec.geometry.target = GeometryTarget::LowPoly;
        spec.geometry.manifold_preferred = false;
        assert!(generated_budget(Some(&spec), Some(100000)).is_none());
    }
}
