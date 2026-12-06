use crate::protocol::{ToolCallResult, ToolDefinition};
use crate::tools::validate_safe_input_path;
use ludium_api::{
    AppState,
    services::{
        asset_service,
        generation_service::ReferenceImage,
        planner_service::{self, AssetPlanItem},
        project_service, reference_service,
    },
};
use ludium_core::{
    domain::{
        asset_spec::{
            AssetSpec, DimensionsSpec, GenerationMode, GeometrySpec, TextureSpec, VisualSpec,
        },
        project::GameEngine,
    },
    storage::repository::AssetSpecRepository,
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use uuid::Uuid;

pub(crate) fn definitions() -> Vec<ToolDefinition> {
    let asset_id = json!({"type": "string", "format": "uuid"});
    let model_targets = json!(["Godot", "Unreal", "Unity", "Custom"]);
    vec![
        ToolDefinition {
            name: "asset.get_spec".into(),
            description: "Read the current specification before editing it. Returns null when the asset has no specification.".into(),
            input_schema: json!({"type": "object", "properties": {"asset_id": asset_id}, "required": ["asset_id"]}),
        },
        ToolDefinition {
            name: "asset.save_spec".into(),
            description: "Save a complete asset specification authored by the caller as a new revision. For an edit, start from asset.get_spec and preserve the fields you are not changing. The asset advances to SpecReady when applicable. This operation does not generate anything.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": asset_id,
                    "spec": {
                        "type": "object",
                        "properties": {
                            "description": { "type": "string", "minLength": 1 },
                            "visual": {
                                "type": "object",
                                "properties": {
                                    "style": { "type": "string" },
                                    "references": { "type": "array", "items": { "type": "string" } }
                                },
                                "required": ["style", "references"]
                            },
                            "geometry": {
                                "type": "object",
                                "properties": {
                                    "target": { "enum": ["GameReady", "HighPoly", "LowPoly"] },
                                    "max_triangles": { "type": ["integer", "null"], "minimum": 1 },
                                    "manifold_preferred": { "type": "boolean" }
                                },
                                "required": ["target", "manifold_preferred"]
                            },
                            "dimensions": {
                                "type": ["object", "null"],
                                "properties": {
                                    "height_m": { "type": ["number", "null"], "exclusiveMinimum": 0 },
                                    "width_m": { "type": ["number", "null"], "exclusiveMinimum": 0 },
                                    "depth_m": { "type": ["number", "null"], "exclusiveMinimum": 0 }
                                }
                            },
                            "textures": {
                                "type": "object",
                                "properties": {
                                    "resolution": { "type": "integer", "minimum": 1 },
                                    "pbr": { "type": "boolean" }
                                },
                                "required": ["resolution", "pbr"]
                            },
                            "engine_targets": { "type": "array", "items": { "enum": model_targets } },
                            "preferred_generation_mode": { "enum": ["TextTo3D", "ImageTo3D", "MultiImageTo3D", "Variation"] },
                            "reference_image_ids": { "type": "array", "items": { "type": "string", "format": "uuid" } }
                        },
                        "required": ["description", "visual", "geometry", "textures", "engine_targets", "preferred_generation_mode", "reference_image_ids"]
                    }
                },
                "required": ["asset_id", "spec"]
            }),
        },
        ToolDefinition {
            name: "asset.apply_plan".into(),
            description: "Write an agent-authored or reviewed asset plan into the specified project's asset registry. Existing names are skipped.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "format": "uuid" },
                    "items": {
                        "type": "array", "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "minLength": 1 },
                                "asset_type": { "enum": ["Model3D", "Character", "Environment", "Prop", "Weapon", "Vehicle", "Building", "Sprite2D", "Texture", "Material", "Icon", "UIElement", "Animation", "VFX", "Audio", "Music"] },
                                "category": { "enum": ["Environment", "Characters", "Props", "Weapons", "Vehicles", "Buildings", "UI", "Effects", "Audio"] },
                                "reason": { "type": "string" },
                                "priority": { "type": "string" },
                                "suggested_style": { "type": "string" }
                            },
                            "required": ["name", "asset_type", "category", "reason", "priority", "suggested_style"]
                        }
                    }
                },
                "required": ["project_id", "items"]
            }),
        },
        ToolDefinition {
            name: "asset.upload_references".into(),
            description: "Attach local PNG, JPEG or WebP images to the specified asset as approved references. Use asset.generate separately to start generation.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": asset_id,
                    "paths": { "type": "array", "minItems": 1, "items": { "type": "string" } }
                },
                "required": ["asset_id", "paths"]
            }),
        },
    ]
}

#[derive(Deserialize)]
struct AssetTarget {
    asset_id: Uuid,
}

#[derive(Deserialize)]
struct SaveSpec {
    asset_id: Uuid,
    spec: SpecFields,
}

#[derive(Deserialize)]
struct SpecFields {
    description: String,
    visual: VisualSpec,
    geometry: GeometrySpec,
    dimensions: Option<DimensionsSpec>,
    textures: TextureSpec,
    engine_targets: Vec<GameEngine>,
    preferred_generation_mode: GenerationMode,
    reference_image_ids: Vec<Uuid>,
}

#[derive(Deserialize)]
struct ApplyPlan {
    project_id: Uuid,
    items: Vec<AssetPlanItem>,
}

#[derive(Deserialize)]
struct UploadReferences {
    asset_id: Uuid,
    paths: Vec<String>,
}

fn input<T: DeserializeOwned>(args: &Value) -> Result<T, String> {
    serde_json::from_value(args.clone()).map_err(|error| error.to_string())
}

async fn run(state: &AppState, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "asset.get_spec" => {
            let AssetTarget { asset_id } = input(args)?;
            require_asset(state, asset_id).await?;
            let spec = planner_service::get_asset_spec(state, asset_id)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!(spec))
        }
        "asset.save_spec" => {
            let SaveSpec { asset_id, spec } = input(args)?;
            require_asset(state, asset_id).await?;
            if spec.description.trim().is_empty()
                || spec.geometry.max_triangles == Some(0)
                || spec.textures.resolution == 0
            {
                return Err(
                    "Supply a description and positive geometry and texture limits when set".into(),
                );
            }
            if let Some(ref dimensions) = spec.dimensions
                && [dimensions.height_m, dimensions.width_m, dimensions.depth_m]
                    .into_iter()
                    .flatten()
                    .any(|value| !value.is_finite() || value <= 0.0)
            {
                return Err("Dimensions in meters must be positive".into());
            }
            let previous = planner_service::get_asset_spec(state, asset_id)
                .await
                .map_err(|e| e.to_string())?;
            let stored = AssetSpec {
                id: previous.map_or_else(Uuid::new_v4, |previous| previous.id),
                asset_id,
                description: spec.description,
                visual: spec.visual,
                geometry: spec.geometry,
                dimensions: spec.dimensions,
                textures: spec.textures,
                engine_targets: spec.engine_targets,
                preferred_generation_mode: spec.preferred_generation_mode,
                reference_image_ids: spec.reference_image_ids,
            };
            let revision = AssetSpecRepository::save_spec(state.storage.as_ref(), &stored)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({ "asset_id": asset_id, "revision": revision }))
        }
        "asset.apply_plan" => {
            let ApplyPlan { project_id, items } = input(args)?;
            project_service::get_project(state, project_id)
                .await
                .map_err(|e| e.to_string())?
                .ok_or_else(|| format!("Project {project_id} not found"))?;
            if items.is_empty() || items.iter().any(|item| item.name.trim().is_empty()) {
                return Err("Supply at least one asset with a nonempty name".into());
            }
            let assets = planner_service::apply_asset_plan(state, project_id, items)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!(assets))
        }
        "asset.upload_references" => {
            let UploadReferences { asset_id, paths } = input(args)?;
            let asset = require_asset(state, asset_id).await?;
            if paths.is_empty() {
                return Err("Supply at least one reference image path".into());
            }
            let mut images = Vec::with_capacity(paths.len());
            for path in paths {
                let path = validate_safe_input_path(&path)?;
                let bytes = tokio::fs::read(path).await.map_err(|e| e.to_string())?;
                let filename = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                    "reference.png"
                } else if bytes.starts_with(b"\xff\xd8\xff") {
                    "reference.jpg"
                } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
                    "reference.webp"
                } else {
                    return Err("References must be PNG, JPEG or WebP images".into());
                };
                images.push(ReferenceImage {
                    filename: filename.into(),
                    bytes,
                });
            }
            let references = reference_service::add_uploaded_references(state, &asset, &images)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!(references))
        }
        _ => Err(format!("Unknown asset workflow tool: {name}")),
    }
}

async fn require_asset(
    state: &AppState,
    id: Uuid,
) -> Result<ludium_core::domain::asset::Asset, String> {
    asset_service::get_asset(state, id)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Asset {id} not found"))
}

pub(crate) async fn call(state: &AppState, name: &str, args: &Value) -> ToolCallResult {
    match run(state, name, args).await {
        Ok(value) => ToolCallResult::text(value.to_string()),
        Err(error) => ToolCallResult::error(error),
    }
}
