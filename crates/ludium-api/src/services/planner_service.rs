use crate::AppState;
use crate::providers::StructuredOutputRequest;
use crate::services::{llm_config, project_context, style_service};
use ludium_core::{
    domain::{
        art_style::ArtStyleGuide,
        asset::{Asset, AssetCategory, AssetType},
        asset_spec::{
            AssetSpec, DimensionsSpec, GenerationMode, GeometrySpec, GeometryTarget, TextureSpec,
            VisualSpec,
        },
    },
    error::{LudiumError, Result},
    storage::repository::{AssetRepository, AssetSpecRepository, ProjectRepository},
};
use serde::{Deserialize, Serialize};
use std::str::FromStr;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetPlanItem {
    pub name: String,
    pub asset_type: AssetType,
    pub category: AssetCategory,
    pub reason: String,
    pub priority: String, // "High", "Medium", "Low"
    pub suggested_style: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReuseSuggestion {
    pub proposed_asset: String,
    pub existing_asset_id: Uuid,
    pub existing_asset_name: String,
    pub reuse_strategy: String,
    pub rationale: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptTarget {
    Geometry,
    StableFast3D,
    ReferenceImage,
    All,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledPrompts {
    pub geometry_prompt: String,
    pub sf3d_prompt: String,
    pub reference_image_prompt: String,
    pub negative_prompt: String,
}

const PLANNER_INSTRUCTIONS: &str = "\
You are the production planner of a game studio. From the project context, list the 3D assets the game \
needs at its current stage. Rules:
- Base the list on the project description and the design document together: everything they mention \
that appears on screen needs an asset, including the player character and enemies or creatures. Do not add \
objects that neither of them mentions or clearly implies.
- asset_type: Character for people, creatures and enemies; Prop for furniture, tools and portable items; \
Weapon for weapons; Building for whole structures; Vehicle for vehicles and mounts; Environment for nature \
pieces such as trees, rocks and plants.
- Only discrete objects a 3D artist can model. No terrains, procedural generators, systems, UI, effects or audio.
- name: a short human-readable name (\"Oak Barrel\", \"Дубовая бочка\"), never an identifier with underscores.
- One asset per distinct game object. A character is ONE asset: never split it into body, clothing or gear parts.
- Prefer reuse: one base asset with material/texture variants instead of numbered duplicates (barrel_01, barrel_02).
- Skip anything already in the Asset Registry.
- Scale to the project stage: Prototype 3-8 essential, generic assets; MVP 8-20; VerticalSlice 15-35; Production: the full list.
- reason: one sentence naming the design section that requires the asset.
- suggested_style: short visual description consistent with the Art Style Guide (empty if no guide yet).
- Write names and texts in the same language as the project description.";

/// Asset types and categories the planner may propose (3D generation is the MVP focus)
const PLAN_ASSET_TYPES: [&str; 7] = [
    "Model3D", "Character", "Environment", "Prop", "Weapon", "Vehicle", "Building",
];
const PLAN_CATEGORIES: [&str; 6] = [
    "Environment", "Characters", "Props", "Weapons", "Vehicles", "Buildings",
];
const MAX_PLANNED_ASSETS: usize = 60;

fn plan_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "assets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "asset_type": { "type": "string", "enum": PLAN_ASSET_TYPES },
                        "category": { "type": "string", "enum": PLAN_CATEGORIES },
                        "reason": { "type": "string" },
                        "priority": { "type": "string", "enum": ["High", "Medium", "Low"] },
                        "suggested_style": { "type": "string" }
                    },
                    "required": ["name", "asset_type", "category", "reason", "priority", "suggested_style"]
                }
            }
        },
        "required": ["assets"]
    })
}

/// The category an asset type always belongs to (generic 3D models can go anywhere).
fn category_for_type(asset_type: AssetType) -> Option<AssetCategory> {
    match asset_type {
        AssetType::Character => Some(AssetCategory::Characters),
        AssetType::Weapon => Some(AssetCategory::Weapons),
        AssetType::Vehicle => Some(AssetCategory::Vehicles),
        AssetType::Building => Some(AssetCategory::Buildings),
        AssetType::Prop => Some(AssetCategory::Props),
        AssetType::Environment => Some(AssetCategory::Environment),
        _ => None,
    }
}

/// Turns the model's JSON into validated plan items: unknown types/categories are dropped,
/// names already in the registry or repeated in the answer are skipped.
fn parse_plan(value: &serde_json::Value, existing: &[Asset]) -> Vec<AssetPlanItem> {
    let mut seen: std::collections::HashSet<String> = existing
        .iter()
        .map(|a| a.name.trim().to_lowercase())
        .collect();
    let mut items = Vec::new();
    for raw in value["assets"].as_array().into_iter().flatten() {
        let text = |k: &str| raw[k].as_str().unwrap_or("").trim().to_string();
        let name = text("name");
        if name.is_empty() || !seen.insert(name.to_lowercase()) {
            continue;
        }
        let (Ok(asset_type), Ok(category)) = (
            AssetType::from_str(&text("asset_type")),
            AssetCategory::from_str(&text("category")),
        ) else {
            continue;
        };
        // The type is the more specific answer; keep the category consistent with it
        let category = category_for_type(asset_type).unwrap_or(category);
        let priority = match text("priority").as_str() {
            p @ ("High" | "Medium" | "Low") => p.to_string(),
            _ => "Medium".to_string(),
        };
        items.push(AssetPlanItem {
            name,
            asset_type,
            category,
            reason: text("reason"),
            priority,
            suggested_style: text("suggested_style"),
        });
        if items.len() >= MAX_PLANNED_ASSETS {
            break;
        }
    }
    items
}

/// Asks the project's LLM which 3D assets the design needs (PRD 10). Nothing is created;
/// the user picks items and adds them with `asset_service::create_planned_assets`.
pub async fn plan_assets_from_gdd(
    state: &AppState,
    project_id: Uuid,
) -> Result<Vec<AssetPlanItem>> {
    let snapshot = project_context::load_snapshot(state, project_id).await?;
    let has_design = snapshot
        .gdd
        .as_ref()
        .is_some_and(|g| g.sections.iter().any(|s| !s.content.trim().is_empty()));
    if !has_design && snapshot.project.description.trim().is_empty() {
        return Err(LudiumError::ValidationError(
            "The design document is empty: describe the game first (AI Assistant or Game Design page)"
                .into(),
        ));
    }

    let llm = llm_config::resolve_llm(state).await;
    let context = project_context::render(&snapshot, llm.context_tokens / 2);
    let request = StructuredOutputRequest {
        prompt: format!("# Project context\n\n{context}\n\nList the 3D assets this game needs."),
        schema_name: "asset_plan".into(),
        system: Some(PLANNER_INSTRUCTIONS.into()),
        schema: Some(plan_schema()),
    };
    let provider = llm.provider.clone();
    let value = llm_config::run_llm(state, &llm, async { provider.structured_output(&request).await })
        .await
        .map_err(|e| {
            LudiumError::Provider(format!("Asset planning needs the LLM ({}): {e}", llm.label))
        })?;

    Ok(parse_plan(&value, &snapshot.assets))
}

/// Adds the plan items the user accepted to the Asset Registry (status Planned, source AiPlanned).
/// Names that already exist in the project are skipped.
pub async fn apply_asset_plan(
    state: &AppState,
    project_id: Uuid,
    items: Vec<AssetPlanItem>,
) -> Result<Vec<Asset>> {
    let mut existing: std::collections::HashSet<String> =
        AssetRepository::list_for_project(&*state.storage, project_id)
            .await?
            .into_iter()
            .map(|a| a.name.trim().to_lowercase())
            .collect();
    let mut created = Vec::new();
    for item in items {
        let name = item.name.trim().to_string();
        if name.is_empty() || !existing.insert(name.to_lowercase()) {
            continue;
        }
        let mut asset = crate::services::asset_service::create_asset(
            state,
            project_id,
            name,
            item.asset_type,
            item.category,
        )
        .await?;
        if !item.suggested_style.trim().is_empty() {
            asset.style = item.suggested_style.trim().to_string();
            AssetRepository::save(&*state.storage, &asset).await?;
        }
        created.push(asset);
    }
    Ok(created)
}

/// Identifies existing assets that can be reused with texture/material variants instead of generating duplicate meshes.
pub async fn detect_asset_reuse(
    state: &AppState,
    project_id: Uuid,
    proposed_names: Vec<String>,
) -> Result<Vec<ReuseSuggestion>> {
    if proposed_names.is_empty() {
        return Ok(Vec::new());
    }

    let existing_assets = state.storage.list_for_project(project_id).await?;
    if existing_assets.is_empty() {
        return Ok(Vec::new());
    }

    let mut suggestions = Vec::new();

    let stop_words: std::collections::HashSet<&str> = [
        "the", "a", "an", "of", "and", "in", "to", "for", "with", "on", "at", "by", "from", "up",
        "about", "into", "over", "after", "is", "are", "model", "asset", "3d", "game",
    ]
    .iter()
    .cloned()
    .collect();

    // Inverted index mapping root keyword -> list of existing assets containing it
    let mut keyword_to_assets: std::collections::HashMap<String, Vec<&Asset>> =
        std::collections::HashMap::new();
    for exist in &existing_assets {
        let exist_lower = exist.name.to_lowercase();
        let exist_words: std::collections::HashSet<&str> = exist_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 3 && !stop_words.contains(*w))
            .collect();
        for w in exist_words {
            keyword_to_assets
                .entry(w.to_string())
                .or_default()
                .push(exist);
        }
    }

    for prop in &proposed_names {
        let prop_lower = prop.to_lowercase();
        let prop_words: Vec<&str> = prop_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 3 && !stop_words.contains(*w))
            .collect();

        // Check if any word in proposed matches indexed existing assets
        for pw in &prop_words {
            if let Some(matching_assets) = keyword_to_assets.get(*pw)
                && let Some(exist) = matching_assets.first()
            {
                let strategy = if prop_lower.contains("golden")
                    || prop_lower.contains("gold")
                    || prop_lower.contains("iron")
                    || prop_lower.contains("bronze")
                    || prop_lower.contains("silver")
                    || prop_lower.contains("steel")
                    || prop_lower.contains("weathered")
                    || prop_lower.contains("rusty")
                    || prop_lower.contains("camo")
                    || prop_lower.contains("desert")
                    || prop_lower.contains("arctic")
                    || prop_lower.contains("neon")
                    || prop_lower.contains("dark")
                    || prop_lower.contains("red")
                    || prop_lower.contains("blue")
                {
                    "Texture/PBR Material Variant (Albedo/Roughness/Metallic Shift)"
                } else if prop_lower.contains("broken")
                    || prop_lower.contains("ruined")
                    || prop_lower.contains("cracked")
                    || prop_lower.contains("damaged")
                {
                    "Mesh Decimation / Mesh Boolean Damage Variant"
                } else if prop_lower.contains("mk2")
                    || prop_lower.contains("mkii")
                    || prop_lower.contains("heavy")
                    || prop_lower.contains("light")
                    || prop_lower.contains("upgraded")
                {
                    "Modular Attachment / Variant Mesh Derivative"
                } else {
                    "Texture/Material Variant"
                };

                suggestions.push(ReuseSuggestion {
                    proposed_asset: prop.clone(),
                    existing_asset_id: exist.id,
                    existing_asset_name: exist.name.clone(),
                    reuse_strategy: strategy.into(),
                    rationale: format!(
                        "Shares base archetype '{}' with existing asset '{}'. Reusing base mesh saves VRAM and preserves consistent silhouette.",
                        pw, exist.name
                    ),
                });
                break;
            }
        }
    }

    // Deduplicate suggestions for the same proposed asset
    suggestions.sort_by(|a, b| a.proposed_asset.cmp(&b.proposed_asset));
    suggestions.dedup_by(|a, b| {
        a.proposed_asset == b.proposed_asset && a.existing_asset_id == b.existing_asset_id
    });

    Ok(suggestions)
}

const SPEC_INSTRUCTIONS: &str = "\
You write production specifications for 3D game assets. Using the project context, describe the asset so \
that an artist (or an image generator making a reference picture) can produce it in the project's art style. \
description: 2-4 sentences on shape, materials, colors and notable details, consistent with the Art Style Guide. \
visual_style: one short line of style keywords. Dimensions are real-world sizes in meters. \
max_triangles: a sensible game-ready budget for this object, at most the given limit. \
Write texts in the same language as the project description.";

fn spec_schema(limit: u32) -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "description": { "type": "string" },
            "visual_style": { "type": "string" },
            "height_m": { "type": "number" },
            "width_m": { "type": "number" },
            "depth_m": { "type": "number" },
            "max_triangles": { "type": "integer", "maximum": limit }
        },
        "required": ["description", "visual_style", "height_m", "width_m", "depth_m", "max_triangles"]
    })
}

/// Lets the project's LLM write the descriptive parts of a spec; category rules stay the limits.
async fn enrich_spec_with_llm(
    state: &AppState,
    project_id: Uuid,
    title: &str,
    category: AssetCategory,
    spec: &mut AssetSpec,
) -> Result<()> {
    let llm = llm_config::resolve_llm(state).await;
    let context = project_context::build(state, project_id, llm.context_tokens / 4).await?;
    let limit = spec.geometry.max_triangles.unwrap_or(10_000);
    let request = StructuredOutputRequest {
        prompt: format!(
            "# Project context\n\n{context}\n\nWrite the specification of the asset \"{title}\" \
             (category {category:?}). Triangle limit: {limit}."
        ),
        schema_name: "asset_spec".into(),
        system: Some(SPEC_INSTRUCTIONS.into()),
        schema: Some(spec_schema(limit)),
    };
    let provider = llm.provider.clone();
    let v = llm_config::run_llm(state, &llm, async { provider.structured_output(&request).await })
        .await
        .map_err(|e| {
            LudiumError::Provider(format!("Writing the asset spec needs the LLM ({}): {e}", llm.label))
        })?;

    let text = |k: &str| v[k].as_str().map(str::trim).filter(|s| !s.is_empty());
    let meters = |k: &str| {
        v[k].as_f64()
            .filter(|m| *m > 0.0 && *m < 1000.0)
            .map(|m| m as f32)
    };
    let description = text("description").ok_or_else(|| {
        LudiumError::Parse("The LLM returned a spec without a description".into())
    })?;
    spec.description = description.to_string();
    if let Some(style) = text("visual_style") {
        spec.visual.style = style.to_string();
    }
    if let Some(tris) = v["max_triangles"].as_u64().filter(|t| *t >= 100) {
        spec.geometry.max_triangles = Some((tris as u32).min(limit));
    }
    let (h, w, d) = (meters("height_m"), meters("width_m"), meters("depth_m"));
    if h.is_some() || w.is_some() || d.is_some() {
        spec.dimensions = Some(DimensionsSpec {
            height_m: h,
            width_m: w,
            depth_m: d,
        });
    }
    Ok(())
}

/// Generates a complete AssetSpec from asset title, category and ArtStyleGuide.
///
/// When `asset_id` is given the spec is saved as that asset's specification (replacing any
/// previous one) and a Planned / NeedsSpec asset advances to SpecReady.
pub async fn generate_asset_spec(
    state: &AppState,
    project_id: Uuid,
    asset_id: Option<Uuid>,
    title: &str,
    category: AssetCategory,
) -> Result<AssetSpec> {
    let project = ProjectRepository::get(&*state.storage, project_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Project {} not found", project_id)))?;

    let style = style_service::get_style(state, project_id).await?;

    if let Some(id) = asset_id {
        let asset = AssetRepository::get(&*state.storage, id)
            .await?
            .ok_or_else(|| LudiumError::NotFound(format!("Asset {} not found", id)))?;
        if asset.project_id != project_id {
            return Err(LudiumError::ValidationError(format!(
                "Asset {} does not belong to project {}",
                id, project_id
            )));
        }
    }
    let target_asset_id = asset_id.unwrap_or_else(Uuid::new_v4);
    let mut spec = default_asset_spec(target_asset_id, title, category, &style, project.engine);
    enrich_spec_with_llm(state, project_id, title, category, &mut spec).await?;

    if asset_id.is_some() {
        AssetSpecRepository::save_spec(&*state.storage, &spec).await?;
    }

    Ok(spec)
}

fn default_asset_spec(
    asset_id: Uuid,
    title: &str,
    category: AssetCategory,
    style: &ArtStyleGuide,
    engine: ludium_core::domain::project::GameEngine,
) -> AssetSpec {
    let (max_triangles, dims, res, preferred_mode) = match category {
        AssetCategory::Characters => (
            Some(28_000),
            Some(DimensionsSpec {
                height_m: Some(1.85),
                width_m: Some(0.75),
                depth_m: Some(0.40),
            }),
            2048,
            GenerationMode::ImageTo3D,
        ),
        AssetCategory::Weapons => (
            Some(4_500),
            Some(DimensionsSpec {
                height_m: Some(0.85),
                width_m: Some(0.18),
                depth_m: Some(0.06),
            }),
            2048,
            GenerationMode::ImageTo3D,
        ),
        AssetCategory::Buildings => (
            Some(24_000),
            Some(DimensionsSpec {
                height_m: Some(7.50),
                width_m: Some(5.00),
                depth_m: Some(4.00),
            }),
            4096,
            GenerationMode::ImageTo3D,
        ),
        AssetCategory::Vehicles => (
            Some(18_000),
            Some(DimensionsSpec {
                height_m: Some(2.40),
                width_m: Some(2.20),
                depth_m: Some(4.20),
            }),
            2048,
            GenerationMode::ImageTo3D,
        ),
        AssetCategory::Environment => (
            Some(9_000),
            Some(DimensionsSpec {
                height_m: Some(3.00),
                width_m: Some(3.00),
                depth_m: Some(3.00),
            }),
            2048,
            GenerationMode::ImageTo3D,
        ),
        _ => (
            Some(5_500),
            Some(DimensionsSpec {
                height_m: Some(1.20),
                width_m: Some(0.80),
                depth_m: Some(0.80),
            }),
            2048,
            GenerationMode::ImageTo3D,
        ),
    };

    let visual_style = format!(
        "{}. Visual identity: {}. Textures: {}",
        title, style.style_description, style.textures
    );

    AssetSpec {
        id: Uuid::new_v4(),
        asset_id,
        description: format!(
            "Game-ready 3D asset '{}' in category {:?}, crafted to match {} specifications.",
            title, category, style.style_description
        ),
        visual: VisualSpec {
            style: visual_style,
            references: vec![format!("{:?}", category), "PBR".into(), "GameReady".into()],
        },
        geometry: GeometrySpec {
            target: GeometryTarget::GameReady,
            max_triangles,
            manifold_preferred: true,
        },
        dimensions: dims,
        textures: TextureSpec {
            resolution: res,
            pbr: true,
        },
        engine_targets: vec![engine],
        preferred_generation_mode: preferred_mode,
        reference_image_ids: style.reference_image_ids.clone(),
    }
}

#[derive(Debug, Deserialize)]
pub struct ManualAssetSpec {
    pub description: String,
    pub style: String,
    pub max_triangles: Option<u32>,
    pub texture_resolution: Option<u32>,
    pub dimensions: Option<DimensionsSpec>,
}

#[derive(Debug, Serialize)]
pub struct SavedAssetSpec {
    pub spec: AssetSpec,
    pub version: u32,
}

pub async fn save_manual_asset_spec(
    state: &AppState,
    asset_id: Uuid,
    input: ManualAssetSpec,
) -> Result<SavedAssetSpec> {
    if input.description.trim().is_empty() {
        return Err(LudiumError::ValidationError("Enter a specification description".into()));
    }
    if input.max_triangles == Some(0) || input.texture_resolution == Some(0) {
        return Err(LudiumError::ValidationError("Triangle budget and texture resolution must be positive".into()));
    }
    if let Some(dimensions) = &input.dimensions
        && [dimensions.height_m, dimensions.width_m, dimensions.depth_m]
            .into_iter().flatten().any(|value| !value.is_finite() || value <= 0.0)
    {
        return Err(LudiumError::ValidationError("Dimensions must be positive and finite".into()));
    }

    let asset = AssetRepository::get(state.storage.as_ref(), asset_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("Asset {asset_id} not found")))?;
    let mut spec = match get_asset_spec(state, asset_id).await? {
        Some(spec) => spec,
        None => {
            let project = ProjectRepository::get(state.storage.as_ref(), asset.project_id)
                .await?
                .ok_or_else(|| LudiumError::NotFound(format!("Project {} not found", asset.project_id)))?;
            let style = style_service::get_style(state, asset.project_id).await?;
            default_asset_spec(asset_id, &asset.name, asset.category, &style, project.engine)
        }
    };
    spec.description = input.description.trim().to_owned();
    spec.visual.style = input.style.trim().to_owned();
    spec.geometry.max_triangles = input.max_triangles;
    spec.dimensions = input.dimensions.filter(|dims| {
        dims.height_m.is_some() || dims.width_m.is_some() || dims.depth_m.is_some()
    });
    if let Some(resolution) = input.texture_resolution {
        spec.textures.resolution = resolution;
    }
    let version = AssetSpecRepository::save_spec(state.storage.as_ref(), &spec).await?;
    Ok(SavedAssetSpec { spec, version })
}

/// The saved specification of an asset, if one was generated.
/// Every saved version of an asset's spec, oldest first.
pub async fn list_spec_revisions(
    state: &AppState,
    asset_id: Uuid,
) -> Result<Vec<ludium_core::domain::asset_spec::AssetSpecRevision>> {
    AssetSpecRepository::list_spec_revisions(&*state.storage, asset_id).await
}

pub async fn get_asset_spec(state: &AppState, asset_id: Uuid) -> Result<Option<AssetSpec>> {
    AssetSpecRepository::get_for_asset(&*state.storage, asset_id).await
}

/// Compiles AssetSpec + ArtStyleGuide into targeted prompts for Direct3D-V3, Stable Fast 3D, and reference image generators.
pub fn compile_prompt(
    spec: &AssetSpec,
    style: &ArtStyleGuide,
    _target: PromptTarget,
) -> CompiledPrompts {
    // The description says what the object is; style keywords and the guide say how it looks
    let subject = if !spec.description.trim().is_empty() {
        spec.description.trim()
    } else {
        spec.visual.style.trim()
    };
    let style_part = [spec.visual.style.trim(), style.style_description.trim()]
        .into_iter()
        .filter(|s| !s.is_empty() && *s != subject)
        .collect::<Vec<_>>()
        .join("; ");
    let style_clause = if style_part.is_empty() {
        String::new()
    } else {
        format!(" Style: {style_part}.")
    };

    let geometry_prompt = format!(
        "3D game asset: {subject}.{style_clause} Game-ready, about {} triangles, {}px PBR textures.",
        spec.geometry.max_triangles.unwrap_or(8000),
        spec.textures.resolution
    );

    let sf3d_prompt = format!(
        "Isolated 3D model of {subject}, centered, front three-quarter view, crisp silhouette, plain neutral background, single object."
    );

    // Image-to-3D works best from one clearly lit object on a plain background
    let reference_image_prompt = format!(
        "Studio product photo of one isolated object: {subject}.{style_clause} Single front three-quarter view, \
         centered, entire object visible on seamless light gray, soft even lighting."
    );

    let mut negative_prompt = "contact sheet, concept art, model sheet, sketch, collage, storyboard, multiple views, insets, thumbnails, multiple objects, duplicates, exploded view, detached parts, text, labels, logo, watermark, blurry, cropped, scenery".to_string();
    if !style.avoid.trim().is_empty() {
        negative_prompt.push_str(", ");
        negative_prompt.push_str(style.avoid.trim());
    }

    CompiledPrompts {
        geometry_prompt,
        sf3d_prompt,
        reference_image_prompt,
        negative_prompt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::{
        domain::asset::AssetStatus,
        domain::project::{CreateProjectRequest, GameEngine, ProjectStage},
        storage::sqlite::SqliteStorage,
    };
    use std::sync::Arc;

    async fn llm_state(responses: Vec<serde_json::Value>) -> (AppState, Uuid) {
        use crate::test_support::{fake_json_server, ollama_generate_body};
        use ludium_core::storage::repository::SettingsRepository;

        let url = fake_json_server(
            responses
                .iter()
                .map(|v| (200, ollama_generate_body(v)))
                .collect(),
        )
        .await;
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));
        SettingsRepository::set_setting(state.storage.as_ref(), "llm_provider", "ollama")
            .await
            .unwrap();
        SettingsRepository::set_setting(state.storage.as_ref(), "llm_base_url", &url)
            .await
            .unwrap();
        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "Tavern".into(),
                description: "Run a tavern by a dangerous forest; defend it at night".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        crate::services::gdd_service::create_default_gdd(&state, project.id, "Tavern")
            .await
            .unwrap();
        (state, project.id)
    }

    #[test]
    fn test_parse_plan_validates_and_dedupes() {
        let now = chrono::Utc::now();
        let existing = vec![Asset {
            id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            name: "Oak Barrel".into(),
            asset_type: AssetType::Prop,
            category: AssetCategory::Props,
            status: AssetStatus::Planned,
            source: ludium_core::domain::asset::AssetSource::AiPlanned,
            reusable: false,
            style: String::new(),
            current_version_id: None,
            created_at: now,
            updated_at: now,
        }];
        let value = serde_json::json!({ "assets": [
            { "name": "Tavern Keeper", "asset_type": "Character", "category": "Characters", "reason": "Core Loop", "priority": "High", "suggested_style": "" },
            { "name": "tavern keeper", "asset_type": "Character", "category": "Characters", "reason": "dup", "priority": "High", "suggested_style": "" },
            { "name": "oak barrel", "asset_type": "Prop", "category": "Props", "reason": "exists", "priority": "Low", "suggested_style": "" },
            { "name": "Forest Wolf", "asset_type": "Monster", "category": "Characters", "reason": "bad type", "priority": "High", "suggested_style": "" },
            { "name": "Bar Counter", "asset_type": "Prop", "category": "Vehicles", "reason": "Locations", "priority": "Urgent", "suggested_style": "worn oak" }
        ]});
        let items = parse_plan(&value, &existing);
        let names: Vec<_> = items.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["Tavern Keeper", "Bar Counter"]);
        assert_eq!(items[1].priority, "Medium");
        assert_eq!(items[1].category, AssetCategory::Props);
        assert_eq!(items[1].suggested_style, "worn oak");
    }

    #[tokio::test]
    async fn test_manual_spec_creates_and_updates_revisions_without_llm() {
        let (state, project_id) = llm_state(vec![]).await;
        let asset = crate::services::asset_service::create_asset(
            &state, project_id, "Oak Barrel".into(), AssetType::Prop, AssetCategory::Props,
        ).await.unwrap();
        let input = |description: &str, texture_resolution| ManualAssetSpec {
            description: description.into(),
            style: "Glazed ceramic".into(),
            max_triangles: Some(2000),
            texture_resolution,
            dimensions: None,
        };
        assert!(save_manual_asset_spec(&state, asset.id, input("  ", None)).await.is_err());
        let first = save_manual_asset_spec(&state, asset.id, input("  Oak barrel  ", Some(1024)))
            .await.unwrap();
        let second = save_manual_asset_spec(&state, asset.id, input("Oak barrel with iron bands", None))
            .await.unwrap();

        assert_eq!((first.version, second.version), (1, 2));
        assert_eq!(first.spec.id, second.spec.id);
        assert_eq!(second.spec.textures.resolution, 1024);
        assert_eq!(second.spec.engine_targets, vec![GameEngine::Godot]);
        let revisions = list_spec_revisions(&state, asset.id).await.unwrap();
        assert_eq!(revisions[0].spec.description, "Oak barrel");
        assert_eq!(revisions[1].spec.description, "Oak barrel with iron bands");
        let saved_asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
        assert_eq!(saved_asset.status, AssetStatus::SpecReady);
    }

    #[tokio::test]
    async fn test_plan_and_spec_come_from_the_llm() {
        let (state, project_id) = llm_state(vec![
            serde_json::json!({ "assets": [
                { "name": "Tavern Keeper", "asset_type": "Character", "category": "Characters", "reason": "Overview: the player runs a tavern", "priority": "High", "suggested_style": "" }
            ]}),
            serde_json::json!({
                "description": "Sturdy oak barrel with two iron bands.",
                "visual_style": "hand-painted, worn",
                "height_m": 1.1, "width_m": 0.7, "depth_m": 0.7,
                "max_triangles": 999999
            }),
        ])
        .await;

        let planned = plan_assets_from_gdd(&state, project_id).await.unwrap();
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].name, "Tavern Keeper");
        assert_eq!(planned[0].asset_type, AssetType::Character);

        // Accepting the plan twice creates the asset once
        let created = apply_asset_plan(&state, project_id, planned.clone()).await.unwrap();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].status, AssetStatus::Planned);
        assert!(apply_asset_plan(&state, project_id, planned).await.unwrap().is_empty());

        let asset = crate::services::asset_service::create_asset(
            &state,
            project_id,
            "Oak Barrel".into(),
            AssetType::Prop,
            AssetCategory::Props,
        )
        .await
        .unwrap();
        let spec = generate_asset_spec(&state, project_id, Some(asset.id), "Oak Barrel", AssetCategory::Props)
            .await
            .unwrap();
        assert_eq!(spec.description, "Sturdy oak barrel with two iron bands.");
        assert_eq!(spec.dimensions.as_ref().unwrap().height_m, Some(1.1));
        // The category budget stays the upper limit even if the model asks for more
        assert_eq!(spec.geometry.max_triangles, Some(5_500));
        assert_eq!(spec.preferred_generation_mode, GenerationMode::ImageTo3D);

        // Saved as the asset's spec; asset advanced to SpecReady
        let saved = get_asset_spec(&state, asset.id).await.unwrap().unwrap();
        assert_eq!(saved.description, spec.description);
        let asset = AssetRepository::get(&*state.storage, asset.id).await.unwrap().unwrap();
        assert_eq!(asset.status, AssetStatus::SpecReady);
    }

    #[tokio::test]
    async fn test_planning_fails_clearly_without_llm() {
        let (state, project_id) = llm_state(vec![]).await;
        // Point the provider at a closed port
        ludium_core::storage::repository::SettingsRepository::set_setting(
            state.storage.as_ref(),
            "llm_base_url",
            "http://127.0.0.1:9",
        )
        .await
        .unwrap();
        let err = plan_assets_from_gdd(&state, project_id).await.unwrap_err();
        assert!(err.to_string().contains("Asset planning needs the LLM"), "{err}");
    }

    #[tokio::test]
    async fn test_prompts_and_reuse_detection() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));
        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "Rome".into(),
                description: "Legion conquest".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        let style = style_service::get_style(&state, project.id).await.unwrap();
        let spec = AssetSpec {
            id: Uuid::new_v4(),
            asset_id: Uuid::new_v4(),
            description: "Ancient Gladius".into(),
            visual: VisualSpec {
                style: "bronze".into(),
                references: vec![],
            },
            geometry: GeometrySpec {
                target: GeometryTarget::GameReady,
                max_triangles: Some(4500),
                manifold_preferred: true,
            },
            dimensions: None,
            textures: TextureSpec {
                resolution: 2048,
                pbr: true,
            },
            engine_targets: vec![GameEngine::Godot],
            preferred_generation_mode: GenerationMode::ImageTo3D,
            reference_image_ids: vec![],
        };
        let prompts = compile_prompt(&spec, &style, PromptTarget::All);
        assert!(prompts.geometry_prompt.contains("Ancient Gladius"));
        assert!(prompts.reference_image_prompt.contains("Ancient Gladius"));
        assert!(prompts.negative_prompt.contains("blurry"));

        let _ = crate::services::asset_service::create_asset(
            &state,
            project.id,
            "Imperial Gladius Sword".into(),
            AssetType::Weapon,
            AssetCategory::Weapons,
        )
        .await
        .unwrap();
        let reuse = detect_asset_reuse(
            &state,
            project.id,
            vec!["Golden Gladius Blade".into(), "Random Rock".into()],
        )
        .await
        .unwrap();
        assert_eq!(reuse.len(), 1);
        assert_eq!(reuse[0].existing_asset_name, "Imperial Gladius Sword");
    }

    #[tokio::test]
    async fn test_detect_asset_reuse_modern_and_scifi() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "SciFi Project".into(),
                description: "Test reuse".into(),
                stage: ProjectStage::MVP,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        let _ = crate::services::asset_service::create_asset(
            &state,
            project.id,
            "Pulse Laser Rifle".into(),
            AssetType::Weapon,
            AssetCategory::Weapons,
        )
        .await
        .unwrap();

        let _ = crate::services::asset_service::create_asset(
            &state,
            project.id,
            "Sentry Drone".into(),
            AssetType::Character,
            AssetCategory::Characters,
        )
        .await
        .unwrap();

        let proposed = vec![
            "Neon Laser Rifle".into(),
            "Laser Rifle Mk2".into(),
            "Broken Sentry Drone".into(),
            "Random Tree".into(),
        ];

        let suggestions = detect_asset_reuse(&state, project.id, proposed)
            .await
            .unwrap();
        assert_eq!(suggestions.len(), 3);

        let neon_match = suggestions
            .iter()
            .find(|s| s.proposed_asset == "Neon Laser Rifle")
            .unwrap();
        assert!(
            neon_match
                .reuse_strategy
                .contains("Texture/PBR Material Variant")
        );

        let mk2_match = suggestions
            .iter()
            .find(|s| s.proposed_asset == "Laser Rifle Mk2")
            .unwrap();
        assert!(mk2_match.reuse_strategy.contains("Modular Attachment"));

        let broken_match = suggestions
            .iter()
            .find(|s| s.proposed_asset == "Broken Sentry Drone")
            .unwrap();
        assert!(broken_match.reuse_strategy.contains("Mesh Decimation"));
    }
}
