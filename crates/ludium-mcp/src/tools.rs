use crate::protocol::{ToolCallResult, ToolDefinition};
use ludium_api::{
    app_state::AppState,
    services::{
        asset_service::{self, UpdateAssetRequest},
        doctor_service, gdd_service, generation_service, job_service, planner_service,
        memory_service, project_service, reference_service,
        style_service::{self, UpdateStyleRequest},
    },
};
use ludium_core::domain::{
    asset::{AssetCategory, AssetSource, AssetStatus, AssetType},
    gdd::SectionStatus,
    project::GameEngine,
};
use serde_json::{Value, json};
use std::str::FromStr;
use uuid::Uuid;

pub fn list_tools() -> Vec<ToolDefinition> {
    let mut tools = crate::project_tools::definitions();
    tools.extend(crate::design_tools::definitions());
    tools.extend(crate::asset_workflow_tools::definitions());
    tools.push(ToolDefinition {
        name: "asset.paint_mesh".into(),
        description: "Paint an explicit static GLB version. Prepare its neutral cameras, style and review each view, preview projected UV coverage, then publish the confirmed GLB. Accept requires the reviewed frame_sha256 and publish requires preview_sha256.".into(),
        input_schema: json!({"type":"object","required":["action","asset_id","version_id"],"properties":{
            "action":{"enum":["prepare","latest","get","style","accept","exclude","preview","publish","cancel"]},
            "asset_id":{"type":"string"},"version_id":{"type":"string"},"session_id":{"type":"string"},
            "view":{"enum":["front","right","back","left","top","bottom"]},"prompt":{"type":"string"},
            "reference_id":{"type":"string"},"atlas_size":{"enum":[512,1024,2048]},"seed":{"type":"integer","minimum":0,"maximum":4294967295u64},
            "preview_sha256":{"type":"string"},"frame_sha256":{"type":"string"}
        }})
    });
    tools.extend([
        // Game Design & Project Tools
        ToolDefinition {
            name: "game.get_project".into(),
            description: "Retrieve project metadata, settings, stage, and engine targets by project ID or current active project.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. If omitted, uses the currently active project." }
                }
            }),
        },
        ToolDefinition {
            name: "game.get_design".into(),
            description: "Retrieve the full Game Design Document (GDD) with sections and design state for a project.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project." }
                }
            }),
        },
        ToolDefinition {
            name: "game.update_design".into(),
            description: "Update or refine a specific section of the Game Design Document (GDD).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "UUID of the project." },
                    "section_id": { "type": "string", "description": "UUID of the section to update." },
                    "title": { "type": "string", "description": "Optional new title for the section." },
                    "content": { "type": "string", "description": "Optional new Markdown content for the section." },
                    "status": { "type": "string", "enum": ["Draft", "InProgress", "Review", "Approved"], "description": "Optional workflow status." }
                },
                "required": ["project_id", "section_id"]
            }),
        },

        // Asset Registry Tools
        ToolDefinition {
            name: "asset.list".into(),
            description: "List all assets belonging to a project with optional category and status filters.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." },
                    "category": { "type": "string", "description": "Optional category filter (e.g. Characters, Weapons, Props, Buildings, Environment)." },
                    "status": { "type": "string", "description": "Optional status filter (e.g. Planned, SpecReady, Generating, Review, Approved, Exported)." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.get".into(),
            description: "Get detailed information about a single asset by its UUID.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "UUID of the asset (or use 'asset_id')." },
                    "asset_id": { "type": "string", "description": "Alternative UUID parameter for the asset." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.create".into(),
            description: "Register a new asset entry in the project registry.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." },
                    "name": { "type": "string", "description": "Human-readable name of the asset." },
                    "asset_type": { "type": "string", "description": "Optional asset type (e.g. Model3D, Prop, Weapon, Character, Building, Environment)." },
                    "category": { "type": "string", "description": "Optional category (e.g. Characters, Weapons, Props, Buildings, Environment, UI)." }
                },
                "required": ["name"]
            }),
        },
        ToolDefinition {
            name: "asset.update".into(),
            description: "Update properties of an existing asset (name, status, category, asset_type, style, reusable).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "UUID of the asset (or use 'asset_id')." },
                    "asset_id": { "type": "string", "description": "Alternative UUID parameter for the asset." },
                    "name": { "type": "string", "description": "Updated asset name." },
                    "asset_type": { "type": "string", "description": "Updated asset type." },
                    "category": { "type": "string", "description": "Updated category." },
                    "status": { "type": "string", "description": "Updated status (Planned, NeedsSpec, SpecReady, ReadyToGenerate, Generating, Generated, Processing, Review, Approved, Exported)." },
                    "source": { "type": "string", "description": "Updated source (AiPlanned, AiGenerated, ManuallyCreated, Imported)." },
                    "reusable": { "type": "boolean", "description": "Whether this asset is flagged for reusable variant generation." },
                    "style": { "type": "string", "description": "Art style notes for this asset." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.search".into(),
            description: "Search assets in a project by query matching name or style.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "UUID of the project. Defaults to active project if omitted." },
                    "query": { "type": "string", "description": "Search query keyword." }
                },
                "required": ["query"]
            }),
        },

        // Generation & Pipeline Tools
        ToolDefinition {
            name: "asset.generate_spec".into(),
            description: "Automatically generate a full AssetSpec (polycount targets, dimensions, textures, generation mode) for an asset using project art direction and category rules.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." },
                    "title": { "type": "string", "description": "Title or concept name of the asset." },
                    "category": { "type": "string", "description": "Optional category (e.g. Weapons, Props, Characters, Buildings)." },
                    "asset_id": { "type": "string", "description": "Optional asset UUID to associate the spec with." }
                },
                "required": ["title"]
            }),
        },
        ToolDefinition {
            name: "asset.generate".into(),
            description: "Generate a GLB and run the Asset Doctor. Auto uses one concept with VecShape or reconstructs a coarse mesh from every camera of a complete approved six-view set before Direct3D-V3 refinement. Multiview explicitly requires all six views. Returns a background job for jobs.get and records the actual inputs in provenance.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset to generate (create it with asset.create first)." },
                    "geometry_mode": {"enum":["auto","single","multiview"],"description":"Choose the geometry conditioning path (default auto)."},
                    "surface_reference": {"enum":["rgb","flux_white_clay"],"description":"Image used for surface refinement (default rgb). FLUX white clay emphasizes relief."},
                    "view_set_id": {"type":"string","format":"uuid","description":"The specific approved six-view job to use for multiview geometry."},
                    "image_path": { "type": "string", "description": "Path to a reference image on disk." },
                    "image_paths": { "type": "array", "items": { "type": "string" }, "description": "Images to save as approved references. The first is used for this generation." },
                    "image_base64": { "type": "string", "description": "Base64-encoded reference image." },
                    "seed": { "type": "integer", "description": "Optional deterministic seed (the used seed is always recorded)." }
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "memory.list_decisions".into(),
            description: "Design decisions recorded for the project (by the user, the built-in assistant or agents). They are part of the assistant's context in every conversation.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional; defaults to the active project." }
                }
            }),
        },
        ToolDefinition {
            name: "memory.record_decision".into(),
            description: "Record a design decision agreed with the user, so later conversations (yours, the built-in assistant's, other agents') respect it.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional; defaults to the active project." },
                    "title": { "type": "string", "description": "The decision, e.g. 'No permadeath'." },
                    "rationale": { "type": "string" },
                    "alternatives": { "type": "array", "items": { "type": "string" }, "description": "Rejected options." },
                    "impact": { "type": "string", "description": "Systems, assets or scope it affects." }
                },
                "required": ["title", "rationale"]
            }),
        },
        ToolDefinition {
            name: "asset.history".into(),
            description: "An asset's history: every version (source, file, provenance with processing pipeline, latest health score, LODs; which one is current), every saved revision of its specification, and the stored Asset Doctor report of the current version. Switch versions with asset.set_version.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset." }
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.set_version".into(),
            description: "Make a version the asset's current one (e.g. undo a repair or decimation by switching back to its parent). Export, inspection and processing use the current version.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset." },
                    "version_id": { "type": "string", "description": "UUID of the version (from asset.history)." }
                },
                "required": ["asset_id", "version_id"]
            }),
        },
        ToolDefinition {
            name: "asset.generate_reference".into(),
            description: "Generate candidate reference images for an asset with the local image model, from a prompt compiled from the asset spec and Art Style Guide (one object, three-quarter view, plain background). Runs in the background: returns a job; poll jobs.get, then list the candidates with asset.list_references and approve one with asset.review_reference.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset." },
                    "count": { "type": "integer", "minimum": 1, "maximum": reference_service::MAX_REFERENCE_COUNT, "description": "Number of candidates (default 4)." },
                    "seed": { "type": "integer", "description": "Base seed; candidate i uses seed + i (always recorded)." },
                    "prompt": { "type": "string", "description": "Replaces the compiled prompt (optional)." },
                    "negative_prompt": { "type": "string", "description": "Replaces the compiled negative prompt (optional)." }
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.prepare_front".into(),
            description: "Prepare a separate frontal diagnostic image using FLUX. For a production camera set, use asset.generate_views with source=object and the original three-quarter concept.".into(),
            input_schema: json!({"type":"object","properties":{
                "asset_id":{"type":"string","format":"uuid"},"reference_id":{"type":"string","format":"uuid"},
                "front_landmark":{"type":"string","minLength":1},"seed":{"type":"integer"}
            },"required":["asset_id","reference_id","front_landmark"]}),
        },
        ToolDefinition {
            name: "asset.generate_views".into(),
            description: "Generate six camera views from the original three-quarter concept. In object mode, describe the front landmark and which side owns any distinguishing details. Predicted gives CRM views relative to the reference camera. Guided renders a mesh guide. Poll jobs.get and inspect the six images before asset.approve_views.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "reference_id": {"type": "string", "format": "uuid"},
                    "source":{"enum":["object","guided","predicted","flux"],"description":"object (default) retains the full original artwork for every camera. flux requests six uncalibrated views directly from FLUX.2."},
                    "front_landmark":{"type":"string","maxLength":1000},
                    "source_pose":{"enum":["auto","three_quarter","front_left","front_right","straight_on"]},
                    "camera_seed":{"type":"integer","minimum":0,"maximum":u32::MAX,"description":"Optional seed of the joint camera prediction stage for reproducing a reviewed set."},
                    "seed": {"type": "integer"}
                },
                "required": ["asset_id", "reference_id"]
            }),
        },
        ToolDefinition {
            name: "asset.regenerate_reference_view".into(),
            description: "Re-render this slot using the parent set's saved camera and scene. For an object-view set this is a deterministic CPU render. Legacy sets use the original set recipe. Returns a background job; poll jobs.get.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "reference_id": {"type": "string", "format": "uuid"}
                },
                "required": ["asset_id", "reference_id"]
            }),
        },
        ToolDefinition {
            name: "asset.approve_views".into(),
            description: "Select one six-camera set and its source concept. Multiview 3D generation consumes all six labelled images.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "job_id": {"type": "string", "format": "uuid"}
                },
                "required": ["asset_id", "job_id"]
            }),
        },
        ToolDefinition {
            name: "asset.list_references".into(),
            description: "List an asset's reference images (generated candidates and uploads) with status Candidate / Approved / Rejected, file path, prompt, seed and model. Approved references are what asset.generate uses.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset." }
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.review_reference".into(),
            description: "Approve, reject or delete a reference image. Approving a generated candidate makes it the asset's only approved reference (candidates are different designs) and moves the asset to ReadyToGenerate; uploaded references stay approved together as multiple views.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "reference_id": { "type": "string", "description": "UUID of the reference image." },
                    "decision": { "type": "string", "enum": ["approve", "reject", "delete"] }
                },
                "required": ["reference_id", "decision"]
            }),
        },
        ToolDefinition {
            name: "asset.optimize".into(),
            description: "Repair and reinspect the current mesh. For static models whose spec prefers a closed surface, Asset Doctor also removes verified extra triangles and fills simple planar triangular or quadrilateral openings. Returns remaining defects and the verified version ID. A registered GLB keeps its source version if both cleanup attempts worsen topology. An external file is repaired into a sibling copy.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset to repair/optimize (or use 'id')." },
                    "id": { "type": "string", "description": "Alternative asset UUID parameter." },
                    "file_path": { "type": "string", "description": "Optional explicit path to the 3D mesh file." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.inspect".into(),
            description: "Run Asset Doctor inspection on an asset to evaluate geometry, normals, UV layout, materials, and overall health score (0-100).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset to inspect (or use 'id')." },
                    "id": { "type": "string", "description": "Alternative asset UUID parameter." },
                    "file_path": { "type": "string", "description": "Optional path to the 3D file." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.export".into(),
            description: "Export the current asset model, or export its already generated LOD levels together with a manifest. Run asset.lod on the current version before including LODs. Collision built with asset.collision for the current version is included automatically (see the result's collision field).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset to export (or use 'id')." },
                    "id": { "type": "string", "description": "Alternative asset UUID parameter." },
                    "format": { "type": "string", "enum": ["glb", "obj", "fbx"], "description": "Target format. Defaults to GLB for a single model; an LOD bundle uses the engine's default (GLB or FBX)." },
                    "target_engine": { "type": "string", "enum": ["Godot", "Unity", "Unreal", "Custom"], "description": "Defaults to the asset project's engine." },
                    "target_path": { "type": "string", "description": "Optional target folder path." },
                    "include_lods": { "type": "boolean", "description": "Export a separate bundle containing the current version's LOD0 through the final level. Supports GLB or FBX." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.retopology".into(),
            description: "Rebuild the current static mesh with Blender QuadriFlow, preparing a fresh UV atlas. Saves a new GLB version and an editable Blender quad mesh. Run asset.bake to project the source materials onto it.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "target_triangles": {"type": "integer", "minimum": 32, "maximum": 200000, "description": "Approximate triangle target after export. Defaults to the asset spec or 4000."}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.bake".into(),
            description: "Bake base color, tangent-space normal, ambient occlusion, roughness, and metallic from a high-poly static mesh version onto the current version. Saves a new GLB version with embedded textures.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "source_version_id": {"type": "string", "format": "uuid", "description": "Optional high-poly source version of the same asset. Defaults to the version before retopology or decimation, or the source of the previous bake."},
                    "resolution": {"type": "integer", "enum": [64, 128, 256, 512, 1024, 2048, 4096], "description": "Map size in pixels. Defaults to the asset spec or 1024."}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.texture_with_flux".into(),
            description: "Paint a base-color texture on the current static GLB with the configured FLUX image worker. Saves a new asset version. Uses the selected approved reference by default.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid", "description": "UUID of the asset to texture."},
                    "prompt": {"type": "string", "maxLength": 1600, "description": "Optional surface appearance. Defaults to the asset spec."},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295u64, "description": "Optional unsigned 32-bit generation seed."},
                    "resolution": {"type": "integer", "enum": [512, 1024], "description": "Optional texture resolution in pixels."},
                    "reference_id": {"type": "string", "format": "uuid", "description": "Optional UUID of an approved reference. Defaults to the selected approved reference."}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.resize_textures".into(),
            description: "Downscale embedded material textures of the current mesh version, preserving aspect ratio. Saves a new GLB version only when at least one texture is reduced.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "max_size": {"type": "integer", "minimum": 4, "maximum": 8192, "description": "Maximum allowed width or height. Defaults to the asset spec or 512."}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.scale_to_spec".into(),
            description: "Scale the current mesh uniformly about its pivot so it matches the real-world size in the asset spec (dimensions.height_m, width_m or depth_m, in meters). Saves a new version unless the size already matches within 0.5%. Generation does this automatically after repair when the spec has dimensions. Run it before asset.collision.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "axis": {"type": "string", "enum": ["height", "width", "depth"], "description": "Spec dimension to match. Defaults to the first of height, width and depth that the spec sets."}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.collision".into(),
            description: "Build convex collision hulls for the current version with Blender and store them with that version (not in the model file). asset.export then embeds them as UCX_<name>_NN (Unreal) or <name>_col_NN-convcolonly (Godot), or writes a separate <name>_collision file (Unity, Custom, OBJ). A new version needs its own collision, so scale and optimize first.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "method": {"type": "string", "enum": ["decomposed", "convex", "box"], "description": "decomposed (default): several hulls that follow concave shapes; convex: one hull; box: one axis-aligned box."},
                    "max_hulls": {"type": "integer", "minimum": 1, "maximum": 32, "description": "Hull budget for decomposed collision. Default 8."}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.get_collision".into(),
            description: "Read the stored collision of the current version (or version_id): method, hull count and vertices per hull. Returns null when the version has none.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "format": "uuid"},
                    "version_id": {"type": "string", "format": "uuid"}
                },
                "required": ["asset_id"]
            }),
        },
        ToolDefinition {
            name: "asset.decimate".into(),
            description: "Decimate the asset's current version by ratio or target face count (Blender). The result becomes a new current version (version_id); the previous one stays available.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset to decimate." },
                    "id": { "type": "string", "description": "Alternative asset UUID parameter." },
                    "ratio": { "type": "number", "description": "Decimation ratio between 0.01 and 1.0." },
                    "target_faces": { "type": "integer", "description": "Target face count." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.lod".into(),
            description: "Generate LODs for the asset's current version with Blender (ratios from the lod_ratios setting, default 1, 0.5, 0.25, 0.1). The LODs are stored with that version.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string", "description": "UUID of the asset to generate LODs for." },
                    "id": { "type": "string", "description": "Alternative asset UUID parameter." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.scan".into(),
            description: "Scan project directory for existing 3D models (.glb, .gltf, .fbx, .obj) and import them into Ludium registry.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project." },
                    "path": { "type": "string", "description": "Optional custom directory path to scan." }
                }
            }),
        },
        ToolDefinition {
            name: "game.audit".into(),
            description: "Run dynamic AI Critic audit on the Game Design Document (evaluating mechanics depth, balance, orphan entities without models, and gaps).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." }
                }
            }),
        },

        // Art Style Tools
        ToolDefinition {
            name: "style.get".into(),
            description: "Get the Art Style Guide for a project (style description, geometry guidelines, texture principles, character rules, avoid traits).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." }
                }
            }),
        },
        ToolDefinition {
            name: "style.update".into(),
            description: "Update the project Art Style Guide parameters and constraints.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." },
                    "style_description": { "type": "string", "description": "Overall visual style description." },
                    "geometry": { "type": "string", "description": "Geometry rules and polycount standards." },
                    "textures": { "type": "string", "description": "Texture and PBR material rules." },
                    "characters": { "type": "string", "description": "Character proportions, costume, and design rules." },
                    "environment": { "type": "string", "description": "World and architectural motifs." },
                    "avoid": { "type": "string", "description": "Forbidden traits and styles to prevent in prompts." },
                    "reference_image_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional list of reference image UUIDs." }
                }
            }),
        },

        // Job Queue Tools
        ToolDefinition {
            name: "jobs.list".into(),
            description: "List all background generation and optimization jobs for a project.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." }
                }
            }),
        },
        ToolDefinition {
            name: "jobs.get".into(),
            description: "Get the status, progress (0.0 - 1.0), and details of a specific job.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "UUID of the job." }
                },
                "required": ["id"]
            }),
        },
        ToolDefinition {
            name: "jobs.cancel".into(),
            description: "Cancel a queued or running job (also stops the Direct3D-V3 worker process).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "UUID of the job." }
                },
                "required": ["id"]
            }),
        },
        ToolDefinition {
            name: "asset.plan".into(),
            description: "Automatically parse GDD sections and generate recommended production assets scaled by project stage (Prototype vs Production).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." }
                }
            }),
        },
        ToolDefinition {
            name: "asset.detect_reuse".into(),
            description: "Analyze proposed asset names against the existing asset catalog to suggest material/texture variants and save mesh generation budget.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of the project. Defaults to active project." },
                    "proposed_names": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "List of asset concept names to check for reuse opportunities."
                    }
                },
                "required": ["proposed_names"]
            }),
        },
        ToolDefinition {
            name: "runtime.get_health".into(),
            description: "Run the full runtime health check (GPU, Docker, Ollama, Qwen, Direct3D-V3 supervisor, metrics, inference test, reference image worker).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        },
        ToolDefinition {
            name: "runtime.get_gpu_status".into(),
            description: "Query physical GPU VRAM metrics (total, used, free MB), current VRAM State Machine state, and active AI profile.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        },
        ToolDefinition {
            name: "runtime.get_ai_memory".into(),
            description: "Inspect project AI Memory and token budget allocation (up to 262,144 tokens).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "description": "Optional UUID of project." }
                }
            }),
        },
    ]);
    tools
}

pub async fn call_tool(state: &AppState, tool_name: &str, arguments: &Value) -> ToolCallResult {
    match tool_name {
        "game.list_projects" | "game.create_project" | "game.update_project" => {
            crate::project_tools::call(state, tool_name, arguments).await
        }
        "game.create_section" | "game.update_brief" => {
            crate::design_tools::call(state, tool_name, arguments).await
        }
        "asset.get_spec" | "asset.save_spec" | "asset.apply_plan" | "asset.upload_references" => {
            crate::asset_workflow_tools::call(state, tool_name, arguments).await
        }
        // --- game.get_project ---
        "game.get_project" => {
            let proj = if let Some(s) = arguments
                .get("project_id")
                .or_else(|| arguments.get("id"))
                .and_then(|v| v.as_str())
            {
                let id = match Uuid::parse_str(s) {
                    Ok(id) => id,
                    Err(_) => {
                        return ToolCallResult::error(format!("Invalid project_id UUID: {}", s));
                    }
                };
                project_service::get_project(state, id).await
            } else if let Some(id) = state.current_project_id().await {
                project_service::get_project(state, id).await
            } else {
                let list = project_service::list_projects(state).await;
                match list {
                    Ok(projects) => Ok(projects.into_iter().next()),
                    Err(e) => Err(e),
                }
            };

            match proj {
                Ok(Some(p)) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&p).unwrap_or_default())
                }
                Ok(None) => ToolCallResult::error("No project found"),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- game.get_design ---
        "game.get_design" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match gdd_service::get_design(state, proj_id).await {
                Ok(Some(gdd)) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&gdd).unwrap_or_default())
                }
                Ok(None) => ToolCallResult::error("No GDD found for project"),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- game.update_design ---
        "game.update_design" => {
            let proj_id = match resolve_project_id_for_mutation(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let sec_id = match get_required_uuid(arguments, "section_id") {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            let title = arguments
                .get("title")
                .and_then(|v| v.as_str())
                .map(String::from);
            let content = arguments
                .get("content")
                .and_then(|v| v.as_str())
                .map(String::from);
            let status = match arguments.get("status").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_section_status(s) {
                    Ok(st) => Some(st),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            match gdd_service::update_section(state, proj_id, sec_id, title, content, status).await
            {
                Ok(sec) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&sec).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.list ---
        "asset.list" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            let category_filter = match arguments.get("category").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_category(s) {
                    Ok(c) => Some(c),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            let status_filter = match arguments.get("status").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_status(s) {
                    Ok(st) => Some(st),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            match asset_service::list_assets(state, proj_id, None).await {
                Ok(mut assets) => {
                    if let Some(cat) = category_filter {
                        assets.retain(|a| a.category == cat);
                    }
                    if let Some(st) = status_filter {
                        assets.retain(|a| a.status == st);
                    }
                    ToolCallResult::text(serde_json::to_string_pretty(&assets).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.get ---
        "asset.get" => {
            let id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match asset_service::get_asset(state, id).await {
                Ok(Some(a)) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&a).unwrap_or_default())
                }
                Ok(None) => ToolCallResult::error(format!("Asset {} not found", id)),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.create ---
        "asset.create" => {
            let proj_id = match resolve_project_id_for_mutation(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let name = match arguments.get("name").and_then(|v| v.as_str()) {
                Some(n) if !n.trim().is_empty() => n.trim().to_string(),
                _ => return ToolCallResult::error("Missing or empty required argument: 'name'"),
            };

            let at = match arguments.get("asset_type").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_type(s) {
                    Ok(t) => t,
                    Err(e) => return ToolCallResult::error(e),
                },
                None => AssetType::Prop,
            };

            let cat = match arguments.get("category").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_category(s) {
                    Ok(c) => c,
                    Err(e) => return ToolCallResult::error(e),
                },
                None => AssetCategory::Props,
            };

            match asset_service::create_asset(state, proj_id, name, at, cat).await {
                Ok(a) => ToolCallResult::text(serde_json::to_string_pretty(&a).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.update ---
        "asset.update" => {
            let id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            let asset_type = match arguments.get("asset_type").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_type(s) {
                    Ok(t) => Some(t),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            let category = match arguments.get("category").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_category(s) {
                    Ok(c) => Some(c),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            let status = match arguments.get("status").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_status(s) {
                    Ok(st) => Some(st),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            let source = match arguments.get("source").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_source(s) {
                    Ok(src) => Some(src),
                    Err(e) => return ToolCallResult::error(e),
                },
                None => None,
            };

            let req = UpdateAssetRequest {
                name: arguments
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                asset_type,
                category,
                status,
                source,
                reusable: arguments.get("reusable").and_then(|v| v.as_bool()),
                style: arguments
                    .get("style")
                    .and_then(|v| v.as_str())
                    .map(String::from),
            };

            match asset_service::update_asset(state, id, req).await {
                Ok(a) => ToolCallResult::text(serde_json::to_string_pretty(&a).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.search ---
        "asset.search" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let query = arguments
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();

            match asset_service::search_assets(state, proj_id, query).await {
                Ok(assets) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&assets).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.generate_spec ---
        "asset.generate_spec" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let title = match arguments.get("title").and_then(|v| v.as_str()) {
                Some(t) if !t.trim().is_empty() => t.trim(),
                _ => return ToolCallResult::error("Missing required argument: 'title'"),
            };
            let cat = match arguments.get("category").and_then(|v| v.as_str()) {
                Some(s) => match parse_flexible_category(s) {
                    Ok(c) => c,
                    Err(e) => return ToolCallResult::error(e),
                },
                None => AssetCategory::Props,
            };
            let asset_id = if let Some(s) = arguments
                .get("asset_id")
                .or_else(|| arguments.get("id"))
                .and_then(|v| v.as_str())
            {
                if s.trim().is_empty() {
                    None
                } else {
                    match Uuid::parse_str(s.trim()) {
                        Ok(u) => Some(u),
                        Err(_) => {
                            return ToolCallResult::error(format!("Invalid asset_id UUID: {}", s));
                        }
                    }
                }
            } else {
                None
            };

            match planner_service::generate_asset_spec(state, proj_id, asset_id, title, cat).await {
                Ok(spec) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&spec).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.generate ---
        "asset.generate" => {
            let asset_id = match arguments
                .get("asset_id")
                .or_else(|| arguments.get("id"))
                .and_then(|v| v.as_str())
                .map(str::trim)
            {
                Some(s) if !s.is_empty() => match Uuid::parse_str(s) {
                    Ok(u) => u,
                    Err(_) => return ToolCallResult::error(format!("Invalid asset_id UUID: {}", s)),
                },
                _ => {
                    return ToolCallResult::error(
                        "Missing required argument 'asset_id': create the asset first (asset.create), then generate it",
                    );
                }
            };
            let seed = arguments.get("seed").and_then(|v| v.as_i64());

            // Reference images: any mix of file paths and base64 payloads
            let mut images = Vec::new();
            let mut paths: Vec<String> = Vec::new();
            if let Some(p) = arguments.get("image_path").and_then(|v| v.as_str()) {
                paths.push(p.to_string());
            }
            if let Some(arr) = arguments.get("image_paths").and_then(|v| v.as_array()) {
                paths.extend(arr.iter().filter_map(|v| v.as_str().map(String::from)));
            }
            for path in &paths {
                let safe_p = match validate_safe_input_path(path) {
                    Ok(p) => p,
                    Err(e) => {
                        return ToolCallResult::error(format!(
                            "Forbidden image path '{}': {}",
                            path, e
                        ));
                    }
                };
                match tokio::fs::read(&safe_p).await {
                    Ok(bytes) => images.push(generation_service::ReferenceImage {
                        bytes,
                        filename: safe_p
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "reference.png".into()),
                    }),
                    Err(e) => {
                        return ToolCallResult::error(format!(
                            "Failed to read image file at '{}': {}",
                            path, e
                        ));
                    }
                }
            }
            if let Some(b64) = arguments.get("image_base64").and_then(|v| v.as_str()) {
                let clean = match b64.find(";base64,") {
                    Some(idx) => &b64[idx + 8..],
                    None => b64,
                };
                use base64::prelude::*;
                match BASE64_STANDARD.decode(clean.trim()) {
                    Ok(bytes) => images.push(generation_service::ReferenceImage {
                        bytes,
                        filename: "reference.png".into(),
                    }),
                    Err(e) => {
                        return ToolCallResult::error(format!("Invalid base64 image data: {}", e));
                    }
                }
            }

            let mode = match arguments.get("geometry_mode") {
                None => generation_service::GeometryMode::Auto,
                Some(value) => match serde_json::from_value(value.clone()) {
                    Ok(mode) => mode,
                    Err(_) => return ToolCallResult::error("geometry_mode must be auto, single or multiview"),
                },
            };
            let set_id = match arguments.get("view_set_id") {
                None => None,
                Some(value) => match value.as_str().and_then(|s| Uuid::parse_str(s).ok()) {
                    Some(id) => Some(id),
                    None => return ToolCallResult::error("view_set_id must be a UUID"),
                },
            };
            let surface = match arguments.get("surface_reference").cloned().map(serde_json::from_value).transpose() {
                Ok(surface) => surface.unwrap_or_default(),
                Err(_) => return ToolCallResult::error("surface_reference must be rgb or flux_white_clay"),
            };
            match generation_service::start_generation_with_surface(
                state,
                generation_service::GenerateAssetRequest {
                    asset_id,
                    images,
                    seed,
                },
                mode,
                set_id,
                surface,
            )
            .await
            {
                Ok(job) => ToolCallResult::text(format!(
                    "Generation started as job {}. Poll jobs.get until status is Ready, Failed or Cancelled; \
                     on Ready the model is the asset's current version and the asset is in Review.\n{}",
                    job.id,
                    serde_json::to_string_pretty(&job).unwrap_or_default()
                )),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- memory.list_decisions ---
        "memory.list_decisions" => {
            let project_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            match memory_service::list_decisions(state, project_id).await {
                Ok(d) => ToolCallResult::text(serde_json::to_string_pretty(&d).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- memory.record_decision ---
        "memory.record_decision" => {
            let project_id = match resolve_project_id_for_mutation(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let text = |key: &str| arguments.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
            let alternatives = arguments
                .get("alternatives")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let impact = arguments.get("impact").and_then(|v| v.as_str()).map(String::from);
            match memory_service::record_decision(
                state,
                project_id,
                &text("title"),
                &text("rationale"),
                alternatives,
                impact,
            )
            .await
            {
                Ok(d) => ToolCallResult::text(serde_json::to_string_pretty(&d).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.history ---
        "asset.history" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let asset = match asset_service::get_asset(state, asset_id).await {
                Ok(Some(a)) => a,
                Ok(None) => return ToolCallResult::error(format!("Asset {asset_id} not found")),
                Err(e) => return ToolCallResult::error(e.to_string()),
            };
            let history = async {
                let mut versions = Vec::new();
                for v in asset_service::list_asset_versions(state, asset_id).await? {
                    let lods = doctor_service::list_version_lods(state, v.version_id).await?;
                    versions.push(json!({
                        "version_id": v.version_id,
                        "version_number": v.version_number,
                        "current": asset.current_version_id == Some(v.version_id),
                        "source": v.source,
                        "file_path": v.file_path,
                        "created_at": v.created_at,
                        "health_score": v.health_score,
                        "provenance": v.provenance,
                        "lods": lods,
                    }));
                }
                let specs = planner_service::list_spec_revisions(state, asset_id).await?;
                let health = doctor_service::latest_health_report(state, asset_id).await?;
                Ok::<_, ludium_core::error::LudiumError>(json!({
                    "asset_id": asset_id,
                    "current_version_id": asset.current_version_id,
                    "versions": versions,
                    "spec_revisions": specs,
                    "current_health": health,
                }))
            };
            match history.await {
                Ok(v) => ToolCallResult::text(serde_json::to_string_pretty(&v).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.set_version ---
        "asset.set_version" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let version_id = match arguments
                .get("version_id")
                .and_then(|v| v.as_str())
                .map(|s| Uuid::parse_str(s.trim()))
            {
                Some(Ok(id)) => id,
                Some(Err(_)) => return ToolCallResult::error("Invalid version_id UUID"),
                None => return ToolCallResult::error("Missing required argument 'version_id'"),
            };
            match asset_service::set_current_version(state, asset_id, version_id).await {
                Ok(asset) => ToolCallResult::text(serde_json::to_string_pretty(&asset).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.generate_reference ---
        "asset.generate_reference" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let count = match arguments.get("count") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_u64() {
                    Some(n) => Some(n.min(u32::MAX as u64) as u32),
                    None => return ToolCallResult::error("'count' must be a positive integer"),
                },
            };
            let text = |key: &str| arguments.get(key).and_then(|v| v.as_str()).map(String::from);
            match reference_service::start_reference_generation(
                state,
                reference_service::GenerateReferencesRequest {
                    asset_id,
                    count,
                    seed: arguments.get("seed").and_then(|v| v.as_i64()),
                    prompt: text("prompt"),
                    negative_prompt: text("negative_prompt"),
                },
            )
            .await
            {
                Ok(job) => ToolCallResult::text(format!(
                    "Reference generation started as job {}. Poll jobs.get until Ready, then call \
                     asset.list_references and approve one candidate with asset.review_reference.\n{}",
                    job.id,
                    serde_json::to_string_pretty(&job).unwrap_or_default()
                )),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        "asset.regenerate_reference_view" => {
            let asset_id = match get_required_uuid(arguments, "asset_id") {
                Ok(id) => id,
                Err(error) => return ToolCallResult::error(error),
            };
            let reference_id = match get_required_uuid(arguments, "reference_id") {
                Ok(id) => id,
                Err(error) => return ToolCallResult::error(error),
            };
            match reference_service::start_reference_view_regeneration(
                state,
                asset_id,
                reference_id,
                None,
            )
            .await
            {
                Ok(job) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&job).unwrap_or_default())
                }
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }

        "asset.prepare_front" => {
            let aid = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id, Err(error) => return ToolCallResult::error(error),
            };
            let Some(reference) = arguments.get("reference_id").and_then(Value::as_str).and_then(|v| Uuid::parse_str(v).ok()) else {
                return ToolCallResult::error("reference_id must be a UUID");
            };
            let Some(landmark) = arguments.get("front_landmark").and_then(Value::as_str) else {
                return ToolCallResult::error("Describe which face or feature should face the camera");
            };
            match reference_service::start_front_reference(
                state, aid, reference, landmark.to_string(), arguments.get("seed").and_then(Value::as_i64),
            ).await {
                Ok(job) => ToolCallResult::text(json!(job).to_string()),
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }
        "asset.generate_views" | "asset.approve_views" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(error) => return ToolCallResult::error(error),
            };
            let generate = tool_name == "asset.generate_views";
            let key = if generate { "reference_id" } else { "job_id" };
            let Some(id) = arguments.get(key).and_then(Value::as_str).and_then(|id| Uuid::parse_str(id).ok()) else {
                return ToolCallResult::error(format!("{key} must be a UUID"));
            };
            let result = if generate {
                let seed = arguments.get("seed").and_then(Value::as_i64);
                match arguments.get("source").and_then(Value::as_str).unwrap_or("object") {
                    "object" => reference_service::start_object_reference_views(state, asset_id, id, arguments.get("front_landmark").and_then(Value::as_str).map(str::to_owned), arguments.get("source_pose").and_then(Value::as_str).map(str::to_owned), seed, arguments.get("camera_seed").and_then(Value::as_i64)).await,
                    "predicted" => reference_service::start_predicted_reference_views(state, asset_id, id, seed).await,
                    "flux" => reference_service::start_flux_reference_views(state, asset_id, id, seed).await,
                    "guided" => reference_service::start_reference_views(state, asset_id, id, seed).await,
                    _ => return ToolCallResult::error("source must be object, guided, flux or predicted"),
                }.map(|job| json!(job))
            } else {
                reference_service::approve_reference_views(state, asset_id, id).await.map(|refs| json!(refs))
            };
            match result {
                Ok(value) => ToolCallResult::text(value.to_string()),
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }

        // --- asset.list_references ---
        "asset.list_references" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            match reference_service::list_references(state, asset_id).await {
                Ok(refs) => ToolCallResult::text(serde_json::to_string_pretty(&refs).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.review_reference ---
        "asset.review_reference" => {
            let reference_id = match arguments
                .get("reference_id")
                .or_else(|| arguments.get("id"))
                .and_then(|v| v.as_str())
                .map(|s| Uuid::parse_str(s.trim()))
            {
                Some(Ok(id)) => id,
                Some(Err(_)) => return ToolCallResult::error("Invalid reference_id UUID"),
                None => return ToolCallResult::error("Missing required argument 'reference_id'"),
            };
            let decision = arguments
                .get("decision")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let result = match decision.as_str() {
                "approve" => reference_service::approve_reference(state, reference_id)
                    .await
                    .map(|r| serde_json::to_string_pretty(&r).unwrap_or_default()),
                "reject" => reference_service::reject_reference(state, reference_id)
                    .await
                    .map(|r| serde_json::to_string_pretty(&r).unwrap_or_default()),
                "delete" => reference_service::delete_reference(state, reference_id)
                    .await
                    .map(|()| format!("Reference {reference_id} deleted")),
                other => {
                    return ToolCallResult::error(format!(
                        "Invalid decision '{other}': use approve, reject or delete"
                    ));
                }
            };
            match result {
                Ok(text) => ToolCallResult::text(text),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.optimize ---
        "asset.optimize" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let file_path = arguments
                .get("file_path")
                .and_then(|v| v.as_str())
                .map(std::path::PathBuf::from);

            if file_path.is_none() {
                match asset_service::get_asset(state, asset_id).await {
                    Ok(Some(_)) => {}
                    Ok(None) => {
                        return ToolCallResult::error(format!("Asset {} not found", asset_id));
                    }
                    Err(e) => return ToolCallResult::error(e.to_string()),
                }
            }

            match doctor_service::repair_asset(state, asset_id, file_path).await {
                Ok(report) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&report).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.inspect ---
        "asset.inspect" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let file_path = arguments
                .get("file_path")
                .and_then(|v| v.as_str())
                .map(std::path::PathBuf::from);

            if file_path.is_none() {
                match asset_service::get_asset(state, asset_id).await {
                    Ok(Some(_)) => {}
                    Ok(None) => {
                        return ToolCallResult::error(format!("Asset {} not found", asset_id));
                    }
                    Err(e) => return ToolCallResult::error(e.to_string()),
                }
            }

            match doctor_service::inspect_asset(state, asset_id, file_path).await {
                Ok(report) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&report).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.export ---
        "asset.export" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let include_lods = match arguments.get("include_lods") {
                None => false,
                Some(Value::Bool(value)) => *value,
                Some(_) => return ToolCallResult::error("include_lods must be a boolean"),
            };
            let format = arguments.get("format").and_then(Value::as_str).map(str::to_string)
                .or_else(|| (!include_lods).then(|| "glb".into()));
            let target_engine = match arguments.get("target_engine").and_then(Value::as_str) {
                Some(engine) => match GameEngine::from_str(engine) {
                    Ok(engine) => Some(engine),
                    Err(_) => return ToolCallResult::error(format!("Unknown target engine: {engine}")),
                },
                None => None,
            };
            let target_path = arguments.get("target_path").and_then(|v| v.as_str());

            let dest_dir = if let Some(tp) = target_path {
                match validate_safe_input_path(tp) {
                    Ok(_) => Some(std::path::PathBuf::from(tp)),
                    Err(e) => return ToolCallResult::error(format!("Invalid target_path: {}", e)),
                }
            } else {
                None
            };

            match doctor_service::export_asset_files(state, asset_id, target_engine, format, dest_dir, include_lods).await {
                Ok(res) => ToolCallResult::text(serde_json::to_string_pretty(&res).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        "asset.paint_mesh" => {
            let request=match serde_json::from_value(arguments.clone()) {
                Ok(q)=>q, Err(e)=>return ToolCallResult::error(format!("Invalid paint request: {e}")),
            };
            match ludium_api::services::mesh_paint::run(state,request).await {
                Ok(value)=>ToolCallResult::text(value.to_string()),Err(e)=>ToolCallResult::error(e.to_string()),
            }
        }
        "asset.retopology" | "asset.bake" | "asset.resize_textures" | "asset.texture_with_flux"
        | "asset.scale_to_spec" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(error) => return ToolCallResult::error(error),
            };
            let mut input = arguments.clone();
            input["operation"] = json!(tool_name.trim_start_matches("asset."));
            let operation = match serde_json::from_value::<doctor_service::MeshOptimization>(input) {
                Ok(operation) => operation,
                Err(error) => return ToolCallResult::error(format!("Invalid mesh optimization options: {error}")),
            };
            match doctor_service::optimize_mesh(state, asset_id, operation).await {
                Ok(result) => ToolCallResult::text(serde_json::to_string_pretty(&result).unwrap_or_default()),
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }

        "asset.collision" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(error) => return ToolCallResult::error(error),
            };
            let method = match arguments.get("method") {
                None | Some(Value::Null) => None,
                Some(value) => match serde_json::from_value::<doctor_service::CollisionMethod>(value.clone()) {
                    Ok(method) => Some(method),
                    Err(_) => return ToolCallResult::error("method must be decomposed, convex or box"),
                },
            };
            let max_hulls = match arguments.get("max_hulls") {
                None | Some(Value::Null) => None,
                Some(value) => match value.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(n) => Some(n),
                    None => return ToolCallResult::error("max_hulls must be a whole number"),
                },
            };
            match doctor_service::generate_collision(state, asset_id, method, max_hulls).await {
                Ok(result) => ToolCallResult::text(serde_json::to_string_pretty(&result).unwrap_or_default()),
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }

        "asset.get_collision" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(error) => return ToolCallResult::error(error),
            };
            let version_id = match arguments.get("version_id").and_then(Value::as_str) {
                Some(id) => match Uuid::parse_str(id) {
                    Ok(id) => Some(id),
                    Err(_) => return ToolCallResult::error("version_id must be a UUID"),
                },
                None => None,
            };
            match doctor_service::get_collision(state, asset_id, version_id).await {
                Ok(result) => ToolCallResult::text(serde_json::to_string_pretty(&result).unwrap_or_default()),
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }

        // --- asset.decimate ---
        "asset.decimate" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let ratio = arguments.get("ratio").and_then(|v| v.as_f64()).map(|f| f as f32);
            let target_faces = arguments.get("target_faces").and_then(|v| v.as_u64());

            match doctor_service::decimate_asset(state, asset_id, ratio, target_faces, None).await {
                Ok(res) => ToolCallResult::text(serde_json::to_string_pretty(&res).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.lod ---
        "asset.lod" => {
            let asset_id = match get_uuid_id_or_asset_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match doctor_service::generate_lods(state, asset_id, None).await {
                Ok(res) => ToolCallResult::text(serde_json::to_string_pretty(&res).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.scan ---
        "asset.scan" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            let custom_path = arguments.get("path").and_then(|v| v.as_str()).map(std::path::PathBuf::from);

            match asset_service::scan_and_import_project_assets(state, proj_id, custom_path).await {
                Ok(assets) => ToolCallResult::text(serde_json::to_string_pretty(&assets).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- game.audit ---
        "game.audit" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match gdd_service::audit_gdd(state, proj_id).await {
                Ok(report) => ToolCallResult::text(serde_json::to_string_pretty(&report).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }


        // --- style.get ---
        "style.get" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match style_service::get_style(state, proj_id).await {
                Ok(guide) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&guide).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- style.update ---
        "style.update" => {
            let proj_id = match resolve_project_id_for_mutation(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            let reference_image_ids = arguments
                .get("reference_image_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().and_then(|s| Uuid::parse_str(s).ok()))
                        .collect::<Vec<Uuid>>()
                });

            let req = UpdateStyleRequest {
                style_description: arguments
                    .get("style_description")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                geometry: arguments
                    .get("geometry")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                textures: arguments
                    .get("textures")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                characters: arguments
                    .get("characters")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                environment: arguments
                    .get("environment")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                avoid: arguments
                    .get("avoid")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                reference_image_ids,
            };

            match style_service::update_style(state, proj_id, req).await {
                Ok(guide) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&guide).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- jobs.list ---
        "jobs.list" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match job_service::list_jobs(state, proj_id).await {
                Ok(jobs) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&jobs).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- jobs.get ---
        "jobs.get" => {
            let id = match get_uuid_id_or_job_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match job_service::get_job(state, id).await {
                Ok(Some(j)) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&j).unwrap_or_default())
                }
                Ok(None) => ToolCallResult::error(format!("Job {} not found", id)),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- jobs.cancel ---
        "jobs.cancel" => {
            let id = match get_uuid_id_or_job_id(arguments) {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            match job_service::cancel_job(state, id).await {
                Ok(j) => ToolCallResult::text(serde_json::to_string_pretty(&j).unwrap_or_default()),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.plan / planner.plan_assets ---
        "asset.plan" | "planner.plan_assets" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            match planner_service::plan_assets_from_gdd(state, proj_id).await {
                Ok(planned) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&planned).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- asset.detect_reuse / planner.detect_reuse ---
        "asset.detect_reuse" | "planner.detect_reuse" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };

            let proposed_names = arguments
                .get("proposed_names")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect::<Vec<String>>()
                })
                .unwrap_or_default();

            if proposed_names.is_empty() {
                return ToolCallResult::error(
                    "Missing required argument: 'proposed_names' (non-empty array of strings)",
                );
            }

            match planner_service::detect_asset_reuse(state, proj_id, proposed_names).await {
                Ok(suggestions) => ToolCallResult::text(
                    serde_json::to_string_pretty(&suggestions).unwrap_or_default(),
                ),
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        // --- runtime.get_health ---
        "runtime.get_health" => {
            let bridge = generation_service::worker_bridge(state).await;
            let geometry = ludium_api::providers::GeometryProvider::new(bridge.clone());
            let image_gen = ludium_api::providers::ImageGenProvider::new(bridge);
            let llm = ludium_api::services::llm_config::resolve_llm(state).await;
            let report = state
                .runtime_manager
                .run_runtime_health_check(state, &llm, &geometry, &image_gen)
                .await;
            ToolCallResult::text(serde_json::to_string_pretty(&report).unwrap_or_default())
        }

        // --- runtime.get_gpu_status ---
        "runtime.get_gpu_status" => {
            let state_enum = state.gpu_scheduler.current_state().await;
            let metrics = state.gpu_scheduler.query_actual_vram().await;
            let profile = state.runtime_manager.active_profile().await;
            let val = json!({
                "state": format!("{:?}", state_enum),
                "metrics": metrics,
                "profile": profile,
            });
            ToolCallResult::text(serde_json::to_string_pretty(&val).unwrap_or_default())
        }

        // --- runtime.get_ai_memory ---
        "runtime.get_ai_memory" => {
            let proj_id = match resolve_project_id(state, arguments).await {
                Ok(id) => id,
                Err(e) => return ToolCallResult::error(e),
            };
            match ludium_api::services::llm_service::get_ai_memory_usage(state, proj_id).await {
                Ok(mem) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&mem).unwrap_or_default())
                }
                Err(e) => ToolCallResult::error(e.to_string()),
            }
        }

        other => ToolCallResult::error(format!("Unknown tool: {}", other)),
    }
}

pub fn parse_flexible_status(s: &str) -> Result<AssetStatus, String> {
    let clean = s.trim().to_lowercase().replace(['_', '-', ' '], "");
    match clean.as_str() {
        "planned" => Ok(AssetStatus::Planned),
        "needsspec" => Ok(AssetStatus::NeedsSpec),
        "specready" => Ok(AssetStatus::SpecReady),
        "readytogenerate" | "referenceapproved" => Ok(AssetStatus::ReadyToGenerate),
        "generating" => Ok(AssetStatus::Generating),
        "generated" | "meshgenerated" => Ok(AssetStatus::Generated),
        "processing" | "inspecting" => Ok(AssetStatus::Processing),
        "review" | "inreview" | "readyforreview" => Ok(AssetStatus::Review),
        "approved" => Ok(AssetStatus::Approved),
        "exported" => Ok(AssetStatus::Exported),
        _ => Err(format!(
            "Invalid status '{}'. Allowed: Planned, NeedsSpec, SpecReady, ReadyToGenerate, Generating, Generated, Processing, Review, Approved, Exported",
            s
        )),
    }
}

pub fn parse_flexible_category(s: &str) -> Result<AssetCategory, String> {
    let clean = s.trim().to_lowercase().replace(['_', '-', ' '], "");
    match clean.as_str() {
        "characters" | "character" => Ok(AssetCategory::Characters),
        "weapons" | "weapon" => Ok(AssetCategory::Weapons),
        "props" | "prop" => Ok(AssetCategory::Props),
        "buildings" | "building" | "architecture" => Ok(AssetCategory::Buildings),
        "environment" | "environments" => Ok(AssetCategory::Environment),
        "vehicles" | "vehicle" => Ok(AssetCategory::Vehicles),
        "ui" => Ok(AssetCategory::UI),
        "effects" | "effect" | "vfx" => Ok(AssetCategory::Effects),
        "audio" | "music" | "sound" => Ok(AssetCategory::Audio),
        _ => AssetCategory::from_str(s).map_err(|_| format!(
            "Invalid category '{}'. Allowed: Characters, Weapons, Props, Buildings, Environment, Vehicles, UI, Effects, Audio",
            s
        )),
    }
}

pub fn parse_flexible_type(s: &str) -> Result<AssetType, String> {
    let clean = s.trim().to_lowercase().replace(['_', '-', ' '], "");
    match clean.as_str() {
        "model3d" | "model" | "3d" => Ok(AssetType::Model3D),
        "character" => Ok(AssetType::Character),
        "environment" => Ok(AssetType::Environment),
        "prop" => Ok(AssetType::Prop),
        "weapon" => Ok(AssetType::Weapon),
        "vehicle" => Ok(AssetType::Vehicle),
        "building" => Ok(AssetType::Building),
        "sprite2d" | "sprite" => Ok(AssetType::Sprite2D),
        "texture" => Ok(AssetType::Texture),
        "material" => Ok(AssetType::Material),
        "icon" => Ok(AssetType::Icon),
        "uielement" | "ui" => Ok(AssetType::UIElement),
        "animation" => Ok(AssetType::Animation),
        "vfx" => Ok(AssetType::VFX),
        "audio" => Ok(AssetType::Audio),
        "music" => Ok(AssetType::Music),
        _ => AssetType::from_str(s).map_err(|_| format!("Invalid asset_type '{}'", s)),
    }
}

pub fn parse_flexible_section_status(s: &str) -> Result<SectionStatus, String> {
    let clean = s.trim().to_lowercase().replace(['_', '-', ' '], "");
    match clean.as_str() {
        "draft" => Ok(SectionStatus::Draft),
        "inprogress" => Ok(SectionStatus::InProgress),
        "review" | "inreview" => Ok(SectionStatus::Review),
        "approved" => Ok(SectionStatus::Approved),
        _ => SectionStatus::from_str(s).map_err(|_| {
            format!(
                "Invalid section status '{}'. Allowed: Draft, InProgress, Review, Approved",
                s
            )
        }),
    }
}

pub fn parse_flexible_source(s: &str) -> Result<AssetSource, String> {
    let clean = s.trim().to_lowercase().replace(['_', '-', ' '], "");
    match clean.as_str() {
        "aiplanned" | "planned" => Ok(AssetSource::AiPlanned),
        "aigenerated" | "generated" => Ok(AssetSource::AiGenerated),
        "manuallycreated" | "manual" => Ok(AssetSource::ManuallyCreated),
        "imported" | "import" => Ok(AssetSource::Imported),
        _ => AssetSource::from_str(s).map_err(|_| {
            format!(
                "Invalid source '{}'. Allowed: AiPlanned, AiGenerated, ManuallyCreated, Imported",
                s
            )
        }),
    }
}

fn get_uuid_id_or_asset_id(args: &Value) -> Result<Uuid, String> {
    args.get("id")
        .or_else(|| args.get("asset_id"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required argument: 'id' (or 'asset_id')".to_string())
        .and_then(|s| Uuid::parse_str(s).map_err(|_| format!("Invalid UUID: {}", s)))
}

fn get_uuid_id_or_job_id(args: &Value) -> Result<Uuid, String> {
    args.get("id")
        .or_else(|| args.get("job_id"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing required argument: 'id'".to_string())
        .and_then(|s| Uuid::parse_str(s).map_err(|_| format!("Invalid UUID: {}", s)))
}

fn get_required_uuid(args: &Value, field: &str) -> Result<Uuid, String> {
    args.get(field)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing required argument: '{}'", field))
        .and_then(|s| {
            Uuid::parse_str(s).map_err(|_| format!("Invalid UUID for '{}': {}", field, s))
        })
}

async fn resolve_project_id(state: &AppState, args: &Value) -> Result<Uuid, String> {
    if let Some(s) = args
        .get("project_id")
        .or_else(|| args.get("id"))
        .and_then(|v| v.as_str())
    {
        Uuid::parse_str(s).map_err(|_| format!("Invalid project_id UUID: {}", s))
    } else if let Some(id) = state.current_project_id().await {
        Ok(id)
    } else {
        let list = project_service::list_projects(state)
            .await
            .map_err(|e| e.to_string())?;
        list.into_iter()
            .next()
            .map(|p| p.id)
            .ok_or_else(|| "No project found".into())
    }
}

pub(crate) fn validate_safe_input_path(path_str: &str) -> Result<std::path::PathBuf, String> {
    let trimmed = path_str.trim();
    if trimmed.is_empty() {
        return Err("Path cannot be empty".into());
    }
    if trimmed.contains('\0') {
        return Err("Path contains null bytes".into());
    }

    let normalized = trimmed.replace('\\', "/");

    // Block Windows UNC paths (\\host\share, //host/share) and device namespaces (\\?\, \\.\)
    if normalized.starts_with("//") || trimmed.starts_with(r"\\") {
        return Err("UNC network and device paths are prohibited".into());
    }
    if normalized.starts_with("/?/")
        || trimmed.starts_with(r"\\?\")
        || normalized.starts_with("/./")
        || trimmed.starts_with(r"\\.\")
    {
        return Err("Device paths are prohibited".into());
    }

    // Block Alternate Data Streams (colon after drive separator, or multiple colons)
    let colon_count = trimmed.chars().filter(|&c| c == ':').count();
    if colon_count > 1 || (colon_count == 1 && trimmed.chars().nth(1) != Some(':')) {
        return Err("Alternate data streams and invalid colon characters are prohibited".into());
    }

    let p = std::path::Path::new(trimmed);
    for component in p.components() {
        match component {
            std::path::Component::ParentDir => {
                return Err("Path traversal (..) is strictly prohibited".into());
            }
            #[cfg(windows)]
            std::path::Component::Prefix(prefix) => {
                use std::path::Prefix;
                match prefix.kind() {
                    Prefix::UNC(..) | Prefix::VerbatimUNC(..) | Prefix::DeviceNS(..) => {
                        return Err("UNC network and device paths are prohibited".into());
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // Windows DOS device names: CON, PRN, AUX, NUL, COM1..9, LPT1..9
    const RESERVED_DOS_NAMES: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    for comp in normalized.split('/') {
        let stem = comp.split('.').next().unwrap_or("").to_uppercase();
        if RESERVED_DOS_NAMES.contains(&stem.as_str()) {
            return Err(format!("Reserved device name '{}' is prohibited", comp));
        }
    }

    let lower_norm = normalized.to_lowercase();
    // Unix system roots
    if lower_norm.starts_with("/etc")
        || lower_norm.starts_with("/root")
        || lower_norm.starts_with("/var")
        || lower_norm.starts_with("/proc")
        || lower_norm.starts_with("/sys")
        || lower_norm.starts_with("/dev")
    {
        return Err("Access to sensitive system paths is prohibited".into());
    }

    // Windows system roots (e.g. C:/Windows, C:/Program Files, C:/ProgramData)
    let stripped = if lower_norm.len() >= 2 && lower_norm.chars().nth(1) == Some(':') {
        &lower_norm[2..]
    } else {
        &lower_norm[..]
    };
    let win_check = stripped.trim_start_matches('/');
    if win_check.starts_with("windows")
        || win_check.starts_with("winnt")
        || win_check.starts_with("program files")
        || win_check.starts_with("programdata")
        || win_check.starts_with("system volume information")
        || win_check.starts_with("$recycle.bin")
    {
        return Err("Access to Windows system directories is prohibited".into());
    }

    // Sensitive files and credentials anywhere in path
    if lower_norm.contains(".ssh")
        || lower_norm.contains(".env")
        || lower_norm.contains(".git/")
        || lower_norm.contains(".aws")
        || lower_norm.contains(".azure")
        || lower_norm.contains(".kube")
        || lower_norm.contains("id_rsa")
        || lower_norm.contains("id_ed25519")
        || lower_norm.contains("/etc/shadow")
        || lower_norm.contains("/etc/passwd")
    {
        return Err("Access to sensitive credentials and configuration is prohibited".into());
    }

    Ok(p.to_path_buf())
}

async fn resolve_project_id_for_mutation(state: &AppState, args: &Value) -> Result<Uuid, String> {
    if let Some(s) = args
        .get("project_id")
        .or_else(|| args.get("id"))
        .and_then(|v| v.as_str())
    {
        Uuid::parse_str(s).map_err(|_| format!("Invalid project_id UUID: {}", s))
    } else if let Some(id) = state.current_project_id().await {
        Ok(id)
    } else {
        Err(
            "Mutating operations require an explicit 'project_id' or an active project in state"
                .into(),
        )
    }
}
