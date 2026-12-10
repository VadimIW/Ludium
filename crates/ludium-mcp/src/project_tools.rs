use crate::protocol::{ToolCallResult, ToolDefinition};
use ludium_api::{
    app_state::AppState,
    services::{gdd_service, project_service},
};
use ludium_core::domain::project::{GameEngine, ProjectStage, UpdateProjectRequest};
use serde::{de::DeserializeOwned, Deserialize, Deserializer};
use serde_json::{json, Value};
use std::path::PathBuf;
use uuid::Uuid;

pub(crate) fn definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "game.list_projects".into(),
            description: "List all game projects with their stage, engine, paths, and timestamps."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "game.create_project".into(),
            description: "Create a game project and initialize its starter Game Design Document."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Nonblank project name."
                    },
                    "description": {
                        "type": "string",
                        "description": "Optional short project description."
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["Godot", "Unity", "Unreal", "Custom"],
                        "description": "Game engine (default: Godot)."
                    },
                    "stage": {
                        "type": "string",
                        "enum": ["Prototype", "MVP", "VerticalSlice", "Production"],
                        "description": "Project stage (default: Prototype)."
                    }
                },
                "required": ["name"],
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "game.update_project".into(),
            description: "Update selected project metadata. Omitted fields are left unchanged; null or empty paths clear the corresponding path."
                .into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": {
                        "type": "string",
                        "description": "UUID of the project to update."
                    },
                    "name": { "type": "string", "description": "New nonblank project name." },
                    "description": { "type": "string", "description": "New project description." },
                    "engine": {
                        "type": "string",
                        "enum": ["Godot", "Unity", "Unreal", "Custom"]
                    },
                    "stage": {
                        "type": "string",
                        "enum": ["Prototype", "MVP", "VerticalSlice", "Production"]
                    },
                    "project_path": {
                        "anyOf": [{ "type": "string" }, { "type": "null" }],
                        "description": "Project directory path; null or empty clears it."
                    },
                    "assets_path": {
                        "anyOf": [{ "type": "string" }, { "type": "null" }],
                        "description": "Assets directory path; null or empty clears it."
                    }
                },
                "required": ["project_id"],
                "additionalProperties": false
            }),
        },
    ]
}

pub(crate) async fn call(state: &AppState, name: &str, arguments: &Value) -> ToolCallResult {
    match name {
        "game.list_projects" => {
            if let Err(error) = parse_arguments::<EmptyArgs>(arguments) {
                return ToolCallResult::error(error);
            }

            match project_service::list_projects(state).await {
                Ok(projects) => ToolCallResult::text(
                    serde_json::to_string_pretty(&projects).unwrap_or_else(|_| "[]".into()),
                ),
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }
        "game.create_project" => {
            let args: CreateProjectArgs = match parse_arguments(arguments) {
                Ok(args) => args,
                Err(error) => return ToolCallResult::error(error),
            };
            let name = args.name.trim();
            if name.is_empty() {
                return ToolCallResult::error("Project name must not be blank");
            }

            let project = match project_service::create_project(
                state,
                name.to_string(),
                args.description.unwrap_or_default(),
                args.engine.unwrap_or(GameEngine::Godot),
                args.stage.unwrap_or(ProjectStage::Prototype),
            )
            .await
            {
                Ok(project) => project,
                Err(error) => return ToolCallResult::error(error.to_string()),
            };

            if let Err(error) =
                gdd_service::create_default_gdd(state, project.id, &project.name).await
            {
                return ToolCallResult::error(format!(
                    "Project {} was created, but starter GDD initialization failed: {}",
                    project.id, error
                ));
            }

            ToolCallResult::text(
                serde_json::to_string_pretty(&project)
                    .unwrap_or_else(|_| format!("Project {} was created successfully", project.id)),
            )
        }
        "game.update_project" => {
            let args: UpdateProjectArgs = match parse_arguments(arguments) {
                Ok(args) => args,
                Err(error) => return ToolCallResult::error(error),
            };
            let project_id = match Uuid::parse_str(&args.project_id) {
                Ok(id) => id,
                Err(_) => {
                    return ToolCallResult::error(format!(
                        "Invalid project_id UUID: {}",
                        args.project_id
                    ));
                }
            };

            let name = match args.name {
                Some(name) if name.trim().is_empty() => {
                    return ToolCallResult::error("Project name must not be blank");
                }
                Some(name) => Some(name.trim().to_string()),
                None => None,
            };
            let project_path = match path_update("project_path", args.project_path) {
                Ok(path) => path,
                Err(error) => return ToolCallResult::error(error),
            };
            let assets_path = match path_update("assets_path", args.assets_path) {
                Ok(path) => path,
                Err(error) => return ToolCallResult::error(error),
            };

            let request = UpdateProjectRequest {
                name,
                description: args.description,
                stage: args.stage,
                engine: args.engine,
                project_path,
                assets_path,
            };

            match project_service::update_project(state, project_id, request).await {
                Ok(project) => {
                    ToolCallResult::text(serde_json::to_string_pretty(&project).unwrap_or_else(
                        |_| format!("Project {} was updated successfully", project.id),
                    ))
                }
                Err(error) => ToolCallResult::error(error.to_string()),
            }
        }
        other => ToolCallResult::error(format!("Unknown project tool: {other}")),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyArgs {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateProjectArgs {
    name: String,
    description: Option<String>,
    engine: Option<GameEngine>,
    stage: Option<ProjectStage>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateProjectArgs {
    project_id: String,
    name: Option<String>,
    description: Option<String>,
    engine: Option<GameEngine>,
    stage: Option<ProjectStage>,
    #[serde(default)]
    project_path: PathPatch,
    #[serde(default)]
    assets_path: PathPatch,
}

#[derive(Default)]
enum PathPatch {
    #[default]
    Missing,
    Clear,
    Set(String),
}

impl<'de> Deserialize<'de> for PathPatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        match Option::<String>::deserialize(deserializer)? {
            Some(path) => Ok(Self::Set(path)),
            None => Ok(Self::Clear),
        }
    }
}

fn parse_arguments<T: DeserializeOwned>(arguments: &Value) -> Result<T, String> {
    if !arguments.is_object() {
        return Err("Tool arguments must be a JSON object".into());
    }
    serde_json::from_value(arguments.clone()).map_err(|error| format!("Invalid arguments: {error}"))
}

fn path_update(field: &str, patch: PathPatch) -> Result<Option<Option<PathBuf>>, String> {
    match patch {
        PathPatch::Missing => Ok(None),
        PathPatch::Clear => Ok(Some(None)),
        PathPatch::Set(path) if path.trim().is_empty() => Ok(Some(None)),
        PathPatch::Set(path) => crate::tools::validate_safe_input_path(&path)
            .map(|path| Some(Some(path)))
            .map_err(|error| format!("Invalid {field}: {error}")),
    }
}
