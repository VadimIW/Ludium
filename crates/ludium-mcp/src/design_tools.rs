use crate::protocol::{ToolCallResult, ToolDefinition};
use ludium_api::{
    app_state::AppState,
    services::{gdd_service, project_service},
};
use serde::{Deserialize, Deserializer, de::DeserializeOwned};
use serde_json::{Value, json};
use uuid::Uuid;

pub(crate) fn definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "game.create_section".into(),
            description: "Add a section to a project's GDD. Requires an explicit project_id; a default GDD is created first for existing projects that do not have one yet.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "format": "uuid", "description": "UUID of the project." },
                    "title": { "type": "string", "minLength": 1, "description": "Title of the new section." },
                    "content": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "null" }
                        ],
                        "description": "Optional Markdown content for the section."
                    }
                },
                "required": ["project_id", "title"],
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "game.update_brief".into(),
            description: "Patch the GDD brief fields for a project. Omitted fields are left unchanged; null clears tagline, description, genre, or style. Requires an explicit project_id.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_id": { "type": "string", "format": "uuid", "description": "UUID of the project." },
                    "title": { "type": "string", "minLength": 1, "description": "Optional new GDD title." },
                    "tagline": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "null" }
                        ],
                        "description": "Optional tagline; null clears it."
                    },
                    "description": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "null" }
                        ],
                        "description": "Optional description; null clears it."
                    },
                    "genre": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "null" }
                        ],
                        "description": "Optional genre; null clears it."
                    },
                    "style": {
                        "anyOf": [
                            { "type": "string" },
                            { "type": "null" }
                        ],
                        "description": "Optional style; null clears it."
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
        "game.create_section" => create_section(state, arguments).await,
        "game.update_brief" => update_brief(state, arguments).await,
        other => ToolCallResult::error(format!("Unknown design tool: {other}")),
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateSectionInput {
    project_id: String,
    title: String,
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateBriefInput {
    project_id: String,
    #[serde(default)]
    title: StringPatch,
    #[serde(default)]
    tagline: NullableStringPatch,
    #[serde(default)]
    description: NullableStringPatch,
    #[serde(default)]
    genre: NullableStringPatch,
    #[serde(default)]
    style: NullableStringPatch,
}

#[derive(Debug, Default)]
enum StringPatch {
    #[default]
    Missing,
    Set(String),
}

impl<'de> Deserialize<'de> for StringPatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer).map(Self::Set)
    }
}

#[derive(Debug, Default)]
enum NullableStringPatch {
    #[default]
    Missing,
    Clear,
    Set(String),
}

impl<'de> Deserialize<'de> for NullableStringPatch {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(match Option::<String>::deserialize(deserializer)? {
            Some(value) => Self::Set(value),
            None => Self::Clear,
        })
    }
}

async fn create_section(state: &AppState, arguments: &Value) -> ToolCallResult {
    let input: CreateSectionInput = match decode_input(arguments) {
        Ok(input) => input,
        Err(error) => return ToolCallResult::error(error),
    };
    let project_id = match parse_project_id(&input.project_id) {
        Ok(project_id) => project_id,
        Err(error) => return ToolCallResult::error(error),
    };
    if input.title.trim().is_empty() {
        return ToolCallResult::error("Section title must not be blank");
    }

    if let Err(error) = load_or_create_design(state, project_id).await {
        return ToolCallResult::error(error);
    }

    match gdd_service::create_section(state, project_id, input.title, input.content).await {
        Ok(section) => {
            ToolCallResult::text(serde_json::to_string_pretty(&section).unwrap_or_default())
        }
        Err(error) => ToolCallResult::error(error.to_string()),
    }
}

async fn update_brief(state: &AppState, arguments: &Value) -> ToolCallResult {
    let input: UpdateBriefInput = match decode_input(arguments) {
        Ok(input) => input,
        Err(error) => return ToolCallResult::error(error),
    };
    let project_id = match parse_project_id(&input.project_id) {
        Ok(project_id) => project_id,
        Err(error) => return ToolCallResult::error(error),
    };

    let title = match input.title {
        StringPatch::Missing => None,
        StringPatch::Set(value) if value.trim().is_empty() => {
            return ToolCallResult::error("GDD title must not be blank");
        }
        StringPatch::Set(value) => Some(value),
    };
    let tagline = into_optional_patch(input.tagline);
    let description = into_optional_patch(input.description);
    let genre = into_optional_patch(input.genre);
    let style = into_optional_patch(input.style);

    if title.is_none()
        && tagline.is_none()
        && description.is_none()
        && genre.is_none()
        && style.is_none()
    {
        return ToolCallResult::error("Provide at least one brief field to update");
    }

    let design = match load_or_create_design(state, project_id).await {
        Ok(design) => design,
        Err(error) => return ToolCallResult::error(error),
    };
    let has_changes = title.as_ref().is_some_and(|value| &design.title != value)
        || tagline
            .as_ref()
            .is_some_and(|value| &design.tagline != value)
        || description
            .as_ref()
            .is_some_and(|value| &design.description != value)
        || genre.as_ref().is_some_and(|value| &design.genre != value)
        || style.as_ref().is_some_and(|value| &design.style != value);
    if !has_changes {
        return ToolCallResult::error("No changes to apply to the GDD brief");
    }

    let patch = gdd_service::UpdateGddBrief {
        title,
        tagline,
        description,
        genre,
        style,
    };
    match gdd_service::update_brief(state, project_id, patch).await {
        Ok(design) => {
            ToolCallResult::text(serde_json::to_string_pretty(&design).unwrap_or_default())
        }
        Err(error) => ToolCallResult::error(error.to_string()),
    }
}

fn into_optional_patch(patch: NullableStringPatch) -> Option<Option<String>> {
    match patch {
        NullableStringPatch::Missing => None,
        NullableStringPatch::Clear => Some(None),
        NullableStringPatch::Set(value) => Some(Some(value)),
    }
}

async fn load_or_create_design(
    state: &AppState,
    project_id: Uuid,
) -> Result<ludium_core::domain::gdd::GameDesignDocument, String> {
    let project = project_service::get_project(state, project_id)
        .await
        .map_err(|error| error.to_string())?
        .ok_or_else(|| format!("Project {project_id} not found"))?;

    match gdd_service::get_design(state, project_id)
        .await
        .map_err(|error| error.to_string())?
    {
        Some(design) => Ok(design),
        None => gdd_service::create_default_gdd(state, project_id, &project.name)
            .await
            .map_err(|error| error.to_string()),
    }
}

fn decode_input<T: DeserializeOwned>(arguments: &Value) -> Result<T, String> {
    serde_json::from_value(arguments.clone()).map_err(|error| format!("Invalid arguments: {error}"))
}

fn parse_project_id(value: &str) -> Result<Uuid, String> {
    Uuid::parse_str(value).map_err(|_| format!("Invalid project_id UUID: {value}"))
}
