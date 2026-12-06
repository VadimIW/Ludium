use crate::AppState;
pub use ludium_core::domain::gdd::UpdateGddBrief;
use ludium_core::{
    domain::gdd::{DesignGap, GameDesignDocument, GapSeverity, GddSection, SectionStatus},
    error::{LudiumError, Result},
    storage::repository::{DesignGapRepository, GddRepository, ProjectRepository},
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GddAuditReport {
    pub gdd_id: Uuid,
    pub overall_score: u32,
    pub summary: String,
    pub gaps: Vec<DesignGap>,
    pub orphan_entities: Vec<String>,
    pub balance_insights: Vec<String>,
    pub recommendations: Vec<String>,
}


pub async fn get_design(state: &AppState, project_id: Uuid) -> Result<Option<GameDesignDocument>> {
    GddRepository::get_for_project(state.storage.as_ref(), project_id).await
}

pub async fn save_design(state: &AppState, gdd: &GameDesignDocument) -> Result<()> {
    GddRepository::save(state.storage.as_ref(), gdd).await
}

pub async fn update_brief(
    state: &AppState,
    project_id: Uuid,
    update: UpdateGddBrief,
) -> Result<GameDesignDocument> {
    GddRepository::patch_brief(state.storage.as_ref(), project_id, update).await?;
    get_design(state, project_id)
        .await?
        .ok_or_else(|| LudiumError::NotFound(format!("GDD for project {project_id} not found")))
}

/// Sections of a new Living GDD (PRD section 6). Only the Overview is pre-filled, with the
/// project description the user wrote; everything else is discovered in the AI interview.
pub const DEFAULT_GDD_SECTIONS: [&str; 11] = [
    "Overview",
    "Core Fantasy",
    "Core Loop",
    "Gameplay Systems",
    "World",
    "Characters",
    "Enemies",
    "Items",
    "Locations",
    "UI",
    "Art Direction",
];

pub async fn create_default_gdd(
    state: &AppState,
    project_id: Uuid,
    title: &str,
) -> Result<GameDesignDocument> {
    let description = ProjectRepository::get(state.storage.as_ref(), project_id)
        .await?
        .map(|p| p.description.trim().to_string())
        .filter(|d| !d.is_empty());

    let gdd_id = Uuid::new_v4();
    let sections = DEFAULT_GDD_SECTIONS
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let content = if i == 0 {
                description.clone().unwrap_or_default()
            } else {
                String::new()
            };
            GddSection {
                id: Uuid::new_v4(),
                gdd_id,
                parent_id: None,
                title: (*name).into(),
                status: if content.is_empty() {
                    SectionStatus::Draft
                } else {
                    SectionStatus::InProgress
                },
                content,
                order: i as i32 + 1,
            }
        })
        .collect();

    let gdd = GameDesignDocument {
        id: gdd_id,
        project_id,
        title: title.to_string(),
        tagline: None,
        description,
        genre: None,
        style: None,
        sections,
    };
    GddRepository::save(state.storage.as_ref(), &gdd).await?;
    Ok(gdd)
}

pub async fn update_section(
    state: &AppState,
    project_id: Uuid,
    section_id: Uuid,
    title: Option<String>,
    content: Option<String>,
    status: Option<SectionStatus>,
) -> Result<GddSection> {
    GddRepository::patch_section(
        state.storage.as_ref(), project_id, section_id, title, content, status,
    )
    .await?;
    get_design(state, project_id)
        .await?
        .and_then(|gdd| gdd.sections.into_iter().find(|section| section.id == section_id))
        .ok_or_else(|| LudiumError::NotFound(format!("Section {section_id} not found in project {project_id}")))
}

pub async fn create_section(
    state: &AppState,
    project_id: Uuid,
    title: String,
    content: Option<String>,
) -> Result<GddSection> {
    let gdd = GddRepository::get_for_project(state.storage.as_ref(), project_id)
        .await?
        .ok_or_else(|| {
            LudiumError::NotFound(format!("GDD for project {} not found", project_id))
        })?;

    let mut new_section = GddSection {
        id: Uuid::new_v4(),
        gdd_id: gdd.id,
        parent_id: None,
        title,
        content: content.unwrap_or_default(),
        status: SectionStatus::Draft,
        order: 0,
    };

    new_section.order = GddRepository::append_section(state.storage.as_ref(), &new_section).await?;
    Ok(new_section)
}

pub async fn delete_section(state: &AppState, project_id: Uuid, section_id: Uuid) -> Result<()> {
    let mut gdd = GddRepository::get_for_project(state.storage.as_ref(), project_id)
        .await?
        .ok_or_else(|| {
            LudiumError::NotFound(format!("GDD for project {} not found", project_id))
        })?;

    let before_len = gdd.sections.len();
    gdd.sections.retain(|s| s.id != section_id);
    if gdd.sections.len() == before_len {
        return Err(LudiumError::NotFound(format!(
            "Section {} not found",
            section_id
        )));
    }

    // Re-index order
    for (i, sec) in gdd.sections.iter_mut().enumerate() {
        sec.order = (i as i32) + 1;
    }

    GddRepository::save(state.storage.as_ref(), &gdd).await?;
    Ok(())
}


const CRITIC_INSTRUCTIONS: &str = "\
You are a critical reviewer of game design documents (the AI Critic). Review the project below and report \
real problems, not praise:
- mechanics that are mentioned but not worked out;
- mechanics that conflict with each other;
- entities (characters, items, places) that appear in the design but are never used by any mechanic;
- mechanics that need assets missing from the Asset Registry: put the specific named objects in \
orphan_entities (e.g. \"Forest Wolf\", \"Bar Counter\"), never categories like \"Enemies\";
- ideas that greatly increase production scope for the current project stage.
Never estimate effort in person-hours. Severity: High blocks the core loop, Medium weakens it, Low is polish. \
overall_score (0-100) rates how complete and consistent the design is for its stage. \
Base every finding on the text; do not invent content. Write everything (summary included) in the same \
language as the project description.";

fn audit_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "overall_score": { "type": "integer", "minimum": 0, "maximum": 100 },
            "summary": { "type": "string" },
            "gaps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "description": { "type": "string" },
                        "severity": { "type": "string", "enum": ["High", "Medium", "Low"] },
                        "category": { "type": "string" },
                        "suggested_fix": { "type": "string" }
                    },
                    "required": ["title", "description", "severity", "category", "suggested_fix"]
                }
            },
            "orphan_entities": { "type": "array", "items": { "type": "string" } },
            "balance_insights": { "type": "array", "items": { "type": "string" } },
            "recommendations": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["overall_score", "summary", "gaps", "orphan_entities", "balance_insights", "recommendations"]
    })
}

/// Sections with no or almost no content (language-independent, no LLM needed).
fn structural_gaps(gdd: &GameDesignDocument) -> Vec<DesignGap> {
    gdd.sections
        .iter()
        .filter_map(|sec| {
            let words = sec.content.split_whitespace().count();
            (words < 5).then(|| DesignGap {
                id: Uuid::new_v4(),
                gdd_id: gdd.id,
                title: format!("'{}' is not designed yet", sec.title),
                description: if words == 0 {
                    format!("Section '{}' is empty.", sec.title)
                } else {
                    format!("Section '{}' has only {} words.", sec.title, words)
                },
                severity: GapSeverity::Low,
                category: Some("Documentation".into()),
                suggested_fix: Some(format!(
                    "Discuss '{}' with the AI Assistant and apply its proposals.",
                    sec.title
                )),
            })
        })
        .collect()
}

/// AI Critic (PRD 7): the project's LLM reviews the design; empty sections are added as
/// low-severity gaps. Found gaps are stored as the GDD's design gaps.
/// Gaps found by the last critique (`audit_gdd`), without running a new one.
pub async fn list_design_gaps(
    state: &AppState,
    project_id: Uuid,
) -> Result<Vec<ludium_core::domain::gdd::DesignGap>> {
    match GddRepository::get_for_project(state.storage.as_ref(), project_id).await? {
        Some(gdd) => DesignGapRepository::list_for_gdd(state.storage.as_ref(), gdd.id).await,
        None => Ok(vec![]),
    }
}

pub async fn audit_gdd(state: &AppState, project_id: Uuid) -> Result<GddAuditReport> {
    let snapshot = crate::services::project_context::load_snapshot(state, project_id).await?;
    let gdd = snapshot.gdd.clone().ok_or_else(|| {
        LudiumError::NotFound(format!("GDD for project {} not found", project_id))
    })?;

    let llm = crate::services::llm_config::resolve_llm(state).await;
    let context = crate::services::project_context::render(&snapshot, llm.context_tokens / 2);
    let request = crate::providers::StructuredOutputRequest {
        prompt: format!("# Project context\n\n{context}\n\nReview this game design."),
        schema_name: "gdd_audit".into(),
        system: Some(CRITIC_INSTRUCTIONS.into()),
        schema: Some(audit_schema()),
    };
    let provider = llm.provider.clone();
    let v = crate::services::llm_config::run_llm(state, &llm, async {
        provider.structured_output(&request).await
    })
    .await
    .map_err(|e| LudiumError::Provider(format!("The AI critique needs the LLM ({}): {e}", llm.label)))?;

    let strings = |k: &str| -> Vec<String> {
        v[k].as_array()
            .into_iter()
            .flatten()
            .filter_map(|s| s.as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from))
            .collect()
    };
    let mut gaps: Vec<DesignGap> = v["gaps"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|g| {
            let text = |k: &str| g[k].as_str().map(str::trim).unwrap_or("").to_string();
            let title = text("title");
            if title.is_empty() {
                return None;
            }
            Some(DesignGap {
                id: Uuid::new_v4(),
                gdd_id: gdd.id,
                title,
                description: text("description"),
                severity: match text("severity").as_str() {
                    "High" => GapSeverity::High,
                    "Low" => GapSeverity::Low,
                    _ => GapSeverity::Medium,
                },
                category: Some(text("category")).filter(|c| !c.is_empty()),
                suggested_fix: Some(text("suggested_fix")).filter(|c| !c.is_empty()),
            })
        })
        .collect();
    gaps.extend(structural_gaps(&gdd));

    // Orphans that meanwhile got an asset are not orphans
    let asset_names: std::collections::HashSet<String> =
        snapshot.assets.iter().map(|a| a.name.trim().to_lowercase()).collect();
    let orphan_entities: Vec<String> = strings("orphan_entities")
        .into_iter()
        .filter(|n| !asset_names.contains(&n.to_lowercase()))
        .collect();

    DesignGapRepository::save_gaps(state.storage.as_ref(), gdd.id, &gaps).await?;

    Ok(GddAuditReport {
        gdd_id: gdd.id,
        overall_score: v["overall_score"].as_u64().unwrap_or(0).min(100) as u32,
        summary: v["summary"].as_str().unwrap_or("").trim().to_string(),
        gaps,
        orphan_entities,
        balance_insights: strings("balance_insights"),
        recommendations: strings("recommendations"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::{
        domain::project::{CreateProjectRequest, GameEngine, ProjectStage},
        storage::sqlite::SqliteStorage,
    };
    use std::sync::Arc;

    #[tokio::test]
    async fn test_gdd_service_workflow() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "GDD Test Project".into(),
                description: "Test".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        let gdd = create_default_gdd(&state, project.id, "GDD Test Project")
            .await
            .unwrap();
        assert_eq!(gdd.sections.len(), DEFAULT_GDD_SECTIONS.len());
        // Only the Overview is seeded, with the user's own description
        assert_eq!(gdd.sections[0].title, "Overview");
        assert_eq!(gdd.sections[0].content, "Test");
        assert!(gdd.sections[1..].iter().all(|s| s.content.is_empty()));

        let fetched = get_design(&state, project.id).await.unwrap();
        assert!(fetched.is_some());
        assert_eq!(fetched.unwrap().title, "GDD Test Project");

        let first_sec_id = gdd.sections[0].id;
        let updated_sec = update_section(
            &state,
            project.id,
            first_sec_id,
            Some("Updated Core Loop".into()),
            Some("New gameplay details".into()),
            Some(SectionStatus::Approved),
        )
        .await
        .unwrap();

        assert_eq!(updated_sec.title, "Updated Core Loop");
        assert_eq!(updated_sec.status, SectionStatus::Approved);

        let new_sec = create_section(
            &state,
            project.id,
            "Audio & Music".into(),
            Some("Orchestral".into()),
        )
        .await
        .unwrap();
        assert_eq!(new_sec.title, "Audio & Music");
        assert_eq!(new_sec.order, DEFAULT_GDD_SECTIONS.len() as i32 + 1);

        // AI critique from a fake LLM, merged with structural (empty-section) gaps
        let url = crate::test_support::fake_json_server(vec![(
            200,
            crate::test_support::ollama_generate_body(&serde_json::json!({
                "overall_score": 35,
                "summary": "Core loop is undefined.",
                "gaps": [{ "title": "No win condition", "description": "...", "severity": "High",
                           "category": "Core Loop", "suggested_fix": "Define how a night ends." }],
                "orphan_entities": ["Forest Wolf"],
                "balance_insights": [],
                "recommendations": ["Define the night defense loop"]
            })),
        )])
        .await;
        ludium_core::storage::repository::SettingsRepository::set_setting(
            state.storage.as_ref(),
            "llm_base_url",
            &url,
        )
        .await
        .unwrap();
        let audit = audit_gdd(&state, project.id).await.expect("audit gdd");
        assert_eq!(audit.overall_score, 35);
        assert_eq!(audit.gaps[0].title, "No win condition");
        assert_eq!(audit.gaps[0].severity, GapSeverity::High);
        assert!(audit.gaps.iter().any(|g| g.title == "'Core Fantasy' is not designed yet"));
        assert_eq!(audit.orphan_entities, vec!["Forest Wolf".to_string()]);
        assert_eq!(audit.gdd_id, gdd.id);

        delete_section(&state, project.id, first_sec_id)
            .await
            .unwrap();
        let final_gdd = get_design(&state, project.id).await.unwrap().unwrap();
        assert_eq!(final_gdd.sections.len(), DEFAULT_GDD_SECTIONS.len());
        assert!(!final_gdd.sections.iter().any(|s| s.id == first_sec_id));
    }
}

