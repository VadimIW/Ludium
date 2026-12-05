//! What the AI knows about a project: a stable, structured text block built from the project,
//! its Living GDD, Art Style Guide, Asset Registry and recorded decisions (project memory). It is placed at the start of every
//! prompt (stable prefix, so the KV cache can be reused between turns).

use crate::AppState;
use crate::services::context_manager::ContextManager;
use crate::services::style_service;
use ludium_core::{
    domain::{
        art_style::ArtStyleGuide, asset::Asset, gdd::GameDesignDocument, project::Project,
        project_memory::Decision,
    },
    error::{LudiumError, Result},
    storage::repository::{
        AssetRepository, GddRepository, ProjectMemoryRepository, ProjectRepository,
    },
};
use uuid::Uuid;

pub struct ProjectSnapshot {
    pub project: Project,
    pub gdd: Option<GameDesignDocument>,
    pub style: ArtStyleGuide,
    pub assets: Vec<Asset>,
    /// Decisions recorded in project memory, oldest first
    pub decisions: Vec<Decision>,
}

pub async fn load_snapshot(state: &AppState, project_id: Uuid) -> Result<ProjectSnapshot> {
    // Independent reads: run them concurrently on the connection pool
    let storage = state.storage.as_ref();
    let (project, gdd, assets, decisions) = tokio::try_join!(
        ProjectRepository::get(storage, project_id),
        GddRepository::get_for_project(storage, project_id),
        AssetRepository::list_for_project(storage, project_id),
        ProjectMemoryRepository::list_decisions(storage, project_id),
    )?;
    let project =
        project.ok_or_else(|| LudiumError::NotFound(format!("Project {project_id} not found")))?;
    // May create the project's empty guide, so it runs once the project is known to exist
    let style = style_service::get_style(state, project_id).await?;
    Ok(ProjectSnapshot {
        project,
        gdd,
        style,
        assets,
        decisions,
    })
}

/// Renders the snapshot within `budget_tokens` (GDD 55%, assets 20%, style 15%, project 5%,
/// decisions 5%).
pub fn render(snapshot: &ProjectSnapshot, budget_tokens: u32) -> String {
    let p = &snapshot.project;
    let project_block = format!(
        "## Project\nName: {}\nStage: {:?}\nTarget engine: {:?}\nDescription: {}\n",
        p.name,
        p.stage,
        p.engine,
        if p.description.trim().is_empty() {
            "(none)"
        } else {
            p.description.trim()
        }
    );

    let mut gdd_block = String::from("## Game Design Document\n");
    match &snapshot.gdd {
        None => gdd_block.push_str("(no GDD yet)\n"),
        Some(doc) => {
            gdd_block.push_str(&format!("Title: {}\n", doc.title));
            for (label, value) in [
                ("Tagline", &doc.tagline),
                ("Genre", &doc.genre),
                ("Style", &doc.style),
            ] {
                if let Some(v) = value.as_ref().filter(|v| !v.trim().is_empty()) {
                    gdd_block.push_str(&format!("{label}: {v}\n"));
                }
            }
            let mut sections = doc.sections.clone();
            sections.sort_by_key(|s| s.order);
            for sec in sections {
                gdd_block.push_str(&format!("\n### {} [{:?}]\n", sec.title, sec.status));
                let content = sec.content.trim();
                gdd_block.push_str(if content.is_empty() {
                    "(empty: not designed yet)"
                } else {
                    content
                });
                gdd_block.push('\n');
            }
        }
    }

    let s = &snapshot.style;
    let mut style_block = String::from("## Art Style Guide\n");
    let fields = [
        ("Style", &s.style_description),
        ("Geometry", &s.geometry),
        ("Textures", &s.textures),
        ("Characters", &s.characters),
        ("Environment", &s.environment),
        ("Avoid", &s.avoid),
    ];
    if fields.iter().all(|(_, v)| v.trim().is_empty()) {
        style_block.push_str("(not defined yet)\n");
    } else {
        for (label, value) in fields {
            if !value.trim().is_empty() {
                style_block.push_str(&format!("{label}: {}\n", value.trim()));
            }
        }
    }

    let mut assets_block = format!("## Asset Registry ({} assets)\n", snapshot.assets.len());
    if snapshot.assets.is_empty() {
        assets_block.push_str("(empty)\n");
    }
    for a in &snapshot.assets {
        assets_block.push_str(&format!(
            "- {} | {:?} / {:?} | {:?}\n",
            a.name, a.asset_type, a.category, a.status
        ));
    }

    let mut decisions_block = String::from("## Decisions (agreed with the user)\n");
    if snapshot.decisions.is_empty() {
        decisions_block.push_str("(none recorded)\n");
    }
    // Newest first, so truncation drops the oldest
    for d in snapshot.decisions.iter().rev() {
        decisions_block.push_str(&format!("- {}: {}", d.title, d.rationale));
        if !d.alternatives.is_empty() {
            decisions_block.push_str(&format!(" (rejected: {})", d.alternatives.join(", ")));
        }
        if let Some(impact) = d.impact.as_ref().filter(|i| !i.trim().is_empty()) {
            decisions_block.push_str(&format!(" Impact: {impact}"));
        }
        decisions_block.push('\n');
    }

    let pct = |n: u32| budget_tokens / 100 * n;
    [
        ContextManager::compress_to_budget(&project_block, pct(5).max(200)),
        ContextManager::compress_to_budget(&gdd_block, pct(55)),
        ContextManager::compress_to_budget(&decisions_block, pct(5).max(200)),
        ContextManager::compress_to_budget(&style_block, pct(15)),
        ContextManager::compress_to_budget(&assets_block, pct(20)),
    ]
    .join("\n")
}

pub async fn build(state: &AppState, project_id: Uuid, budget_tokens: u32) -> Result<String> {
    let snapshot = load_snapshot(state, project_id).await?;
    Ok(render(&snapshot, budget_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::{asset_service, gdd_service, project_service};
    use ludium_core::domain::{
        asset::{AssetCategory, AssetType},
        project::{GameEngine, ProjectStage},
    };
    use ludium_core::storage::sqlite::SqliteStorage;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_context_contains_design_style_and_assets() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));
        let project = project_service::create_project(
            &state,
            "Таверна".into(),
            "Игрок управляет таверной у опасного леса".into(),
            GameEngine::Godot,
            ProjectStage::Prototype,
        )
        .await
        .unwrap();
        gdd_service::create_default_gdd(&state, project.id, "Таверна").await.unwrap();
        asset_service::create_asset(&state, project.id, "Barrel".into(), AssetType::Prop, AssetCategory::Props)
            .await
            .unwrap();

        let text = build(&state, project.id, 8000).await.unwrap();
        assert!(text.contains("Игрок управляет таверной"));
        assert!(text.contains("### Core Loop [Draft]"));
        assert!(text.contains("(empty: not designed yet)"));
        assert!(text.contains("## Art Style Guide\n(not defined yet)"));
        assert!(text.contains("- Barrel | Prop / Props | Planned"));
        assert!(text.contains("## Decisions (agreed with the user)\n(none recorded)"));

        ProjectMemoryRepository::save_decision(
            state.storage.as_ref(),
            &Decision {
                id: Uuid::new_v4(),
                project_id: project.id,
                title: "No permadeath".into(),
                rationale: "Cozy pacing".into(),
                alternatives: vec!["Roguelike runs".into()],
                impact: Some("Save system".into()),
                created_at: chrono::Utc::now(),
            },
        )
        .await
        .unwrap();
        let text = build(&state, project.id, 8000).await.unwrap();
        assert!(text.contains("- No permadeath: Cozy pacing (rejected: Roguelike runs) Impact: Save system"));

        // A tiny budget truncates on UTF-8 boundaries instead of panicking
        let small = build(&state, project.id, 100).await.unwrap();
        assert!(small.contains("[Context truncated to fit budget]"));
    }
}
