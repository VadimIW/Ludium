use crate::AppState;
use chrono::Utc;
use ludium_core::{
    domain::art_style::ArtStyleGuide, error::Result, storage::repository::ArtStyleRepository,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateStyleRequest {
    pub style_description: Option<String>,
    pub geometry: Option<String>,
    pub textures: Option<String>,
    pub characters: Option<String>,
    pub environment: Option<String>,
    pub avoid: Option<String>,
    pub reference_image_ids: Option<Vec<Uuid>>,
}

pub async fn get_style(state: &AppState, project_id: Uuid) -> Result<ArtStyleGuide> {
    if let Some(guide) = state.storage.get_for_project(project_id).await? {
        return Ok(guide);
    }

    // New projects start with an empty guide; prompts only use what the user defined
    let default_guide = ArtStyleGuide {
        id: Uuid::new_v4(),
        project_id,
        style_description: String::new(),
        geometry: String::new(),
        textures: String::new(),
        characters: String::new(),
        environment: String::new(),
        avoid: String::new(),
        reference_image_ids: vec![],
        updated_at: Utc::now(),
    };

    state.storage.save(&default_guide).await?;
    Ok(default_guide)
}

pub async fn update_style(
    state: &AppState,
    project_id: Uuid,
    req: UpdateStyleRequest,
) -> Result<ArtStyleGuide> {
    let mut guide = get_style(state, project_id).await?;

    if let Some(desc) = req.style_description {
        guide.style_description = desc;
    }
    if let Some(geom) = req.geometry {
        guide.geometry = geom;
    }
    if let Some(tex) = req.textures {
        guide.textures = tex;
    }
    if let Some(chars) = req.characters {
        guide.characters = chars;
    }
    if let Some(env) = req.environment {
        guide.environment = env;
    }
    if let Some(av) = req.avoid {
        guide.avoid = av;
    }
    if let Some(refs) = req.reference_image_ids {
        guide.reference_image_ids = refs;
    }
    guide.updated_at = Utc::now();

    state.storage.save(&guide).await?;
    Ok(guide)
}

pub async fn add_reference_image(
    state: &AppState,
    project_id: Uuid,
    image_id: Uuid,
) -> Result<ArtStyleGuide> {
    let mut guide = get_style(state, project_id).await?;
    if !guide.reference_image_ids.contains(&image_id) {
        guide.reference_image_ids.push(image_id);
        guide.updated_at = Utc::now();
        state.storage.save(&guide).await?;
    }
    Ok(guide)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::storage::repository::ProjectRepository;
    use ludium_core::storage::sqlite::SqliteStorage;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_style_service_workflow() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));
        let project = state
            .storage
            .create(ludium_core::domain::project::CreateProjectRequest {
                name: "Style Test".into(),
                description: "Test".into(),
                stage: ludium_core::domain::project::ProjectStage::Prototype,
                engine: ludium_core::domain::project::GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        let proj_id = project.id;

        // 1. Getting style initializes default guide
        let guide = get_style(&state, proj_id).await.unwrap();
        assert_eq!(guide.project_id, proj_id);
        assert!(guide.style_description.is_empty());

        // 2. Update style
        let updated = update_style(
            &state,
            proj_id,
            UpdateStyleRequest {
                style_description: Some("Stylized Toon Roman".into()),
                geometry: Some("Low poly faceted".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(updated.style_description, "Stylized Toon Roman");
        assert_eq!(updated.geometry, "Low poly faceted");

        // 3. Add reference image
        let ref_id = Uuid::new_v4();
        let with_ref = add_reference_image(&state, proj_id, ref_id).await.unwrap();
        assert_eq!(with_ref.reference_image_ids, vec![ref_id]);
    }
}
