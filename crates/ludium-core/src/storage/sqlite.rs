use crate::domain::{
    art_style::ArtStyleGuide,
    asset::{Asset, AssetCategory, AssetSource, AssetStatus, AssetType},
    asset_spec::{
        AssetSpec, AssetSpecRevision, DimensionsSpec, GenerationMode, GeometrySpec, GeometryTarget,
        TextureSpec, VisualSpec,
    },
    asset_version::{AssetLod, AssetVersion, Provenance, VersionSource},
    conversation::{ConversationMessage, MessageRole},
    gdd::{DesignGap, GameDesignDocument, GapSeverity, GddSection, SectionStatus, UpdateGddBrief},
    health::{AssetHealthReport, HealthCheck, HealthStatus},
    job::{Job, JobStatus, JobType},
    project::{CreateProjectRequest, GameEngine, Project, ProjectStage, UpdateProjectRequest},
    project_memory::{Decision, ToolExecution},
    reference::{AssetReference, ReferenceSource, ReferenceStatus, ReferenceView},
};
use crate::error::{LudiumError, Result};
use crate::storage::repository::{
    ArtStyleRepository, AssetRepository, AssetSpecRepository, AssetVersionRepository,
    ConversationRepository, DesignGapRepository, GddRepository, HealthReportRepository,
    JobRepository, LodRepository, ProjectMemoryRepository, ProjectRepository, ProvenanceRepository,
    ReferenceRepository, SettingsRepository,
};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::{
    Row, SqliteConnection, SqlitePool,
    migrate::{Migrate, Migrator},
    sqlite::SqlitePoolOptions,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use uuid::Uuid;

#[derive(Clone)]
pub struct SqliteStorage {
    pool: SqlitePool,
}

static MIGRATOR: Migrator = sqlx::migrate!("./migrations");
const ASSET_REFERENCES_VERSION: i64 = 9;
const INITIAL_SCHEMA_WITHOUT_GAP_DETAILS: &str = "EDC8262530BA61ACF99D8DA40E4EC3A4C1C67C74652B56E7B5F97C1A7BF3515D10332032E2458864A02564B7D6A26BD0";

async fn upgrade_early_desktop_schema(connection: &mut SqliteConnection) -> Result<()> {
    let checksum: Option<String> = sqlx::query_scalar(
        "SELECT hex(checksum) FROM _sqlx_migrations WHERE version = 1 AND success",
    )
    .fetch_optional(&mut *connection)
    .await?;
    if checksum.as_deref() != Some(INITIAL_SCHEMA_WITHOUT_GAP_DETAILS) {
        return Ok(());
    }

    // The early desktop database predates these optional design-gap fields in migration 1.
    let gap_columns: Vec<String> =
        sqlx::query_scalar("SELECT name FROM pragma_table_info('design_gaps')")
            .fetch_all(&mut *connection)
            .await?;
    for (column, alter) in [
        (
            "category",
            "ALTER TABLE design_gaps ADD COLUMN category TEXT",
        ),
        (
            "suggested_fix",
            "ALTER TABLE design_gaps ADD COLUMN suggested_fix TEXT",
        ),
    ] {
        if !gap_columns.iter().any(|name| name == column) {
            sqlx::query(alter).execute(&mut *connection).await?;
        }
    }

    let initial = MIGRATOR
        .iter()
        .find(|migration| migration.version == 1)
        .expect("initial migration");
    sqlx::query("UPDATE _sqlx_migrations SET checksum = ? WHERE version = 1")
        .bind(initial.checksum.as_ref())
        .execute(&mut *connection)
        .await?;
    Ok(())
}

async fn migrate_storage(pool: &SqlitePool) -> Result<()> {
    // The desktop app and MCP server may open the same database at startup.
    let mut transaction = pool.begin_with("BEGIN IMMEDIATE").await?;
    transaction
        .ensure_migrations_table()
        .await
        .map_err(|error| LudiumError::Database(error.to_string()))?;
    upgrade_early_desktop_schema(&mut transaction).await?;

    // Both branches used version 4. The reference-images migration moved to version 9
    // with identical SQL, so its original checksum identifies databases from that branch.
    let asset_references = MIGRATOR
        .iter()
        .find(|migration| migration.version == ASSET_REFERENCES_VERSION)
        .expect("asset references migration");
    sqlx::query(
        "UPDATE _sqlx_migrations SET version = ? WHERE version = 4 AND success AND checksum = ?",
    )
    .bind(ASSET_REFERENCES_VERSION)
    .bind(asset_references.checksum.as_ref())
    .execute(&mut *transaction)
    .await?;

    MIGRATOR
        .run(&mut *transaction)
        .await
        .map_err(|error| LudiumError::Database(error.to_string()))?;
    transaction.commit().await?;
    Ok(())
}

impl SqliteStorage {
    pub async fn new<P: AsRef<Path>>(db_path: P) -> Result<Self> {
        let path = db_path.as_ref();
        let path_str = path.to_str().unwrap_or("ludium.db");

        let pool = if path_str == ":memory:" {
            let options = sqlx::sqlite::SqliteConnectOptions::from_str("sqlite::memory:")
                .map_err(|e| LudiumError::Database(e.to_string()))?
                .pragma("foreign_keys", "ON");
            SqlitePoolOptions::new()
                .max_connections(1)
                .connect_with(options)
                .await
                .map_err(|e| LudiumError::Database(e.to_string()))?
        } else {
            // The desktop app and the MCP server open the same file concurrently:
            // WAL lets readers run during writes, and the busy timeout makes writers wait
            // instead of failing with "database is locked".
            // synchronous=NORMAL is the recommended pairing for WAL: commits no longer fsync
            // (only checkpoints do), which makes every write several times cheaper while the
            // database stays consistent after an application crash.
            let options = sqlx::sqlite::SqliteConnectOptions::new()
                .filename(path)
                .create_if_missing(true)
                .journal_mode(sqlx::sqlite::SqliteJournalMode::Wal)
                .synchronous(sqlx::sqlite::SqliteSynchronous::Normal)
                .busy_timeout(std::time::Duration::from_secs(10))
                .pragma("foreign_keys", "ON")
                // Keeps query-planner statistics fresh for the new composite indexes
                .optimize_on_close(true, 400);
            SqlitePoolOptions::new()
                .max_connections(5)
                .connect_with(options)
                .await
                .map_err(|e| LudiumError::Database(e.to_string()))?
        };

        migrate_storage(&pool).await?;

        Ok(Self { pool })
    }

    /// Commits a new version, its provenance and health together. Processing can require
    /// the selected source to still be current after a long-running worker finishes.
    pub async fn append_asset_version(
        &self,
        mut version: AssetVersion,
        provenance: Option<Provenance>,
        health: Option<&mut AssetHealthReport>,
        expected_current: Option<Uuid>,
    ) -> Result<AssetVersion> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let asset_id = version.asset_id.to_string();
        let current = expected_current.map(|id| id.to_string());
        let updated = sqlx::query(
            "UPDATE assets SET current_version_id = ?, updated_at = ?
             WHERE id = ? AND (? IS NULL OR current_version_id = ?)",
        )
        .bind(version.id.to_string())
        .bind(version.created_at)
        .bind(&asset_id)
        .bind(&current)
        .bind(&current)
        .execute(&mut *tx)
        .await?;
        if updated.rows_affected() != 1 {
            return Err(LudiumError::InvalidState(
                "The asset or its current version changed while preparing the new version".into(),
            ));
        }

        let next: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(version_number), 0) + 1 FROM asset_versions WHERE asset_id = ?",
        )
        .bind(asset_id)
        .fetch_one(&mut *tx)
        .await?;
        version.version_number = u32::try_from(next)
            .map_err(|_| LudiumError::Database("Asset version number is out of range".into()))?;
        save_asset_version(&mut tx, &version).await?;
        if let Some(mut provenance) = provenance {
            provenance.id = Uuid::new_v4();
            provenance.version_id = version.id;
            provenance.created_at = version.created_at;
            save_provenance(&mut tx, &provenance).await?;
        }
        if let Some(report) = health {
            report.version_id = version.id;
            save_health_report(&mut tx, report).await?;
        }
        tx.commit().await?;
        Ok(version)
    }

    /// An export of a previously selected version must not mark a newer version as exported.
    pub async fn mark_version_exported(&self, asset_id: Uuid, version_id: Uuid) -> Result<()> {
        sqlx::query(
            "UPDATE assets SET status = ?, updated_at = ? WHERE id = ? AND current_version_id = ?",
        )
        .bind(AssetStatus::Exported.to_string())
        .bind(Utc::now())
        .bind(asset_id.to_string())
        .bind(version_id.to_string())
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}

#[async_trait]
impl ProjectRepository for SqliteStorage {
    async fn create(&self, req: CreateProjectRequest) -> Result<Project> {
        let id = Uuid::new_v4();
        let now = Utc::now();
        let stage_str = req.stage.to_string();
        let engine_str = req.engine.to_string();
        let proj_path = req
            .project_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let assets_path = req
            .assets_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        sqlx::query(
            "INSERT INTO projects (id, name, description, stage, engine, project_path, assets_path, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        .bind(id.to_string())
        .bind(&req.name)
        .bind(&req.description)
        .bind(&stage_str)
        .bind(&engine_str)
        .bind(&proj_path)
        .bind(&assets_path)
        .bind(now)
        .bind(now)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(Project {
            id,
            name: req.name,
            description: req.description,
            stage: req.stage,
            engine: req.engine,
            project_path: req.project_path,
            assets_path: req.assets_path,
            created_at: now,
            updated_at: now,
        })
    }

    async fn get(&self, id: Uuid) -> Result<Option<Project>> {
        let row = sqlx::query("SELECT * FROM projects WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            Ok(Some(parse_project(&r)?))
        } else {
            Ok(None)
        }
    }

    async fn list(&self) -> Result<Vec<Project>> {
        let rows = sqlx::query("SELECT * FROM projects ORDER BY updated_at DESC")
            .fetch_all(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut projects = Vec::new();
        for r in rows {
            projects.push(parse_project(&r)?);
        }
        Ok(projects)
    }

    async fn update(&self, id: Uuid, req: UpdateProjectRequest) -> Result<Project> {
        let mut proj = ProjectRepository::get(self, id)
            .await?
            .ok_or_else(|| LudiumError::NotFound("Project not found".into()))?;

        if let Some(name) = req.name {
            proj.name = name;
        }
        if let Some(desc) = req.description {
            proj.description = desc;
        }
        if let Some(stage) = req.stage {
            proj.stage = stage;
        }
        if let Some(engine) = req.engine {
            proj.engine = engine;
        }
        if let Some(p) = req.project_path {
            proj.project_path = p;
        }
        if let Some(a) = req.assets_path {
            proj.assets_path = a;
        }

        proj.updated_at = Utc::now();

        let stage_str = proj.stage.to_string();
        let engine_str = proj.engine.to_string();
        let proj_path = proj
            .project_path
            .as_ref()
            .map(|p: &PathBuf| p.to_string_lossy().into_owned());
        let assets_path = proj
            .assets_path
            .as_ref()
            .map(|p: &PathBuf| p.to_string_lossy().into_owned());

        sqlx::query(
            "UPDATE projects SET name = ?, description = ?, stage = ?, engine = ?, project_path = ?, assets_path = ?, updated_at = ? WHERE id = ?"
        )
        .bind(&proj.name)
        .bind(&proj.description)
        .bind(&stage_str)
        .bind(&engine_str)
        .bind(&proj_path)
        .bind(&assets_path)
        .bind(proj.updated_at)
        .bind(id.to_string())
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(proj)
    }

    async fn delete(&self, id: Uuid) -> Result<()> {
        sqlx::query("DELETE FROM projects WHERE id = ?")
            .bind(id.to_string())
            .execute(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }
}

fn parse_project(row: &sqlx::sqlite::SqliteRow) -> Result<Project> {
    let id_str: String = row
        .try_get("id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let id = Uuid::parse_str(&id_str).map_err(|_| LudiumError::Parse("Invalid UUID".into()))?;

    let stage_str: String = row.try_get("stage").unwrap_or_else(|_| "Prototype".into());
    let engine_str: String = row.try_get("engine").unwrap_or_else(|_| "Godot".into());

    Ok(Project {
        id,
        name: row.try_get("name").unwrap_or_default(),
        description: row.try_get("description").unwrap_or_default(),
        stage: ProjectStage::from_str(&stage_str).unwrap_or(ProjectStage::Prototype),
        engine: GameEngine::from_str(&engine_str).unwrap_or(GameEngine::Godot),
        project_path: row
            .try_get::<Option<String>, _>("project_path")
            .unwrap_or(None)
            .map(PathBuf::from),
        assets_path: row
            .try_get::<Option<String>, _>("assets_path")
            .unwrap_or(None)
            .map(PathBuf::from),
        created_at: row.try_get("created_at").unwrap_or_else(|_| Utc::now()),
        updated_at: row.try_get("updated_at").unwrap_or_else(|_| Utc::now()),
    })
}

#[async_trait]
impl GddRepository for SqliteStorage {
    async fn patch_brief(&self, project_id: Uuid, update: UpdateGddBrief) -> Result<()> {
        let changed = sqlx::query(
            "UPDATE gdds SET title = COALESCE(?, title),
                tagline = CASE WHEN ? THEN ? ELSE tagline END,
                description = CASE WHEN ? THEN ? ELSE description END,
                genre = CASE WHEN ? THEN ? ELSE genre END,
                style = CASE WHEN ? THEN ? ELSE style END
             WHERE id = (SELECT id FROM gdds WHERE project_id = ? LIMIT 1)",
        )
        .bind(update.title)
        .bind(update.tagline.is_some())
        .bind(update.tagline.flatten())
        .bind(update.description.is_some())
        .bind(update.description.flatten())
        .bind(update.genre.is_some())
        .bind(update.genre.flatten())
        .bind(update.style.is_some())
        .bind(update.style.flatten())
        .bind(project_id.to_string())
        .execute(&self.pool)
        .await?;
        if changed.rows_affected() == 0 {
            return Err(LudiumError::NotFound(format!(
                "GDD for project {project_id} not found"
            )));
        }
        Ok(())
    }

    async fn append_section(&self, section: &GddSection) -> Result<i32> {
        let gdd_id = section.gdd_id.to_string();
        let order = sqlx::query_scalar(
            "INSERT INTO gdd_sections (id, gdd_id, parent_id, title, content, status, `order`)
             VALUES (?, ?, ?, ?, ?, ?,
                (SELECT COALESCE(MAX(`order`), 0) + 1 FROM gdd_sections WHERE gdd_id = ?))
             RETURNING `order`",
        )
        .bind(section.id.to_string())
        .bind(&gdd_id)
        .bind(section.parent_id.map(|id| id.to_string()))
        .bind(&section.title)
        .bind(&section.content)
        .bind(section.status.to_string())
        .bind(&gdd_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(order)
    }

    async fn patch_section(
        &self,
        project_id: Uuid,
        section_id: Uuid,
        title: Option<String>,
        content: Option<String>,
        status: Option<SectionStatus>,
    ) -> Result<()> {
        let changed = sqlx::query(
            "UPDATE gdd_sections SET title = COALESCE(?, title), content = COALESCE(?, content),
                status = COALESCE(?, status)
             WHERE id = ? AND gdd_id = (SELECT id FROM gdds WHERE project_id = ? LIMIT 1)",
        )
        .bind(title)
        .bind(content)
        .bind(status.map(|value| value.to_string()))
        .bind(section_id.to_string())
        .bind(project_id.to_string())
        .execute(&self.pool)
        .await?;
        if changed.rows_affected() == 0 {
            return Err(LudiumError::NotFound(format!(
                "Section {section_id} not found in project {project_id}"
            )));
        }
        Ok(())
    }

    async fn get_for_project(&self, project_id: Uuid) -> Result<Option<GameDesignDocument>> {
        // Find GDD for project, then get sections
        let row = sqlx::query("SELECT * FROM gdds WHERE project_id = ?")
            .bind(project_id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        let gdd_row = match row {
            Some(r) => r,
            None => return Ok(None),
        };

        let gdd_id_str: String = gdd_row
            .try_get("id")
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        let gdd_id = Uuid::parse_str(&gdd_id_str)
            .map_err(|_| LudiumError::Parse("Invalid GDD UUID".into()))?;

        let sections_rows =
            sqlx::query("SELECT * FROM gdd_sections WHERE gdd_id = ? ORDER BY `order` ASC")
                .bind(&gdd_id_str)
                .fetch_all(&self.pool)
                .await
                .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut sections = Vec::new();
        for r in sections_rows {
            let id_str: String = r
                .try_get("id")
                .map_err(|e| LudiumError::Database(e.to_string()))?;
            let parent_id_str: Option<String> = r.try_get("parent_id").unwrap_or(None);
            let status_str: String = r.try_get("status").unwrap_or_else(|_| "Draft".into());

            sections.push(GddSection {
                id: Uuid::parse_str(&id_str)
                    .map_err(|_| LudiumError::Parse("Invalid section UUID".into()))?,
                gdd_id,
                parent_id: parent_id_str.and_then(|s| Uuid::parse_str(&s).ok()),
                title: r.try_get("title").unwrap_or_default(),
                content: r.try_get("content").unwrap_or_default(),
                status: SectionStatus::from_str(&status_str).unwrap_or(SectionStatus::Draft),
                order: r.try_get("order").unwrap_or(0),
            });
        }

        Ok(Some(GameDesignDocument {
            id: gdd_id,
            project_id,
            title: gdd_row.try_get("title").unwrap_or_default(),
            tagline: gdd_row.try_get("tagline").unwrap_or(None),
            description: gdd_row.try_get("description").unwrap_or(None),
            genre: gdd_row.try_get("genre").unwrap_or(None),
            style: gdd_row.try_get("style").unwrap_or(None),
            sections,
        }))
    }

    async fn save(&self, gdd: &GameDesignDocument) -> Result<()> {
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        sqlx::query(
            "INSERT INTO gdds (id, project_id, title, tagline, description, genre, style) VALUES (?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET title = excluded.title, tagline = excluded.tagline, description = excluded.description, genre = excluded.genre, style = excluded.style"
        )
        .bind(gdd.id.to_string())
        .bind(gdd.project_id.to_string())
        .bind(&gdd.title)
        .bind(&gdd.tagline)
        .bind(&gdd.description)
        .bind(&gdd.genre)
        .bind(&gdd.style)
        .execute(&mut *tx)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        let keep_ids: Vec<String> = gdd.sections.iter().map(|s| s.id.to_string()).collect();
        if keep_ids.is_empty() {
            sqlx::query("DELETE FROM gdd_sections WHERE gdd_id = ?")
                .bind(gdd.id.to_string())
                .execute(&mut *tx)
                .await
                .map_err(|e| LudiumError::Database(e.to_string()))?;
        } else {
            let placeholders = keep_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let delete_query = format!(
                "DELETE FROM gdd_sections WHERE gdd_id = ? AND id NOT IN ({})",
                placeholders
            );
            let mut q = sqlx::query(&delete_query).bind(gdd.id.to_string());
            for id in &keep_ids {
                q = q.bind(id);
            }
            q.execute(&mut *tx)
                .await
                .map_err(|e| LudiumError::Database(e.to_string()))?;
        }

        for sec in &gdd.sections {
            let status_str = sec.status.to_string();
            let parent_id = sec.parent_id.map(|u| u.to_string());
            sqlx::query(
                "INSERT INTO gdd_sections (id, gdd_id, parent_id, title, content, status, `order`) VALUES (?, ?, ?, ?, ?, ?, ?)
                 ON CONFLICT(id) DO UPDATE SET parent_id = excluded.parent_id, title = excluded.title, content = excluded.content, status = excluded.status, `order` = excluded.`order`"
            )
            .bind(sec.id.to_string())
            .bind(gdd.id.to_string())
            .bind(parent_id)
            .bind(&sec.title)
            .bind(&sec.content)
            .bind(&status_str)
            .bind(sec.order)
            .execute(&mut *tx)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        }

        tx.commit()
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }
}

#[async_trait]
impl AssetRepository for SqliteStorage {
    async fn get(&self, id: Uuid) -> Result<Option<Asset>> {
        let row = sqlx::query("SELECT * FROM assets WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            Ok(Some(parse_asset(&r)?))
        } else {
            Ok(None)
        }
    }

    async fn list_for_project(&self, project_id: Uuid) -> Result<Vec<Asset>> {
        let rows = sqlx::query("SELECT * FROM assets WHERE project_id = ?")
            .bind(project_id.to_string())
            .fetch_all(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut assets = Vec::new();
        for r in rows {
            assets.push(parse_asset(&r)?);
        }
        Ok(assets)
    }

    async fn save(&self, asset: &Asset) -> Result<()> {
        let type_str = asset.asset_type.to_string();
        let cat_str = asset.category.to_string();
        let status_str = asset.status.to_string();
        let source_str = asset.source.to_string();
        let cur_ver = asset.current_version_id.map(|u| u.to_string());

        sqlx::query(
            "INSERT INTO assets (id, project_id, name, asset_type, category, status, source, reusable, style, current_version_id, created_at, updated_at) 
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET name = excluded.name, asset_type = excluded.asset_type, category = excluded.category, status = excluded.status, source = excluded.source, reusable = excluded.reusable, style = excluded.style, current_version_id = excluded.current_version_id, updated_at = excluded.updated_at"
        )
        .bind(asset.id.to_string())
        .bind(asset.project_id.to_string())
        .bind(&asset.name)
        .bind(&type_str)
        .bind(&cat_str)
        .bind(&status_str)
        .bind(&source_str)
        .bind(asset.reusable)
        .bind(&asset.style)
        .bind(cur_ver)
        .bind(asset.created_at)
        .bind(asset.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(())
    }

    async fn delete(&self, id: Uuid) -> Result<()> {
        sqlx::query("DELETE FROM assets WHERE id = ?")
            .bind(id.to_string())
            .execute(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }
}

fn parse_asset(row: &sqlx::sqlite::SqliteRow) -> Result<Asset> {
    let id_str: String = row
        .try_get("id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let proj_id_str: String = row
        .try_get("project_id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;

    let type_str: String = row
        .try_get("asset_type")
        .unwrap_or_else(|_| "Model3D".into());
    let cat_str: String = row.try_get("category").unwrap_or_else(|_| "Props".into());
    let status_str: String = row.try_get("status").unwrap_or_else(|_| "Planned".into());
    let source_str: String = row.try_get("source").unwrap_or_else(|_| "AiPlanned".into());
    let cur_ver_str: Option<String> = row.try_get("current_version_id").unwrap_or(None);

    Ok(Asset {
        id: Uuid::parse_str(&id_str)
            .map_err(|_| LudiumError::Parse("Invalid asset UUID".into()))?,
        project_id: Uuid::parse_str(&proj_id_str)
            .map_err(|_| LudiumError::Parse("Invalid project UUID".into()))?,
        name: row.try_get("name").unwrap_or_default(),
        asset_type: AssetType::from_str(&type_str).unwrap_or(AssetType::Model3D),
        category: AssetCategory::from_str(&cat_str).unwrap_or(AssetCategory::Props),
        status: AssetStatus::from_str(&status_str).unwrap_or(AssetStatus::Planned),
        source: AssetSource::from_str(&source_str).unwrap_or(AssetSource::AiPlanned),
        reusable: row.try_get("reusable").unwrap_or(false),
        style: row.try_get("style").unwrap_or_default(),
        current_version_id: cur_ver_str.and_then(|s| Uuid::parse_str(&s).ok()),
        created_at: row.try_get("created_at").unwrap_or_else(|_| Utc::now()),
        updated_at: row.try_get("updated_at").unwrap_or_else(|_| Utc::now()),
    })
}

#[async_trait]
impl JobRepository for SqliteStorage {
    async fn reserve_geometry(&self, job: &Job) -> Result<bool> {
        let asset_id = job.asset_id.ok_or_else(|| LudiumError::InvalidState("Geometry needs an asset".into()))?;
        let result = sqlx::query(
            "INSERT INTO jobs (id, project_id, asset_id, job_type, status, progress, created_at, heartbeat_at)
             SELECT ?, ?, ?, 'Generate3D', 'Queued', 0, ?, ? WHERE NOT EXISTS (
               SELECT 1 FROM jobs WHERE asset_id = ? AND job_type = 'Generate3D'
               AND status NOT IN ('Ready', 'Failed', 'Cancelled')
             )"
        ).bind(job.id.to_string()).bind(job.project_id.to_string()).bind(asset_id.to_string())
            .bind(job.created_at).bind(job.heartbeat_at).bind(asset_id.to_string()).execute(&self.pool).await?;
        Ok(result.rows_affected() == 1)
    }

    async fn finish_geometry(&self, job_id: Uuid, status: JobStatus, error: Option<&str>, previous: AssetStatus) -> Result<JobStatus> {
        let mut tx = self.pool.begin().await?;
        let now = Utc::now();
        let id = job_id.to_string();
        sqlx::query(
            "UPDATE jobs SET status = ?, error = ?, completed_at = ?, heartbeat_at = ?,
             progress = CASE WHEN ? = 'Ready' THEN 1 ELSE progress END
             WHERE id = ? AND job_type = 'Generate3D' AND status NOT IN ('Ready','Failed','Cancelled')"
        ).bind(status.to_string()).bind(error).bind(now).bind(now).bind(status.to_string()).bind(&id)
            .execute(&mut *tx).await?;
        let row = sqlx::query("SELECT * FROM jobs WHERE id = ? AND job_type = 'Generate3D'")
            .bind(&id).fetch_one(&mut *tx).await?;
        let final_job = parse_job(&row)?;
        let target = if final_job.status == JobStatus::Ready { AssetStatus::Review } else { previous };
        sqlx::query(
            "UPDATE assets SET status = ?, updated_at = ? WHERE id = ? AND status = 'Generating'
             AND NOT EXISTS (SELECT 1 FROM jobs WHERE asset_id = assets.id AND job_type = 'Generate3D'
               AND id != ? AND status NOT IN ('Ready','Failed','Cancelled'))"
        ).bind(target.to_string()).bind(now).bind(final_job.asset_id.map(|uuid| uuid.to_string()))
            .bind(&id).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(final_job.status)
    }

    async fn get(&self, id: Uuid) -> Result<Option<Job>> {
        let row = sqlx::query("SELECT * FROM jobs WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            Ok(Some(parse_job(&r)?))
        } else {
            Ok(None)
        }
    }

    async fn list_for_project(&self, project_id: Uuid) -> Result<Vec<Job>> {
        let rows = sqlx::query("SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC")
            .bind(project_id.to_string())
            .fetch_all(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut jobs = Vec::new();
        for r in rows {
            jobs.push(parse_job(&r)?);
        }
        Ok(jobs)
    }

    async fn save(&self, job: &Job) -> Result<bool> {
        let type_str = job.job_type.to_string();
        let status_str = job.status.to_string();
        let asset_id = job.asset_id.map(|u| u.to_string());

        let result = sqlx::query(
            "INSERT INTO jobs (id, project_id, asset_id, job_type, status, progress, error, created_at, started_at, completed_at, worker_job_id, heartbeat_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET asset_id = excluded.asset_id, status = excluded.status, progress = excluded.progress, error = excluded.error, started_at = excluded.started_at, completed_at = excluded.completed_at, worker_job_id = excluded.worker_job_id, heartbeat_at = excluded.heartbeat_at
             WHERE jobs.status NOT IN ('Ready', 'Failed', 'Cancelled')"
        )
        .bind(job.id.to_string())
        .bind(job.project_id.to_string())
        .bind(asset_id)
        .bind(&type_str)
        .bind(&status_str)
        .bind(job.progress)
        .bind(&job.error)
        .bind(job.created_at)
        .bind(job.started_at)
        .bind(job.completed_at)
        .bind(&job.worker_job_id)
        .bind(job.heartbeat_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(result.rows_affected() != 0)
    }

    async fn fail_stale_jobs(&self, cutoff: DateTime<Utc>, reason: &str) -> Result<u64> {
        let res = sqlx::query(
            "UPDATE jobs SET status = 'Failed', error = ?, completed_at = ?
             WHERE status NOT IN ('Ready', 'Failed', 'Cancelled')
               AND COALESCE(heartbeat_at, created_at) < ?",
        )
        .bind(reason)
        .bind(Utc::now())
        .bind(cutoff)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(res.rows_affected())
    }
}

fn parse_job(row: &sqlx::sqlite::SqliteRow) -> Result<Job> {
    let id_str: String = row
        .try_get("id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let proj_id_str: String = row
        .try_get("project_id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let asset_id_str: Option<String> = row.try_get("asset_id").unwrap_or(None);

    let type_str: String = row
        .try_get("job_type")
        .unwrap_or_else(|_| "Generate3D".into());
    let status_str: String = row.try_get("status").unwrap_or_else(|_| "Queued".into());

    Ok(Job {
        id: Uuid::parse_str(&id_str).map_err(|_| LudiumError::Parse("Invalid job UUID".into()))?,
        project_id: Uuid::parse_str(&proj_id_str)
            .map_err(|_| LudiumError::Parse("Invalid project UUID".into()))?,
        asset_id: asset_id_str.and_then(|s| Uuid::parse_str(&s).ok()),
        job_type: JobType::from_str(&type_str).unwrap_or(JobType::Generate3D),
        status: JobStatus::from_str(&status_str).unwrap_or(JobStatus::Queued),
        progress: row.try_get("progress").unwrap_or(0.0),
        error: row.try_get("error").unwrap_or(None),
        created_at: row.try_get("created_at").unwrap_or_else(|_| Utc::now()),
        started_at: row.try_get("started_at").unwrap_or(None),
        completed_at: row.try_get("completed_at").unwrap_or(None),
        worker_job_id: row.try_get("worker_job_id").unwrap_or(None),
        heartbeat_at: row.try_get("heartbeat_at").unwrap_or(None),
    })
}

#[async_trait]
impl AssetSpecRepository for SqliteStorage {
    async fn get_for_asset(&self, asset_id: Uuid) -> Result<Option<AssetSpec>> {
        let row = sqlx::query("SELECT * FROM asset_specs WHERE asset_id = ?")
            .bind(asset_id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        row.map(|r| parse_asset_spec(&r)).transpose()
    }

    async fn save_spec(&self, spec: &AssetSpec) -> Result<u32> {
        let to_json =
            |v: serde_json::Result<String>| v.map_err(|e| LudiumError::Parse(e.to_string()));
        let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db)?;

        let previous = sqlx::query("SELECT * FROM asset_specs WHERE asset_id = ?")
            .bind(spec.asset_id.to_string())
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?
            .map(|r| parse_asset_spec(&r))
            .transpose()?;
        let mut latest: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(version), 0) FROM asset_spec_revisions WHERE asset_id = ?",
        )
        .bind(spec.asset_id.to_string())
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        // A spec saved before revisions existed becomes revision 1
        if latest == 0
            && let Some(prev) = previous
        {
            insert_spec_revision(&mut tx, &prev, 1).await?;
            latest = 1;
        }

        let dims = spec.dimensions.as_ref();
        sqlx::query(
            "INSERT INTO asset_specs (id, asset_id, description, visual_style, visual_references,
                geometry_target, geometry_max_triangles, geometry_manifold_preferred,
                dimensions_height, dimensions_width, dimensions_depth, textures_resolution,
                textures_pbr, engine_targets, preferred_generation_mode, reference_image_ids)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(asset_id) DO UPDATE SET
                description = excluded.description, visual_style = excluded.visual_style,
                visual_references = excluded.visual_references, geometry_target = excluded.geometry_target,
                geometry_max_triangles = excluded.geometry_max_triangles,
                geometry_manifold_preferred = excluded.geometry_manifold_preferred,
                dimensions_height = excluded.dimensions_height, dimensions_width = excluded.dimensions_width,
                dimensions_depth = excluded.dimensions_depth, textures_resolution = excluded.textures_resolution,
                textures_pbr = excluded.textures_pbr, engine_targets = excluded.engine_targets,
                preferred_generation_mode = excluded.preferred_generation_mode,
                reference_image_ids = excluded.reference_image_ids",
        )
        .bind(spec.id.to_string())
        .bind(spec.asset_id.to_string())
        .bind(&spec.description)
        .bind(&spec.visual.style)
        .bind(to_json(serde_json::to_string(&spec.visual.references))?)
        .bind(spec.geometry.target.to_string())
        .bind(spec.geometry.max_triangles.map(|v| v as i64))
        .bind(spec.geometry.manifold_preferred)
        .bind(dims.and_then(|d| d.height_m))
        .bind(dims.and_then(|d| d.width_m))
        .bind(dims.and_then(|d| d.depth_m))
        .bind(spec.textures.resolution as i64)
        .bind(spec.textures.pbr)
        .bind(to_json(serde_json::to_string(&spec.engine_targets))?)
        .bind(spec.preferred_generation_mode.to_string())
        .bind(to_json(serde_json::to_string(&spec.reference_image_ids))?)
        .execute(&mut *tx)
        .await
        .map_err(db)?;

        let version = (latest + 1) as u32;
        insert_spec_revision(&mut tx, spec, version).await?;
        sqlx::query(
            "UPDATE assets SET status = 'SpecReady', updated_at = ?
             WHERE id = ? AND status IN ('Planned', 'NeedsSpec')",
        )
        .bind(Utc::now())
        .bind(spec.asset_id.to_string())
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(version)
    }

    async fn current_spec_version(&self, asset_id: Uuid) -> Result<u32> {
        let latest: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(version), 0) FROM asset_spec_revisions WHERE asset_id = ?",
        )
        .bind(asset_id.to_string())
        .fetch_one(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        if latest > 0 {
            return Ok(latest as u32);
        }
        // A spec from before revisions existed counts as revision 1
        Ok(u32::from(
            AssetSpecRepository::get_for_asset(self, asset_id)
                .await?
                .is_some(),
        ))
    }

    async fn list_spec_revisions(&self, asset_id: Uuid) -> Result<Vec<AssetSpecRevision>> {
        let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
        let rows = sqlx::query(
            "SELECT * FROM asset_spec_revisions WHERE asset_id = ? ORDER BY version ASC",
        )
        .bind(asset_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.iter()
            .map(|row| {
                let version: i64 = row.try_get("version").map_err(db)?;
                let json: String = row.try_get("spec_json").map_err(db)?;
                Ok(AssetSpecRevision {
                    asset_id,
                    version: version as u32,
                    spec: serde_json::from_str(&json)
                        .map_err(|e| LudiumError::Parse(format!("Invalid stored spec: {e}")))?,
                    created_at: row.try_get("created_at").map_err(db)?,
                })
            })
            .collect()
    }
}

async fn insert_spec_revision(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    spec: &AssetSpec,
    version: u32,
) -> Result<()> {
    let json = serde_json::to_string(spec).map_err(|e| LudiumError::Parse(e.to_string()))?;
    sqlx::query(
        "INSERT INTO asset_spec_revisions (id, asset_id, version, spec_json, created_at)
         VALUES (?, ?, ?, ?, ?)",
    )
    .bind(Uuid::new_v4().to_string())
    .bind(spec.asset_id.to_string())
    .bind(version as i64)
    .bind(json)
    .bind(Utc::now())
    .execute(&mut **tx)
    .await
    .map_err(|e| LudiumError::Database(e.to_string()))?;
    Ok(())
}

fn parse_health_report(row: &sqlx::sqlite::SqliteRow) -> Result<AssetHealthReport> {
    let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
    let uuid = |field: &str| -> Result<Uuid> {
        let v: String = row.try_get(field).map_err(db)?;
        Uuid::parse_str(&v).map_err(|_| LudiumError::Parse(format!("Invalid {field}: {v}")))
    };
    let check = |name: &str| -> Result<HealthCheck> {
        // Columns added later are NULL in older reports
        let status: Option<String> = row.try_get(format!("{name}_status").as_str()).map_err(db)?;
        let Some(status) = status else {
            return Ok(HealthCheck::not_checked());
        };
        Ok(HealthCheck {
            status: HealthStatus::from_str(&status)
                .map_err(|_| LudiumError::Parse(format!("Invalid health status: {status}")))?,
            details: row
                .try_get::<Option<String>, _>(format!("{name}_details").as_str())
                .map_err(db)?
                .unwrap_or_default(),
        })
    };
    let metrics: Option<String> = row.try_get("metrics").map_err(db)?;
    let score: i64 = row.try_get("overall_score").map_err(db)?;
    Ok(AssetHealthReport {
        id: uuid("id")?,
        asset_id: uuid("asset_id")?,
        version_id: uuid("version_id")?,
        overall_score: score as u32,
        geometry: check("geometry")?,
        normals: check("normals")?,
        uv: check("uv")?,
        materials: check("materials")?,
        transform: check("transform")?,
        polycount: check("polycount")?,
        metrics: metrics
            .and_then(|m| serde_json::from_str(&m).ok())
            .unwrap_or(serde_json::Value::Null),
        created_at: row.try_get("created_at").map_err(db)?,
    })
}

#[async_trait]
impl HealthReportRepository for SqliteStorage {
    async fn save_health_report(&self, r: &AssetHealthReport) -> Result<()> {
        let mut connection = self.pool.acquire().await?;
        save_health_report(&mut connection, r).await
    }

    async fn latest_health_report(&self, version_id: Uuid) -> Result<Option<AssetHealthReport>> {
        let row = sqlx::query(
            "SELECT * FROM health_reports WHERE version_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
        )
        .bind(version_id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        row.as_ref().map(parse_health_report).transpose()
    }

    async fn list_health_reports(&self, asset_id: Uuid) -> Result<Vec<AssetHealthReport>> {
        let rows = sqlx::query(
            "SELECT * FROM health_reports WHERE asset_id = ? ORDER BY created_at DESC, rowid DESC",
        )
        .bind(asset_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        rows.iter().map(parse_health_report).collect()
    }
}

fn parse_asset_spec(row: &sqlx::sqlite::SqliteRow) -> Result<AssetSpec> {
    let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
    fn json<T: serde::de::DeserializeOwned>(name: &str, raw: String) -> Result<T> {
        serde_json::from_str(&raw)
            .map_err(|e| LudiumError::Parse(format!("asset_specs.{name}: {e}")))
    }
    let uuid = |raw: String| {
        Uuid::parse_str(&raw).map_err(|_| LudiumError::Parse("Invalid asset spec UUID".into()))
    };

    let height: Option<f32> = row.try_get("dimensions_height").map_err(db)?;
    let width: Option<f32> = row.try_get("dimensions_width").map_err(db)?;
    let depth: Option<f32> = row.try_get("dimensions_depth").map_err(db)?;
    let max_tris: Option<i64> = row.try_get("geometry_max_triangles").map_err(db)?;
    let target: String = row.try_get("geometry_target").map_err(db)?;
    let mode: String = row.try_get("preferred_generation_mode").map_err(db)?;
    let resolution: i64 = row.try_get("textures_resolution").map_err(db)?;

    Ok(AssetSpec {
        id: uuid(row.try_get("id").map_err(db)?)?,
        asset_id: uuid(row.try_get("asset_id").map_err(db)?)?,
        description: row.try_get("description").map_err(db)?,
        visual: VisualSpec {
            style: row.try_get("visual_style").map_err(db)?,
            references: json(
                "visual_references",
                row.try_get("visual_references").map_err(db)?,
            )?,
        },
        geometry: GeometrySpec {
            target: GeometryTarget::from_str(&target)
                .map_err(|_| LudiumError::Parse(format!("Unknown geometry target '{target}'")))?,
            max_triangles: max_tris.map(|v| v as u32),
            manifold_preferred: row.try_get("geometry_manifold_preferred").map_err(db)?,
        },
        dimensions: (height.is_some() || width.is_some() || depth.is_some()).then_some(
            DimensionsSpec {
                height_m: height,
                width_m: width,
                depth_m: depth,
            },
        ),
        textures: TextureSpec {
            resolution: resolution as u32,
            pbr: row.try_get("textures_pbr").map_err(db)?,
        },
        engine_targets: json("engine_targets", row.try_get("engine_targets").map_err(db)?)?,
        preferred_generation_mode: GenerationMode::from_str(&mode)
            .map_err(|_| LudiumError::Parse(format!("Unknown generation mode '{mode}'")))?,
        reference_image_ids: json(
            "reference_image_ids",
            row.try_get("reference_image_ids").map_err(db)?,
        )?,
    })
}

fn parse_conversation_message(
    r: &sqlx::sqlite::SqliteRow,
    project_id: Uuid,
) -> Result<ConversationMessage> {
    let id_str: String = r.try_get("id")?;
    let role_str: String = r.try_get("role").unwrap_or_else(|_| "User".into());
    let metadata_str: Option<String> = r.try_get("metadata").unwrap_or(None);

    Ok(ConversationMessage {
        id: Uuid::parse_str(&id_str)
            .map_err(|_| LudiumError::Parse("Invalid message UUID".into()))?,
        project_id,
        role: MessageRole::from_str(&role_str).unwrap_or(MessageRole::User),
        content: r.try_get("content").unwrap_or_default(),
        metadata: metadata_str.and_then(|s| serde_json::from_str(&s).ok()),
        created_at: r.try_get("created_at").unwrap_or_else(|_| Utc::now()),
    })
}

#[async_trait]
impl ConversationRepository for SqliteStorage {
    async fn list_for_project(&self, project_id: Uuid) -> Result<Vec<ConversationMessage>> {
        let rows = sqlx::query(
            "SELECT * FROM conversation_messages WHERE project_id = ? ORDER BY created_at ASC",
        )
        .bind(project_id.to_string())
        .fetch_all(&self.pool)
        .await?;
        rows.iter()
            .map(|r| parse_conversation_message(r, project_id))
            .collect()
    }

    async fn list_recent(&self, project_id: Uuid, limit: u64) -> Result<Vec<ConversationMessage>> {
        let rows = sqlx::query(
            "SELECT * FROM (SELECT * FROM conversation_messages WHERE project_id = ? ORDER BY created_at DESC LIMIT ?) ORDER BY created_at ASC"
        )
        .bind(project_id.to_string())
        .bind(limit as i64)
        .fetch_all(&self.pool)
        .await?;
        rows.iter()
            .map(|r| parse_conversation_message(r, project_id))
            .collect()
    }

    async fn add_message(&self, message: &ConversationMessage) -> Result<()> {
        let role_str = message.role.to_string();
        let metadata_str = message
            .metadata
            .as_ref()
            .map(|v| serde_json::to_string(v).unwrap_or_default());

        sqlx::query(
            "INSERT INTO conversation_messages (id, project_id, role, content, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?)"
        )
        .bind(message.id.to_string())
        .bind(message.project_id.to_string())
        .bind(&role_str)
        .bind(&message.content)
        .bind(metadata_str)
        .bind(message.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(())
    }
}

#[async_trait]
impl ArtStyleRepository for SqliteStorage {
    async fn get_for_project(&self, project_id: Uuid) -> Result<Option<ArtStyleGuide>> {
        let row = sqlx::query("SELECT * FROM art_style_guides WHERE project_id = ?")
            .bind(project_id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            let id_str: String = r
                .try_get("id")
                .map_err(|e| LudiumError::Database(e.to_string()))?;
            let ref_ids_str: String = r
                .try_get("reference_image_ids")
                .unwrap_or_else(|_| "[]".into());
            let ref_ids: Vec<Uuid> = serde_json::from_str(&ref_ids_str).unwrap_or_default();

            Ok(Some(ArtStyleGuide {
                id: Uuid::parse_str(&id_str)
                    .map_err(|_| LudiumError::Parse("Invalid art style UUID".into()))?,
                project_id,
                style_description: r.try_get("style_description").unwrap_or_default(),
                geometry: r.try_get("geometry").unwrap_or_default(),
                textures: r.try_get("textures").unwrap_or_default(),
                characters: r.try_get("characters").unwrap_or_default(),
                environment: r.try_get("environment").unwrap_or_default(),
                avoid: r.try_get("avoid").unwrap_or_default(),
                reference_image_ids: ref_ids,
                updated_at: r.try_get("updated_at").unwrap_or_else(|_| Utc::now()),
            }))
        } else {
            Ok(None)
        }
    }

    async fn save(&self, style: &ArtStyleGuide) -> Result<()> {
        let ref_ids_json =
            serde_json::to_string(&style.reference_image_ids).unwrap_or_else(|_| "[]".into());

        sqlx::query(
            "INSERT INTO art_style_guides (id, project_id, style_description, geometry, textures, characters, environment, avoid, reference_image_ids, updated_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET
                project_id = excluded.project_id,
                style_description = excluded.style_description,
                geometry = excluded.geometry,
                textures = excluded.textures,
                characters = excluded.characters,
                environment = excluded.environment,
                avoid = excluded.avoid,
                reference_image_ids = excluded.reference_image_ids,
                updated_at = excluded.updated_at"
        )
        .bind(style.id.to_string())
        .bind(style.project_id.to_string())
        .bind(&style.style_description)
        .bind(&style.geometry)
        .bind(&style.textures)
        .bind(&style.characters)
        .bind(&style.environment)
        .bind(&style.avoid)
        .bind(ref_ids_json)
        .bind(style.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(())
    }
}

fn parse_asset_version(row: &sqlx::sqlite::SqliteRow) -> Result<AssetVersion> {
    let id_str: String = row
        .try_get("id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let asset_id_str: String = row
        .try_get("asset_id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let ver_num: i64 = row
        .try_get("version_number")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let source_str: String = row.try_get("source").unwrap_or_else(|_| "Generated".into());
    let file_path: String = row.try_get("file_path").unwrap_or_default();
    let file_format: String = row.try_get("file_format").unwrap_or_else(|_| "glb".into());
    let created_at: chrono::DateTime<Utc> =
        row.try_get("created_at").unwrap_or_else(|_| Utc::now());

    Ok(AssetVersion {
        id: Uuid::parse_str(&id_str)
            .map_err(|_| LudiumError::Parse("Invalid version UUID".into()))?,
        asset_id: Uuid::parse_str(&asset_id_str)
            .map_err(|_| LudiumError::Parse("Invalid asset UUID".into()))?,
        version_number: ver_num as u32,
        source: VersionSource::from_str(&source_str).unwrap_or(VersionSource::Generated),
        file_path,
        file_format,
        created_at,
    })
}

fn parse_provenance(row: &sqlx::sqlite::SqliteRow) -> Result<Provenance> {
    let id_str: String = row
        .try_get("id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let version_id_str: String = row
        .try_get("version_id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let generator: String = row.try_get("generator").unwrap_or_default();
    let model: String = row.try_get("model").unwrap_or_default();
    let model_version: String = row.try_get("model_version").unwrap_or_default();
    let seed: Option<i64> = row.try_get("seed").unwrap_or(None);
    let prompt: String = row.try_get("prompt").unwrap_or_default();
    let spec_ver: i64 = row.try_get("asset_spec_version").unwrap_or(1);
    let ref_imgs_str: String = row
        .try_get("reference_images")
        .unwrap_or_else(|_| "[]".into());
    let gen_params_str: String = row
        .try_get("generation_parameters")
        .unwrap_or_else(|_| "{}".into());
    let proc_pipe_str: String = row
        .try_get("processing_pipeline")
        .unwrap_or_else(|_| "[]".into());
    let created_at: chrono::DateTime<Utc> =
        row.try_get("created_at").unwrap_or_else(|_| Utc::now());

    Ok(Provenance {
        id: Uuid::parse_str(&id_str)
            .map_err(|_| LudiumError::Parse("Invalid provenance UUID".into()))?,
        version_id: Uuid::parse_str(&version_id_str)
            .map_err(|_| LudiumError::Parse("Invalid version UUID".into()))?,
        generator,
        model,
        model_version,
        seed,
        prompt,
        asset_spec_version: spec_ver as u32,
        reference_images: serde_json::from_str(&ref_imgs_str).unwrap_or_default(),
        generation_parameters: serde_json::from_str(&gen_params_str)
            .unwrap_or_else(|_| serde_json::json!({})),
        processing_pipeline: serde_json::from_str(&proc_pipe_str).unwrap_or_default(),
        created_at,
    })
}

fn parse_design_gap(row: &sqlx::sqlite::SqliteRow) -> Result<DesignGap> {
    let id_str: String = row
        .try_get("id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let gdd_id_str: String = row
        .try_get("gdd_id")
        .map_err(|e| LudiumError::Database(e.to_string()))?;
    let title: String = row.try_get("title").unwrap_or_default();
    let description: String = row.try_get("description").unwrap_or_default();
    let sev_str: String = row.try_get("severity").unwrap_or_else(|_| "Medium".into());

    let category_str: Option<String> = row
        .try_get::<Option<String>, _>("category")
        .unwrap_or_default();
    let fix_str: Option<String> = row
        .try_get::<Option<String>, _>("suggested_fix")
        .unwrap_or_default();

    Ok(DesignGap {
        id: Uuid::parse_str(&id_str).map_err(|_| LudiumError::Parse("Invalid gap UUID".into()))?,
        gdd_id: Uuid::parse_str(&gdd_id_str)
            .map_err(|_| LudiumError::Parse("Invalid GDD UUID".into()))?,
        title,
        description,
        severity: GapSeverity::from_str(&sev_str).unwrap_or(GapSeverity::Medium),
        category: category_str,
        suggested_fix: fix_str,
    })
}

#[async_trait]
impl AssetVersionRepository for SqliteStorage {
    async fn get(&self, id: Uuid) -> Result<Option<AssetVersion>> {
        let row = sqlx::query("SELECT * FROM asset_versions WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            Ok(Some(parse_asset_version(&r)?))
        } else {
            Ok(None)
        }
    }

    async fn list_for_asset(&self, asset_id: Uuid) -> Result<Vec<AssetVersion>> {
        let rows = sqlx::query(
            "SELECT * FROM asset_versions WHERE asset_id = ? ORDER BY version_number ASC",
        )
        .bind(asset_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut list = Vec::new();
        for r in rows {
            list.push(parse_asset_version(&r)?);
        }
        Ok(list)
    }

    async fn get_latest_for_asset(&self, asset_id: Uuid) -> Result<Option<AssetVersion>> {
        let row = sqlx::query(
            "SELECT * FROM asset_versions WHERE asset_id = ? ORDER BY version_number DESC LIMIT 1",
        )
        .bind(asset_id.to_string())
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            Ok(Some(parse_asset_version(&r)?))
        } else {
            Ok(None)
        }
    }

    async fn create_version(&self, version: &AssetVersion) -> Result<()> {
        let mut connection = self.pool.acquire().await?;
        save_asset_version(&mut connection, version).await
    }
}

#[async_trait]
impl LodRepository for SqliteStorage {
    async fn replace_lods(&self, version_id: Uuid, lods: &[AssetLod]) -> Result<()> {
        let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query("DELETE FROM asset_lods WHERE version_id = ?")
            .bind(version_id.to_string())
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        for lod in lods {
            sqlx::query(
                "INSERT INTO asset_lods (id, version_id, level, file_path, ratio, face_count, vertex_count, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(lod.id.to_string())
            .bind(version_id.to_string())
            .bind(lod.level as i64)
            .bind(&lod.file_path)
            .bind(lod.ratio as f64)
            .bind(lod.face_count as i64)
            .bind(lod.vertex_count as i64)
            .bind(lod.created_at)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)
    }

    async fn list_lods(&self, version_id: Uuid) -> Result<Vec<AssetLod>> {
        let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
        let rows = sqlx::query("SELECT * FROM asset_lods WHERE version_id = ? ORDER BY level ASC")
            .bind(version_id.to_string())
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
        rows.iter()
            .map(|row| {
                let id: String = row.try_get("id").map_err(db)?;
                let version: String = row.try_get("version_id").map_err(db)?;
                let level: i64 = row.try_get("level").map_err(db)?;
                let ratio: f64 = row.try_get("ratio").map_err(db)?;
                let faces: i64 = row.try_get("face_count").map_err(db)?;
                let verts: i64 = row.try_get("vertex_count").map_err(db)?;
                Ok(AssetLod {
                    id: Uuid::parse_str(&id)
                        .map_err(|_| LudiumError::Parse("Invalid LOD UUID".into()))?,
                    version_id: Uuid::parse_str(&version)
                        .map_err(|_| LudiumError::Parse("Invalid version UUID".into()))?,
                    level: level as u32,
                    file_path: row.try_get("file_path").map_err(db)?,
                    ratio: ratio as f32,
                    face_count: faces as u64,
                    vertex_count: verts as u64,
                    created_at: row.try_get("created_at").map_err(db)?,
                })
            })
            .collect()
    }
}

#[async_trait]
impl ProvenanceRepository for SqliteStorage {
    async fn get_for_version(&self, version_id: Uuid) -> Result<Option<Provenance>> {
        let row = sqlx::query("SELECT * FROM provenance WHERE version_id = ?")
            .bind(version_id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            Ok(Some(parse_provenance(&r)?))
        } else {
            Ok(None)
        }
    }

    async fn list_for_asset(&self, asset_id: Uuid) -> Result<HashMap<Uuid, Provenance>> {
        let rows = sqlx::query(
            "SELECT p.* FROM provenance p
             JOIN asset_versions v ON v.id = p.version_id
             WHERE v.asset_id = ?",
        )
        .bind(asset_id.to_string())
        .fetch_all(&self.pool)
        .await?;
        rows.iter()
            .map(|r| parse_provenance(r).map(|p| (p.version_id, p)))
            .collect()
    }

    async fn save(&self, prov: &Provenance) -> Result<()> {
        let mut connection = self.pool.acquire().await?;
        save_provenance(&mut connection, prov).await
    }
}

async fn save_asset_version(
    connection: &mut SqliteConnection,
    version: &AssetVersion,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO asset_versions (id, asset_id, version_number, source, file_path, file_format, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
            version_number = excluded.version_number,
            source = excluded.source,
            file_path = excluded.file_path,
            file_format = excluded.file_format",
    )
    .bind(version.id.to_string())
    .bind(version.asset_id.to_string())
    .bind(version.version_number as i64)
    .bind(version.source.to_string())
    .bind(&version.file_path)
    .bind(&version.file_format)
    .bind(version.created_at)
    .execute(connection)
    .await?;
    Ok(())
}

async fn save_provenance(connection: &mut SqliteConnection, prov: &Provenance) -> Result<()> {
    let ref_imgs_json =
        serde_json::to_string(&prov.reference_images).unwrap_or_else(|_| "[]".into());
    let gen_params_json =
        serde_json::to_string(&prov.generation_parameters).unwrap_or_else(|_| "{}".into());
    let proc_pipe_json =
        serde_json::to_string(&prov.processing_pipeline).unwrap_or_else(|_| "[]".into());

    sqlx::query(
        "INSERT INTO provenance (id, version_id, generator, model, model_version, seed, prompt, asset_spec_version, reference_images, generation_parameters, processing_pipeline, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
            generator = excluded.generator,
            model = excluded.model,
            model_version = excluded.model_version,
            seed = excluded.seed,
            prompt = excluded.prompt,
            asset_spec_version = excluded.asset_spec_version,
            reference_images = excluded.reference_images,
            generation_parameters = excluded.generation_parameters,
            processing_pipeline = excluded.processing_pipeline",
    )
    .bind(prov.id.to_string())
    .bind(prov.version_id.to_string())
    .bind(&prov.generator)
    .bind(&prov.model)
    .bind(&prov.model_version)
    .bind(prov.seed)
    .bind(&prov.prompt)
    .bind(prov.asset_spec_version as i64)
    .bind(ref_imgs_json)
    .bind(gen_params_json)
    .bind(proc_pipe_json)
    .bind(prov.created_at)
    .execute(connection)
    .await?;
    Ok(())
}

async fn save_health_report(
    connection: &mut SqliteConnection,
    r: &AssetHealthReport,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO health_reports (id, asset_id, version_id, overall_score,
            geometry_status, geometry_details, normals_status, normals_details,
            uv_status, uv_details, materials_status, materials_details,
            transform_status, transform_details, polycount_status, polycount_details,
            metrics, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    )
    .bind(r.id.to_string())
    .bind(r.asset_id.to_string())
    .bind(r.version_id.to_string())
    .bind(r.overall_score as i64)
    .bind(r.geometry.status.to_string())
    .bind(&r.geometry.details)
    .bind(r.normals.status.to_string())
    .bind(&r.normals.details)
    .bind(r.uv.status.to_string())
    .bind(&r.uv.details)
    .bind(r.materials.status.to_string())
    .bind(&r.materials.details)
    .bind(r.transform.status.to_string())
    .bind(&r.transform.details)
    .bind(r.polycount.status.to_string())
    .bind(&r.polycount.details)
    .bind((!r.metrics.is_null()).then(|| r.metrics.to_string()))
    .bind(r.created_at)
    .execute(connection)
    .await?;
    Ok(())
}

#[async_trait]
impl DesignGapRepository for SqliteStorage {
    async fn list_for_gdd(&self, gdd_id: Uuid) -> Result<Vec<DesignGap>> {
        let rows = sqlx::query("SELECT * FROM design_gaps WHERE gdd_id = ?")
            .bind(gdd_id.to_string())
            .fetch_all(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut list = Vec::new();
        for r in rows {
            list.push(parse_design_gap(&r)?);
        }
        Ok(list)
    }

    async fn save_gaps(&self, gdd_id: Uuid, gaps: &[DesignGap]) -> Result<()> {
        // One transaction: the replacement is atomic and costs a single commit
        let mut tx = self.pool.begin().await?;
        sqlx::query("DELETE FROM design_gaps WHERE gdd_id = ?")
            .bind(gdd_id.to_string())
            .execute(&mut *tx)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        for gap in gaps {
            sqlx::query(
                "INSERT INTO design_gaps (id, gdd_id, title, description, severity, category, suggested_fix) VALUES (?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(gap.id.to_string())
            .bind(gap.gdd_id.to_string())
            .bind(&gap.title)
            .bind(&gap.description)
            .bind(gap.severity.to_string())
            .bind(&gap.category)
            .bind(&gap.suggested_fix)
            .execute(&mut *tx)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        }
        tx.commit().await?;
        Ok(())
    }
}

fn parse_reference(row: &sqlx::sqlite::SqliteRow) -> Result<AssetReference> {
    let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
    let uuid = |field: &str, v: String| {
        Uuid::parse_str(&v).map_err(|_| LudiumError::Parse(format!("Invalid {field} UUID: {v}")))
    };
    let source: String = row.try_get("source").map_err(db)?;
    let status: String = row.try_get("status").map_err(db)?;
    let job_id: Option<String> = row.try_get("job_id").map_err(db)?;
    let view: Option<String> = row.try_get("view").map_err(db)?;
    Ok(AssetReference {
        id: uuid("reference", row.try_get("id").map_err(db)?)?,
        asset_id: uuid("asset", row.try_get("asset_id").map_err(db)?)?,
        project_id: uuid("project", row.try_get("project_id").map_err(db)?)?,
        file_path: row.try_get("file_path").map_err(db)?,
        source: ReferenceSource::from_str(&source)
            .map_err(|_| LudiumError::Parse(format!("Invalid reference source: {source}")))?,
        status: ReferenceStatus::from_str(&status)
            .map_err(|_| LudiumError::Parse(format!("Invalid reference status: {status}")))?,
        prompt: row.try_get("prompt").map_err(db)?,
        negative_prompt: row.try_get("negative_prompt").map_err(db)?,
        seed: row.try_get("seed").map_err(db)?,
        model: row.try_get("model").map_err(db)?,
        model_version: row.try_get("model_version").map_err(db)?,
        job_id: job_id.map(|j| uuid("job", j)).transpose()?,
        view: view
            .map(|view| {
                ReferenceView::from_str(&view)
                    .map_err(|_| LudiumError::Parse(format!("Invalid reference view: {view}")))
            })
            .transpose()?,
        created_at: row.try_get("created_at").map_err(db)?,
    })
}

fn validate_reference_set(
    references: &[AssetReference],
    asset_id: Uuid,
    job_id: Uuid,
    allow_approved: bool,
) -> Result<()> {
    if references.len() != ReferenceView::ORDER.len() {
        return Err(LudiumError::ValidationError(format!(
            "A reference set must contain all {} views",
            ReferenceView::ORDER.len()
        )));
    }

    let project_id = references[0].project_id;
    let mut views = HashSet::with_capacity(ReferenceView::ORDER.len());
    for reference in references {
        if reference.asset_id != asset_id
            || reference.project_id != project_id
            || reference.job_id != Some(job_id)
        {
            return Err(LudiumError::ValidationError(
                "Every view in a reference set must belong to the same asset, project and job"
                    .into(),
            ));
        }
        if reference.source != ReferenceSource::Generated {
            return Err(LudiumError::ValidationError(
                "Only generated references can be saved as a six-view set".into(),
            ));
        }
        if reference.status != ReferenceStatus::Candidate
            && !(allow_approved && reference.status == ReferenceStatus::Approved)
        {
            return Err(LudiumError::ValidationError(
                "Reference-set views must be candidates or already approved".into(),
            ));
        }
        let Some(view) = reference.view else {
            return Err(LudiumError::ValidationError(
                "Every reference in a six-view set must name its camera view".into(),
            ));
        };
        if !views.insert(view) {
            return Err(LudiumError::ValidationError(format!(
                "A reference set contains the view '{view}' more than once"
            )));
        }
    }

    if !ReferenceView::ORDER.iter().all(|view| views.contains(view)) {
        return Err(LudiumError::ValidationError(
            "A reference set must contain front, back, left, right, top and bottom views".into(),
        ));
    }
    Ok(())
}

const VIEW_ANCHOR_PROMPT_PREFIX: &str = "Six views conditioned on reference ";
const PREPARED_FRONT_PROMPT_PREFIX: &str = "Prepared orthographic front anchor from concept reference ";

fn reference_prompt_uuid(prompt: &str, prefix: &str) -> Option<Uuid> {
    let first_line = prompt.lines().next()?;
    Uuid::parse_str(first_line.strip_prefix(prefix)?).ok()
}

fn reference_set_source_concept_id(
    references: &[AssetReference],
    set_views: &[AssetReference],
    asset_id: Uuid,
    project_id: Uuid,
) -> Option<Uuid> {
    let front = set_views
        .iter()
        .find(|reference| reference.view == Some(ReferenceView::Front))?;
    if front.job_id.is_none() {
        return None;
    }
    let anchor_id = reference_prompt_uuid(&front.prompt, VIEW_ANCHOR_PROMPT_PREFIX)?;
    let anchor = references.iter().find(|reference| reference.id == anchor_id)?;
    if anchor.asset_id != asset_id
        || anchor.project_id != project_id
        || anchor.status == ReferenceStatus::Rejected
        || anchor.view.is_some()
    {
        return None;
    }

    // Older CRM view sets name a prepared frontal image in their first prompt. Follow
    // its provenance one level back to the original concept rather than approving the
    // technical anchor as a second concept.
    let source_id = match anchor.prompt.lines().next() {
        Some(first_line) if first_line.starts_with(PREPARED_FRONT_PROMPT_PREFIX) => {
            Uuid::parse_str(first_line.strip_prefix(PREPARED_FRONT_PROMPT_PREFIX)?).ok()?
        }
        _ => anchor.id,
    };
    let source = references.iter().find(|reference| reference.id == source_id)?;
    if source.asset_id != asset_id
        || source.project_id != project_id
        || source.status == ReferenceStatus::Rejected
        || source.view.is_some()
        || source.prompt.lines().next().is_some_and(|line| {
            line.starts_with(PREPARED_FRONT_PROMPT_PREFIX)
        })
    {
        return None;
    }
    Some(source.id)
}

fn order_reference_views(references: &mut [AssetReference]) {
    references.sort_by_key(|reference| {
        reference
            .view
            .and_then(|view| {
                ReferenceView::ORDER
                    .iter()
                    .position(|ordered| *ordered == view)
            })
            .unwrap_or(ReferenceView::ORDER.len())
    });
}

#[async_trait]
impl ReferenceRepository for SqliteStorage {
    async fn get_reference(&self, id: Uuid) -> Result<Option<AssetReference>> {
        let row = sqlx::query("SELECT * FROM asset_references WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        row.as_ref().map(parse_reference).transpose()
    }

    async fn list_references_for_asset(&self, asset_id: Uuid) -> Result<Vec<AssetReference>> {
        let rows = sqlx::query(
            "SELECT * FROM asset_references WHERE asset_id = ? ORDER BY created_at ASC, rowid ASC",
        )
        .bind(asset_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        rows.iter().map(parse_reference).collect()
    }

    async fn save_reference(&self, r: &AssetReference) -> Result<()> {
        sqlx::query(
            "INSERT INTO asset_references (id, asset_id, project_id, file_path, source, status, prompt, negative_prompt, seed, model, model_version, job_id, view, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET
                file_path = excluded.file_path,
                source = excluded.source,
                status = excluded.status,
                prompt = excluded.prompt,
                negative_prompt = excluded.negative_prompt,
                seed = excluded.seed,
                model = excluded.model,
                model_version = excluded.model_version,
                job_id = excluded.job_id,
                view = excluded.view",
        )
        .bind(r.id.to_string())
        .bind(r.asset_id.to_string())
        .bind(r.project_id.to_string())
        .bind(&r.file_path)
        .bind(r.source.to_string())
        .bind(r.status.to_string())
        .bind(&r.prompt)
        .bind(&r.negative_prompt)
        .bind(r.seed)
        .bind(&r.model)
        .bind(&r.model_version)
        .bind(r.job_id.map(|j| j.to_string()))
        .bind(r.view.map(|view| view.to_string()))
        .bind(r.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }

    async fn save_reference_set(&self, references: &[AssetReference]) -> Result<()> {
        let first = references.first().ok_or_else(|| {
            LudiumError::ValidationError("A six-view reference set cannot be empty".into())
        })?;
        let job_id = first.job_id.ok_or_else(|| {
            LudiumError::ValidationError("A generated six-view set must have a job id".into())
        })?;
        validate_reference_set(references, first.asset_id, job_id, false)?;

        let mut transaction = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        for reference in references {
            sqlx::query(
                "INSERT INTO asset_references
                    (id, asset_id, project_id, file_path, source, status, prompt,
                     negative_prompt, seed, model, model_version, job_id, view, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(reference.id.to_string())
            .bind(reference.asset_id.to_string())
            .bind(reference.project_id.to_string())
            .bind(&reference.file_path)
            .bind(reference.source.to_string())
            .bind(reference.status.to_string())
            .bind(&reference.prompt)
            .bind(&reference.negative_prompt)
            .bind(reference.seed)
            .bind(&reference.model)
            .bind(&reference.model_version)
            .bind(reference.job_id.map(|id| id.to_string()))
            .bind(reference.view.map(|view| view.to_string()))
            .bind(reference.created_at)
            .execute(&mut *transaction)
            .await
            .map_err(|error| LudiumError::Database(error.to_string()))?;
        }
        transaction.commit().await?;
        Ok(())
    }

    async fn replace_reference_view(
        &self,
        previous_path: &str,
        replacement: &AssetReference,
        generation_job_id: Uuid,
    ) -> Result<bool> {
        let updated = sqlx::query(
            "UPDATE asset_references
             SET file_path = ?, prompt = ?, negative_prompt = ?, seed = ?, model = ?, model_version = ?,
                 status = CASE WHEN status = 'Rejected' THEN 'Candidate' ELSE status END
             WHERE id = ? AND view IS NOT NULL AND file_path = ?
               AND EXISTS (SELECT 1 FROM jobs WHERE id = ? AND status = 'Processing')",
        )
        .bind(&replacement.file_path)
        .bind(&replacement.prompt)
        .bind(&replacement.negative_prompt)
        .bind(replacement.seed)
        .bind(&replacement.model)
        .bind(&replacement.model_version)
        .bind(replacement.id.to_string())
        .bind(previous_path)
        .bind(generation_job_id.to_string())
        .execute(&self.pool)
        .await?;
        Ok(updated.rows_affected() == 1)
    }

    async fn approve_reference_set(
        &self,
        asset_id: Uuid,
        job_id: Uuid,
    ) -> Result<Vec<AssetReference>> {
        let mut transaction = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let rows = sqlx::query(
            "SELECT * FROM asset_references WHERE job_id = ? ORDER BY created_at ASC, rowid ASC",
        )
        .bind(job_id.to_string())
        .fetch_all(&mut *transaction)
        .await
        .map_err(|error| LudiumError::Database(error.to_string()))?;
        let mut references = rows
            .iter()
            .map(parse_reference)
            .collect::<Result<Vec<_>>>()?;

        // Validate the entire incoming set before changing any existing approval.
        validate_reference_set(&references, asset_id, job_id, true)?;
        let project_id = references[0].project_id;
        let all_rows = sqlx::query(
            "SELECT * FROM asset_references WHERE asset_id = ? ORDER BY created_at ASC, rowid ASC",
        )
        .bind(asset_id.to_string())
        .fetch_all(&mut *transaction)
        .await
        .map_err(|error| LudiumError::Database(error.to_string()))?;
        let all_references = all_rows
            .iter()
            .map(parse_reference)
            .collect::<Result<Vec<_>>>()?;
        let source_concept_id = reference_set_source_concept_id(
            &all_references,
            &references,
            asset_id,
            project_id,
        );
        let set_ids = references
            .iter()
            .map(|reference| reference.id)
            .collect::<HashSet<_>>();

        for reference in &all_references {
            let next_status = if set_ids.contains(&reference.id) {
                ReferenceStatus::Approved
            } else if source_concept_id == Some(reference.id) {
                ReferenceStatus::Approved
            } else if reference.status != ReferenceStatus::Approved
                || reference.source == ReferenceSource::Uploaded
            {
                reference.status
            } else if reference.view.is_some() {
                // Approving another six-view set switches the active camera set. Keep
                // existing viewless concepts when the old prompt format has no source id.
                ReferenceStatus::Candidate
            } else if let Some(source_id) = source_concept_id {
                if reference.id == source_id {
                    ReferenceStatus::Approved
                } else {
                    ReferenceStatus::Candidate
                }
            } else {
                reference.status
            };
            if next_status != reference.status {
                sqlx::query("UPDATE asset_references SET status = ? WHERE id = ?")
                    .bind(next_status.to_string())
                    .bind(reference.id.to_string())
                    .execute(&mut *transaction)
                    .await
                    .map_err(|error| LudiumError::Database(error.to_string()))?;
            }
        }
        transaction.commit().await?;

        for reference in &mut references {
            reference.status = ReferenceStatus::Approved;
        }
        order_reference_views(&mut references);
        Ok(references)
    }

    async fn approve_reference(
        &self,
        id: Uuid,
        view_sets_to_clear: &[Uuid],
    ) -> Result<AssetReference> {
        let mut transaction = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let row = sqlx::query("SELECT * FROM asset_references WHERE id = ?")
            .bind(id.to_string())
            .fetch_optional(&mut *transaction)
            .await
            .map_err(|error| LudiumError::Database(error.to_string()))?
            .ok_or_else(|| LudiumError::NotFound(format!("Reference image {id} not found")))?;
        let mut selected = parse_reference(&row)?;
        if selected.view.is_some()
            || selected.prompt.lines().next().is_some_and(|line| {
                line.starts_with(PREPARED_FRONT_PROMPT_PREFIX)
            })
        {
            return Err(LudiumError::ValidationError(
                "A technical front anchor or camera view cannot replace the original concept".into(),
            ));
        }
        if selected.status == ReferenceStatus::Rejected {
            return Err(LudiumError::ValidationError(
                "A rejected reference cannot become the selected concept".into(),
            ));
        }

        let rows = sqlx::query(
            "SELECT * FROM asset_references WHERE asset_id = ? ORDER BY created_at ASC, rowid ASC",
        )
        .bind(selected.asset_id.to_string())
        .fetch_all(&mut *transaction)
        .await
        .map_err(|error| LudiumError::Database(error.to_string()))?;
        let references = rows
            .iter()
            .map(parse_reference)
            .collect::<Result<Vec<_>>>()?;
        let view_jobs_to_clear = view_sets_to_clear.iter().copied().collect::<HashSet<_>>();

        for reference in &references {
            let next_status = if reference.id == selected.id {
                ReferenceStatus::Approved
            } else if reference.status != ReferenceStatus::Approved
                || reference.source == ReferenceSource::Uploaded
            {
                // Keep user-uploaded images available together, as before.
                reference.status
            } else if reference.view.is_none()
                || reference
                    .job_id
                    .is_some_and(|job_id| view_jobs_to_clear.contains(&job_id))
            {
                ReferenceStatus::Candidate
            } else {
                // A set linked to this concept, or a legacy set whose source cannot be
                // determined, is left alone. Only explicit links to another concept clear.
                reference.status
            };
            if next_status != reference.status {
                sqlx::query("UPDATE asset_references SET status = ? WHERE id = ?")
                    .bind(next_status.to_string())
                    .bind(reference.id.to_string())
                    .execute(&mut *transaction)
                    .await
                    .map_err(|error| LudiumError::Database(error.to_string()))?;
            }
        }
        transaction.commit().await?;
        selected.status = ReferenceStatus::Approved;
        Ok(selected)
    }

    async fn delete_reference(&self, id: Uuid) -> Result<()> {
        sqlx::query("DELETE FROM asset_references WHERE id = ?")
            .bind(id.to_string())
            .execute(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }
}

#[async_trait]
impl ProjectMemoryRepository for SqliteStorage {
    async fn save_decision(&self, d: &Decision) -> Result<()> {
        sqlx::query(
            "INSERT INTO project_decisions (id, project_id, title, rationale, alternatives, impact, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET title = excluded.title, rationale = excluded.rationale,
                alternatives = excluded.alternatives, impact = excluded.impact",
        )
        .bind(d.id.to_string())
        .bind(d.project_id.to_string())
        .bind(&d.title)
        .bind(&d.rationale)
        .bind(serde_json::to_string(&d.alternatives).map_err(|e| LudiumError::Parse(e.to_string()))?)
        .bind(&d.impact)
        .bind(d.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }

    async fn list_decisions(&self, project_id: Uuid) -> Result<Vec<Decision>> {
        let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
        let rows = sqlx::query(
            "SELECT * FROM project_decisions WHERE project_id = ? ORDER BY created_at ASC, rowid ASC",
        )
        .bind(project_id.to_string())
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.iter()
            .map(|row| {
                let id: String = row.try_get("id").map_err(db)?;
                let alternatives: String = row.try_get("alternatives").map_err(db)?;
                Ok(Decision {
                    id: Uuid::parse_str(&id)
                        .map_err(|_| LudiumError::Parse("Invalid decision UUID".into()))?,
                    project_id,
                    title: row.try_get("title").map_err(db)?,
                    rationale: row.try_get("rationale").map_err(db)?,
                    alternatives: serde_json::from_str(&alternatives).unwrap_or_default(),
                    impact: row.try_get("impact").map_err(db)?,
                    created_at: row.try_get("created_at").map_err(db)?,
                })
            })
            .collect()
    }

    async fn delete_decision(&self, id: Uuid) -> Result<()> {
        sqlx::query("DELETE FROM project_decisions WHERE id = ?")
            .bind(id.to_string())
            .execute(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }

    async fn save_tool_execution(&self, t: &ToolExecution) -> Result<()> {
        sqlx::query(
            "INSERT INTO tool_executions (id, project_id, tool_name, arguments, result, success, duration_ms, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(t.id.to_string())
        .bind(t.project_id.to_string())
        .bind(&t.tool_name)
        .bind(t.arguments.to_string())
        .bind(t.result.as_ref().map(|r| r.to_string()))
        .bind(t.success)
        .bind(t.duration_ms as i64)
        .bind(t.created_at)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;
        Ok(())
    }

    async fn list_tool_executions(
        &self,
        project_id: Uuid,
        limit: u32,
    ) -> Result<Vec<ToolExecution>> {
        let db = |e: sqlx::Error| LudiumError::Database(e.to_string());
        let rows = sqlx::query(
            "SELECT * FROM tool_executions WHERE project_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
        )
        .bind(project_id.to_string())
        .bind(limit as i64)
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.iter()
            .map(|row| {
                let id: String = row.try_get("id").map_err(db)?;
                let arguments: String = row.try_get("arguments").map_err(db)?;
                let result: Option<String> = row.try_get("result").map_err(db)?;
                let duration: i64 = row.try_get("duration_ms").map_err(db)?;
                Ok(ToolExecution {
                    id: Uuid::parse_str(&id)
                        .map_err(|_| LudiumError::Parse("Invalid execution UUID".into()))?,
                    project_id,
                    tool_name: row.try_get("tool_name").map_err(db)?,
                    arguments: serde_json::from_str(&arguments).unwrap_or(serde_json::Value::Null),
                    result: result.and_then(|r| serde_json::from_str(&r).ok()),
                    success: row.try_get("success").map_err(db)?,
                    duration_ms: duration as u64,
                    created_at: row.try_get("created_at").map_err(db)?,
                })
            })
            .collect()
    }
}

#[async_trait]
impl SettingsRepository for SqliteStorage {
    async fn get_setting(&self, key: &str) -> Result<Option<String>> {
        let row = sqlx::query("SELECT value FROM app_settings WHERE key = ?")
            .bind(key)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        if let Some(r) = row {
            let val: String = r.try_get("value").unwrap_or_default();
            Ok(Some(val))
        } else {
            Ok(None)
        }
    }

    async fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        let now = Utc::now();
        sqlx::query(
            "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        )
        .bind(key)
        .bind(value)
        .bind(now)
        .execute(&self.pool)
        .await
        .map_err(|e| LudiumError::Database(e.to_string()))?;

        Ok(())
    }

    async fn set_settings(&self, entries: &HashMap<String, String>) -> Result<()> {
        let now = Utc::now();
        let mut tx = self.pool.begin().await?;
        for (key, value) in entries {
            sqlx::query(
                "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            )
            .bind(key)
            .bind(value)
            .bind(now)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    async fn get_all_settings(&self) -> Result<HashMap<String, String>> {
        let rows = sqlx::query("SELECT key, value FROM app_settings")
            .fetch_all(&self.pool)
            .await
            .map_err(|e| LudiumError::Database(e.to_string()))?;

        let mut map = HashMap::new();
        for r in rows {
            let k: String = r.try_get("key").unwrap_or_default();
            let v: String = r.try_get("value").unwrap_or_default();
            map.insert(k, v);
        }
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        asset::{AssetCategory, AssetSource, AssetStatus, AssetType},
        asset_version::{AssetVersion, Provenance, VersionSource},
        conversation::MessageRole,
        gdd::{DesignGap, GapSeverity, GddSection, SectionStatus},
        job::{JobStatus, JobType},
        project::{CreateProjectRequest, GameEngine, ProjectStage},
    };

    #[tokio::test]
    async fn upgrades_early_desktop_database_with_existing_design_gaps() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        let initial = MIGRATOR
            .iter()
            .find(|migration| migration.version == 1)
            .unwrap();
        let legacy = sqlx::migrate::Migration::new(
            initial.version,
            initial.description.clone(),
            initial.migration_type,
            initial
                .sql
                .replace("    category TEXT,\n    suggested_fix TEXT,\n", "")
                .into(),
            initial.no_tx,
        );
        {
            let mut connection = pool.acquire().await.unwrap();
            connection.ensure_migrations_table().await.unwrap();
            connection.apply(&legacy).await.unwrap();
        }
        sqlx::raw_sql(
            "INSERT INTO projects (id, name, description, stage, engine, created_at, updated_at)
             VALUES ('project', 'Project', '', 'Prototype', 'Godot', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
             INSERT INTO gdds (id, project_id) VALUES ('gdd', 'project');
             INSERT INTO design_gaps (id, gdd_id, title, description, severity)
             VALUES ('gap', 'gdd', 'Original title', 'Original notes', 'High');",
        )
        .execute(&pool)
        .await
        .unwrap();

        migrate_storage(&pool).await.unwrap();
        migrate_storage(&pool).await.unwrap();

        let gap: (String, String, Option<String>, Option<String>) = sqlx::query_as(
            "SELECT title, description, category, suggested_fix FROM design_gaps WHERE id = 'gap'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(
            gap,
            ("Original title".into(), "Original notes".into(), None, None)
        );
    }

    #[tokio::test]
    async fn migrates_legacy_worker_settings() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        {
            let mut connection = pool.acquire().await.unwrap();
            connection.ensure_migrations_table().await.unwrap();
            for migration in MIGRATOR.iter().filter(|migration| migration.version < 11) {
                connection.apply(migration).await.unwrap();
            }
        }
        sqlx::raw_sql(
            "INSERT INTO app_settings (key, value, updated_at) VALUES
                ('trellis_url', 'http://192.168.1.20:8001', CURRENT_TIMESTAMP),
                ('image_gen_url', 'http://127.0.0.1:8003/', CURRENT_TIMESTAMP);",
        )
        .execute(&pool)
        .await
        .unwrap();

        migrate_storage(&pool).await.unwrap();
        migrate_storage(&pool).await.unwrap();

        let storage = SqliteStorage { pool };
        let settings = SettingsRepository::get_all_settings(&storage).await.unwrap();
        assert_eq!(settings["geometry_url"], "http://192.168.1.20:8001");
        assert_eq!(settings["image_gen_url"], "http://127.0.0.1:8005");
    }

    #[tokio::test]
    async fn upgrades_reference_branch_database_with_both_migrations() {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        {
            let mut connection = pool.acquire().await.unwrap();
            connection.ensure_migrations_table().await.unwrap();
            let mut legacy_reference = MIGRATOR
                .iter()
                .find(|migration| migration.version == ASSET_REFERENCES_VERSION)
                .unwrap()
                .clone();
            legacy_reference.version = 4;
            for migration in MIGRATOR
                .iter()
                .filter(|migration| migration.version < ASSET_REFERENCES_VERSION)
            {
                let migration = if migration.version == 4 {
                    &legacy_reference
                } else {
                    migration
                };
                connection.apply(migration).await.unwrap();
            }
        }
        sqlx::raw_sql(
            "INSERT INTO projects (id, name, description, stage, engine, created_at, updated_at)
             VALUES ('project', 'Project', '', 'Prototype', 'Godot', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
             INSERT INTO assets (id, project_id, name, asset_type, category, status, source, style, created_at, updated_at)
             VALUES ('asset', 'project', 'Barrel', 'Prop', 'Props', 'SpecReady', 'AiPlanned', '', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
             INSERT INTO asset_references (id, asset_id, project_id, file_path, source, status, created_at)
             VALUES ('reference', 'asset', 'project', 'barrel.png', 'Generated', 'Approved', CURRENT_TIMESTAMP);",
        )
        .execute(&pool)
        .await
        .unwrap();

        migrate_storage(&pool).await.unwrap();
        migrate_storage(&pool).await.unwrap();

        let path: String =
            sqlx::query_scalar("SELECT file_path FROM asset_references WHERE id = 'reference'")
                .fetch_one(&pool)
                .await
                .unwrap();
        assert_eq!(path, "barrel.png");
        let added_index: String = sqlx::query_scalar(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_jobs_project_created'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(added_index, "idx_jobs_project_created");
    }

    #[tokio::test]
    async fn test_sqlite_storage_lifecycle() {
        let storage = SqliteStorage::new(":memory:")
            .await
            .expect("failed to init in-memory sqlite");

        // Create project
        let project = storage
            .create(CreateProjectRequest {
                name: "Test Project".into(),
                description: "Test Desc".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .expect("failed to create project");

        assert_eq!(project.name, "Test Project");

        // List projects
        let list = storage.list().await.expect("failed to list projects");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, project.id);

        // Get project
        let fetched: Option<Project> = ProjectRepository::get(&storage, project.id)
            .await
            .expect("failed to get project");
        assert!(fetched.is_some());
        assert_eq!(fetched.unwrap().id, project.id);

        // Test GDD Repository
        let gdd_id = Uuid::new_v4();
        let gdd = GameDesignDocument {
            id: gdd_id,
            project_id: project.id,
            title: "Test GDD".into(),
            tagline: Some("A grand adventure".into()),
            description: Some("Design doc description".into()),
            genre: Some("RPG".into()),
            style: Some("Grimdark".into()),
            sections: vec![GddSection {
                id: Uuid::new_v4(),
                gdd_id,
                parent_id: None,
                title: "Section 1".into(),
                content: "Content 1".into(),
                status: SectionStatus::InProgress,
                order: 1,
            }],
        };
        GddRepository::save(&storage, &gdd).await.expect("save gdd");
        let fetched_gdd = GddRepository::get_for_project(&storage, project.id)
            .await
            .expect("get gdd")
            .expect("gdd must exist");
        assert_eq!(fetched_gdd.title, "Test GDD");
        assert_eq!(fetched_gdd.sections.len(), 1);
        assert_eq!(fetched_gdd.sections[0].title, "Section 1");

        // Test Asset Repository
        let asset_id = Uuid::new_v4();
        let asset = Asset {
            id: asset_id,
            project_id: project.id,
            name: "Roman Pillar".into(),
            asset_type: AssetType::Prop,
            category: AssetCategory::Buildings,
            status: AssetStatus::Planned,
            source: AssetSource::AiPlanned,
            reusable: true,
            style: "Classical".into(),
            current_version_id: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };
        AssetRepository::save(&storage, &asset)
            .await
            .expect("save asset");
        let asset_list = AssetRepository::list_for_project(&storage, project.id)
            .await
            .expect("list assets");
        assert_eq!(asset_list.len(), 1);
        assert_eq!(asset_list[0].name, "Roman Pillar");
        let fetched_asset = AssetRepository::get(&storage, asset_id)
            .await
            .expect("get asset")
            .expect("asset exists");
        assert_eq!(fetched_asset.id, asset_id);

        // Test Job Repository
        let job_id = Uuid::new_v4();
        let job = Job {
            id: job_id,
            project_id: project.id,
            asset_id: Some(asset_id),
            job_type: JobType::Generate3D,
            status: JobStatus::Queued,
            progress: 0.0,
            error: None,
            created_at: Utc::now(),
            started_at: None,
            completed_at: None,
            worker_job_id: None,
            heartbeat_at: None,
        };
        JobRepository::save(&storage, &job).await.expect("save job");
        let job_list = JobRepository::list_for_project(&storage, project.id)
            .await
            .expect("list jobs");
        assert_eq!(job_list.len(), 1);
        assert_eq!(job_list[0].id, job_id);

        // Asset and worker linkage survive an update (asset_id used to be dropped on conflict)
        let mut linked = job_list[0].clone();
        linked.worker_job_id = Some("worker-123".into());
        linked.heartbeat_at = Some(Utc::now());
        JobRepository::save(&storage, &linked)
            .await
            .expect("update job");
        let reloaded = JobRepository::get(&storage, job_id).await.unwrap().unwrap();
        assert_eq!(reloaded.worker_job_id.as_deref(), Some("worker-123"));
        assert_eq!(reloaded.asset_id, Some(asset_id));

        // Fresh heartbeat: not stale. Cutoff in the future: stale -> Failed.
        let n = JobRepository::fail_stale_jobs(
            &storage,
            Utc::now() - chrono::Duration::minutes(5),
            "gone",
        )
        .await
        .unwrap();
        assert_eq!(n, 0);
        let n = JobRepository::fail_stale_jobs(
            &storage,
            Utc::now() + chrono::Duration::minutes(5),
            "gone",
        )
        .await
        .unwrap();
        assert_eq!(n, 1);
        let failed = JobRepository::get(&storage, job_id).await.unwrap().unwrap();
        assert_eq!(failed.status, JobStatus::Failed);
        assert_eq!(failed.error.as_deref(), Some("gone"));
        assert!(!JobRepository::save(&storage, &reloaded).await.unwrap());

        let queued = Job { id: Uuid::new_v4(), ..reloaded };
        assert!(JobRepository::save(&storage, &queued).await.unwrap());
        let cancelled = Job { status: JobStatus::Cancelled, ..queued.clone() };
        assert!(JobRepository::save(&storage, &cancelled).await.unwrap());
        // A runner that read Queued before the cancellation cannot revive the job.
        assert!(!JobRepository::save(&storage, &queued).await.unwrap());
        let current = JobRepository::get(&storage, queued.id).await.unwrap().unwrap();
        assert_eq!(current.status, JobStatus::Cancelled);

        // Asset spec round-trip and upsert (one spec per asset)
        let mut spec = AssetSpec {
            id: Uuid::new_v4(),
            asset_id,
            description: "Wooden barrel".into(),
            visual: VisualSpec {
                style: "Stylized".into(),
                references: vec!["PBR".into()],
            },
            geometry: GeometrySpec {
                target: GeometryTarget::GameReady,
                max_triangles: Some(8000),
                manifold_preferred: true,
            },
            dimensions: Some(DimensionsSpec {
                height_m: Some(1.1),
                width_m: None,
                depth_m: None,
            }),
            textures: TextureSpec {
                resolution: 2048,
                pbr: true,
            },
            engine_targets: vec![GameEngine::Godot],
            preferred_generation_mode: GenerationMode::ImageTo3D,
            reference_image_ids: vec![],
        };
        assert_eq!(
            AssetSpecRepository::current_spec_version(&storage, asset_id)
                .await
                .unwrap(),
            0
        );
        assert_eq!(
            AssetSpecRepository::save_spec(&storage, &spec)
                .await
                .expect("save spec"),
            1
        );
        spec.description = "Wooden barrel, iron bands".into();
        assert_eq!(
            AssetSpecRepository::save_spec(&storage, &spec)
                .await
                .expect("upsert spec"),
            2
        );
        assert_eq!(
            AssetSpecRepository::current_spec_version(&storage, asset_id)
                .await
                .unwrap(),
            2
        );
        let revisions = AssetSpecRepository::list_spec_revisions(&storage, asset_id)
            .await
            .unwrap();
        assert_eq!(
            revisions.iter().map(|r| r.version).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(revisions[0].spec.description, "Wooden barrel");
        assert_eq!(revisions[1].spec.description, "Wooden barrel, iron bands");
        let loaded = AssetSpecRepository::get_for_asset(&storage, asset_id)
            .await
            .unwrap()
            .expect("spec");
        assert_eq!(loaded.description, "Wooden barrel, iron bands");
        assert_eq!(loaded.geometry.max_triangles, Some(8000));
        assert_eq!(loaded.engine_targets, vec![GameEngine::Godot]);
        assert_eq!(loaded.dimensions.unwrap().height_m, Some(1.1));

        // Test Conversation Repository
        let msg = ConversationMessage {
            id: Uuid::new_v4(),
            project_id: project.id,
            role: MessageRole::User,
            content: "Hello AI".into(),
            metadata: None,
            created_at: Utc::now(),
        };
        ConversationRepository::add_message(&storage, &msg)
            .await
            .expect("add msg");
        let msgs = ConversationRepository::list_for_project(&storage, project.id)
            .await
            .expect("list msgs");
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "Hello AI");

        // Test Art Style Repository
        let style = ArtStyleGuide {
            id: Uuid::new_v4(),
            project_id: project.id,
            style_description: "Classical Roman".into(),
            geometry: "Clean manifold".into(),
            textures: "PBR".into(),
            characters: "Roman Legionnaires".into(),
            environment: "Marble Forum".into(),
            avoid: "Neon colors".into(),
            reference_image_ids: vec![],
            updated_at: Utc::now(),
        };
        ArtStyleRepository::save(&storage, &style)
            .await
            .expect("save art style");
        let fetched_style = ArtStyleRepository::get_for_project(&storage, project.id)
            .await
            .expect("get art style")
            .expect("style must exist");
        assert_eq!(fetched_style.style_description, "Classical Roman");

        // Test AssetVersion and Provenance Repository
        let version_id = Uuid::new_v4();
        let version = AssetVersion {
            id: version_id,
            asset_id,
            version_number: 1,
            source: VersionSource::Generated,
            file_path: "data/assets/roman_pillar_v1.glb".into(),
            file_format: "glb".into(),
            created_at: Utc::now(),
        };
        AssetVersionRepository::create_version(&storage, &version)
            .await
            .expect("save asset version");

        let versions = AssetVersionRepository::list_for_asset(&storage, asset_id)
            .await
            .expect("list versions");
        assert_eq!(versions.len(), 1);
        assert_eq!(versions[0].version_number, 1);

        let latest_ver = AssetVersionRepository::get_latest_for_asset(&storage, asset_id)
            .await
            .expect("get latest version")
            .expect("must exist");
        assert_eq!(latest_ver.id, version_id);

        let prov = Provenance {
            id: Uuid::new_v4(),
            version_id,
            generator: "trellis".into(),
            model: "microsoft/TRELLIS-image-large".into(),
            model_version: "v1".into(),
            seed: Some(42),
            prompt: "Roman pillar".into(),
            asset_spec_version: 1,
            reference_images: vec!["ref1.png".into()],
            generation_parameters: serde_json::json!({"steps": 30}),
            processing_pipeline: vec!["generate".into(), "decimate".into()],
            created_at: Utc::now(),
        };
        ProvenanceRepository::save(&storage, &prov)
            .await
            .expect("save provenance");
        let fetched_prov = ProvenanceRepository::get_for_version(&storage, version_id)
            .await
            .expect("get provenance")
            .expect("must exist");
        assert_eq!(fetched_prov.generator, "trellis");
        assert_eq!(fetched_prov.seed, Some(42));

        // Batched lookup: every version's provenance of the asset in one query
        let by_version = ProvenanceRepository::list_for_asset(&storage, asset_id)
            .await
            .expect("list provenance for asset");
        assert_eq!(by_version.len(), 1);
        assert_eq!(by_version[&version_id].id, prov.id);
        assert!(
            ProvenanceRepository::list_for_asset(&storage, Uuid::new_v4())
                .await
                .unwrap()
                .is_empty()
        );

        // Test DesignGap Repository
        let gdd = GddRepository::get_for_project(&storage, project.id)
            .await
            .expect("get gdd")
            .expect("gdd must exist");
        let gaps = vec![DesignGap {
            id: Uuid::new_v4(),
            gdd_id: gdd.id,
            title: "Missing Combat Poise Rules".into(),
            description: "No balance specification for heavy armor poise damage".into(),
            severity: GapSeverity::High,
            category: Some("Combat".into()),
            suggested_fix: Some("Define poise formulas and stagger thresholds".into()),
        }];
        DesignGapRepository::save_gaps(&storage, gdd.id, &gaps)
            .await
            .expect("save gaps");
        let fetched_gaps = DesignGapRepository::list_for_gdd(&storage, gdd.id)
            .await
            .expect("list gaps");
        assert_eq!(fetched_gaps.len(), 1);
        assert_eq!(fetched_gaps[0].severity, GapSeverity::High);
        assert_eq!(fetched_gaps[0].category.as_deref(), Some("Combat"));
        assert_eq!(
            fetched_gaps[0].suggested_fix.as_deref(),
            Some("Define poise formulas and stagger thresholds")
        );

        // Test Settings Repository
        SettingsRepository::set_setting(&storage, "blender_path", "C:\\Blender\\blender.exe")
            .await
            .expect("save setting");
        let fetched_setting = SettingsRepository::get_setting(&storage, "blender_path")
            .await
            .expect("get setting")
            .expect("must exist");
        assert_eq!(fetched_setting, "C:\\Blender\\blender.exe");

        let all_settings = SettingsRepository::get_all_settings(&storage)
            .await
            .expect("get all settings");
        assert_eq!(
            all_settings.get("blender_path").map(|s| s.as_str()),
            Some("C:\\Blender\\blender.exe")
        );

        // Batch write: inserts new keys and overwrites existing ones
        let batch: HashMap<String, String> = [
            ("blender_path".to_string(), "/usr/bin/blender".to_string()),
            ("llm_model".to_string(), "qwen3.5:9b".to_string()),
        ]
        .into();
        SettingsRepository::set_settings(&storage, &batch)
            .await
            .expect("save settings batch");
        let all_settings = SettingsRepository::get_all_settings(&storage)
            .await
            .unwrap();
        assert_eq!(all_settings.len(), 2);
        assert_eq!(all_settings["blender_path"], "/usr/bin/blender");
        assert_eq!(all_settings["llm_model"], "qwen3.5:9b");
    }
    #[tokio::test]
    async fn test_reference_round_trip_and_cascade() {
        use crate::domain::reference::{AssetReference, ReferenceSource, ReferenceStatus};
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let project = storage
            .create(CreateProjectRequest {
                name: "Refs".into(),
                description: String::new(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        let now = Utc::now();
        let asset = Asset {
            id: Uuid::new_v4(),
            project_id: project.id,
            name: "Barrel".into(),
            asset_type: AssetType::Prop,
            category: AssetCategory::Props,
            status: AssetStatus::SpecReady,
            source: AssetSource::AiPlanned,
            reusable: false,
            style: String::new(),
            current_version_id: None,
            created_at: now,
            updated_at: now,
        };
        AssetRepository::save(&storage, &asset).await.unwrap();

        let mut reference = AssetReference {
            id: Uuid::new_v4(),
            asset_id: asset.id,
            project_id: project.id,
            file_path: "/tmp/ref.png".into(),
            source: ReferenceSource::Generated,
            status: ReferenceStatus::Candidate,
            prompt: "a barrel".into(),
            negative_prompt: "blurry".into(),
            seed: Some(42),
            model: "sdxl".into(),
            model_version: "abc".into(),
            job_id: Some(Uuid::new_v4()),
            view: None,
            created_at: now,
        };
        storage.save_reference(&reference).await.unwrap();
        reference.status = ReferenceStatus::Approved;
        storage.save_reference(&reference).await.unwrap();

        let listed = storage.list_references_for_asset(asset.id).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].status, ReferenceStatus::Approved);
        assert_eq!(listed[0].seed, Some(42));
        assert_eq!(listed[0].job_id, reference.job_id);

        // Deleting the asset removes its references
        AssetRepository::delete(&storage, asset.id).await.unwrap();
        assert!(storage.get_reference(reference.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_six_view_reference_sets_are_atomic_and_approved_together() {
        use crate::domain::reference::{
            AssetReference, ReferenceSource, ReferenceStatus, ReferenceView,
        };
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let project = storage
            .create(CreateProjectRequest {
                name: "Six-view references".into(),
                description: String::new(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        let now = Utc::now();
        let asset = Asset {
            id: Uuid::new_v4(),
            project_id: project.id,
            name: "Mailbox".into(),
            asset_type: AssetType::Prop,
            category: AssetCategory::Props,
            status: AssetStatus::ReadyToGenerate,
            source: AssetSource::AiPlanned,
            reusable: false,
            style: String::new(),
            current_version_id: None,
            created_at: now,
            updated_at: now,
        };
        AssetRepository::save(&storage, &asset).await.unwrap();

        let make_reference = |job_id, view, source, status| AssetReference {
            id: Uuid::new_v4(),
            asset_id: asset.id,
            project_id: project.id,
            file_path: format!("refs/{view:?}.png"),
            source,
            status,
            prompt: "same mailbox".into(),
            negative_prompt: String::new(),
            seed: Some(12),
            model: "image-model".into(),
            model_version: "revision".into(),
            job_id,
            view,
            created_at: now,
        };
        let make_set = |job_id| {
            ReferenceView::ORDER
                .into_iter()
                .map(|view| {
                    make_reference(
                        Some(job_id),
                        Some(view),
                        ReferenceSource::Generated,
                        ReferenceStatus::Candidate,
                    )
                })
                .collect::<Vec<_>>()
        };

        let failed_job = Uuid::new_v4();
        let mut duplicate_id_set = make_set(failed_job);
        duplicate_id_set[1].id = duplicate_id_set[0].id;
        assert!(storage.save_reference_set(&duplicate_id_set).await.is_err());
        assert!(
            storage
                .list_references_for_asset(asset.id)
                .await
                .unwrap()
                .is_empty()
        );

        let set_job = Uuid::new_v4();
        let references = make_set(set_job);
        storage.save_reference_set(&references).await.unwrap();
        let current_set = storage.list_references_for_asset(asset.id).await.unwrap();
        assert_eq!(current_set.len(), ReferenceView::ORDER.len());
        assert!(
            current_set
                .iter()
                .all(|r| r.status == ReferenceStatus::Candidate)
        );

        let previously_approved = make_reference(
            None,
            None,
            ReferenceSource::Uploaded,
            ReferenceStatus::Approved,
        );
        storage.save_reference(&previously_approved).await.unwrap();
        let legacy_approved_concept = make_reference(
            None,
            None,
            ReferenceSource::Generated,
            ReferenceStatus::Approved,
        );
        storage.save_reference(&legacy_approved_concept).await.unwrap();
        let approved = storage
            .approve_reference_set(asset.id, set_job)
            .await
            .unwrap();
        assert_eq!(
            approved
                .iter()
                .map(|reference| reference.view.unwrap())
                .collect::<Vec<_>>(),
            ReferenceView::ORDER
        );
        assert!(
            approved
                .iter()
                .all(|r| r.status == ReferenceStatus::Approved)
        );
        assert_eq!(
            storage
                .get_reference(previously_approved.id)
                .await
                .unwrap()
                .unwrap()
                .status,
            ReferenceStatus::Approved,
            "uploaded concept references remain selected together"
        );
        assert_eq!(
            storage
                .get_reference(legacy_approved_concept.id)
                .await
                .unwrap()
                .unwrap()
                .status,
            ReferenceStatus::Approved,
            "an unparseable legacy view prompt preserves the existing concept selection"
        );

        let invalid_job = Uuid::new_v4();
        for view in ReferenceView::ORDER.into_iter().take(5) {
            let reference = make_reference(
                Some(invalid_job),
                Some(view),
                ReferenceSource::Generated,
                ReferenceStatus::Candidate,
            );
            storage.save_reference(&reference).await.unwrap();
        }
        let still_approved = make_reference(
            None,
            None,
            ReferenceSource::Uploaded,
            ReferenceStatus::Approved,
        );
        storage.save_reference(&still_approved).await.unwrap();
        assert!(
            storage
                .approve_reference_set(asset.id, invalid_job)
                .await
                .is_err()
        );
        assert_eq!(
            storage
                .get_reference(still_approved.id)
                .await
                .unwrap()
                .unwrap()
                .status,
            ReferenceStatus::Approved
        );
        assert!(
            storage
                .list_references_for_asset(asset.id)
                .await
                .unwrap()
                .iter()
                .filter(|reference| reference.job_id == Some(set_job))
                .all(|reference| reference.status == ReferenceStatus::Approved)
        );
    }

    #[tokio::test]
    async fn test_concept_and_linked_view_set_approval_preserves_source_atomically() {
        use crate::domain::reference::{
            AssetReference, ReferenceSource, ReferenceStatus, ReferenceView,
        };
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let project = storage
            .create(CreateProjectRequest {
                name: "Concept-linked view approval".into(),
                description: String::new(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        let now = Utc::now();
        let asset = Asset {
            id: Uuid::new_v4(),
            project_id: project.id,
            name: "Ticket Kiosk".into(),
            asset_type: AssetType::Building,
            category: AssetCategory::Buildings,
            status: AssetStatus::SpecReady,
            source: AssetSource::AiPlanned,
            reusable: false,
            style: String::new(),
            current_version_id: None,
            created_at: now,
            updated_at: now,
        };
        AssetRepository::save(&storage, &asset).await.unwrap();

        let concept_a = Uuid::new_v4();
        let concept_b = Uuid::new_v4();
        let prepared_a = Uuid::new_v4();
        let make_reference = |id, source, status, view, job_id, prompt: String| AssetReference {
            id,
            asset_id: asset.id,
            project_id: project.id,
            file_path: format!("refs/{id}.png"),
            source,
            status,
            prompt,
            negative_prompt: String::new(),
            seed: Some(5),
            model: "crm".into(),
            model_version: "test".into(),
            job_id,
            view,
            created_at: now,
        };
        let source_a = make_reference(
            concept_a,
            ReferenceSource::Generated,
            ReferenceStatus::Candidate,
            None,
            Some(Uuid::new_v4()),
            "Kiosk design A".into(),
        );
        let source_b = make_reference(
            concept_b,
            ReferenceSource::Generated,
            ReferenceStatus::Approved,
            None,
            Some(Uuid::new_v4()),
            "Kiosk design B".into(),
        );
        let technical_anchor = make_reference(
            prepared_a,
            ReferenceSource::Generated,
            ReferenceStatus::Candidate,
            None,
            Some(Uuid::new_v4()),
            format!("Prepared orthographic front anchor from concept reference {concept_a}\nFront landmark: counter"),
        );
        storage.save_reference(&source_a).await.unwrap();
        storage.save_reference(&source_b).await.unwrap();
        storage.save_reference(&technical_anchor).await.unwrap();

        let set_a_job = Uuid::new_v4();
        let set_a = ReferenceView::ORDER
            .into_iter()
            .map(|view| {
                make_reference(
                    Uuid::new_v4(),
                    ReferenceSource::Generated,
                    ReferenceStatus::Candidate,
                    Some(view),
                    Some(set_a_job),
                    format!("Six views conditioned on reference {prepared_a}\nCRM body for {view}"),
                )
            })
            .collect::<Vec<_>>();
        storage.save_reference_set(&set_a).await.unwrap();

        let set_b_job = Uuid::new_v4();
        let set_b = ReferenceView::ORDER
            .into_iter()
            .map(|view| {
                make_reference(
                    Uuid::new_v4(),
                    ReferenceSource::Generated,
                    ReferenceStatus::Candidate,
                    Some(view),
                    Some(set_b_job),
                    format!("Six views conditioned on reference {concept_b}\nOther CRM body for {view}"),
                )
            })
            .collect::<Vec<_>>();
        storage.save_reference_set(&set_b).await.unwrap();

        let approved_set_a = storage.approve_reference_set(asset.id, set_a_job).await.unwrap();
        assert!(approved_set_a.iter().all(|view| view.status == ReferenceStatus::Approved));
        let bottom_view = set_a
            .iter()
            .find(|view| view.view == Some(ReferenceView::Bottom))
            .unwrap();
        assert_eq!(
            storage.get_reference(bottom_view.id).await.unwrap().unwrap().file_path,
            bottom_view.file_path,
            "approval changes statuses only and never persists a derived bottom-view path"
        );
        assert_eq!(
            storage.get_reference(concept_a).await.unwrap().unwrap().status,
            ReferenceStatus::Approved,
            "a prepared front anchor resolves back to the original concept"
        );
        assert_eq!(
            storage.get_reference(prepared_a).await.unwrap().unwrap().status,
            ReferenceStatus::Candidate,
            "the technical anchor is never approved as the selected concept"
        );
        assert_eq!(
            storage.get_reference(concept_b).await.unwrap().unwrap().status,
            ReferenceStatus::Candidate
        );

        let same_concept = storage
            .approve_reference(concept_a, &[])
            .await
            .unwrap();
        assert_eq!(same_concept.status, ReferenceStatus::Approved);
        assert!(storage
            .list_references_for_asset(asset.id)
            .await
            .unwrap()
            .iter()
            .filter(|reference| reference.job_id == Some(set_a_job))
            .all(|reference| reference.status == ReferenceStatus::Approved));

        assert!(storage.approve_reference(prepared_a, &[]).await.is_err());
        assert_eq!(
            storage.get_reference(concept_a).await.unwrap().unwrap().status,
            ReferenceStatus::Approved,
            "attempting to select the technical anchor leaves the original selected"
        );
        assert_eq!(
            storage.get_reference(prepared_a).await.unwrap().unwrap().status,
            ReferenceStatus::Candidate
        );

        storage
            .approve_reference(concept_b, &[set_a_job])
            .await
            .unwrap();
        assert_eq!(
            storage.get_reference(concept_b).await.unwrap().unwrap().status,
            ReferenceStatus::Approved
        );
        assert_eq!(
            storage.get_reference(concept_a).await.unwrap().unwrap().status,
            ReferenceStatus::Candidate
        );
        assert!(storage
            .list_references_for_asset(asset.id)
            .await
            .unwrap()
            .iter()
            .filter(|reference| reference.job_id == Some(set_a_job))
            .all(|reference| reference.status == ReferenceStatus::Candidate),
            "selecting another design clears the previous concept's view set"
        );

        let approved_set_b = storage.approve_reference_set(asset.id, set_b_job).await.unwrap();
        assert!(approved_set_b.iter().all(|view| view.status == ReferenceStatus::Approved));
        assert_eq!(
            storage.get_reference(concept_b).await.unwrap().unwrap().status,
            ReferenceStatus::Approved,
            "the six-view set keeps its own original concept selected"
        );
        assert!(storage
            .list_references_for_asset(asset.id)
            .await
            .unwrap()
            .iter()
            .filter(|reference| reference.job_id == Some(set_a_job))
            .all(|reference| reference.status == ReferenceStatus::Candidate));
    }

    #[tokio::test]
    async fn test_legacy_spec_becomes_revision_one_and_health_reports() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let project = storage
            .create(CreateProjectRequest {
                name: "Legacy".into(),
                description: String::new(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        let now = Utc::now();
        let asset = Asset {
            id: Uuid::new_v4(),
            project_id: project.id,
            name: "Lantern".into(),
            asset_type: AssetType::Prop,
            category: AssetCategory::Props,
            status: AssetStatus::SpecReady,
            source: AssetSource::AiPlanned,
            reusable: false,
            style: String::new(),
            current_version_id: None,
            created_at: now,
            updated_at: now,
        };
        AssetRepository::save(&storage, &asset).await.unwrap();

        // A spec written before revisions existed (directly into asset_specs)
        sqlx::query(
            "INSERT INTO asset_specs (id, asset_id, description, visual_style, visual_references,
                geometry_target, geometry_manifold_preferred, textures_resolution, textures_pbr,
                engine_targets, preferred_generation_mode, reference_image_ids)
             VALUES (?, ?, 'old lantern', '', '[]', 'GameReady', 1, 1024, 1, '[]', 'ImageTo3D', '[]')",
        )
        .bind(Uuid::new_v4().to_string())
        .bind(asset.id.to_string())
        .execute(&storage.pool)
        .await
        .unwrap();
        assert_eq!(
            AssetSpecRepository::current_spec_version(&storage, asset.id)
                .await
                .unwrap(),
            1
        );
        let mut spec = AssetSpecRepository::get_for_asset(&storage, asset.id)
            .await
            .unwrap()
            .unwrap();
        spec.description = "new lantern".into();
        assert_eq!(
            AssetSpecRepository::save_spec(&storage, &spec)
                .await
                .unwrap(),
            2
        );
        let revisions = AssetSpecRepository::list_spec_revisions(&storage, asset.id)
            .await
            .unwrap();
        assert_eq!(revisions[0].spec.description, "old lantern");
        assert_eq!(revisions[1].spec.description, "new lantern");

        // Health reports per version
        let version = AssetVersion {
            id: Uuid::new_v4(),
            asset_id: asset.id,
            version_number: 1,
            source: VersionSource::Generated,
            file_path: "/tmp/x.glb".into(),
            file_format: "glb".into(),
            created_at: now,
        };
        AssetVersionRepository::create_version(&storage, &version)
            .await
            .unwrap();
        let check = |status, details: &str| HealthCheck {
            status,
            details: details.into(),
        };
        let mut report = AssetHealthReport {
            id: Uuid::new_v4(),
            asset_id: asset.id,
            version_id: version.id,
            overall_score: 60,
            geometry: check(HealthStatus::Warning, "holes"),
            normals: check(HealthStatus::Fail, "missing"),
            uv: check(HealthStatus::Ok, "uv ok"),
            materials: check(HealthStatus::Ok, "1 material"),
            transform: HealthCheck::not_checked(),
            polycount: check(HealthStatus::Warning, "1200 / 1000 triangles"),
            metrics: serde_json::json!({ "triangle_count": 1200 }),
            created_at: now,
        };
        storage.save_health_report(&report).await.unwrap();
        report.id = Uuid::new_v4();
        report.overall_score = 92;
        report.normals = check(HealthStatus::Fixed, "recalculated");
        report.created_at = now + chrono::Duration::seconds(1);
        storage.save_health_report(&report).await.unwrap();

        let latest = storage
            .latest_health_report(version.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(latest.overall_score, 92);
        assert_eq!(latest.normals.status, HealthStatus::Fixed);
        assert_eq!(latest.polycount.status, HealthStatus::Warning);
        assert_eq!(latest.transform.status, HealthStatus::NotChecked);
        assert_eq!(latest.metrics["triangle_count"], 1200);
        let all = storage.list_health_reports(asset.id).await.unwrap();
        assert_eq!(
            all.iter().map(|r| r.overall_score).collect::<Vec<_>>(),
            vec![92, 60]
        );
    }
}
