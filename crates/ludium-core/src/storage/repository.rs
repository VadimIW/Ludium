use crate::domain::{
    art_style::ArtStyleGuide,
    asset::{Asset, AssetStatus},
    asset_spec::{AssetSpec, AssetSpecRevision},
    asset_version::{AssetLod, AssetVersion, Provenance},
    conversation::ConversationMessage,
    gdd::{DesignGap, GameDesignDocument, GddSection, SectionStatus, UpdateGddBrief},
    health::AssetHealthReport,
    job::{Job, JobStatus},
    project::{CreateProjectRequest, Project, UpdateProjectRequest},
    project_memory::{Decision, ToolExecution},
    reference::AssetReference,
};
use crate::error::Result;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use std::collections::HashMap;
use uuid::Uuid;

#[async_trait]
pub trait ProjectRepository: Send + Sync {
    async fn create(&self, req: CreateProjectRequest) -> Result<Project>;
    async fn get(&self, id: Uuid) -> Result<Option<Project>>;
    async fn list(&self) -> Result<Vec<Project>>;
    async fn update(&self, id: Uuid, req: UpdateProjectRequest) -> Result<Project>;
    async fn delete(&self, id: Uuid) -> Result<()>;
}

#[async_trait]
pub trait GddRepository: Send + Sync {
    async fn get_for_project(&self, project_id: Uuid) -> Result<Option<GameDesignDocument>>;
    async fn save(&self, gdd: &GameDesignDocument) -> Result<()>;
    async fn patch_brief(&self, project_id: Uuid, update: UpdateGddBrief) -> Result<()>;
    async fn append_section(&self, section: &GddSection) -> Result<i32>;
    async fn patch_section(
        &self,
        project_id: Uuid,
        section_id: Uuid,
        title: Option<String>,
        content: Option<String>,
        status: Option<SectionStatus>,
    ) -> Result<()>;
}

#[async_trait]
pub trait AssetRepository: Send + Sync {
    async fn get(&self, id: Uuid) -> Result<Option<Asset>>;
    async fn list_for_project(&self, project_id: Uuid) -> Result<Vec<Asset>>;
    async fn save(&self, asset: &Asset) -> Result<()>;
    async fn delete(&self, id: Uuid) -> Result<()>;
}

#[async_trait]
pub trait JobRepository: Send + Sync {
    async fn get(&self, id: Uuid) -> Result<Option<Job>>;
    async fn list_for_project(&self, project_id: Uuid) -> Result<Vec<Job>>;
    /// Returns whether the row was written. Terminal jobs reject later updates.
    async fn save(&self, job: &Job) -> Result<bool>;
    /// Atomically reserve the asset before uploads or GPU work can begin.
    async fn reserve_geometry(&self, job: &Job) -> Result<bool>;
    /// Publish the final job and asset statuses together, respecting cancellation and a newer runner.
    async fn finish_geometry(&self, job_id: Uuid, status: JobStatus, error: Option<&str>, previous: AssetStatus) -> Result<JobStatus>;
    /// Marks non-terminal jobs whose heartbeat is older than `cutoff` (or that never sent one
    /// and were created before it) as failed. Returns how many jobs were updated.
    async fn fail_stale_jobs(&self, cutoff: DateTime<Utc>, reason: &str) -> Result<u64>;
}

#[async_trait]
pub trait AssetSpecRepository: Send + Sync {
    async fn get_for_asset(&self, asset_id: Uuid) -> Result<Option<AssetSpec>>;
    /// Inserts or replaces the current spec of `spec.asset_id` and records it as a new
    /// revision. Advances Planned and NeedsSpec assets to SpecReady and returns the revision number.
    async fn save_spec(&self, spec: &AssetSpec) -> Result<u32>;
    /// Revision number of the current spec (0 when the asset has none)
    async fn current_spec_version(&self, asset_id: Uuid) -> Result<u32>;
    /// Oldest first
    async fn list_spec_revisions(&self, asset_id: Uuid) -> Result<Vec<AssetSpecRevision>>;
}

#[async_trait]
pub trait HealthReportRepository: Send + Sync {
    async fn save_health_report(&self, report: &AssetHealthReport) -> Result<()>;
    /// Newest report of a version
    async fn latest_health_report(&self, version_id: Uuid) -> Result<Option<AssetHealthReport>>;
    /// Newest first
    async fn list_health_reports(&self, asset_id: Uuid) -> Result<Vec<AssetHealthReport>>;
}

#[async_trait]
pub trait ConversationRepository: Send + Sync {
    async fn list_for_project(&self, project_id: Uuid) -> Result<Vec<ConversationMessage>>;
    async fn list_recent(&self, project_id: Uuid, limit: u64) -> Result<Vec<ConversationMessage>>;
    async fn add_message(&self, message: &ConversationMessage) -> Result<()>;
}

#[async_trait]
pub trait ArtStyleRepository: Send + Sync {
    async fn get_for_project(&self, project_id: Uuid) -> Result<Option<ArtStyleGuide>>;
    async fn save(&self, style: &ArtStyleGuide) -> Result<()>;
}

#[async_trait]
pub trait AssetVersionRepository: Send + Sync {
    async fn get(&self, id: Uuid) -> Result<Option<AssetVersion>>;
    async fn list_for_asset(&self, asset_id: Uuid) -> Result<Vec<AssetVersion>>;
    async fn get_latest_for_asset(&self, asset_id: Uuid) -> Result<Option<AssetVersion>>;
    async fn create_version(&self, version: &AssetVersion) -> Result<()>;
}

#[async_trait]
pub trait LodRepository: Send + Sync {
    /// Replaces every LOD of `version_id` with `lods`
    async fn replace_lods(&self, version_id: Uuid, lods: &[AssetLod]) -> Result<()>;
    /// Ordered by level
    async fn list_lods(&self, version_id: Uuid) -> Result<Vec<AssetLod>>;
}

#[async_trait]
pub trait ProvenanceRepository: Send + Sync {
    async fn get_for_version(&self, version_id: Uuid) -> Result<Option<Provenance>>;
    /// Provenance of every version of `asset_id` in one query, keyed by version id.
    async fn list_for_asset(&self, asset_id: Uuid) -> Result<HashMap<Uuid, Provenance>>;
    async fn save(&self, provenance: &Provenance) -> Result<()>;
}

#[async_trait]
pub trait DesignGapRepository: Send + Sync {
    async fn list_for_gdd(&self, gdd_id: Uuid) -> Result<Vec<DesignGap>>;
    async fn save_gaps(&self, gdd_id: Uuid, gaps: &[DesignGap]) -> Result<()>;
}

#[async_trait]
pub trait SettingsRepository: Send + Sync {
    async fn get_setting(&self, key: &str) -> Result<Option<String>>;
    async fn set_setting(&self, key: &str, value: &str) -> Result<()>;
    /// Writes several settings atomically (one transaction, one commit).
    async fn set_settings(&self, entries: &HashMap<String, String>) -> Result<()>;
    async fn get_all_settings(&self) -> Result<HashMap<String, String>>;
}

#[async_trait]
pub trait ProjectMemoryRepository: Send + Sync {
    async fn save_decision(&self, decision: &Decision) -> Result<()>;
    /// Oldest first
    async fn list_decisions(&self, project_id: Uuid) -> Result<Vec<Decision>>;
    async fn delete_decision(&self, id: Uuid) -> Result<()>;
    async fn save_tool_execution(&self, execution: &ToolExecution) -> Result<()>;
    /// Newest first, at most `limit`
    async fn list_tool_executions(
        &self,
        project_id: Uuid,
        limit: u32,
    ) -> Result<Vec<ToolExecution>>;
}

#[async_trait]
pub trait ReferenceRepository: Send + Sync {
    async fn get_reference(&self, id: Uuid) -> Result<Option<AssetReference>>;
    /// Oldest first
    async fn list_references_for_asset(&self, asset_id: Uuid) -> Result<Vec<AssetReference>>;
    async fn save_reference(&self, reference: &AssetReference) -> Result<()>;
    /// Atomically inserts one complete six-view set. Every member shares its asset and job id.
    async fn save_reference_set(&self, references: &[AssetReference]) -> Result<()>;
    /// Commits a single camera's new image if its slot and generation job are still current.
    async fn replace_reference_view(
        &self,
        previous_path: &str,
        replacement: &AssetReference,
        generation_job_id: Uuid,
    ) -> Result<bool>;
    /// Atomically validates and approves all six view roles from one reference-generation job.
    async fn approve_reference_set(
        &self,
        asset_id: Uuid,
        job_id: Uuid,
    ) -> Result<Vec<AssetReference>>;
    /// Atomically selects a concept image and clears only specified unrelated view sets.
    /// The operation updates reference statuses only.
    async fn approve_reference(
        &self,
        id: Uuid,
        view_sets_to_clear: &[Uuid],
    ) -> Result<AssetReference>;
    async fn delete_reference(&self, id: Uuid) -> Result<()>;
}
