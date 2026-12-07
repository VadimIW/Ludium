use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: Uuid,
    pub project_id: Uuid,
    pub asset_id: Option<Uuid>,
    pub job_type: JobType,
    pub status: JobStatus,
    pub progress: f32,
    pub error: Option<String>,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    /// Job id on the generation worker (e.g. Direct3D-V3), once submitted
    #[serde(default)]
    pub worker_job_id: Option<String>,
    /// Last time the process running this job reported it alive
    #[serde(default)]
    pub heartbeat_at: Option<DateTime<Utc>>,
}

impl JobStatus {
    /// Ready, Failed and Cancelled jobs never change again.
    pub fn is_terminal(self) -> bool {
        matches!(self, JobStatus::Ready | JobStatus::Failed | JobStatus::Cancelled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum JobType {
    GenerateReference,
    Generate3D,
    Optimize,
    Inspect,
    Export,
    ImportScan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Display, EnumString)]
pub enum JobStatus {
    Queued,
    DownloadingModel,
    GeneratingReference,
    GeneratingGeometry,
    GeneratingTexture,
    Processing,
    Validating,
    Ready,
    Failed,
    Cancelled,
}
