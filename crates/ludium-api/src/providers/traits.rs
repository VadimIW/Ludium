use async_trait::async_trait;
use ludium_core::error::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerHealth {
    pub status: String,
    pub model_loaded: bool,
    pub gpu_available: bool,
    pub vram_total_mb: f64,
    pub vram_used_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerJobResponse {
    pub job_id: String,
    pub status: String,
    pub progress: f32,
    pub error: Option<String>,
    pub result_url: Option<String>,
    /// Seed the worker actually used (reported even when none was requested)
    #[serde(default)]
    pub seed: Option<i64>,
    /// Image worker: seed of each image of the batch, in result order
    #[serde(default)]
    pub seeds: Vec<i64>,
    /// Image worker: number of images at /jobs/{id}/result/{index} once completed
    #[serde(default)]
    pub result_count: u32,
    /// Camera labels in result order for a multi-view job.
    #[serde(default)]
    pub views: Vec<ludium_core::domain::reference::ReferenceView>,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default)]
    pub model_revision: Option<String>,
    #[serde(default)]
    pub generation_parameters: serde_json::Value,
    #[serde(default)]
    pub timings_ms: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerType {
    Geometry,
    StableFast3D,
    /// Text-to-image reference generator (workers/image_gen)
    ImageGen,
}

#[async_trait]
pub trait GenerationProvider: Send + Sync {
    fn name(&self) -> &'static str;
    fn worker_type(&self) -> WorkerType;
    async fn health(&self) -> Result<WorkerHealth>;
    async fn get_job_status(&self, job_id: &str) -> Result<WorkerJobResponse>;
    async fn download_result(&self, job_id: &str) -> Result<Vec<u8>>;
    async fn cancel_job(&self, job_id: &str) -> Result<()>;
}
