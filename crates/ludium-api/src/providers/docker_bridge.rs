use super::traits::{GenerationProvider, WorkerHealth, WorkerJobResponse, WorkerType};
use async_trait::async_trait;
use ludium_core::error::{LudiumError, Result};
use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrellisGenerateTextRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default = "default_output_format")]
    pub output_format: String,
    #[serde(default = "default_guidance_scale")]
    pub guidance_scale: f32,
    #[serde(default = "default_num_steps")]
    pub num_steps: i32,
}

impl Default for TrellisGenerateTextRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            seed: None,
            output_format: default_output_format(),
            guidance_scale: default_guidance_scale(),
            num_steps: default_num_steps(),
        }
    }
}

fn default_output_format() -> String {
    "glb".into()
}
fn default_guidance_scale() -> f32 {
    7.5
}
/// TRELLIS' own default sampler step count
fn default_num_steps() -> i32 {
    12
}

/// Request for the reference image worker (`POST /generate`)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    pub num_images: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance_scale: Option<f32>,
}

pub const DEFAULT_IMAGE_GEN_URL: &str = "http://127.0.0.1:8003";

fn default_image_gen_url() -> String {
    DEFAULT_IMAGE_GEN_URL.into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockerBridgeConfig {
    pub trellis_url: String,
    pub sf3d_url: String,
    #[serde(default = "default_image_gen_url")]
    pub image_gen_url: String,
    pub timeout_secs: u64,
}

impl Default for DockerBridgeConfig {
    fn default() -> Self {
        Self {
            trellis_url: "http://127.0.0.1:8001".into(),
            sf3d_url: "http://127.0.0.1:8002".into(),
            image_gen_url: default_image_gen_url(),
            timeout_secs: 300,
        }
    }
}

#[derive(Clone)]
pub struct DockerBridge {
    pub config: DockerBridgeConfig,
    client: Client,
}

impl DockerBridge {
    pub fn new(config: DockerBridgeConfig) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs))
            .build()
            .unwrap_or_else(|_| {
                Client::builder()
                    .timeout(Duration::from_secs(300))
                    .build()
                    .unwrap_or_default()
            });
        Self { config, client }
    }

    pub fn default_bridge() -> Self {
        Self::new(DockerBridgeConfig::default())
    }

    pub fn base_url(&self, worker: WorkerType) -> &str {
        match worker {
            WorkerType::Trellis => &self.config.trellis_url,
            WorkerType::StableFast3D => &self.config.sf3d_url,
            WorkerType::ImageGen => &self.config.image_gen_url,
        }
    }

    pub async fn check_health(&self, worker: WorkerType) -> Result<WorkerHealth> {
        let url = format!("{}/health", self.base_url(worker));
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Worker health check failed: {e}")))?;

        if !resp.status().is_success() {
            return Err(LudiumError::Provider(format!(
                "Worker health returned status {}",
                resp.status()
            )));
        }

        resp.json::<WorkerHealth>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse health response: {e}")))
    }

    /// Worker `/status`: model id and pinned revision, download/load state, VRAM.
    pub async fn get_worker_status(&self, worker: WorkerType) -> Result<serde_json::Value> {
        let url = format!("{}/status", self.base_url(worker));
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Worker status request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(LudiumError::Provider(format!(
                "Worker status returned {}",
                resp.status()
            )));
        }
        resp.json::<serde_json::Value>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse worker status: {e}")))
    }

    pub async fn get_job_status(
        &self,
        worker: WorkerType,
        job_id: &str,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/jobs/{}", self.base_url(worker), job_id);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to get job status: {e}")))?;

        if !resp.status().is_success() {
            return Err(LudiumError::Provider(format!(
                "Worker returned status {} when checking job {}",
                resp.status(),
                job_id
            )));
        }

        resp.json::<WorkerJobResponse>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse job status: {e}")))
    }

    pub async fn cancel_job(&self, worker: WorkerType, job_id: &str) -> Result<()> {
        let url = format!("{}/jobs/{}", self.base_url(worker), job_id);
        let resp = self
            .client
            .delete(&url)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to cancel job: {e}")))?;

        if !resp.status().is_success() {
            return Err(LudiumError::Provider(format!(
                "Worker returned status {} when cancelling job",
                resp.status()
            )));
        }

        Ok(())
    }

    pub async fn download_job_result(&self, worker: WorkerType, job_id: &str) -> Result<Vec<u8>> {
        let url = format!("{}/jobs/{}/result", self.base_url(worker), job_id);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to download result: {e}")))?;

        if !resp.status().is_success() {
            return Err(LudiumError::Provider(format!(
                "Worker returned status {} when downloading result for job {}",
                resp.status(),
                job_id
            )));
        }

        let bytes = resp
            .bytes()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to read result body: {e}")))?;

        Ok(bytes.to_vec())
    }

    /// Starts a batch of reference images on the image worker.
    pub async fn image_generate(&self, req: &ImageGenerateRequest) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate", self.config.image_gen_url);
        let resp = self
            .client
            .post(&url)
            .json(req)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to start image generation: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Image worker returned {status} on generate: {body}"
            )));
        }
        resp.json::<WorkerJobResponse>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse response: {e}")))
    }

    /// Image `index` of a completed image worker job (PNG bytes).
    pub async fn download_image_result(&self, job_id: &str, index: u32) -> Result<Vec<u8>> {
        let url = format!("{}/jobs/{job_id}/result/{index}", self.config.image_gen_url);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to download image: {e}")))?;
        if !resp.status().is_success() {
            return Err(LudiumError::Provider(format!(
                "Image worker returned {} for image {index} of job {job_id}",
                resp.status()
            )));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to read image body: {e}")))?;
        Ok(bytes.to_vec())
    }

    pub async fn trellis_generate_text_to_3d(
        &self,
        req: TrellisGenerateTextRequest,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/text-to-3d", self.config.trellis_url);
        let resp = self
            .client
            .post(&url)
            .json(&req)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to start text-to-3d: {e}")))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Worker returned {} on text-to-3d: {}",
                status, body
            )));
        }

        resp.json::<WorkerJobResponse>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse response: {e}")))
    }

    pub async fn trellis_generate_image_to_3d(
        &self,
        image_data: Vec<u8>,
        filename: &str,
        seed: Option<i64>,
        guidance_scale: Option<f32>,
        num_steps: Option<i32>,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/image-to-3d", self.config.trellis_url);
        let part = Part::bytes(image_data)
            .file_name(filename.to_string())
            .mime_str("image/png")
            .map_err(|e| LudiumError::InvalidState(e.to_string()))?;

        let mut form = Form::new().part("image", part);
        if let Some(s) = seed {
            form = form.text("seed", s.to_string());
        }
        if let Some(gs) = guidance_scale {
            form = form.text("guidance_scale", gs.to_string());
        }
        if let Some(ns) = num_steps {
            form = form.text("num_steps", ns.to_string());
        }

        let resp = self
            .client
            .post(&url)
            .multipart(form)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to start image-to-3d: {e}")))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Worker returned {} on image-to-3d: {}",
                status, body
            )));
        }

        resp.json::<WorkerJobResponse>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse response: {e}")))
    }

    pub async fn trellis_generate_multi_image_to_3d(
        &self,
        images_data: Vec<(Vec<u8>, String)>,
        seed: Option<i64>,
        guidance_scale: Option<f32>,
        num_steps: Option<i32>,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/multi-image-to-3d", self.config.trellis_url);
        let mut form = Form::new();
        for (bytes, filename) in images_data {
            let part = Part::bytes(bytes)
                .file_name(filename)
                .mime_str("image/png")
                .map_err(|e| LudiumError::InvalidState(e.to_string()))?;
            form = form.part("images", part);
        }
        if let Some(s) = seed {
            form = form.text("seed", s.to_string());
        }
        if let Some(gs) = guidance_scale {
            form = form.text("guidance_scale", gs.to_string());
        }
        if let Some(ns) = num_steps {
            form = form.text("num_steps", ns.to_string());
        }

        let resp = self
            .client
            .post(&url)
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                LudiumError::Provider(format!("Failed to start multi-image-to-3d: {e}"))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Worker returned {} on multi-image-to-3d: {}",
                status, body
            )));
        }

        resp.json::<WorkerJobResponse>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse response: {e}")))
    }

    pub async fn sf3d_generate_image_to_3d(
        &self,
        image_data: Vec<u8>,
        filename: &str,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/image-to-3d", self.config.sf3d_url);
        let part = Part::bytes(image_data)
            .file_name(filename.to_string())
            .mime_str("image/png")
            .map_err(|e| LudiumError::InvalidState(e.to_string()))?;

        let form = Form::new().part("image", part);

        let resp = self
            .client
            .post(&url)
            .multipart(form)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to start SF3D generation: {e}")))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "SF3D worker returned {} on image-to-3d: {}",
                status, body
            )));
        }

        resp.json::<WorkerJobResponse>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse response: {e}")))
    }

    pub async fn poll_job_until_completion(
        &self,
        worker: WorkerType,
        job_id: &str,
        poll_interval_ms: u64,
        max_attempts: u32,
    ) -> Result<WorkerJobResponse> {
        let interval = Duration::from_millis(poll_interval_ms);
        for _ in 0..max_attempts {
            let status = self.get_job_status(worker, job_id).await?;
            if status.status == "completed" || status.status == "failed" {
                return Ok(status);
            }
            tokio::time::sleep(interval).await;
        }
        Err(LudiumError::Provider(format!(
            "Timed out waiting for job {} to complete",
            job_id
        )))
    }
}

pub struct TrellisProvider {
    bridge: DockerBridge,
}

impl TrellisProvider {
    pub fn new(bridge: DockerBridge) -> Self {
        Self { bridge }
    }
}

#[async_trait]
impl GenerationProvider for TrellisProvider {
    fn name(&self) -> &'static str {
        "TRELLIS"
    }

    fn worker_type(&self) -> WorkerType {
        WorkerType::Trellis
    }

    async fn health(&self) -> Result<WorkerHealth> {
        self.bridge.check_health(WorkerType::Trellis).await
    }

    async fn get_job_status(&self, job_id: &str) -> Result<WorkerJobResponse> {
        self.bridge
            .get_job_status(WorkerType::Trellis, job_id)
            .await
    }

    async fn download_result(&self, job_id: &str) -> Result<Vec<u8>> {
        self.bridge
            .download_job_result(WorkerType::Trellis, job_id)
            .await
    }

    async fn cancel_job(&self, job_id: &str) -> Result<()> {
        self.bridge.cancel_job(WorkerType::Trellis, job_id).await
    }
}

/// Reference image worker (text-to-image) behind the same provider interface.
pub struct ImageGenProvider {
    bridge: DockerBridge,
}

impl ImageGenProvider {
    pub fn new(bridge: DockerBridge) -> Self {
        Self { bridge }
    }
}

#[async_trait]
impl GenerationProvider for ImageGenProvider {
    fn name(&self) -> &'static str {
        "Reference Image Generator"
    }

    fn worker_type(&self) -> WorkerType {
        WorkerType::ImageGen
    }

    async fn health(&self) -> Result<WorkerHealth> {
        self.bridge.check_health(WorkerType::ImageGen).await
    }

    async fn get_job_status(&self, job_id: &str) -> Result<WorkerJobResponse> {
        self.bridge.get_job_status(WorkerType::ImageGen, job_id).await
    }

    async fn download_result(&self, job_id: &str) -> Result<Vec<u8>> {
        self.bridge.download_image_result(job_id, 0).await
    }

    async fn cancel_job(&self, job_id: &str) -> Result<()> {
        self.bridge.cancel_job(WorkerType::ImageGen, job_id).await
    }
}

pub struct Sf3dProvider {
    bridge: DockerBridge,
}

impl Sf3dProvider {
    pub fn new(bridge: DockerBridge) -> Self {
        Self { bridge }
    }
}

#[async_trait]
impl GenerationProvider for Sf3dProvider {
    fn name(&self) -> &'static str {
        "Stable Fast 3D"
    }

    fn worker_type(&self) -> WorkerType {
        WorkerType::StableFast3D
    }

    async fn health(&self) -> Result<WorkerHealth> {
        self.bridge.check_health(WorkerType::StableFast3D).await
    }

    async fn get_job_status(&self, job_id: &str) -> Result<WorkerJobResponse> {
        self.bridge
            .get_job_status(WorkerType::StableFast3D, job_id)
            .await
    }

    async fn download_result(&self, job_id: &str) -> Result<Vec<u8>> {
        self.bridge
            .download_job_result(WorkerType::StableFast3D, job_id)
            .await
    }

    async fn cancel_job(&self, job_id: &str) -> Result<()> {
        self.bridge
            .cancel_job(WorkerType::StableFast3D, job_id)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_docker_bridge_config_default() {
        let config = DockerBridgeConfig::default();
        assert_eq!(config.trellis_url, "http://127.0.0.1:8001");
        assert_eq!(config.sf3d_url, "http://127.0.0.1:8002");
        assert_eq!(config.image_gen_url, "http://127.0.0.1:8003");
        assert_eq!(config.timeout_secs, 300);
    }

    #[test]
    fn test_docker_bridge_url_routing() {
        let bridge = DockerBridge::default_bridge();
        assert_eq!(
            bridge.base_url(WorkerType::Trellis),
            "http://127.0.0.1:8001"
        );
        assert_eq!(
            bridge.base_url(WorkerType::StableFast3D),
            "http://127.0.0.1:8002"
        );
        assert_eq!(bridge.base_url(WorkerType::ImageGen), "http://127.0.0.1:8003");
    }

    #[test]
    fn test_trellis_generate_text_request_default() {
        let req = TrellisGenerateTextRequest::default();
        assert_eq!(req.output_format, "glb");
        assert_eq!(req.guidance_scale, 7.5);
        assert_eq!(req.num_steps, 12);
        assert!(req.prompt.is_empty());
        assert!(req.seed.is_none());
    }

    #[test]
    fn test_providers_initialization() {
        let bridge = DockerBridge::default_bridge();
        let trellis = TrellisProvider::new(bridge.clone());
        assert_eq!(trellis.name(), "TRELLIS");
        assert_eq!(trellis.worker_type(), WorkerType::Trellis);

        let sf3d = Sf3dProvider::new(bridge.clone());
        assert_eq!(sf3d.name(), "Stable Fast 3D");
        assert_eq!(sf3d.worker_type(), WorkerType::StableFast3D);

        let image = ImageGenProvider::new(bridge);
        assert_eq!(image.worker_type(), WorkerType::ImageGen);
    }
}
