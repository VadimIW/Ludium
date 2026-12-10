use super::traits::{GenerationProvider, WorkerHealth, WorkerJobResponse, WorkerType};
use async_trait::async_trait;
use ludium_core::domain::reference::ReferenceView;
use ludium_core::error::{LudiumError, Result};
use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use std::time::Duration;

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

pub const DEFAULT_GEOMETRY_URL: &str = "http://127.0.0.1:8001";
pub const DEFAULT_IMAGE_GEN_URL: &str = "http://127.0.0.1:8005";

fn default_geometry_url() -> String {
    DEFAULT_GEOMETRY_URL.into()
}

fn default_image_gen_url() -> String {
    DEFAULT_IMAGE_GEN_URL.into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockerBridgeConfig {
    #[serde(default = "default_geometry_url")]
    pub geometry_url: String,
    pub sf3d_url: String,
    #[serde(default = "default_image_gen_url")]
    pub image_gen_url: String,
    pub timeout_secs: u64,
}

impl Default for DockerBridgeConfig {
    fn default() -> Self {
        Self {
            geometry_url: default_geometry_url(),
            sf3d_url: "http://127.0.0.1:8002".into(),
            image_gen_url: default_image_gen_url(),
            timeout_secs: 300,
        }
    }
}

#[derive(Clone)]
pub struct DockerBridge {
    pub config: DockerBridgeConfig,
}

impl DockerBridge {
    pub fn new(config: DockerBridgeConfig) -> Self {
        Self { config }
    }

    fn client_for(&self, url: &str) -> Client {
        super::shared_http_client(Duration::from_secs(self.config.timeout_secs), url)
    }

    pub fn default_bridge() -> Self {
        Self::new(DockerBridgeConfig::default())
    }

    pub fn base_url(&self, worker: WorkerType) -> &str {
        match worker {
            WorkerType::Geometry => &self.config.geometry_url,
            WorkerType::StableFast3D => &self.config.sf3d_url,
            WorkerType::ImageGen => &self.config.image_gen_url,
        }
    }

    pub async fn check_health(&self, worker: WorkerType) -> Result<WorkerHealth> {
        let url = format!("{}/health", self.base_url(worker));
        let resp = self
            .client_for(&url)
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
            .client_for(&url)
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

    /// Ask the worker to release its model and check the acknowledgement.
    pub(crate) async fn worker_unloaded(&self, worker: WorkerType) -> Result<bool> {
        use reqwest::StatusCode;

        let url = format!("{}/model/unload", self.base_url(worker));
        let response = self.client_for(&url).post(url).timeout(Duration::from_secs(3)).send().await
            .map_err(|error| LudiumError::Provider(format!("Worker unload request failed: {error}")))?;
        let status: serde_json::Value = match response.status() {
            StatusCode::CONFLICT => return Ok(false),
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED => self.get_worker_status(worker).await?,
            code if code.is_success() => response.json().await.map_err(|error| {
                LudiumError::Provider(format!("Invalid worker unload response: {error}"))
            })?,
            code => return Err(LudiumError::Provider(format!("Worker unload returned {code}"))),
        };
        let loaded = status["model_loaded"].as_bool().ok_or_else(|| {
            LudiumError::Provider("Worker did not confirm whether its model is loaded".into())
        })?;
        Ok(!loaded && status["active_jobs"].as_u64().unwrap_or(0) == 0)
    }

    pub async fn get_job_status(
        &self,
        worker: WorkerType,
        job_id: &str,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/jobs/{}", self.base_url(worker), job_id);
        let resp = self
            .client_for(&url)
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
            .client_for(&url)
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
            .client_for(&url)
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
            .client_for(&url)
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

    pub async fn image_generate_views(
        &self,
        payload: Vec<u8>,
        seed: Option<i64>,
        view: Option<ReferenceView>,
        guided: bool,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/views", self.config.image_gen_url);
        let content_type = if guided { "application/zip" } else { "application/octet-stream" };
        let mut request = self.client_for(&url).post(url).header("content-type", content_type);
        if let Some(seed) = seed {
            request = request.query(&[("seed", seed)]);
        }
        if let Some(view) = view {
            request = request.query(&[("view", view)]);
        }
        Self::submit_view_generation(request.body(payload)).await
    }

    pub async fn image_edit_view(
        &self,
        image: Vec<u8>,
        view: ReferenceView,
        prompt: String,
        negative_prompt: String,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/views/edit", self.config.image_gen_url);
        let form = Form::new()
            .part("image", Part::bytes(image).file_name("view.png"))
            .text("view", view.to_string())
            .text("prompt", prompt)
            .text("negative_prompt", negative_prompt);
        Self::submit_view_generation(self.client_for(&url).post(url).multipart(form)).await
    }

    pub async fn paint_texture_view(
        &self,
        image: Vec<u8>,
        mask: Vec<u8>,
        reference: Vec<u8>,
        prompt: String,
        seed: u32,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/texture-view", self.config.image_gen_url);
        let form = Form::new()
            .part("image", Part::bytes(image).file_name("view.png"))
            .part("mask", Part::bytes(mask).file_name("mask.png"))
            .part("reference", Part::bytes(reference).file_name("reference"))
            .text("prompt", prompt)
            .text("seed", seed.to_string());
        Self::submit_view_generation(self.client_for(&url).post(url).multipart(form)).await
    }

    async fn submit_view_generation(request: reqwest::RequestBuilder) -> Result<WorkerJobResponse> {
        let resp = request.send().await
            .map_err(|error| LudiumError::Provider(format!("Could not start view generation: {error}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!("View worker returned {status}: {body}")));
        }
        resp.json().await.map_err(|error| {
            LudiumError::Provider(format!("Invalid response from the view worker: {error}"))
        })
    }

    /// Image `index` of a completed image worker job (PNG bytes).
    pub async fn download_image_result(&self, job_id: &str, index: u32) -> Result<Vec<u8>> {
        let url = format!("{}/jobs/{job_id}/result/{index}", self.config.image_gen_url);
        let resp = self
            .client_for(&url)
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

    pub async fn geometry_generate_image_to_3d(
        &self,
        image_data: Vec<u8>,
        filename: &str,
        seed: Option<i64>,
        coarse_only: bool,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/image-to-3d", self.config.geometry_url);
        let part = Part::bytes(image_data)
            .file_name(filename.to_string())
            .mime_str("image/png")
            .map_err(|e| LudiumError::InvalidState(e.to_string()))?;

        let mut form = Form::new().part("image", part);
        if let Some(s) = seed {
            form = form.text("seed", s.to_string());
        }
        if coarse_only {
            form = form.text("coarse_only", "true");
        }

        let resp = self
            .client_for(&url)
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

    pub async fn geometry_render_view_guides(&self, mesh: Vec<u8>, image: Vec<u8>) -> Result<Vec<u8>> {
        let url = format!("{}/render/view-guides", self.config.geometry_url);
        let form = Form::new()
            .part("mesh", Part::bytes(mesh).file_name("guide.glb"))
            .part("image", Part::bytes(image).file_name("reference.png"));
        let response = self.client_for(&url).post(url).multipart(form).timeout(Duration::from_secs(60))
            .send().await.map_err(|error| LudiumError::Provider(format!("Camera guide rendering failed: {error}")))?;
        if !response.status().is_success() {
            let status = response.status();
            let detail = response.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!("Camera guide rendering returned {status}: {detail}")));
        }
        let bytes = response.bytes().await.map_err(|error| LudiumError::Provider(error.to_string()))?;
        if !bytes.starts_with(b"PK\x03\x04") || bytes.len() > 25 * 1024 * 1024 {
            return Err(LudiumError::Provider("Geometry worker returned an invalid camera guide bundle".into()));
        }
        Ok(bytes.to_vec())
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
            .client_for(&url)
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
            if matches!(status.status.as_str(), "completed" | "failed" | "cancelled") {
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

pub struct GeometryProvider {
    bridge: DockerBridge,
}

impl GeometryProvider {
    pub fn new(bridge: DockerBridge) -> Self {
        Self { bridge }
    }
}

#[async_trait]
impl GenerationProvider for GeometryProvider {
    fn name(&self) -> &'static str {
        "Direct3D-V3"
    }

    fn worker_type(&self) -> WorkerType {
        WorkerType::Geometry
    }

    async fn health(&self) -> Result<WorkerHealth> {
        self.bridge.check_health(WorkerType::Geometry).await
    }

    async fn get_job_status(&self, job_id: &str) -> Result<WorkerJobResponse> {
        self.bridge
            .get_job_status(WorkerType::Geometry, job_id)
            .await
    }

    async fn download_result(&self, job_id: &str) -> Result<Vec<u8>> {
        self.bridge
            .download_job_result(WorkerType::Geometry, job_id)
            .await
    }

    async fn cancel_job(&self, job_id: &str) -> Result<()> {
        self.bridge.cancel_job(WorkerType::Geometry, job_id).await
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
        assert_eq!(config.geometry_url, "http://127.0.0.1:8001");
        assert_eq!(config.sf3d_url, "http://127.0.0.1:8002");
        assert_eq!(config.image_gen_url, "http://127.0.0.1:8005");
        assert_eq!(config.timeout_secs, 300);
    }

    #[test]
    fn test_docker_bridge_url_routing() {
        let bridge = DockerBridge::default_bridge();
        assert_eq!(
            bridge.base_url(WorkerType::Geometry),
            "http://127.0.0.1:8001"
        );
        assert_eq!(
            bridge.base_url(WorkerType::StableFast3D),
            "http://127.0.0.1:8002"
        );
        assert_eq!(bridge.base_url(WorkerType::ImageGen), "http://127.0.0.1:8005");
    }

    #[test]
    fn test_providers_initialization() {
        let bridge = DockerBridge::default_bridge();
        let geometry = GeometryProvider::new(bridge.clone());
        assert_eq!(geometry.name(), "Direct3D-V3");
        assert_eq!(geometry.worker_type(), WorkerType::Geometry);

        let sf3d = Sf3dProvider::new(bridge.clone());
        assert_eq!(sf3d.name(), "Stable Fast 3D");
        assert_eq!(sf3d.worker_type(), WorkerType::StableFast3D);

        let image = ImageGenProvider::new(bridge);
        assert_eq!(image.worker_type(), WorkerType::ImageGen);
    }
}
