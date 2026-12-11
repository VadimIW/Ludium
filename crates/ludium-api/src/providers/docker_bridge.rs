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

    pub(crate) fn client_for(&self, url: &str) -> Client {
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
        reference: Option<Vec<u8>>,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/views", self.config.image_gen_url);
        let mut request = self.client_for(&url).post(&url);
        if let Some(seed) = seed {
            request = request.query(&[("seed", seed)]);
        }
        if let Some(view) = view {
            request = request.query(&[("view", view)]);
        }
        if let Some(reference) = reference {
            let guides = Part::bytes(payload)
                .file_name("guides.zip")
                .mime_str("application/zip")
                .map_err(|error| {
                    LudiumError::Provider(format!("Could not prepare camera guides: {error}"))
                })?;
            let reference = Part::bytes(reference).file_name("reference");
            let form = Form::new()
                .part("guides", guides)
                .part("reference", reference);
            request = request.multipart(form);
        } else {
            let content_type = if guided {
                "application/zip"
            } else {
                "application/octet-stream"
            };
            request = request.header("content-type", content_type).body(payload);
        }
        Self::submit_view_generation(request).await
    }

    pub async fn image_edit_view(
        &self,
        image: Vec<u8>,
        view: ReferenceView,
        prompt: String,
        negative_prompt: String,
        seed: Option<i64>,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/views/edit", self.config.image_gen_url);
        let mut form = Form::new()
            .part("image", Part::bytes(image).file_name("view.png"))
            .text("view", view.to_string())
            .text("prompt", prompt)
            .text("negative_prompt", negative_prompt);
        if let Some(seed) = seed {
            form = form.text("seed", seed.to_string());
        }
        Self::submit_view_generation(self.client_for(&url).post(url).multipart(form)).await
    }

    pub async fn image_white_clay(&self, image: Vec<u8>, seed: Option<i64>) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/white-clay", self.config.image_gen_url);
        let mut form = Form::new().part("image", Part::bytes(image).file_name("source.png"));
        if let Some(seed) = seed {
            form = form.text("seed", seed.to_string());
        }
        Self::submit_view_generation(self.client_for(&url).post(url).multipart(form)).await
    }

    pub async fn paint_texture_view(
        &self,
        image: Vec<u8>,
        mask: Vec<u8>,
        reference: Vec<u8>,
        prompt: String,
        seed: u32,
        view: &str,
        reference_mode: &str,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/texture-view", self.config.image_gen_url);
        let form = Form::new()
            .part("image", Part::bytes(image).file_name("view.png"))
            .part("mask", Part::bytes(mask).file_name("mask.png"))
            .part("reference", Part::bytes(reference).file_name("reference"))
            .text("view", view.to_owned())
            .text("reference_mode", reference_mode.to_owned())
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
        let mut resp = self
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
        const LIMIT: usize = 20 * 1024 * 1024;
        if resp.content_length().is_some_and(|size| size > LIMIT as u64) {
            return Err(LudiumError::Provider("Image result exceeds 20 MiB".into()));
        }
        let mut bytes = Vec::with_capacity(resp.content_length().unwrap_or(0) as usize);
        while let Some(chunk) = resp.chunk().await.map_err(|e| LudiumError::Provider(format!("Failed to read image body: {e}")))? {
            if chunk.len() > LIMIT - bytes.len() {
                return Err(LudiumError::Provider("Image result exceeds 20 MiB".into()));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }

    pub async fn geometry_generate_image_to_3d(
        &self,
        image_data: Vec<u8>,
        filename: &str,
        seed: Option<i64>,
        coarse_only: bool,
    ) -> Result<WorkerJobResponse> {
        self.geometry_generate_image_with_surface(image_data, filename, seed, coarse_only, None).await
    }

    pub async fn geometry_generate_image_with_surface(
        &self, image_data: Vec<u8>, filename: &str, seed: Option<i64>, coarse_only: bool,
        clay: Option<Vec<u8>>,
    ) -> Result<WorkerJobResponse> {
        let url = format!("{}/generate/image-to-3d", self.config.geometry_url);
        let part = Part::bytes(image_data)
            .file_name(filename.to_string())
            .mime_str("image/png")
            .map_err(|e| LudiumError::InvalidState(e.to_string()))?;

        let mut form = Self::surface_form(Form::new().part("image", part), clay);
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

    fn surface_form(form: Form, clay: Option<Vec<u8>>) -> Form {
        match clay {
            Some(png) => form.text("surface_reference", "flux_white_clay")
                .part("clay_image", Part::bytes(png).file_name("white-clay.png")),
            None => form,
        }
    }

    pub async fn geometry_generate_multiview(
        &self,
        images: Vec<(ReferenceView, Vec<u8>, String)>,
        seed: Option<i64>,
    ) -> Result<WorkerJobResponse> {
        self.geometry_generate_multiview_with_surface(images, seed, None).await
    }

    pub async fn geometry_generate_multiview_with_surface(
        &self, images: Vec<(ReferenceView, Vec<u8>, String)>, seed: Option<i64>, clay: Option<Vec<u8>>,
    ) -> Result<WorkerJobResponse> {
        use std::collections::HashSet;

        if images.len() != ReferenceView::ORDER.len() {
            return Err(LudiumError::ValidationError(format!(
                "Multi-view geometry requires exactly {} images",
                ReferenceView::ORDER.len()
            )));
        }

        let mut views = HashSet::with_capacity(images.len());
        for (view, data, filename) in &images {
            if !views.insert(*view) {
                return Err(LudiumError::ValidationError(format!(
                    "Multi-view geometry contains duplicate view '{view}'"
                )));
            }
            if data.is_empty() {
                return Err(LudiumError::ValidationError(format!(
                    "Multi-view geometry image for '{view}' is empty"
                )));
            }
            if filename.trim().is_empty() {
                return Err(LudiumError::ValidationError(format!(
                    "Multi-view geometry image for '{view}' has no filename"
                )));
            }
        }
        let missing: Vec<_> = ReferenceView::ORDER
            .into_iter()
            .filter(|view| !views.contains(view))
            .collect();
        if !missing.is_empty() {
            return Err(LudiumError::ValidationError(format!(
                "Multi-view geometry is missing views: {}",
                missing.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
            )));
        }

        let url = format!("{}/generate/multiview-to-3d", self.config.geometry_url);
        let mut form = Self::surface_form(Form::new(), clay);
        for (view, data, filename) in images {
            let part = Part::bytes(data)
                .file_name(filename)
                .mime_str("image/png")
                .map_err(|error| {
                    LudiumError::InvalidState(format!("Could not prepare {view} image: {error}"))
                })?;
            form = form.part(view.to_string(), part);
        }
        if let Some(seed) = seed {
            form = form.text("seed", seed.to_string());
        }

        let response = self
            .client_for(&url)
            .post(&url)
            .multipart(form)
            .send()
            .await
            .map_err(|error| {
                LudiumError::Provider(format!("Failed to start multiview-to-3d: {error}"))
            })?;
        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Geometry worker returned {status} on multiview-to-3d: {body}"
            )));
        }
        response.json::<WorkerJobResponse>().await.map_err(|error| {
            LudiumError::Provider(format!("Failed to parse multiview-to-3d response: {error}"))
        })
    }

    pub async fn geometry_project_object_views(
        &self, concept: Vec<u8>, front_artwork: Vec<u8>, inputs: Vec<(ReferenceView, Vec<u8>)>, source_pose: &str, structure_kind: &str, preserve_legacy_structure: bool, automatic_front: bool, recover_openings: bool,
    ) -> Result<(Vec<Vec<u8>>, serde_json::Value, Vec<u8>)> {
        use base64::Engine;
        let url = format!("{}/render/object-views", self.config.geometry_url);
        use sha2::{Digest, Sha256};
        let expected = format!("{:x}", Sha256::digest(&concept));
        let mut form = Form::new().part("concept", Part::bytes(concept).file_name("concept.png"))
            .part("front_artwork", Part::bytes(front_artwork).file_name("front-guide.png"))
            .text("structure_kind", structure_kind.to_owned())
            .text("include_scene", "true")
            .text("preserve_legacy_structure", preserve_legacy_structure.to_string())
            .text("automatic_front", automatic_front.to_string())
            .text("recover_openings", recover_openings.to_string())
            .text("source_pose", source_pose.to_owned());
        for (role, bytes) in inputs {
            form = form.part(role.to_string(), Part::bytes(bytes).file_name(format!("{role}.png")));
        }
        let response = self.client_for(&url).post(&url).multipart(form).timeout(Duration::from_secs(180))
            .send().await.map_err(|err| LudiumError::Provider(format!("Projecting the concept onto object cameras failed: {err}")))?;
        if !response.status().is_success() {
            let status = response.status();
            return Err(LudiumError::Provider(format!("Object camera projection returned {status}: {}", response.text().await.unwrap_or_default())));
        }
        let data: serde_json::Value = response.json().await.map_err(|e| LudiumError::Provider(e.to_string()))?;
        if data["parameters"]["camera_basis"] != "ludium_orthographic_v2"
            || data["parameters"]["concept_sha256"].as_str() != Some(expected.as_str())
            || data["parameters"]["source_pose"] != source_pose
            || data["parameters"]["structure_kind"] != structure_kind
            || data["parameters"]["projection_revision"] != "4"
            || !ReferenceView::ORDER.iter().all(|role| data["parameters"]["output_cameras"][role.to_string()].is_object()) {
            return Err(LudiumError::Provider("The geometry worker did not confirm the requested pose, original concept and object camera basis".into()));
        }
        let mut frames = Vec::new();
        for role in ReferenceView::ORDER {
            let png = data["images"][role.to_string()].as_str().filter(|s| s.len() <= 6*1024*1024)
                .and_then(|s| base64::engine::general_purpose::STANDARD.decode(s).ok())
                .filter(|b| b.starts_with(b"\x89PNG\r\n\x1a\n"))
                .ok_or_else(|| LudiumError::Provider(format!("Missing or invalid projected {role} image")))?;
            frames.push(png);
        }
        let scene = data["render_scene"].as_str().filter(|s| s.len() <= 45*1024*1024)
            .and_then(|s| base64::engine::general_purpose::STANDARD.decode(s).ok())
            .filter(|b| b.starts_with(b"PK\x03\x04") && b.len() <= 32*1024*1024)
            .ok_or_else(|| LudiumError::Provider("The geometry worker did not save its calibrated scene".into()))?;
        if data["parameters"]["render_scene_sha256"] != format!("{:x}", Sha256::digest(&scene)) {
            return Err(LudiumError::Provider("The calibrated scene fingerprint did not match".into()));
        }
        Ok((frames,data["parameters"].clone(),scene))
    }

    pub async fn geometry_render_object_view(&self, scene: Vec<u8>, view: ReferenceView) -> Result<Vec<u8>> {
        use sha2::{Digest, Sha256};
        let expected = format!("{:x}", Sha256::digest(&scene));
        let role = view.to_string();
        let url = format!("{}/render/object-view", self.config.geometry_url);
        let form = Form::new().part("scene", Part::bytes(scene).file_name("camera-scene.npz"))
            .text("view", role.clone());
        let response = self.client_for(&url).post(&url).multipart(form).timeout(Duration::from_secs(90))
            .send().await.map_err(|e| LudiumError::Provider(format!("Rendering the saved {view} camera failed: {e}")))?;
        if !response.status().is_success() {
            let status = response.status();
            return Err(LudiumError::Provider(format!("The saved camera renderer returned {status}: {}", response.text().await.unwrap_or_default())));
        }
        let header = |name| response.headers().get(name).and_then(|value| value.to_str().ok());
        if header("x-ludium-view") != Some(role.as_str()) || header("x-ludium-scene-sha256") != Some(expected.as_str()) {
            return Err(LudiumError::Provider("Camera renderer returned another scene or view".into()));
        }
        let png=response.bytes().await.map_err(|e| LudiumError::Provider(e.to_string()))?;
        if !png.starts_with(b"\x89PNG\r\n\x1a\n") || png.len()>6*1024*1024 {
            return Err(LudiumError::Provider("Camera renderer returned an invalid image".into()));
        }
        Ok(png.to_vec())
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
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    #[derive(Debug, PartialEq, Eq)]
    struct MockMultipartPart {
        name: String,
        filename: Option<String>,
        bytes: Vec<u8>,
    }

    fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|window| window == needle)
    }

    async fn receive_mock_request(stream: &mut TcpStream) -> (String, String, Vec<u8>) {
        let header_separator = b"\r\n\r\n";
        let mut bytes = Vec::new();
        let (header_end, content_length) = loop {
            if let Some(header_end) = find_bytes(&bytes, header_separator) {
                let headers = String::from_utf8_lossy(&bytes[..header_end]);
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                    })
                    .expect("multipart request should include content-length");
                if bytes.len() >= header_end + header_separator.len() + content_length {
                    break (header_end, content_length);
                }
            }

            let mut chunk = [0u8; 4096];
            let read = stream.read(&mut chunk).await.unwrap();
            assert_ne!(read, 0, "client closed before finishing the request");
            bytes.extend_from_slice(&chunk[..read]);
        };
        let headers = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
        let body_start = header_end + header_separator.len();
        let body = bytes[body_start..body_start + content_length].to_vec();
        let request_line = headers.lines().next().unwrap_or_default().to_owned();
        (request_line, headers, body)
    }

    fn parse_mock_multipart(content_type: &str, body: &[u8]) -> Vec<MockMultipartPart> {
        let boundary = content_type
            .split(';')
            .find_map(|parameter| {
                parameter
                    .trim()
                    .strip_prefix("boundary=")
                    .map(|value| value.trim_matches('"').to_owned())
            })
            .expect("multipart request should include a boundary");
        let delimiter = format!("--{boundary}").into_bytes();
        let mut parts = Vec::new();
        let mut position = 0;

        loop {
            assert_eq!(
                &body[position..position + delimiter.len()],
                delimiter.as_slice(),
                "multipart body has an unexpected delimiter"
            );
            position += delimiter.len();
            if body[position..].starts_with(b"--") {
                break;
            }
            assert!(body[position..].starts_with(b"\r\n"));
            position += 2;

            let header_relative_end = find_bytes(&body[position..], b"\r\n\r\n")
                .expect("multipart part should include headers");
            let part_headers = String::from_utf8_lossy(
                &body[position..position + header_relative_end],
            );
            let disposition = part_headers
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .starts_with("content-disposition:")
                        .then(|| line.split_once(':').unwrap().1.trim())
                })
                .expect("multipart part should include Content-Disposition");
            let parameter = |key: &str| {
                disposition
                    .split(';')
                    .map(str::trim)
                    .find_map(|item| {
                        item.strip_prefix(&format!("{key}="))
                            .map(|value| value.trim_matches('"').to_owned())
                    })
            };
            let data_start = position + header_relative_end + 4;
            let terminator = format!("\r\n--{boundary}").into_bytes();
            let data_end = data_start
                + find_bytes(&body[data_start..], &terminator)
                    .expect("multipart part should end at the next boundary");
            parts.push(MockMultipartPart {
                name: parameter("name").expect("part should have a name"),
                filename: parameter("filename"),
                bytes: body[data_start..data_end].to_vec(),
            });
            position = data_end + 2;
        }
        parts
    }

    fn multiview_images() -> Vec<(ReferenceView, Vec<u8>, String)> {
        ReferenceView::ORDER
            .into_iter()
            .map(|view| {
                let name = view.to_string();
                (
                    view,
                    format!("payload-{name}").into_bytes(),
                    format!("{name}.png"),
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn geometry_generate_multiview_posts_six_named_image_parts_and_seed() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let mock = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request = receive_mock_request(&mut stream).await;
            let response = br#"{"job_id":"mock-multiview","status":"queued","progress":0.0,"error":null,"result_url":null,"seed":73}"#;
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response.len()
            );
            stream.write_all(headers.as_bytes()).await.unwrap();
            stream.write_all(response).await.unwrap();
            request
        });

        let bridge = DockerBridge::new(DockerBridgeConfig {
            geometry_url: format!("http://{address}"),
            ..DockerBridgeConfig::default()
        });
        let expected = multiview_images();
        let job = bridge
            .geometry_generate_multiview(expected.clone(), Some(73))
            .await
            .unwrap();
        let (request_line, headers, body) = mock.await.unwrap();

        assert_eq!(
            job.job_id, "mock-multiview",
            "service should deserialize the worker's normal job response"
        );
        assert_eq!(job.seed, Some(73));
        assert_eq!(request_line, "POST /generate/multiview-to-3d HTTP/1.1");
        let content_type = headers
            .lines()
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .starts_with("content-type:")
                    .then(|| line.split_once(':').unwrap().1.trim().to_owned())
            })
            .unwrap();
        assert!(content_type.starts_with("multipart/form-data; boundary="));

        let parts = parse_mock_multipart(&content_type, &body);
        assert_eq!(parts.len(), ReferenceView::ORDER.len() + 1);
        for (view, expected_bytes, expected_filename) in expected {
            assert!(parts.iter().any(|part| {
                part.name == view.to_string()
                    && part.filename.as_deref() == Some(expected_filename.as_str())
                    && part.bytes == expected_bytes
            }), "multipart request omitted the named, byte-exact {view} image part");
        }
        assert!(parts.iter().any(|part| {
            part.name == "seed" && part.filename.is_none() && part.bytes == b"73"
        }));
    }

    #[tokio::test]
    async fn geometry_generate_multiview_rejects_missing_duplicate_and_empty_views() {
        let bridge = DockerBridge::default_bridge();

        let mut missing = multiview_images();
        missing.pop();
        assert!(matches!(
            bridge.geometry_generate_multiview(missing, None).await,
            Err(LudiumError::ValidationError(_))
        ));

        let mut duplicate = multiview_images();
        duplicate[5].0 = duplicate[0].0;
        assert!(matches!(
            bridge.geometry_generate_multiview(duplicate, None).await,
            Err(LudiumError::ValidationError(_))
        ));

        let mut empty = multiview_images();
        empty[2].1.clear();
        assert!(matches!(
            bridge.geometry_generate_multiview(empty, None).await,
            Err(LudiumError::ValidationError(_))
        ));
    }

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
