use crate::{
    AppState,
    providers::{DockerBridge, WorkerType},
    services::{generation_service::with_configured_workers, gpu_runtime, reference_service},
};
use ludium_core::{
    domain::{
        asset::Asset,
        asset_spec::AssetSpec,
        reference::{AssetReference, ReferenceStatus, ReferenceView},
    },
    error::{LudiumError, Result},
};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Stdio;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::Command,
};
use uuid::Uuid;

#[cfg(test)]
#[path = "doctor_texture_test.rs"]
mod tests;

pub(super) struct PaintRequest {
    reference: AssetReference,
    prompt: String,
    seed: u32,
}

impl PaintRequest {
    pub(super) async fn resolve(
        state: &AppState,
        asset: &Asset,
        spec: Option<&AssetSpec>,
        prompt: Option<String>,
        reference_id: Option<Uuid>,
        seed: Option<u32>,
    ) -> Result<Self> {
        let reference = match reference_id {
            Some(id) => reference_service::list_references(state, asset.id)
                .await?
                .into_iter()
                .find(|r| r.id == id && r.status == ReferenceStatus::Approved),
            None => reference_service::geometry_reference(state, asset.id).await?,
        }
        .ok_or_else(|| {
            LudiumError::ValidationError(
                "Choose an approved reference image for this asset before texturing".into(),
            )
        })?;
        if !Path::new(&reference.file_path).is_file() {
            return Err(LudiumError::NotFound(
                "The approved reference image is missing".into(),
            ));
        }
        let prompt = match prompt.filter(|p| !p.trim().is_empty()) {
            Some(p) if p.chars().count() > 1600 => {
                return Err(LudiumError::ValidationError(
                    "Describe the appearance in at most 1600 characters".into(),
                ));
            }
            Some(p) => p.trim().to_owned(),
            None => {
                let mut parts = vec![asset.name.as_str()];
                if let Some(spec) = spec {
                    parts.extend([spec.description.trim(), spec.visual.style.trim()]);
                }
                parts.retain(|p| !p.is_empty());
                parts.join(". ").chars().take(1600).collect()
            }
        };
        Ok(Self {
            reference,
            prompt,
            seed: seed.unwrap_or_else(|| Uuid::new_v4().as_u128() as u32),
        })
    }

    pub(super) async fn run(
        self,
        state: &AppState,
        blender: &Path,
        source: &Path,
        output: &Path,
        size: u32,
    ) -> Result<Value> {
        let state = with_configured_workers(state).await;
        let worker = WorkerType::ImageGen;
        let bridge = &state.docker_bridge;
        let status = bridge.get_worker_status(worker).await?;
        if status["supports_texture_views"].as_bool() != Some(true) {
            return Err(LudiumError::ValidationError(
                "Update the FLUX image worker to enable texture painting (supports_texture_views)"
                    .into(),
            ));
        }
        let lease = state.gpu_scheduler.try_acquire()?.ok_or_else(|| {
            LudiumError::Provider(
                "The GPU is in use by another Ludium task. Try texturing after it finishes".into(),
            )
        })?;
        let released = gpu_runtime::prepare_generation(&state).await?;
        let required = state.gpu_scheduler.config().await.default_image_vram_mb;
        let action = self.paint_with_blender(bridge, blender, source, output, size);
        let mut details = state
            .gpu_scheduler
            .run_exclusive_gpu(
                &lease,
                required,
                released,
                gpu_runtime::run_worker(&state, worker, action),
            )
            .await?;
        details["reference_id"] = Value::String(self.reference.id.to_string());
        details["prompt"] = Value::String(self.prompt);
        details["seed"] = json!(self.seed);
        Ok(details)
    }
    async fn paint_with_blender(
        &self,
        bridge: &DockerBridge,
        blender: &Path,
        source: &Path,
        output: &Path,
        size: u32,
    ) -> Result<Value> {
        let reference_path = Path::new(&self.reference.file_path);
        if !(1..=20 * 1024 * 1024).contains(&tokio::fs::metadata(reference_path).await?.len()) {
            return Err(LudiumError::ValidationError(
                "Select a reference of up to 20 MiB".into(),
            ));
        }
        let reference = tokio::fs::read(reference_path).await?;
        let work = tempfile::Builder::new().prefix("ludium-paint-").tempdir()?;
        let script = super::super::get_blender_script_path("texture_with_flux.py");
        let mut child = Command::new(blender)
            .args([
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
            ])
            .arg(script)
            .arg("--")
            .arg("--input")
            .arg(source)
            .arg("--output")
            .arg(output)
            .arg("--work")
            .arg(work.path())
            .arg("--size")
            .arg(size.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let mut stdout = BufReader::new(child.stdout.take().expect("piped Blender output"));
        let mut stdin = child.stdin.take().expect("piped Blender input");
        let session = async {
            let mut line = Vec::new();
            let mut views = Vec::new();
            let mut report: Option<Value> = None;
            while stdout.read_until(b'\n', &mut line).await? > 0 {
                let message = String::from_utf8_lossy(&line);
                if let Some(name) = message.trim().strip_prefix("LUDIUM_PAINT_VIEW ") {
                    let index = ReferenceView::ORDER
                        .iter()
                        .position(|v| v.to_string() == name)
                        .ok_or_else(|| LudiumError::Parse("Unrecognized paint camera".into()))?;
                    let seed = self.seed.wrapping_add(index as u32);
                    views.push(
                        self.paint_view(bridge, work.path(), name, seed, &reference)
                            .await?,
                    );
                    stdin.write_all(b"ready\n").await?;
                    stdin.flush().await?;
                } else if let Some(value) = message.trim().strip_prefix("LUDIUM_PAINT_RESULT ") {
                    report =
                        Some(serde_json::from_str(value).map_err(|e| {
                            LudiumError::Parse(format!("Invalid paint result: {e}"))
                        })?);
                }
                line.clear();
            }
            let mut report = report.ok_or_else(|| {
                LudiumError::Provider("Blender exited without a texture result".into())
            })?;
            if let Some(error) = report["error"].as_str() {
                return Err(LudiumError::Provider(format!("Blender texturing: {error}")));
            }
            if report["success"] != true || views.is_empty() {
                return Err(LudiumError::Provider(
                    "Blender did not finish painting the mesh".into(),
                ));
            }
            report["view_jobs"] = json!(views);
            Ok(report)
        }
        .await;
        drop(stdin);
        if session.is_err() {
            let _ = child.kill().await;
        }
        let status = child.wait().await?;
        let details = session?;
        if !status.success() {
            return Err(LudiumError::Provider(format!(
                "Blender paint process exited with {status}"
            )));
        }
        Ok(details)
    }

    async fn paint_view(
        &self,
        bridge: &DockerBridge,
        work: &Path,
        name: &str,
        seed: u32,
        reference: &[u8],
    ) -> Result<Value> {
        let image = tokio::fs::read(work.join("view.png")).await?;
        let mask = tokio::fs::read(work.join("mask.png")).await?;
        let prompt = format!(
            "Paint the masked area of the {name} view of this mesh. Match the reference palette and markings. \
             Follow the rendered geometry and continue previously painted surfaces across their boundaries. \
             Paint flat base color with surface detail, without shadows or reflections. \
             Place each detail only on its physical side. {}",
            self.prompt
        );
        let job = bridge
            .paint_texture_view(image, mask, reference.to_owned(), prompt, seed)
            .await?;
        let id = Uuid::parse_str(&job.job_id)
            .map_err(|_| LudiumError::Parse("Invalid FLUX paint job ID".into()))?
            .to_string();
        let worker = WorkerType::ImageGen;
        let result = async {
            let done = bridge.poll_job_until_completion(worker, &id, 500, 3600).await?;
            if done.status != "completed" || done.job_id != id {
                return Err(LudiumError::Provider(format!("FLUX {name} view {}: {}", done.status, done.error.unwrap_or_default())));
            }
            let png = bridge.download_image_result(&id, 0).await?;
            if png.len() > 16 * 1024 * 1024 || !png.starts_with(b"\x89PNG\r\n\x1a\n") {
                return Err(LudiumError::Provider("FLUX returned an invalid texture image".into()));
            }
            tokio::fs::write(work.join("result.png"), png).await?;
            Ok(json!({"view":name, "seed":seed, "job_id":id, "model":done.model_name, "revision":done.model_revision}))
        }.await;
        if result.is_err() {
            let _ = bridge.cancel_job(worker, &id).await;
        }
        result
    }
}
