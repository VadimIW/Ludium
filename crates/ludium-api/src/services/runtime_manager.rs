use crate::providers::{GenerationProvider, LLMProvider};
use crate::services::gpu_scheduler::GpuScheduler;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::process::Stdio;
use tokio::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub gpu_name: String,
    pub total_vram_mb: u64,
    pub system_ram_mb: u64,
    pub cpu_cores: usize,
    pub is_cuda_available: bool,
    pub is_docker_available: bool,
    pub is_wsl2_environment: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AiProfileType {
    Lite,
    Balanced, // RTX 4080 default
    Quality,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiProfile {
    pub profile_type: AiProfileType,
    pub name: String,
    pub model_id: String,
    pub quantization: String,
    pub context_size: u32,
    pub kv_cache_type: String,
    pub flash_attention: bool,
    pub max_parallel_generations: u32,
    pub exclusive_gpu_tasks: bool,
    pub safety_reserve_mb: u64,
}

impl AiProfile {
    pub fn rtx_4080_balanced() -> Self {
        Self {
            profile_type: AiProfileType::Balanced,
            name: "RTX 4080 Balanced Profile".into(),
            model_id: "qwen3.5:9b".into(),
            quantization: "Q4_K_M".into(),
            context_size: 262_144, // 256k+
            kv_cache_type: "Q8".into(),
            flash_attention: true,
            max_parallel_generations: 1,
            exclusive_gpu_tasks: true,
            safety_reserve_mb: 1536,
        }
    }

    pub fn lite() -> Self {
        Self {
            profile_type: AiProfileType::Lite,
            name: "Lite Profile".into(),
            model_id: "qwen2.5:3b".into(),
            quantization: "Q4_K_M".into(),
            context_size: 32_768,
            kv_cache_type: "Q4".into(),
            flash_attention: true,
            max_parallel_generations: 1,
            exclusive_gpu_tasks: true,
            safety_reserve_mb: 1024,
        }
    }

    pub fn quality() -> Self {
        Self {
            profile_type: AiProfileType::Quality,
            name: "Quality Profile (24GB+ VRAM)".into(),
            model_id: "qwen2.5:32b".into(),
            quantization: "Q4_K_M".into(),
            context_size: 262_144,
            kv_cache_type: "Q8".into(),
            flash_attention: true,
            max_parallel_generations: 2,
            exclusive_gpu_tasks: false,
            safety_reserve_mb: 2048,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthStepResult {
    pub step_name: String,
    pub is_healthy: bool,
    pub details: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeHealthReport {
    pub overall_healthy: bool,
    pub steps: Vec<HealthStepResult>,
    pub hardware: HardwareInfo,
    pub active_profile: AiProfile,
    pub checked_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryRecord {
    pub timestamp: DateTime<Utc>,
    pub task_type: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub ttft_ms: Option<u64>,
    pub tok_per_sec: Option<f64>,
    pub context_size: u32,
    pub kv_type: String,
    pub vram_before_mb: u64,
    pub vram_after_mb: u64,
    pub vram_peak_mb: u64,
    pub gpu_lock_duration_ms: u64,
}

pub struct AIRuntimeManager {
    hardware: HardwareInfo,
    active_profile: RwLock<AiProfile>,
    telemetry_log: RwLock<Vec<TelemetryRecord>>,
}

impl Default for AIRuntimeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AIRuntimeManager {
    pub fn determine_profile(hardware: &HardwareInfo) -> AiProfile {
        if hardware.total_vram_mb >= 24_000 {
            AiProfile::quality()
        } else if hardware.total_vram_mb >= 14_000 {
            AiProfile::rtx_4080_balanced()
        } else {
            AiProfile::lite()
        }
    }

    pub fn from_hardware(hardware: HardwareInfo) -> Self {
        let profile = Self::determine_profile(&hardware);
        Self {
            hardware,
            active_profile: RwLock::new(profile),
            telemetry_log: RwLock::new(Vec::new()),
        }
    }

    pub fn new() -> Self {
        let hardware = Self::detect_hardware_sync();
        Self::from_hardware(hardware)
    }

    pub async fn detect_hardware() -> HardwareInfo {
        tokio::task::spawn_blocking(Self::detect_hardware_sync)
            .await
            .unwrap_or_else(|_| Self::detect_hardware_sync())
    }

    pub async fn new_async() -> Self {
        let hardware = Self::detect_hardware().await;
        Self::from_hardware(hardware)
    }

    pub fn hardware_info(&self) -> &HardwareInfo {
        &self.hardware
    }

    pub async fn active_profile(&self) -> AiProfile {
        self.active_profile.read().await.clone()
    }

    pub async fn set_profile(&self, profile: AiProfile) {
        let mut cur = self.active_profile.write().await;
        *cur = profile;
    }

    fn detect_hardware_sync() -> HardwareInfo {
        let mut gpu_name = "Generic / Virtual GPU".to_string();
        let mut vram_mb = 16384u64; // RTX 4080 default
        let mut cuda = false;

        // Try nvidia-smi
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
            .output()
            && out.status.success()
        {
            cuda = true;
            let s = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = s.trim().split(',').map(|p| p.trim()).collect();
            if !parts.is_empty() && !parts[0].is_empty() {
                gpu_name = parts[0].to_string();
            }
            if parts.len() >= 2 {
                let num_str: String = parts[1].chars().filter(|c| c.is_ascii_digit()).collect();
                if let Ok(val) = num_str.parse::<u64>() {
                    vram_mb = val;
                }
            }
        }

        // Docker check
        let docker_avail = std::process::Command::new("docker")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);

        // System RAM estimate (default 32 GB)
        let ram_mb = 32_768u64;

        HardwareInfo {
            gpu_name,
            total_vram_mb: vram_mb,
            system_ram_mb: ram_mb,
            cpu_cores,
            is_cuda_available: cuda,
            is_docker_available: docker_avail,
            is_wsl2_environment: cfg!(target_os = "linux")
                && std::path::Path::new("/proc/sys/fs/binfmt_misc/WSLInterop").exists(),
        }
    }

    /// Section 34 Full Runtime Health Checks (8 steps), plus the reference image worker
    pub async fn run_runtime_health_check(
        &self,
        llm: &dyn LLMProvider,
        llm_model: &str,
        geometry: &dyn GenerationProvider,
        image_gen: &dyn GenerationProvider,
        scheduler: &GpuScheduler,
    ) -> RuntimeHealthReport {
        let mut steps = Vec::new();

        // 1. NVIDIA GPU available?
        let vram = scheduler.query_actual_vram().await;
        steps.push(HealthStepResult {
            step_name: "1. NVIDIA GPU Available".into(),
            is_healthy: self.hardware.is_cuda_available || vram.is_hardware_reported,
            details: if self.hardware.is_cuda_available || vram.is_hardware_reported {
                format!(
                    "Device: {} ({} MB VRAM)",
                    self.hardware.gpu_name, vram.total_mb
                )
            } else {
                "nvidia-smi not found or failed; no NVIDIA GPU detected".into()
            },
        });

        // 2. Docker available?
        steps.push(HealthStepResult {
            step_name: "2. Docker Available".into(),
            is_healthy: self.hardware.is_docker_available,
            details: if self.hardware.is_docker_available {
                "Docker daemon running".into()
            } else {
                "Docker command not found or inactive".into()
            },
        });

        // 3. Ollama reachable?
        let llm_status = llm.get_status().await;
        let ollama_ok = llm_status.as_ref().map(|s| s.is_available).unwrap_or(false);
        let llm_status_error = llm_status.as_ref().err().map(|e| e.to_string());
        steps.push(HealthStepResult {
            step_name: "3. Ollama Reachable".into(),
            is_healthy: ollama_ok,
            details: if ollama_ok {
                "Ollama HTTP API responded successfully".into()
            } else {
                llm_status_error.unwrap_or_else(|| "Ollama HTTP API unreachable".into())
            },
        });

        // 4. Qwen available?
        let profile = self.active_profile().await;
        let target_model = llm_model.to_lowercase();
        let model_present = llm_status
            .as_ref()
            .map(|s| {
                s.models_available.iter().any(|m| {
                    let m = m.to_lowercase();
                    m == target_model || m == format!("{target_model}:latest")
                })
            })
            .unwrap_or(false);
        steps.push(HealthStepResult {
            step_name: "4. Qwen Model Available".into(),
            is_healthy: ollama_ok && model_present,
            details: if !ollama_ok {
                format!("Target model: {llm_model} (Ollama unreachable)")
            } else if model_present {
                format!("Target model: {llm_model} is pulled")
            } else {
                format!("Target model: {llm_model} is not pulled (run: ollama pull {llm_model})")
            },
        });

        // 5. Direct3D-V3 container reachable?
        let geometry_health = geometry.health().await;
        let geometry_container_ok = geometry_health.is_ok();
        let geometry_error = geometry_health.as_ref().err().map(|e| e.to_string());
        steps.push(HealthStepResult {
            step_name: "5. Direct3D-V3 Container Reachable".into(),
            is_healthy: geometry_container_ok,
            details: if geometry_container_ok {
                "Port 8001 connected".into()
            } else {
                geometry_error
                    .clone()
                    .unwrap_or_else(|| "Port 8001 unreachable".into())
            },
        });

        // 6. Direct3D-V3 API healthy?
        let geometry_api_ok = geometry_health
            .as_ref()
            .map(|h| h.status == "ok")
            .unwrap_or(false);
        steps.push(HealthStepResult {
            step_name: "6. Direct3D-V3 API Healthy".into(),
            is_healthy: geometry_api_ok,
            details: if geometry_api_ok {
                "Direct3D-V3 supervisor API healthy (lazy load confirmed)".into()
            } else {
                match &geometry_health {
                    Ok(h) => format!("Direct3D-V3 reported status '{}'", h.status),
                    Err(_) => "Direct3D-V3 API unreachable".into(),
                }
            },
        });

        // 7. GPU metrics available?
        steps.push(HealthStepResult {
            step_name: "7. GPU Metrics Available".into(),
            is_healthy: vram.is_hardware_reported,
            details: if vram.is_hardware_reported {
                format!(
                    "Free VRAM: {} MB / Total: {} MB",
                    vram.free_mb, vram.total_mb
                )
            } else {
                "nvidia-smi unavailable; VRAM figures are estimates only".into()
            },
        });

        // 8. Inference test successful?
        let test_req = crate::providers::GenerateRequest {
            prompt: "Test token".into(),
            system: None,
            max_tokens: Some(4),
            temperature: Some(0.1),
        };
        let test_res = llm.generate(&test_req).await;
        steps.push(HealthStepResult {
            step_name: "8. Inference Test Successful".into(),
            is_healthy: test_res.is_ok(),
            details: match &test_res {
                Ok(_) => "Sample token generation succeeded".into(),
                Err(e) => format!("Inference failed: {e}"),
            },
        });

        // 9. Reference image worker (Asset Spec -> reference image -> image-to-3D)
        let image_health = image_gen.health().await;
        steps.push(HealthStepResult {
            step_name: "9. Image Worker Reachable".into(),
            is_healthy: image_health.is_ok(),
            details: match &image_health {
                Ok(h) => format!(
                    "Image worker '{}' up; model {}",
                    h.status,
                    if h.model_loaded { "generating" } else { "idle (not in VRAM)" }
                ),
                Err(e) => format!(
                    "{e}. Reference images can still be uploaded; start the generator with \
                     docker compose -f docker/docker-compose.yml up -d flux2_klein"
                ),
            },
        });

        let overall = steps.iter().all(|s| s.is_healthy);

        RuntimeHealthReport {
            overall_healthy: overall,
            steps,
            hardware: self.hardware.clone(),
            active_profile: profile,
            checked_at: Utc::now(),
        }
    }

    pub async fn record_telemetry(&self, record: TelemetryRecord) {
        let mut log = self.telemetry_log.write().await;
        log.push(record);
        if log.len() > 100 {
            log.remove(0);
        }
    }

    pub async fn get_recent_telemetry(&self) -> Vec<TelemetryRecord> {
        self.telemetry_log.read().await.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{DockerBridge, ImageGenProvider, MockLLMProvider, GeometryProvider};

    #[test]
    fn test_rtx_4080_balanced_profile_specs() {
        let profile = AiProfile::rtx_4080_balanced();
        assert_eq!(profile.context_size, 262_144);
        assert_eq!(profile.kv_cache_type, "Q8");
        assert_eq!(profile.quantization, "Q4_K_M");
        assert_eq!(profile.max_parallel_generations, 1);
        assert!(profile.exclusive_gpu_tasks);
        assert_eq!(profile.safety_reserve_mb, 1536);
    }

    #[tokio::test]
    async fn test_runtime_health_check_runs_all_steps() {
        let manager = AIRuntimeManager::new();
        let llm = MockLLMProvider::default();
        let geometry = GeometryProvider::new(DockerBridge::default_bridge());
        let image_gen = ImageGenProvider::new(DockerBridge::default_bridge());
        let scheduler = GpuScheduler::default_scheduler();
        scheduler
            .set_simulated_vram(Some(crate::services::gpu_scheduler::VramMetrics {
                total_mb: 16384,
                used_mb: 4096,
                free_mb: 12288,
                queried_at: chrono::Utc::now(),
                is_hardware_reported: true,
            }))
            .await;

        let report = manager
            .run_runtime_health_check(&llm, "qwen3.5:9b", &geometry, &image_gen, &scheduler)
            .await;

        assert_eq!(report.steps.len(), 9);
        assert_eq!(report.steps[8].step_name, "9. Image Worker Reachable");
        assert_eq!(report.steps[0].step_name, "1. NVIDIA GPU Available");
        assert_eq!(report.steps[7].step_name, "8. Inference Test Successful");
        assert_eq!(report.active_profile.context_size, 262_144);
    }

    #[tokio::test]
    async fn test_telemetry_recording() {
        let manager = AIRuntimeManager::new();
        let record = TelemetryRecord {
            timestamp: Utc::now(),
            task_type: "LLM_INFERENCE".into(),
            prompt_tokens: 120,
            completion_tokens: 45,
            ttft_ms: Some(150),
            tok_per_sec: Some(42.5),
            context_size: 262_144,
            kv_type: "Q8".into(),
            vram_before_mb: 2048,
            vram_after_mb: 6144,
            vram_peak_mb: 6400,
            gpu_lock_duration_ms: 1250,
        };

        manager.record_telemetry(record).await;
        let logs = manager.get_recent_telemetry().await;
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].task_type, "LLM_INFERENCE");
        assert_eq!(logs[0].context_size, 262_144);
    }
}
