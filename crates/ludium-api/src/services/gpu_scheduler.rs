use crate::providers::LLMProvider;
use super::runtime_timing::{RuntimeTiming, record_elapsed};
use chrono::{DateTime, Utc};
use ludium_core::error::{LudiumError, Result};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions, TryLockError};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::{Mutex, OwnedMutexGuard, RwLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VramState {
    Idle,
    LlmLoading,
    LlmActive,
    LlmUnloading,
    GpuReleasing,
    GeometryLoading,
    GeometryActive,
    GeometryUnloading,
    GpuError,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramMetrics {
    pub total_mb: u64,
    pub used_mb: u64,
    pub free_mb: u64,
    pub queried_at: DateTime<Utc>,
    pub is_hardware_reported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSchedulerConfig {
    pub total_vram_mb: u64,
    pub safety_reserve_mb: u64,
    pub default_llm_vram_mb: u64,
    pub default_geometry_vram_mb: u64,
    /// Reference image model (FLUX.2 Klein at 1024 px with model CPU offload)
    #[serde(default = "default_image_vram_mb")]
    pub default_image_vram_mb: u64,
    pub poll_interval_ms: u64,
    pub release_timeout_secs: u64,
}

fn default_image_vram_mb() -> u64 {
    9216
}

impl Default for GpuSchedulerConfig {
    fn default() -> Self {
        Self {
            total_vram_mb: 16384,           // RTX 4080 16 GB baseline
            safety_reserve_mb: 1024,        // 1 GB safety reserve (1-2 GB requirement)
            default_llm_vram_mb: 6144,      // Qwen3.5-9B Q4_K_M + Q8 KV (~6GB)
            // VecShape and Direct3D-V3 run sequentially. The coarse stage peaked near 8.4 GiB.
            default_geometry_vram_mb: 9216,
            default_image_vram_mb: default_image_vram_mb(),
            poll_interval_ms: 250,
            release_timeout_secs: 15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTaskSpec {
    pub task_id: String,
    pub task_name: String,
    pub required_vram_mb: u64,
    pub temporary_vram_mb: u64,
    pub exclusive_gpu: bool,
    pub can_unload_llm: bool,
}

/// Exclusive ownership of the GPU for heavy models. Held for the whole duration of a 3D
/// generation or an LLM inference; released on drop.
pub struct GpuLease {
    _local: OwnedMutexGuard<()>,
    /// OS file lock shared by every Ludium process (desktop app, MCP server)
    _file: Option<File>,
}

pub struct GpuScheduler {
    config: RwLock<GpuSchedulerConfig>,
    state: RwLock<VramState>,
    vram_lock: Arc<Mutex<()>>,
    lock_file: Option<PathBuf>,
    llm_inference_lock: Mutex<()>,
    last_vram_metrics: RwLock<VramMetrics>,
    simulated_vram: RwLock<Option<VramMetrics>>,
}

impl GpuScheduler {
    pub fn new(config: GpuSchedulerConfig) -> Self {
        let initial_metrics = VramMetrics {
            total_mb: config.total_vram_mb,
            used_mb: 0,
            free_mb: config.total_vram_mb,
            queried_at: Utc::now(),
            is_hardware_reported: false,
        };

        Self {
            config: RwLock::new(config),
            state: RwLock::new(VramState::Idle),
            vram_lock: Arc::new(Mutex::new(())),
            lock_file: None,
            llm_inference_lock: Mutex::new(()),
            last_vram_metrics: RwLock::new(initial_metrics),
            simulated_vram: RwLock::new(None),
        }
    }

    pub fn default_scheduler() -> Self {
        Self::new(GpuSchedulerConfig::default())
    }

    /// Makes the VRAM lock global across processes by also locking `path`.
    /// Every Ludium process must use the same path (the shared data directory).
    pub fn with_lock_file(mut self, path: PathBuf) -> Self {
        self.lock_file = Some(path);
        self
    }

    /// Takes the GPU if nobody (in this or another Ludium process) holds it.
    pub fn try_acquire(&self) -> Result<Option<GpuLease>> {
        let Ok(local) = self.vram_lock.clone().try_lock_owned() else {
            return Ok(None);
        };
        let file = match &self.lock_file {
            None => None,
            Some(path) => {
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                let f = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .open(path)?;
                match f.try_lock() {
                    Ok(()) => Some(f),
                    Err(TryLockError::WouldBlock) => return Ok(None),
                    Err(TryLockError::Error(e)) => {
                        return Err(LudiumError::Io(format!(
                            "Failed to lock {}: {e}",
                            path.display()
                        )));
                    }
                }
            }
        };
        Ok(Some(GpuLease {
            _local: local,
            _file: file,
        }))
    }

    /// Waits until the GPU is free and takes it.
    pub async fn acquire(&self) -> Result<GpuLease> {
        loop {
            if let Some(lease) = self.try_acquire()? {
                return Ok(lease);
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn force_state(&self, new_state: VramState) {
        *self.state.write().await = new_state;
    }

    pub async fn set_simulated_vram(&self, metrics: Option<VramMetrics>) {
        let mut sim = self.simulated_vram.write().await;
        *sim = metrics;
    }

    pub async fn current_state(&self) -> VramState {
        *self.state.read().await
    }

    pub async fn transition_state(&self, new_state: VramState) -> Result<()> {
        let mut cur = self.state.write().await;
        // Validate state machine transitions as mandated by Section 16
        let valid = match (*cur, new_state) {
            (VramState::Idle, VramState::LlmLoading) => true,
            (VramState::Idle, VramState::GeometryLoading) => true,
            (VramState::LlmLoading, VramState::LlmActive) => true,
            (VramState::LlmLoading, VramState::GpuError) => true,
            (VramState::LlmActive, VramState::LlmUnloading) => true,
            (VramState::LlmActive, VramState::GpuError) => true,
            (VramState::LlmUnloading, VramState::GpuReleasing) => true,
            (VramState::LlmUnloading, VramState::GpuError) => true,
            (VramState::GpuReleasing, VramState::Idle) => true,
            (VramState::GpuReleasing, VramState::GpuError) => true,
            (VramState::GeometryLoading, VramState::GeometryActive) => true,
            (VramState::GeometryLoading, VramState::GpuError) => true,
            (VramState::GeometryActive, VramState::GeometryUnloading) => true,
            (VramState::GeometryActive, VramState::GpuError) => true,
            (VramState::GeometryUnloading, VramState::GpuReleasing) => true,
            (VramState::GeometryUnloading, VramState::GpuError) => true,
            (VramState::GpuError, VramState::Idle) => true,
            // Emergency/cancellation transitions to Idle
            (VramState::LlmActive, VramState::Idle) => true,
            (VramState::LlmLoading, VramState::Idle) => true,
            (VramState::GeometryLoading, VramState::Idle) => true,
            (VramState::GeometryActive, VramState::Idle) => true,
            // Same state no-op
            (a, b) if a == b => true,
            _ => false,
        };

        if !valid {
            return Err(LudiumError::InvalidState(format!(
                "Invalid VRAM State Machine transition from {:?} to {:?}",
                *cur, new_state
            )));
        }

        *cur = new_state;
        Ok(())
    }

    /// Forcefully resets scheduler to Idle state regardless of current state
    pub async fn force_reset_to_idle(&self) {
        let mut cur = self.state.write().await;
        *cur = VramState::Idle;
    }

    /// Queries actual physical GPU metrics using nvidia-smi if available
    pub async fn query_actual_vram(&self) -> VramMetrics {
        self.query_vram(true).await
    }

    async fn query_vram(&self, allow_cached: bool) -> VramMetrics {
        if let Some(ref sim) = *self.simulated_vram.read().await {
            let mut last = self.last_vram_metrics.write().await;
            *last = sim.clone();
            return sim.clone();
        }

        // Only a measured sample can stand in for nvidia-smi. The startup placeholder
        // and software estimates must not delay the first real measurement.
        if allow_cached {
            let last = self.last_vram_metrics.read().await;
            if last.is_hardware_reported {
                let age = Utc::now().signed_duration_since(last.queried_at);
                if age.num_milliseconds() >= 0 && age.num_milliseconds() < 2000 {
                    return last.clone();
                }
            }
        }

        // Run nvidia-smi query
        let output = Command::new("nvidia-smi")
            .args([
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await;

        if let Ok(out) = output
            && out.status.success()
        {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = stdout.trim().split(',').map(|s| s.trim()).collect();
            if parts.len() >= 3
                && let (Ok(total), Ok(used), Ok(free)) = (
                    parts[0].parse::<u64>(),
                    parts[1].parse::<u64>(),
                    parts[2].parse::<u64>(),
                )
            {
                let metrics = VramMetrics {
                    total_mb: total,
                    used_mb: used,
                    free_mb: free,
                    queried_at: Utc::now(),
                    is_hardware_reported: true,
                };
                let mut last = self.last_vram_metrics.write().await;
                *last = metrics.clone();
                return metrics;
            }
        }

        // Fallback calculation based on scheduler state
        let state = *self.state.read().await;
        let used = match state {
            VramState::Idle => 512, // Desktop compositor / display
            VramState::LlmLoading | VramState::LlmActive => 6144,
            VramState::GeometryLoading | VramState::GeometryActive => 12288,
            VramState::LlmUnloading | VramState::GeometryUnloading | VramState::GpuReleasing => 2048,
            VramState::GpuError => 1024,
        };
        let total_vram = self.config.read().await.total_vram_mb;
        let free = total_vram.saturating_sub(used);

        let metrics = VramMetrics {
            total_mb: total_vram,
            used_mb: used,
            free_mb: free,
            queried_at: Utc::now(),
            is_hardware_reported: false,
        };
        let mut last = self.last_vram_metrics.write().await;
        *last = metrics.clone();
        metrics
    }

    /// Section 18 Admission Control:
    /// free_vram >= required_vram + temporary_vram + safety_reserve
    pub async fn check_admission(&self, required_mb: u64, temp_mb: u64) -> Result<()> {
        let metrics = self.query_actual_vram().await;
        let safety_reserve = self.config.read().await.safety_reserve_mb;
        let needed = required_mb + temp_mb + safety_reserve;

        if metrics.free_mb < needed {
            return Err(LudiumError::Provider(format!(
                "Not enough free GPU memory: {} MB free, {} MB needed ({} MB task + {} MB reserve).                  Close other GPU-heavy applications and retry (thresholds: settings geometry_vram_mb / image_vram_mb / vram_safety_reserve_mb).",
                metrics.free_mb, needed, required_mb + temp_mb, safety_reserve
            )));
        }

        Ok(())
    }

    pub async fn config(&self) -> GpuSchedulerConfig {
        self.config.read().await.clone()
    }

    pub async fn update_config(&self, new_config: GpuSchedulerConfig) {
        let mut cfg = self.config.write().await;
        *cfg = new_config;
    }

    pub async fn update_from_settings(&self, storage: &dyn ludium_core::storage::repository::SettingsRepository) {
        // Older builds saved the GPU size in GB under this key; values that small are not a reserve
        if let Ok(Some(val)) = storage.get_setting("vram_safety_reserve_mb").await
            && let Ok(num) = val.trim().parse::<u64>()
            && num >= 256
        {
            self.config.write().await.safety_reserve_mb = num;
        }
        if let Ok(Some(val)) = storage.get_setting("geometry_vram_mb").await
            && let Ok(num) = val.trim().parse::<u64>()
            && num > 0
        {
            self.config.write().await.default_geometry_vram_mb = num;
        }
        if let Ok(Some(val)) = storage.get_setting("image_vram_mb").await
            && let Ok(num) = val.trim().parse::<u64>()
            && num > 0
        {
            self.config.write().await.default_image_vram_mb = num;
        }
        if let Ok(Some(val)) = storage.get_setting("vram_limit_mb").await {
            if let Ok(num) = val.parse::<u64>() {
                if num > 0 {
                    let mut cfg = self.config.write().await;
                    if num <= 64 {
                        cfg.total_vram_mb = num * 1024;
                    } else {
                        cfg.total_vram_mb = num;
                    }
                }
            }
        }
    }

    /// Single Concurrent LLM Generation Guard (Section 37).
    ///
    /// Inference needs the GPU too, so it takes the VRAM lease without waiting: while a 3D
    /// generation owns the GPU, loading the LLM would push both models into VRAM at once.
    pub async fn execute_llm_inference<F, R>(&self, action: F) -> Result<R>
    where
        F: std::future::Future<Output = Result<R>>,
    {
        let started = Instant::now();
        let _guard = self.llm_inference_lock.lock().await;
        let lease = self.try_acquire();
        record_elapsed("gpu_wait", started);
        let _lease = lease?.ok_or_else(|| {
            LudiumError::Provider(
                "The GPU is busy with a 3D generation; the local LLM is available again when it finishes"
                    .into(),
            )
        })?;

        let cur_state = self.current_state().await;
        if cur_state == VramState::Idle {
            self.force_state(VramState::LlmActive).await;
        }

        let result = action.await;
        if result.is_err() {
            self.force_state(VramState::Idle).await;
        }
        result
    }

    /// Run generation after the previous runtime has stopped, while holding the shared lease.
    pub(crate) async fn run_exclusive_gpu<F, R>(
        &self,
        _lease: &GpuLease,
        required_mb: u64,
        released_previous: bool,
        generation_task: F,
    ) -> Result<R>
    where
        F: std::future::Future<Output = Result<R>>,
    {
        let cfg = self.config.read().await.clone();
        let poll = Duration::from_millis(cfg.poll_interval_ms);
        let release_timeout = Duration::from_secs(cfg.release_timeout_secs);
        self.force_state(VramState::Idle).await;
        let started = Instant::now();
        let needed = required_mb + cfg.safety_reserve_mb;
        let mut before = self.query_vram(false).await;
        if before.is_hardware_reported && before.free_mb < needed && released_previous {
            // Driver memory accounting may lag behind the runner's exit.
            while before.free_mb < needed && started.elapsed() < release_timeout {
                tokio::time::sleep(poll).await;
                before = self.query_vram(false).await;
            }
        }
        record_elapsed("gpu_admission", started);
        self.check_admission(required_mb, 0).await?;
        if let Some(timing) = RuntimeTiming::current() && before.is_hardware_reported {
            timing.detail("vram_before_mb", before.used_mb.to_string());
        }

        self.force_state(VramState::GeometryActive).await;
        let gen_result = generation_task.await;

        let started = Instant::now();
        self.force_state(VramState::GeometryUnloading).await;
        self.force_state(VramState::GpuReleasing).await;
        if before.is_hardware_reported {
            loop {
                let now = self.query_vram(false).await;
                if let Some(timing) = RuntimeTiming::current() && now.is_hardware_reported {
                    timing.detail("vram_after_mb", now.used_mb.to_string());
                }
                if !now.is_hardware_reported || now.used_mb <= before.used_mb.saturating_add(512) {
                    break;
                }
                if started.elapsed() >= release_timeout {
                    tracing::warn!(
                        "VRAM did not return to the pre-generation level: {} MB used now vs {} MB before",
                        now.used_mb, before.used_mb,
                    );
                    break;
                }
                tokio::time::sleep(poll).await;
            }
        }
        record_elapsed("vram_release", started);
        self.force_state(VramState::Idle).await;
        gen_result
    }

    /// CUDA OOM Recovery (Section 20)
    pub async fn handle_cuda_oom(&self, llm: &dyn LLMProvider, model_name: &str) -> Result<()> {
        tracing::error!("CUDA OOM detected! Initiating automated recovery procedure...");
        let _ = self.transition_state(VramState::GpuError).await;

        // Force unload both LLM and any worker
        let _ = llm.unload_model(model_name).await;

        // Release VRAM lock and poll GPU state
        tokio::time::sleep(Duration::from_secs(1)).await;
        let _ = self.query_actual_vram().await;

        // Reset state to Idle
        let _ = self.transition_state(VramState::Idle).await;
        tracing::info!("GPU recovery complete. Scheduler returned to Idle safe state.");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::MockLLMProvider;

    #[tokio::test]
    async fn first_vram_query_does_not_reuse_the_startup_placeholder() {
        let scheduler = GpuScheduler::default_scheduler();
        let measured = scheduler.query_actual_vram().await;
        assert!(measured.is_hardware_reported || measured.used_mb > 0);
    }

    #[tokio::test]
    async fn test_state_machine_valid_transitions() {
        let scheduler = GpuScheduler::default_scheduler();
        assert_eq!(scheduler.current_state().await, VramState::Idle);

        // Idle -> LlmLoading -> LlmActive -> LlmUnloading -> GpuReleasing -> Idle
        assert!(
            scheduler
                .transition_state(VramState::LlmLoading)
                .await
                .is_ok()
        );
        assert_eq!(scheduler.current_state().await, VramState::LlmLoading);

        assert!(
            scheduler
                .transition_state(VramState::LlmActive)
                .await
                .is_ok()
        );
        assert_eq!(scheduler.current_state().await, VramState::LlmActive);

        assert!(
            scheduler
                .transition_state(VramState::LlmUnloading)
                .await
                .is_ok()
        );
        assert!(
            scheduler
                .transition_state(VramState::GpuReleasing)
                .await
                .is_ok()
        );
        assert!(scheduler.transition_state(VramState::Idle).await.is_ok());
        assert_eq!(scheduler.current_state().await, VramState::Idle);
    }

    #[tokio::test]
    async fn test_state_machine_invalid_transitions() {
        let scheduler = GpuScheduler::default_scheduler();
        scheduler
            .transition_state(VramState::LlmLoading)
            .await
            .unwrap();
        scheduler
            .transition_state(VramState::LlmActive)
            .await
            .unwrap();

        // Direct transition from LlmActive -> GeometryLoading is forbidden
        let res = scheduler.transition_state(VramState::GeometryLoading).await;
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn test_admission_control() {
        let scheduler = GpuScheduler::default_scheduler();
        // Provide simulated 16GB VRAM with 14GB free
        scheduler
            .set_simulated_vram(Some(VramMetrics {
                total_mb: 16384,
                used_mb: 2048,
                free_mb: 14336,
                queried_at: Utc::now(),
                is_hardware_reported: true,
            }))
            .await;

        // Requesting 4GB should easily pass on 14GB free
        assert!(scheduler.check_admission(4096, 512).await.is_ok());

        // Requesting 32GB should fail admission control
        let fail_res = scheduler.check_admission(32768, 4096).await;
        assert!(fail_res.is_err());
    }

    #[tokio::test]
    async fn test_exclusive_3d_task_execution() {
        let scheduler = GpuScheduler::default_scheduler();
        scheduler
            .set_simulated_vram(Some(VramMetrics {
                total_mb: 16384,
                used_mb: 2048,
                free_mb: 14336,
                queried_at: Utc::now(),
                is_hardware_reported: true,
            }))
            .await;

        // The previous model was already released before scheduling the worker.
        scheduler
            .transition_state(VramState::LlmLoading)
            .await
            .unwrap();
        scheduler
            .transition_state(VramState::LlmActive)
            .await
            .unwrap();

        let lease = scheduler.try_acquire().unwrap().unwrap();
        let executed = scheduler
            .run_exclusive_gpu(&lease, 9216, true, async { Ok(42) })
            .await;

        assert_eq!(executed.unwrap(), 42);
        assert_eq!(scheduler.current_state().await, VramState::Idle);
    }

    fn lock_path() -> PathBuf {
        std::env::temp_dir().join(format!("ludium-gpu-test-{}.lock", uuid::Uuid::new_v4()))
    }

    #[tokio::test]
    async fn test_lease_is_exclusive_across_schedulers_sharing_a_lock_file() {
        // Two schedulers on one lock file behave like the desktop app and the MCP server
        let path = lock_path();
        let app = GpuScheduler::default_scheduler().with_lock_file(path.clone());
        let mcp = GpuScheduler::default_scheduler().with_lock_file(path.clone());

        let lease = app.try_acquire().unwrap().expect("first lease");
        assert!(app.try_acquire().unwrap().is_none(), "same process");
        assert!(mcp.try_acquire().unwrap().is_none(), "other process");
        drop(lease);
        assert!(mcp.try_acquire().unwrap().is_some());
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn test_llm_inference_refused_while_3d_holds_gpu() {
        let scheduler = GpuScheduler::default_scheduler();
        let _lease = scheduler.try_acquire().unwrap().unwrap();
        let res: Result<u32> = scheduler.execute_llm_inference(async { Ok(1) }).await;
        let err = res.unwrap_err().to_string();
        assert!(err.contains("busy"), "{err}");
    }

    #[tokio::test]
    async fn test_admission_rejection_does_not_run_task() {
        let scheduler = GpuScheduler::default_scheduler();
        scheduler
            .set_simulated_vram(Some(VramMetrics {
                total_mb: 16384,
                used_mb: 12000,
                free_mb: 4384,
                queried_at: Utc::now(),
                is_hardware_reported: true,
            }))
            .await;
        let lease = scheduler.try_acquire().unwrap().unwrap();
        let ran = std::sync::atomic::AtomicBool::new(false);
        let res = scheduler
            .run_exclusive_gpu(&lease, 9216, false, async {
                ran.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            })
            .await;
        assert!(res.unwrap_err().to_string().contains("Not enough free GPU memory"));
        assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(scheduler.current_state().await, VramState::Idle);
    }

    #[tokio::test]
    async fn test_cuda_oom_recovery() {
        let scheduler = GpuScheduler::default_scheduler();
        let llm = MockLLMProvider::default();

        scheduler
            .transition_state(VramState::LlmLoading)
            .await
            .unwrap();
        scheduler
            .transition_state(VramState::LlmActive)
            .await
            .unwrap();

        assert!(scheduler.handle_cuda_oom(&llm, "qwen3.5:9b").await.is_ok());
        assert_eq!(scheduler.current_state().await, VramState::Idle);
    }

    #[tokio::test]
    async fn test_execute_llm_inference_failure_resets_to_idle() {
        let scheduler = GpuScheduler::default_scheduler();
        assert_eq!(scheduler.current_state().await, VramState::Idle);

        let res: Result<()> = scheduler
            .execute_llm_inference(async {
                Err(LudiumError::Provider(
                    "LLM timeout or inference failure".into(),
                ))
            })
            .await;

        assert!(res.is_err());
        // Must be safely reset to Idle, eliminating deadlock risk
        assert_eq!(scheduler.current_state().await, VramState::Idle);
    }
}
