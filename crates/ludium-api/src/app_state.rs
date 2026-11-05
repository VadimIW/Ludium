use crate::providers::{DockerBridge, LLMProvider, OllamaProvider};
use crate::services::{
    context_manager::ContextManager, gpu_scheduler::GpuScheduler, runtime_manager::AIRuntimeManager,
};
use ludium_core::storage::sqlite::SqliteStorage;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub storage: Arc<SqliteStorage>,
    pub docker_bridge: Arc<DockerBridge>,
    pub current_project_id: Arc<RwLock<Option<Uuid>>>,
    pub llm_provider: Arc<dyn LLMProvider>,
    pub gpu_scheduler: Arc<GpuScheduler>,
    pub context_manager: Arc<ContextManager>,
    pub runtime_manager: Arc<AIRuntimeManager>,
    /// Root for project files (generated models, references) and the cross-process GPU lock.
    /// Every Ludium process sharing a database must use the same directory.
    pub data_dir: PathBuf,
}

impl AppState {
    pub fn new(storage: Arc<SqliteStorage>) -> Self {
        Self {
            storage,
            docker_bridge: Arc::new(DockerBridge::default_bridge()),
            current_project_id: Arc::new(RwLock::new(None)),
            llm_provider: Arc::new(OllamaProvider::default_provider()),
            gpu_scheduler: Arc::new(GpuScheduler::default_scheduler()),
            context_manager: Arc::new(ContextManager::default_manager()),
            runtime_manager: Arc::new(AIRuntimeManager::new()),
            data_dir: default_data_dir(),
        }
    }

    pub fn with_docker_bridge(
        storage: Arc<SqliteStorage>,
        docker_bridge: Arc<DockerBridge>,
    ) -> Self {
        Self {
            storage,
            docker_bridge,
            current_project_id: Arc::new(RwLock::new(None)),
            llm_provider: Arc::new(OllamaProvider::default_provider()),
            gpu_scheduler: Arc::new(GpuScheduler::default_scheduler()),
            context_manager: Arc::new(ContextManager::default_manager()),
            runtime_manager: Arc::new(AIRuntimeManager::new()),
            data_dir: default_data_dir(),
        }
    }

    pub fn with_all(
        storage: Arc<SqliteStorage>,
        docker_bridge: Arc<DockerBridge>,
        llm_provider: Arc<dyn LLMProvider>,
        gpu_scheduler: Arc<GpuScheduler>,
        context_manager: Arc<ContextManager>,
        runtime_manager: Arc<AIRuntimeManager>,
    ) -> Self {
        Self {
            storage,
            docker_bridge,
            current_project_id: Arc::new(RwLock::new(None)),
            llm_provider,
            gpu_scheduler,
            context_manager,
            runtime_manager,
            data_dir: default_data_dir(),
        }
    }

    /// Uses `dir` for project files and makes the GPU lock global across processes using it.
    pub fn with_data_dir(mut self, dir: PathBuf) -> Self {
        self.gpu_scheduler = Arc::new(
            GpuScheduler::default_scheduler().with_lock_file(dir.join("gpu.lock")),
        );
        self.data_dir = dir;
        self
    }

    /// Directory holding a project's generated files.
    pub fn project_dir(&self, project_id: Uuid) -> PathBuf {
        self.data_dir.join("projects").join(project_id.to_string())
    }

    pub async fn set_current_project(&self, id: Uuid) {
        let mut current = self.current_project_id.write().await;
        *current = Some(id);
    }

    pub async fn current_project_id(&self) -> Option<Uuid> {
        let current = self.current_project_id.read().await;
        *current
    }
}

/// Fallback used by tests and tools that do not configure a data directory.
fn default_data_dir() -> PathBuf {
    std::env::temp_dir().join("ludium-data")
}
