pub mod docker_bridge;
pub mod llm_provider;
pub mod traits;

pub use docker_bridge::{
    DockerBridge, DockerBridgeConfig, ImageGenProvider, ImageGenerateRequest, Sf3dProvider,
    TrellisGenerateTextRequest, TrellisProvider,
};
pub use llm_provider::{
    ChatMessage, ChatRequest, ChatResponse, ContextUsage, GenerateRequest, GenerateResponse,
    LLMMemoryUsage, LLMProvider, LLMStatus, MockLLMProvider, ModelStatus, OllamaConfig,
    OllamaProvider, OpenAiConfig, OpenAiProvider, StreamChunk, StructuredOutputRequest, ToolCall,
    ToolSpec,
};
pub use traits::{GenerationProvider, WorkerHealth, WorkerJobResponse, WorkerType};

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

/// Returns the process-wide HTTP client for `timeout`.
///
/// A `reqwest::Client` owns a connection pool and its TLS setup, so building one per request
/// (as every chat, plan and health check used to) pays for client construction and a fresh
/// TCP/TLS handshake each time. Sharing one per timeout keeps connections alive between calls;
/// cloning a client is just a reference-count increment.
pub(crate) fn shared_http_client(timeout: Duration) -> reqwest::Client {
    static CLIENTS: LazyLock<Mutex<HashMap<Duration, reqwest::Client>>> =
        LazyLock::new(Default::default);
    let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    clients
        .entry(timeout)
        .or_insert_with(|| {
            reqwest::Client::builder()
                .timeout(timeout)
                .build()
                .unwrap_or_default()
        })
        .clone()
}
