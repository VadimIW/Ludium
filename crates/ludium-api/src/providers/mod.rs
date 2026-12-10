pub mod docker_bridge;
pub mod llm_provider;
pub mod traits;

pub use docker_bridge::{
    DockerBridge, DockerBridgeConfig, GeometryProvider, ImageGenProvider, ImageGenerateRequest,
    Sf3dProvider,
};
pub use llm_provider::{
    ChatMessage, ChatRequest, ChatResponse, ContextUsage, GenerateRequest, GenerateResponse,
    LLMMemoryUsage, LLMProvider, LLMStatus, MockLLMProvider, ModelStatus, OllamaConfig,
    OllamaProvider, OpenAiConfig, OpenAiProvider, StreamChunk, StructuredOutputRequest, ToolCall,
    ToolSpec,
};
pub use traits::{GenerationProvider, WorkerHealth, WorkerJobResponse, WorkerType};

use ludium_core::error::{LudiumError, Result};
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

pub fn http_endpoint(raw: &str) -> Result<reqwest::Url> {
    let invalid = || LudiumError::ValidationError(
        "Enter an HTTP or HTTPS service URL without credentials, a query, or a fragment".into(),
    );
    let url = reqwest::Url::parse(raw.trim()).map_err(|_| invalid())?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid());
    }
    Ok(url)
}

pub(crate) fn is_local_service_endpoint(endpoint: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(endpoint.trim()) else {
        return false;
    };
    url.host_str().is_some_and(|host| {
        matches!(host, "localhost" | "localhost." | "host.docker.internal" | "host.docker.internal.")
            || host
                .trim_matches(['[', ']'])
                .parse::<IpAddr>()
                .is_ok_and(|ip| {
                    let ip = ip.to_canonical();
                    ip.is_loopback() || ip.is_unspecified()
                })
    })
}

/// Reuse connection pools for services with the same timeout and proxy policy.
///
/// Loopback workers and LLMs must stay reachable when the desktop inherits a system proxy.
pub(crate) fn shared_http_client(timeout: Duration, endpoint: &str) -> reqwest::Client {
    static CLIENTS: LazyLock<Mutex<HashMap<(Duration, bool), reqwest::Client>>> =
        LazyLock::new(Default::default);
    let direct = is_local_service_endpoint(endpoint);
    let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    clients
        .entry((timeout, direct))
        .or_insert_with(|| {
            let builder = reqwest::Client::builder().timeout(timeout);
            let builder = if direct { builder.no_proxy() } else { builder };
            builder.build().unwrap_or_default()
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_bypass_is_limited_to_local_runtime_hosts() {
        for endpoint in [
            "http://localhost:11434",
            "http://localhost./v1",
            "http://127.0.0.2:8005",
            "http://[::1]:8001",
            "http://[::ffff:127.0.0.1]:8001",
            "http://0.0.0.0:8001",
            "http://host.docker.internal:11434",
        ] {
            assert!(is_local_service_endpoint(endpoint), "{endpoint}");
        }
        for endpoint in [
            "http://localhost.example.com/",
            "http://127.0.0.1.example.com/",
            "https://api.openai.com/v1",
            "http://192.168.1.5:8005",
            "/invalid",
        ] {
            assert!(!is_local_service_endpoint(endpoint), "{endpoint}");
        }
    }
}
