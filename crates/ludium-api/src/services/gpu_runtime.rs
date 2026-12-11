use super::llm_config::{ResolvedLlm, resolve_llm};
use super::runtime_timing::{RuntimeTiming, record_elapsed};
use crate::AppState;
use crate::providers::{
    DockerBridge, DockerBridgeConfig, LLMProvider, OllamaConfig, OllamaProvider, WorkerType,
    http_endpoint, is_local_service_endpoint, shared_http_client,
};
use ludium_core::error::{LudiumError, Result};
use ludium_core::storage::repository::SettingsRepository;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::time::{Duration, Instant};

const OWNER_KEY: &str = "_gpu_runtime_owner";

/// Shared by Desktop and MCP. Update this record only while holding their GPU lease.
/// It also identifies the exact runtime to stop after cancellation or an app crash.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RuntimeOwner {
    Ollama {
        endpoint: String,
        model: String,
    },
    ExternalLlm {
        endpoint: String,
        model: String,
    },
    Worker {
        endpoint: String,
        worker: WorkerType,
    },
}

pub(crate) async fn activate_llm(state: &AppState, llm: &ResolvedLlm) -> Result<()> {
    let owner = if let Some(base) = llm.provider.local_ollama_base_url() {
        Some(RuntimeOwner::Ollama {
            endpoint: endpoint(base)?,
            model: llm.model.clone(),
        })
    } else if let Some(base) = &llm.unmanaged_local_url {
        Some(RuntimeOwner::ExternalLlm {
            endpoint: endpoint(base)?,
            model: llm.model.clone(),
        })
    } else {
        None
    };
    switch(state, owner.as_ref()).await?;
    Ok(())
}

/// Switch to a generation mode. Before the first managed switch, discover any configured
/// Ollama model left loaded by a previous version of Ludium.
pub(crate) async fn prepare_generation(state: &AppState) -> Result<bool> {
    if let Some(released_previous) = switch(state, None).await? {
        return Ok(released_previous);
    }
    let llm = resolve_llm(state).await;
    let was_resident = if let Some(base) = llm.provider.local_ollama_base_url() {
        match llm.provider.model_residency(&llm.model).await {
            Ok(Some(resident)) => resident,
            Ok(None) => {
                return Err(LudiumError::Provider(
                    "Ollama did not confirm model residency".into(),
                ));
            }
            Err(error) => {
                if !server_stopped(base).await {
                    return Err(error);
                }
                false
            }
        }
    } else {
        false
    };
    if was_resident {
        let started = Instant::now();
        let cfg = state.gpu_scheduler.config().await;
        let result = stop_ollama(llm.provider.as_ref(), &llm.model, &cfg).await;
        record_elapsed("previous_model_unload", started);
        result?;
    }
    write_owner(state, None).await?;
    Ok(was_resident)
}

/// Explicit switch from the runtime settings screen. The next worker loads on demand.
pub async fn stop_local_runtime(state: &AppState) -> Result<()> {
    let timing = RuntimeTiming::new(uuid::Uuid::new_v4(), "switch_to_generation");
    let outcome = timing
        .scope(async {
            let start = Instant::now();
            let lease = state.gpu_scheduler.try_acquire()?;
            record_elapsed("gpu_wait", start);
            let _lease = lease.ok_or_else(|| {
                LudiumError::Provider(
                    "The GPU is busy; try again when the current job finishes".into(),
                )
            })?;
            prepare_generation(state).await?;
            state.gpu_scheduler.force_reset_to_idle().await;
            Ok(())
        })
        .await;
    timing
        .finish(
            &state.data_dir,
            if outcome.is_ok() { "ready" } else { "failed" },
        )
        .await;
    outcome
}

/// Keep the endpoint durable from submission until that worker confirms it is idle.
pub(crate) async fn run_worker<T, E>(
    state: &AppState,
    worker: WorkerType,
    action: impl Future<Output = std::result::Result<T, E>>,
) -> std::result::Result<T, E>
where
    E: From<LudiumError>,
{
    let owner = RuntimeOwner::Worker {
        endpoint: endpoint(state.docker_bridge.base_url(worker))?,
        worker,
    };
    switch(state, Some(&owner)).await?;
    let result = action.await;

    let started = Instant::now();
    let stopped = release(state, &owner).await;
    record_elapsed("worker_release", started);
    match stopped {
        Ok(()) => write_owner(state, None).await?,
        Err(error) => {
            // A valid result can still be saved. The next mode must retry this release.
            if let Some(timing) = RuntimeTiming::current() {
                timing.detail("worker_release_status", "unconfirmed");
            }
            tracing::warn!("Worker release will be retried before the next GPU job: {error}");
        }
    }
    result
}

/// None denotes the first switch. Otherwise report whether a runtime was stopped.
async fn switch(state: &AppState, next: Option<&RuntimeOwner>) -> Result<Option<bool>> {
    let saved = SettingsRepository::get_setting(state.storage.as_ref(), OWNER_KEY).await?;
    let previous: Option<RuntimeOwner> = match saved.as_deref() {
        Some(json) => serde_json::from_str(json).map_err(|error| {
            LudiumError::InvalidState(format!("Cannot read the last local GPU runtime: {error}"))
        })?,
        None => None,
    };
    // Consecutive requests to the same LLM can use the runner already in memory.
    if saved.is_some()
        && previous.as_ref() == next
        && !matches!(next, Some(RuntimeOwner::Worker { .. }))
    {
        return Ok(Some(false));
    }
    if let Some(previous) = &previous {
        let started = Instant::now();
        let result = release(state, previous).await;
        record_elapsed("previous_model_unload", started);
        result?;
    }
    if saved.is_some() || next.is_some() {
        write_owner(state, next).await?;
    }
    Ok(saved.map(|_| previous.is_some()))
}

async fn write_owner(state: &AppState, owner: Option<&RuntimeOwner>) -> Result<()> {
    let value = serde_json::to_string(&owner)
        .map_err(|error| LudiumError::InvalidState(error.to_string()))?;
    SettingsRepository::set_setting(state.storage.as_ref(), OWNER_KEY, &value).await
}

fn endpoint(raw: &str) -> Result<String> {
    Ok(http_endpoint(raw)?
        .as_str()
        .trim_end_matches('/')
        .to_owned())
}

async fn release(state: &AppState, owner: &RuntimeOwner) -> Result<()> {
    let cfg = state.gpu_scheduler.config().await;
    match owner {
        RuntimeOwner::Ollama { endpoint, model } => {
            let provider = OllamaProvider::new(OllamaConfig {
                base_url: endpoint.clone(),
                default_model: model.clone(),
                ..OllamaConfig::default()
            });
            if provider.local_ollama_base_url().is_none() {
                return Err(LudiumError::InvalidState(
                    "The previous Ollama endpoint is not local".into(),
                ));
            }
            stop_ollama(&provider, model, &cfg).await
        }
        // A worker on another machine does not hold memory on this GPU.
        RuntimeOwner::Worker { endpoint, .. } if !is_local_service_endpoint(endpoint) => Ok(()),
        RuntimeOwner::Worker { endpoint, worker } => {
            let mut bridge = DockerBridgeConfig::default();
            match worker {
                WorkerType::ImageGen => bridge.image_gen_url = endpoint.clone(),
                WorkerType::Geometry => bridge.geometry_url = endpoint.clone(),
                WorkerType::StableFast3D => bridge.sf3d_url = endpoint.clone(),
            }
            let bridge = DockerBridge::new(bridge);
            let result = wait_for_stop(&cfg, "generation worker", || {
                bridge.worker_unloaded(*worker)
            })
            .await;
            if result.is_err() && server_stopped(endpoint).await {
                return Ok(());
            }
            result
        }
        RuntimeOwner::ExternalLlm { endpoint, model } => {
            if server_stopped(endpoint).await {
                Ok(())
            } else {
                Err(LudiumError::Provider(format!(
                    "Stop the externally managed local LLM server for '{model}' before starting another GPU mode"
                )))
            }
        }
    }
}

async fn stop_ollama(
    provider: &dyn LLMProvider,
    model: &str,
    cfg: &super::gpu_scheduler::GpuSchedulerConfig,
) -> Result<()> {
    match provider.model_residency(model).await {
        Ok(Some(false)) => return Ok(()),
        Ok(Some(true)) => {}
        Ok(None) => {
            return Err(LudiumError::Provider(
                "Ollama did not confirm model residency".into(),
            ));
        }
        Err(error) => {
            if let Some(base) = provider.local_ollama_base_url()
                && server_stopped(base).await
            {
                return Ok(());
            }
            return Err(error);
        }
    }
    provider.unload_model(model).await?;
    wait_for_stop(cfg, "Ollama model", || async {
        Ok(provider.model_residency(model).await? == Some(false))
    })
    .await
}

async fn wait_for_stop<F, Fut>(
    cfg: &super::gpu_scheduler::GpuSchedulerConfig,
    runtime: &str,
    mut stopped: F,
) -> Result<()>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<bool>>,
{
    tokio::time::timeout(Duration::from_secs(cfg.release_timeout_secs), async {
        while !stopped().await? {
            tokio::time::sleep(Duration::from_millis(cfg.poll_interval_ms)).await;
        }
        Ok(())
    })
    .await
    .map_err(|_| {
        LudiumError::Provider(format!(
            "The {runtime} did not confirm unloading before the timeout"
        ))
    })?
}

/// True when nothing answers HTTP at `base`: the connection cannot be made, or it is closed
/// before any response (a port proxy whose container is gone). A slow but live server is not.
async fn server_stopped(base: &str) -> bool {
    let Ok(url) = http_endpoint(base) else {
        return false;
    };
    // Windows retries a refused loopback connection for about two seconds before failing.
    let Err(error) = shared_http_client(Duration::from_secs(5), url.as_str())
        .get(url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
    else {
        return false;
    };
    if error.is_connect() && !error.is_timeout() {
        return true;
    }
    let mut cause: &(dyn std::error::Error + 'static) = &error;
    while let Some(source) = cause.source() {
        if source.downcast_ref::<std::io::Error>().is_some_and(|io| {
            use std::io::ErrorKind::*;
            matches!(io.kind(), ConnectionRefused | ConnectionReset | ConnectionAborted | NotConnected)
        }) {
            return true;
        }
        cause = source;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::fake_route_server;
    use ludium_core::storage::sqlite::SqliteStorage;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[tokio::test]
    async fn switch_stops_previous_ollama_model_even_when_only_in_ram() {
        let checks = Arc::new(AtomicUsize::new(0));
        let unloads = Arc::new(AtomicUsize::new(0));
        let endpoint = fake_route_server(Arc::new({
            let (checks, unloads) = (checks.clone(), unloads.clone());
            move |request| {
                let body = if request.starts_with("GET /api/ps ") {
                    match checks.fetch_add(1, Ordering::SeqCst) {
                        0 | 1 => r#"{"models":[{"name":"old-model:latest","size_vram":0}]}"#,
                        _ => r#"{"models":[]}"#,
                    }
                } else {
                    assert!(request.starts_with("POST /api/generate "), "{request}");
                    assert!(request.contains(r#""model":"old-model""#), "{request}");
                    assert!(request.contains(r#""keep_alive":0"#), "{request}");
                    unloads.fetch_add(1, Ordering::SeqCst);
                    r#"{"done":true,"done_reason":"unload"}"#
                };
                (200, "application/json", body.as_bytes().to_vec())
            }
        }))
        .await;
        let storage = Arc::new(SqliteStorage::new(":memory:").await.unwrap());
        let writer = AppState::new(storage.clone());
        let reader = AppState::new(storage);
        {
            let _lease = writer.gpu_scheduler.try_acquire().unwrap().unwrap();
            write_owner(
                &writer,
                Some(&RuntimeOwner::Ollama {
                    endpoint,
                    model: "old-model".into(),
                }),
            )
            .await
            .unwrap();
        }
        SettingsRepository::set_setting(reader.storage.as_ref(), "llm_model", "new-model")
            .await
            .unwrap();
        let _lease = reader.gpu_scheduler.try_acquire().unwrap().unwrap();
        assert!(prepare_generation(&reader).await.unwrap());
        assert!(!prepare_generation(&reader).await.unwrap());
        assert_eq!(checks.load(Ordering::SeqCst), 3);
        assert_eq!(unloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unreachable_remote_worker_does_not_block_the_next_mode() {
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()));
        let _lease = state.gpu_scheduler.try_acquire().unwrap().unwrap();
        // TEST-NET-1 is never routed, so a network request would only time out.
        let remote = RuntimeOwner::Worker {
            endpoint: "http://192.0.2.1:8001".into(),
            worker: WorkerType::Geometry,
        };
        write_owner(&state, Some(&remote)).await.unwrap();
        let started = Instant::now();
        assert!(prepare_generation(&state).await.unwrap());
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn stopped_local_worker_does_not_block_the_next_mode() {
        // Reserve the port without listening. Parallel fake servers cannot reuse it,
        // and the production probe still observes an actual connection refusal.
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let endpoint = format!("http://{}", socket.local_addr().unwrap());
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()));
        let _lease = state.gpu_scheduler.try_acquire().unwrap().unwrap();
        let owner = RuntimeOwner::Worker { endpoint, worker: WorkerType::ImageGen };
        write_owner(&state, Some(&owner)).await.unwrap();
        assert!(prepare_generation(&state).await.unwrap());
    }

    #[tokio::test]
    async fn switch_waits_for_generation_process_to_exit() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let endpoint = fake_route_server(Arc::new({
            let attempts = attempts.clone();
            move |request| {
                assert!(request.starts_with("POST /model/unload "), "{request}");
                if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                    (409, "application/json", b"{}".to_vec())
                } else {
                    (
                        200,
                        "application/json",
                        br#"{"model_loaded":false}"#.to_vec(),
                    )
                }
            }
        }))
        .await;
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()));
        let _lease = state.gpu_scheduler.try_acquire().unwrap().unwrap();
        write_owner(
            &state,
            Some(&RuntimeOwner::Worker {
                endpoint,
                worker: WorkerType::ImageGen,
            }),
        )
        .await
        .unwrap();
        assert!(prepare_generation(&state).await.unwrap());
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }
}
