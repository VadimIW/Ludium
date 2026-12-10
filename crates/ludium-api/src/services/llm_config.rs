//! Turns the saved LLM settings into a provider.
//!
//! Settings keys (written by the desktop Settings page):
//! `llm_provider` (`ollama` | `llamacpp` | `openai`), `llm_base_url`, `llm_model`, `llm_api_key`,
//! `llm_context_size`, `llm_think` (`true`/`false`). Without any of them the app's default
//! provider (local Ollama, active AI profile model) is used.

use crate::AppState;
use crate::providers::{
    LLMProvider, OllamaConfig, OllamaProvider, OpenAiConfig, OpenAiProvider, http_endpoint,
    is_local_service_endpoint, shared_http_client,
};
use crate::services::llm_service::ollama_base_url;
use super::{gpu_runtime, runtime_timing::RuntimeTiming};
use ludium_core::error::LudiumError;
use ludium_core::storage::repository::SettingsRepository;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmKind {
    Ollama,
    /// llama.cpp server, vLLM, LM Studio, OpenAI and other `/v1/chat/completions` APIs
    OpenAiCompatible,
}

#[derive(Clone)]
pub struct ResolvedLlm {
    pub provider: Arc<dyn LLMProvider>,
    pub kind: LlmKind,
    pub model: String,
    /// Runs on this machine's GPU, so it must hold the VRAM lease while generating
    pub uses_local_gpu: bool,
    /// Local OpenAI-compatible servers own their runner and must be stopped at the server.
    pub(crate) unmanaged_local_url: Option<String>,
    /// Context window in tokens (prompt budgets are derived from it)
    pub context_tokens: u32,
    pub label: String,
}

/// Per-request overrides (e.g. from a chat request); `None` keeps the saved setting.
#[derive(Debug, Clone, Default)]
pub struct LlmOverrides {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
}

const KEYS: [&str; 6] = [
    "llm_provider",
    "llm_base_url",
    "llm_model",
    "llm_api_key",
    "llm_context_size",
    "llm_think",
];

pub async fn resolve_llm(state: &AppState) -> ResolvedLlm {
    resolve_llm_with(state, &LlmOverrides::default()).await
}

pub async fn resolve_llm_with(state: &AppState, overrides: &LlmOverrides) -> ResolvedLlm {
    let saved = SettingsRepository::get_all_settings(state.storage.as_ref())
        .await
        .unwrap_or_default();
    let get = |key: &str, ov: &Option<String>| -> Option<String> {
        ov.clone()
            .or_else(|| saved.get(key).cloned())
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };

    let profile = state.runtime_manager.active_profile().await;
    let configured = has_llm_settings(&saved)
        || overrides.provider.is_some()
        || overrides.model.is_some()
        || overrides.base_url.is_some()
        || overrides.api_key.is_some();
    if !configured {
        let provider = if let Some(base) = state.llm_provider.local_ollama_base_url() {
            Arc::new(OllamaProvider::new(OllamaConfig {
                base_url: base.to_owned(),
                default_model: profile.model_id.clone(),
                context_size: profile.context_size,
                ..OllamaConfig::default()
            }))
        } else {
            state.llm_provider.clone()
        };
        return ResolvedLlm {
            provider,
            kind: LlmKind::Ollama,
            model: profile.model_id.clone(),
            uses_local_gpu: true,
            unmanaged_local_url: None,
            context_tokens: profile.context_size,
            label: format!("Ollama ({})", profile.model_id),
        };
    }

    let kind_str = get("llm_provider", &overrides.provider).unwrap_or_else(|| "ollama".into());
    let model = get("llm_model", &overrides.model);
    let base_url = get("llm_base_url", &overrides.base_url);
    let api_key = get("llm_api_key", &overrides.api_key);

    match kind_str.to_lowercase().as_str() {
        "openai" | "llamacpp" | "openai-compatible" => {
            let local = kind_str.eq_ignore_ascii_case("llamacpp");
            let default_base = if local {
                "http://127.0.0.1:8080/v1"
            } else {
                "https://api.openai.com/v1"
            };
            let model = model.unwrap_or_else(|| {
                if local {
                    "default".into()
                } else {
                    "gpt-4o-mini".into()
                }
            });
            let base = base_url.unwrap_or_else(|| default_base.into());
            ResolvedLlm {
                provider: Arc::new(OpenAiProvider::new(OpenAiConfig {
                    base_url: base.clone(),
                    api_key,
                    default_model: model.clone(),
                })),
                kind: LlmKind::OpenAiCompatible,
                uses_local_gpu: local || is_local_service_endpoint(&base),
                unmanaged_local_url: is_local_service_endpoint(&base).then_some(base),
                context_tokens: 128_000,
                label: format!("{} ({model})", if local { "llama.cpp" } else { "OpenAI-compatible" }),
                model,
            }
        }
        _ => {
            let model = model.unwrap_or_else(|| profile.model_id.clone());
            let defaults = OllamaConfig::default();
            let context_size = saved
                .get("llm_context_size")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|v| *v >= 2048)
                .unwrap_or(profile.context_size);
            let think = saved
                .get("llm_think")
                .and_then(|v| v.trim().parse::<bool>().ok())
                .or(defaults.think);
            let base = base_url
                .map(|b| ollama_base_url(&b))
                .unwrap_or_else(|| defaults.base_url.clone());
            ResolvedLlm {
                provider: Arc::new(OllamaProvider::new(OllamaConfig {
                    base_url: base.clone(),
                    default_model: model.clone(),
                    context_size,
                    think,
                    ..defaults
                })),
                kind: LlmKind::Ollama,
                uses_local_gpu: is_local_service_endpoint(&base),
                unmanaged_local_url: None,
                context_tokens: context_size,
                label: format!("Ollama ({model})"),
                model,
            }
        }
    }
}

/// Discovers the model IDs exposed by the explicitly configured LLM service.
///
/// This is used by Settings as a read-only probe; it does not change runtime model selection.
pub async fn discover_models(
    provider: &str,
    base_url: &str,
    api_key: Option<&str>,
) -> ludium_core::error::Result<Vec<String>> {
    let is_ollama = !matches!(
        provider.trim().to_ascii_lowercase().as_str(),
        "openai" | "llamacpp" | "openai-compatible"
    );
    let endpoint = model_catalog_url(provider, base_url)?;
    let client = shared_http_client(Duration::from_secs(5), endpoint.as_str());
    let mut request = client.get(endpoint).timeout(Duration::from_secs(5));
    if !is_ollama {
        if let Some(key) = api_key.map(str::trim).filter(|key| !key.is_empty()) {
            request = request.bearer_auth(key);
        }
    }

    let response = request
        .send()
        .await
        .map_err(|_| LudiumError::Provider("Could not reach the configured LLM service".into()))?;
    let status = response.status();
    if !status.is_success() {
        return Err(LudiumError::Provider(format!(
            "Model catalog request failed with HTTP {status}"
        )));
    }

    let catalog = response.json::<serde_json::Value>().await.map_err(|_| {
        LudiumError::Provider("The LLM service returned an invalid model catalog".into())
    })?;
    parse_model_catalog(&catalog, is_ollama)
}

fn model_catalog_url(
    provider: &str,
    configured_base: &str,
) -> ludium_core::error::Result<reqwest::Url> {
    let provider = provider.trim().to_ascii_lowercase();
    let is_ollama = !matches!(
        provider.as_str(),
        "openai" | "llamacpp" | "openai-compatible"
    );
    let configured_base = configured_base.trim();

    let base = if is_ollama {
        if configured_base.is_empty() {
            OllamaConfig::default().base_url
        } else {
            ollama_base_url(configured_base)
        }
    } else if configured_base.is_empty() {
        if provider == "llamacpp" {
            "http://127.0.0.1:8080/v1".to_string()
        } else {
            "https://api.openai.com/v1".to_string()
        }
    } else {
        let trimmed = configured_base.trim_end_matches('/');
        trimmed
            .strip_suffix("/chat/completions")
            .unwrap_or(trimmed)
            .to_string()
    };

    let path = if is_ollama { "/api/tags" } else { "/models" };
    let catalog_url = format!("{}{path}", base.trim_end_matches('/'));
    http_endpoint(&catalog_url).map_err(|_| {
        LudiumError::ValidationError(
            "The configured LLM URL must be an HTTP(S) URL with a host and without credentials, query, or fragment".into(),
        )
    })
}

fn parse_model_catalog(
    catalog: &serde_json::Value,
    is_ollama: bool,
) -> ludium_core::error::Result<Vec<String>> {
    let key = if is_ollama { "models" } else { "data" };
    let entries = catalog
        .get(key)
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            LudiumError::Provider("The LLM service returned an invalid model catalog".into())
        })?;

    let mut models = BTreeSet::new();
    for entry in entries {
        let model = if is_ollama {
            entry
                .get("name")
                .and_then(serde_json::Value::as_str)
                .or_else(|| entry.get("model").and_then(serde_json::Value::as_str))
        } else {
            entry.get("id").and_then(serde_json::Value::as_str)
        }
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .ok_or_else(|| {
            LudiumError::Provider("The LLM service returned an invalid model catalog".into())
        })?;
        models.insert(model.to_string());
    }

    Ok(models.into_iter().collect())
}

fn has_llm_settings(saved: &HashMap<String, String>) -> bool {
    KEYS.iter()
        .any(|k| saved.get(*k).is_some_and(|v| !v.trim().is_empty()))
}

/// Runs an LLM call, holding the GPU lease when the model runs on this machine's GPU
/// (fails fast with "GPU busy" while a 3D generation owns it).
pub async fn run_llm<F, R>(state: &AppState, llm: &ResolvedLlm, action: F) -> ludium_core::error::Result<R>
where
    F: std::future::Future<Output = ludium_core::error::Result<R>>,
{
    let timing = RuntimeTiming::new(Uuid::new_v4(), "llm");
    timing.detail("model", llm.model.clone());
    timing.detail("backend", format!("{:?}", llm.kind));
    timing.detail("context_tokens", llm.context_tokens.to_string());
    let outcome = timing.scope(async {
        if llm.uses_local_gpu {
            state.gpu_scheduler.execute_llm_inference(async {
                gpu_runtime::activate_llm(state, llm).await?;
                action.await
            }).await
        } else {
            action.await
        }
    }).await;
    timing.finish(&state.data_dir, if outcome.is_ok() { "ready" } else { "failed" }).await;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::storage::sqlite::SqliteStorage;

    #[test]
    fn model_catalog_urls_follow_provider_defaults_and_paths() {
        assert_eq!(
            model_catalog_url("ollama", "http://localhost:11434/api/chat/")
                .unwrap()
                .as_str(),
            "http://localhost:11434/api/tags"
        );
        assert_eq!(
            model_catalog_url("openai", "https://example.com/v1/custom")
                .unwrap()
                .as_str(),
            "https://example.com/v1/custom/models"
        );
        assert_eq!(
            model_catalog_url(
                "openai-compatible",
                "https://example.com/v1/custom/chat/completions"
            )
            .unwrap()
            .as_str(),
            "https://example.com/v1/custom/models"
        );
        assert_eq!(
            model_catalog_url("llamacpp", "").unwrap().as_str(),
            "http://127.0.0.1:8080/v1/models"
        );
    }

    #[test]
    fn model_catalog_urls_reject_unsafe_or_non_http_urls() {
        for invalid in [
            "file:///models",
            "https://user:password@example.com/v1",
            "https://example.com/v1?token=secret",
            "https://example.com/v1#fragment",
        ] {
            assert!(
                model_catalog_url("openai", invalid).is_err(),
                "accepted {invalid}"
            );
        }
    }

    #[test]
    fn parses_and_sorts_provider_catalogs_and_accepts_empty_catalogs() {
        let ollama = serde_json::json!({
            "models": [
                { "name": "z-model" },
                { "model": "a-model" },
                { "name": "z-model" }
            ]
        });
        assert_eq!(
            parse_model_catalog(&ollama, true).unwrap(),
            vec!["a-model", "z-model"]
        );

        let openai = serde_json::json!({
            "data": [{ "id": "model-b" }, { "id": "model-a" }, { "id": "model-a" }]
        });
        assert_eq!(
            parse_model_catalog(&openai, false).unwrap(),
            vec!["model-a", "model-b"]
        );
        assert!(
            parse_model_catalog(&serde_json::json!({ "data": [] }), false)
                .unwrap()
                .is_empty()
        );
        assert!(
            parse_model_catalog(&serde_json::json!({ "models": [] }), true)
                .unwrap()
                .is_empty()
        );
        assert!(parse_model_catalog(&serde_json::json!({ "data": {} }), false).is_err());
    }

    #[test]
    fn test_loopback_detection() {
        assert!(is_local_service_endpoint("http://localhost:11434"));
        assert!(is_local_service_endpoint("http://127.0.0.1:8080/v1"));
        assert!(is_local_service_endpoint("http://[::1]:11434"));
        assert!(!is_local_service_endpoint("https://api.openai.com/v1"));
        assert!(!is_local_service_endpoint("http://192.168.1.20:11434"));
    }

    #[tokio::test]
    async fn test_settings_select_provider() {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let default = resolve_llm(&state).await;
        assert_eq!(default.kind, LlmKind::Ollama);
        assert_eq!(default.model, "qwen3.5:9b");

        for (k, v) in [
            ("llm_provider", "ollama"),
            ("llm_base_url", "http://localhost:11435/api/chat"),
            ("llm_model", "gemma3:12b"),
        ] {
            SettingsRepository::set_setting(state.storage.as_ref(), k, v).await.unwrap();
        }
        let ollama = resolve_llm(&state).await;
        assert_eq!(ollama.kind, LlmKind::Ollama);
        assert_eq!(ollama.model, "gemma3:12b");
        assert!(ollama.uses_local_gpu);

        SettingsRepository::set_setting(state.storage.as_ref(), "llm_provider", "openai").await.unwrap();
        SettingsRepository::set_setting(state.storage.as_ref(), "llm_base_url", "https://api.example.com/v1").await.unwrap();
        let cloud = resolve_llm(&state).await;
        assert_eq!(cloud.kind, LlmKind::OpenAiCompatible);
        assert!(!cloud.uses_local_gpu);

        let overridden = resolve_llm_with(
            &state,
            &LlmOverrides {
                provider: Some("ollama".into()),
                ..Default::default()
            },
        )
        .await;
        assert_eq!(overridden.kind, LlmKind::Ollama);
    }
}
