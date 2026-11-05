//! Turns the saved LLM settings into a provider.
//!
//! Settings keys (written by the desktop Settings page):
//! `llm_provider` (`ollama` | `llamacpp` | `openai`), `llm_base_url`, `llm_model`, `llm_api_key`,
//! `llm_context_size`, `llm_think` (`true`/`false`). Without any of them the app's default
//! provider (local Ollama, active AI profile model) is used.

use crate::AppState;
use crate::providers::{LLMProvider, OllamaConfig, OllamaProvider, OpenAiConfig, OpenAiProvider};
use crate::services::llm_service::ollama_base_url;
use ludium_core::storage::repository::SettingsRepository;
use std::collections::HashMap;
use std::sync::Arc;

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
        return ResolvedLlm {
            provider: state.llm_provider.clone(),
            kind: LlmKind::Ollama,
            model: profile.model_id.clone(),
            uses_local_gpu: true,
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
                uses_local_gpu: local || is_loopback(&base),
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
                uses_local_gpu: is_loopback(&base),
                context_tokens: context_size,
                label: format!("Ollama ({model})"),
                model,
            }
        }
    }
}

fn has_llm_settings(saved: &HashMap<String, String>) -> bool {
    KEYS.iter()
        .any(|k| saved.get(*k).is_some_and(|v| !v.trim().is_empty()))
}

fn is_loopback(url: &str) -> bool {
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or(url)
        .split(['/', ':'])
        .next()
        .unwrap_or("");
    matches!(host, "localhost" | "0.0.0.0" | "host.docker.internal")
        || host.starts_with("127.")
        || url.contains("://[::1]")
}

/// Runs an LLM call, holding the GPU lease when the model runs on this machine's GPU
/// (fails fast with "GPU busy" while a 3D generation owns it).
pub async fn run_llm<F, R>(state: &AppState, llm: &ResolvedLlm, action: F) -> ludium_core::error::Result<R>
where
    F: std::future::Future<Output = ludium_core::error::Result<R>>,
{
    if llm.uses_local_gpu {
        state.gpu_scheduler.execute_llm_inference(action).await
    } else {
        action.await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_core::storage::sqlite::SqliteStorage;

    #[test]
    fn test_loopback_detection() {
        assert!(is_loopback("http://localhost:11434"));
        assert!(is_loopback("http://127.0.0.1:8080/v1"));
        assert!(is_loopback("http://[::1]:11434"));
        assert!(!is_loopback("https://api.openai.com/v1"));
        assert!(!is_loopback("http://192.168.1.20:11434"));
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
