use crate::AppState;
use crate::providers::{ChatMessage, ChatRequest};
#[cfg(test)]
use crate::providers::{OllamaConfig, OllamaProvider};
use crate::services::context_manager::ContextManager;
use crate::services::{llm_config, project_context};
use chrono::Utc;
use ludium_core::{
    domain::conversation::{ConversationMessage, MessageRole},
    error::{LudiumError, Result},
    storage::repository::{ConversationRepository, GddRepository, ProjectRepository},
};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GddProposal {
    pub section_title: String,
    pub content: String,
    pub status: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatAiRequest {
    pub project_id: Uuid,
    pub message: String,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatAiResponse {
    pub user_message: ConversationMessage,
    pub assistant_message: ConversationMessage,
    pub proposals: Vec<GddProposal>,
    pub provider_used: String,
}

/// Normalizes Ollama endpoint URL, returning (url, is_generate_endpoint)
pub fn normalize_ollama_url(base: Option<&str>) -> (String, bool) {
    let raw = base.unwrap_or("http://127.0.0.1:11434");
    let trimmed = raw.trim_end_matches('/');
    if trimmed.ends_with("/api/generate") {
        (trimmed.to_string(), true)
    } else if trimmed.ends_with("/api/chat") {
        (trimmed.to_string(), false)
    } else {
        (format!("{}/api/chat", trimmed), false)
    }
}

/// Normalizes OpenAI endpoint URL
pub fn normalize_openai_url(base: Option<&str>) -> String {
    let raw = base.unwrap_or("https://api.openai.com/v1");
    let trimmed = raw.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{}/chat/completions", trimmed)
    }
}

/// Parses structured GDD proposals from LLM text
pub fn extract_proposals(text: &str) -> Vec<GddProposal> {
    let mut proposals = Vec::new();

    // 1. Search for markdown code blocks (```json, ```JSON, or generic ```)
    let mut search_idx = 0;

    while let Some(start) = text[search_idx..].find("```") {
        let block_start = search_idx + start + 3;
        // Skip optional language tag (e.g. 'json', 'JSON') and newline
        let content_start = if let Some(newline_offset) = text[block_start..].find('\n') {
            block_start + newline_offset + 1
        } else {
            block_start
        };

        if let Some(end) = text[content_start..].find("```") {
            let json_str = text[content_start..content_start + end].trim();
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str)
                && let Some(props) = parsed.get("proposals").and_then(|v| v.as_array())
            {
                for p in props {
                    if let (Some(title), Some(content)) = (
                        p.get("section_title").and_then(|v| v.as_str()),
                        p.get("content").and_then(|v| v.as_str()),
                    ) {
                        proposals.push(GddProposal {
                            section_title: title.to_string(),
                            content: content.to_string(),
                            status: p
                                .get("status")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string()),
                            reason: p
                                .get("reason")
                                .and_then(|v| v.as_str())
                                .unwrap_or("AI Game Design recommendation")
                                .to_string(),
                        });
                    }
                }
            }
            search_idx = content_start + end + 3;
        } else {
            break;
        }
    }

    // 2. Fallback: direct JSON check if text itself contains "proposals" within { ... }
    if proposals.is_empty()
        && let Some(prop_idx) = text.find("\"proposals\"")
        && let Some(first_brace) = text[..prop_idx].rfind('{')
    {
        let parsed_val = serde_json::Deserializer::from_str(&text[first_brace..])
            .into_iter::<serde_json::Value>()
            .next()
            .and_then(|r| r.ok())
            .or_else(|| {
                let last_offset = text[prop_idx..].rfind('}')?;
                let last_brace = prop_idx + last_offset;
                serde_json::from_str::<serde_json::Value>(&text[first_brace..=last_brace]).ok()
            });

        if let Some(parsed) = parsed_val
            && let Some(props) = parsed.get("proposals").and_then(|v| v.as_array())
        {
            for p in props {
                if let (Some(title), Some(content)) = (
                    p.get("section_title").and_then(|v| v.as_str()),
                    p.get("content").and_then(|v| v.as_str()),
                ) {
                    proposals.push(GddProposal {
                        section_title: title.to_string(),
                        content: content.to_string(),
                        status: p
                            .get("status")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string()),
                        reason: p
                            .get("reason")
                            .and_then(|v| v.as_str())
                            .unwrap_or("AI Game Design recommendation")
                            .to_string(),
                    });
                }
            }
        }
    }

    proposals
}

/// Strips an optional `/api/chat` or `/api/generate` suffix so the URL can be used as
/// `OllamaConfig::base_url` (the provider appends the endpoint path itself).
pub fn ollama_base_url(base: &str) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/api/chat")
        .or_else(|| trimmed.strip_suffix("/api/generate"))
        .unwrap_or(trimmed)
        .to_string()
}

/// Instructions for the design assistant (PRD 5: AI interview, PRD 7: AI critic).
const DESIGNER_INSTRUCTIONS: &str = "\
You are Ludium AI, the lead game designer working with the user on the project described below. \
Always reply in the language the user writes in.

How you work:
- Interview: find the most important parts of the design that are still undefined (genre, player fantasy, \
core loop, secondary loops, progression, world, mechanics, characters, enemies, economy, crafting, combat, \
resources, quests, narrative, level structure, UI, controls, multiplayer, game states, win/lose conditions) \
and ask at most two focused questions per reply. Never ask about everything at once.
- Critic: do not simply agree. Point out mechanics that are not worked out, mechanics that conflict, \
entities that appear in the design but are never used, new assets a mechanic would require, and ideas \
that greatly increase production scope. Never estimate effort in person-hours.
- Facts: rely only on the project context and the conversation. Say clearly when something is not defined yet.
- Design document updates: once the user has agreed on something concrete, propose it in a fenced json block:
```json
{\"proposals\": [{\"section_title\": \"Core Loop\", \"content\": \"...\", \"status\": \"InProgress\", \"reason\": \"...\"}]}
```
  Use an existing section title exactly as written in the context; the content is appended to that section, \
so write only the new material, self-contained. Use a new title only for a genuinely new topic.";

/// Primary LLM chat entrypoint (no token callback).
pub async fn chat_ai(state: &AppState, req: ChatAiRequest) -> Result<ChatAiResponse> {
    chat_ai_streaming(state, req, None).await
}

/// Chat with the project's design assistant. `on_token` receives answer text as it is generated.
///
/// Returns an error when the LLM gives no answer; nothing is persisted in that case so a retry
/// does not leave orphaned user messages in the conversation.
pub async fn chat_ai_streaming(
    state: &AppState,
    req: ChatAiRequest,
    on_token: Option<&(dyn Fn(&str) + Send + Sync)>,
) -> Result<ChatAiResponse> {
    let llm = llm_config::resolve_llm_with(
        state,
        &llm_config::LlmOverrides {
            provider: req.provider.clone(),
            model: req.model.clone(),
            base_url: req.base_url.clone(),
            api_key: req.api_key.clone(),
        },
    )
    .await;

    // Half of the context window for the project, a fifth for the conversation, the rest
    // for the question and the answer
    let context_budget = llm.context_tokens / 2;
    let history_budget = llm.context_tokens / 5;
    let project_context = project_context::build(state, req.project_id, context_budget).await?;
    let system = format!("{DESIGNER_INSTRUCTIONS}\n\n# Project context\n\n{project_context}");

    let past_messages =
        ConversationRepository::list_recent(state.storage.as_ref(), req.project_id, 40)
            .await
            .unwrap_or_default();
    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut used = 0u32;
    // Keep the most recent turns that fit the history budget
    for m in past_messages.iter().rev() {
        let tokens = ContextManager::estimate_tokens(&m.content);
        if used + tokens > history_budget {
            break;
        }
        used += tokens;
        messages.push(ChatMessage {
            role: match m.role {
                MessageRole::User => "user",
                MessageRole::Assistant => "assistant",
                MessageRole::System => "system",
            }
            .into(),
            content: m.content.clone(),
        });
    }
    messages.reverse();
    messages.push(ChatMessage {
        role: "user".into(),
        content: req.message.clone(),
    });

    let chat_req = ChatRequest {
        messages,
        system: Some(system),
        temperature: Some(0.7),
        max_tokens: None,
    };

    let provider = llm.provider.clone();
    let answer = llm_config::run_llm(state, &llm, async {
        let mut rx = provider.chat_stream(&chat_req).await?;
        let mut text = String::new();
        while let Some(chunk) = rx.recv().await {
            let chunk = chunk?;
            if !chunk.delta.is_empty() {
                if let Some(cb) = on_token {
                    cb(&chunk.delta);
                }
                text.push_str(&chunk.delta);
            }
            if chunk.is_finished {
                break;
            }
        }
        Ok(text)
    })
    .await
    .map_err(|e| LudiumError::Provider(format!("No LLM answered ({}): {e}", llm.label)))?;

    if answer.trim().is_empty() {
        return Err(LudiumError::Provider(format!(
            "No LLM answered ({}): the model returned an empty answer",
            llm.label
        )));
    }

    // Persist the exchange only once an answer exists
    let user_message = ConversationMessage {
        id: Uuid::new_v4(),
        project_id: req.project_id,
        role: MessageRole::User,
        content: req.message.clone(),
        metadata: None,
        created_at: Utc::now(),
    };
    ConversationRepository::add_message(state.storage.as_ref(), &user_message).await?;

    let proposals = extract_proposals(&answer);
    let assistant_message = ConversationMessage {
        id: Uuid::new_v4(),
        project_id: req.project_id,
        role: MessageRole::Assistant,
        content: answer,
        metadata: (!proposals.is_empty())
            .then(|| serde_json::to_value(&proposals).ok())
            .flatten(),
        created_at: Utc::now(),
    };
    ConversationRepository::add_message(state.storage.as_ref(), &assistant_message).await?;

    Ok(ChatAiResponse {
        user_message,
        assistant_message,
        proposals,
        provider_used: llm.label,
    })
}

pub async fn list_messages(state: &AppState, project_id: Uuid) -> Result<Vec<ConversationMessage>> {
    ConversationRepository::list_for_project(state.storage.as_ref(), project_id).await
}

pub async fn get_ai_memory_usage(
    state: &AppState,
    project_id: Uuid,
) -> Result<crate::services::context_manager::AiMemoryUsage> {
    let project = ProjectRepository::get(state.storage.as_ref(), project_id)
        .await
        .unwrap_or(None);
    let gdd = GddRepository::get_for_project(state.storage.as_ref(), project_id)
        .await
        .unwrap_or(None);
    let messages = ConversationRepository::list_for_project(state.storage.as_ref(), project_id)
        .await
        .unwrap_or_default();
    let memory = ludium_core::domain::project_memory::ProjectMemory {
        project_id,
        ..Default::default()
    };

    let assembled = state.context_manager.build_stable_context(
        project.as_ref(),
        gdd.as_ref(),
        &memory,
        &messages,
        "",
    );

    Ok(assembled.memory_usage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_proposals() {
        let text = r#"
Here is what I recommend:
```json
{
  "proposals": [
    {
      "section_title": "Core Loop",
      "content": "Action combat loop",
      "status": "InProgress",
      "reason": "Developer request"
    }
  ]
}
```
Let me know if you like it!
"#;
        let props = extract_proposals(text);
        assert_eq!(props.len(), 1);
        assert_eq!(props[0].section_title, "Core Loop");
        assert_eq!(props[0].content, "Action combat loop");
        assert_eq!(props[0].status.as_deref(), Some("InProgress"));
    }

    #[test]
    fn test_extract_proposals_case_insensitive_and_raw() {
        let text_caps = r#"
Here is what I suggest:
```JSON
{
  "proposals": [
    {
      "section_title": "Economy",
      "content": "Gold sink loop",
      "reason": "Inflation control"
    }
  ]
}
```
"#;
        let props_caps = extract_proposals(text_caps);
        assert_eq!(props_caps.len(), 1);
        assert_eq!(props_caps[0].section_title, "Economy");

        let text_raw = r#"{"proposals": [{"section_title": "Audio", "content": "Orchestral score", "reason": "Mood"}]}"#;
        let props_raw = extract_proposals(text_raw);
        assert_eq!(props_raw.len(), 1);
        assert_eq!(props_raw[0].section_title, "Audio");

        let text_multiline_raw = "Here is the plan:\n{\n  \"proposals\": [\n    {\n      \"section_title\": \"Cinematics\",\n      \"content\": \"Realtime cutscenes\",\n      \"reason\": \"Immersion\"\n    }\n  ]\n}\nGood luck!";
        let props_multi = extract_proposals(text_multiline_raw);
        assert_eq!(props_multi.len(), 1);
        assert_eq!(props_multi[0].section_title, "Cinematics");

        let text_with_trailing_braces = "Draft:\n{\n  \"proposals\": [\n    {\n      \"section_title\": \"Audio\",\n      \"content\": \"Dynamic music\",\n      \"reason\": \"Audio loop\"\n    }\n  ]\n}\nNote: Check parameter {audio_level} and {volume}.";
        let props_braces = extract_proposals(text_with_trailing_braces);
        assert_eq!(props_braces.len(), 1);
        assert_eq!(props_braces[0].section_title, "Audio");
    }

    #[test]
    fn test_ollama_base_url_strips_endpoint() {
        assert_eq!(ollama_base_url("http://localhost:11434"), "http://localhost:11434");
        assert_eq!(ollama_base_url("http://localhost:11434/"), "http://localhost:11434");
        assert_eq!(ollama_base_url("http://localhost:11434/api/chat"), "http://localhost:11434");
        assert_eq!(
            ollama_base_url("http://localhost:11434/api/generate/"),
            "http://localhost:11434"
        );
    }

    #[tokio::test]
    async fn test_chat_ai_without_llm_returns_error_and_persists_nothing() {
        use ludium_core::storage::sqlite::SqliteStorage;

        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let mut state = AppState::new(Arc::new(storage));
        state.llm_provider = Arc::new(OllamaProvider::new(OllamaConfig {
            base_url: "http://127.0.0.1:0".into(),
            ..Default::default()
        }));
        let project_id = crate::services::project_service::create_project(
            &state,
            "Tavern".into(),
            "Tavern defense".into(),
            ludium_core::domain::project::GameEngine::Godot,
            ludium_core::domain::project::ProjectStage::Prototype,
        )
        .await
        .unwrap()
        .id;

        let err = chat_ai(
            &state,
            ChatAiRequest {
                project_id,
                message: "Design the night defense loop".into(),
                provider: None,
                model: None,
                base_url: None,
                api_key: None,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("No LLM answered"), "{err}");

        let msgs = list_messages(&state, project_id).await.unwrap();
        assert!(msgs.is_empty());
    }

    #[test]
    fn test_url_normalization() {
        let (def_url, def_gen) = normalize_ollama_url(None);
        assert_eq!(def_url, "http://127.0.0.1:11434/api/chat");
        assert!(!def_gen);

        let (url1, is_gen1) = normalize_ollama_url(Some("http://localhost:11434"));
        assert_eq!(url1, "http://localhost:11434/api/chat");
        assert!(!is_gen1);

        let (url2, is_gen2) = normalize_ollama_url(Some("http://localhost:11434/api/generate"));
        assert_eq!(url2, "http://localhost:11434/api/generate");
        assert!(is_gen2);

        let oai1 = normalize_openai_url(Some("https://api.openai.com/v1"));
        assert_eq!(oai1, "https://api.openai.com/v1/chat/completions");

        let oai2 = normalize_openai_url(Some("https://api.openai.com/v1/chat/completions"));
        assert_eq!(oai2, "https://api.openai.com/v1/chat/completions");
    }
}
