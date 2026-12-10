use crate::services::runtime_timing::RuntimeTiming;
use async_trait::async_trait;
use ludium_core::error::{LudiumError, Result};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMStatus {
    pub provider_name: String,
    pub is_available: bool,
    pub active_model: Option<String>,
    pub models_available: Vec<String>,
    pub vram_used_mb: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub model_name: String,
    pub is_loaded: bool,
    pub context_length: u32,
    pub quantization: String,
    pub kv_cache_type: String,
    pub vram_required_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextUsage {
    pub current_tokens: u32,
    pub max_tokens: u32,
    pub system_tokens: u32,
    pub project_tokens: u32,
    pub code_tokens: u32,
    pub conversation_tokens: u32,
    pub retrieved_tokens: u32,
    pub reserved_output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMMemoryUsage {
    pub vram_model_mb: u64,
    pub vram_kv_cache_mb: u64,
    pub vram_total_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub system: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub text: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub time_to_first_token_ms: Option<u64>,
    pub tokens_per_second: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatMessage {
    /// system | user | assistant | tool
    pub role: String,
    pub content: String,
    /// Tools the assistant asked to run (role "assistant")
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Role "tool": the call this message answers (OpenAI `tool_call_id`, Ollama `tool_name`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    /// The result of `call`, sent back to the model.
    pub fn tool_result(call: &ToolCall, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: content.into(),
            tool_call_id: Some(call.id.clone()),
            tool_name: Some(call.name.clone()),
            ..Default::default()
        }
    }
}

/// A function the model may call (JSON Schema `parameters`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// A call the model asked for.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ToolCall {
    /// Provider call id (generated when the provider has none)
    #[serde(default)]
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub system: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// Tools offered to the model; empty = plain chat
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
}

fn tool_specs_json(tools: &[ToolSpec]) -> serde_json::Value {
    serde_json::Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": { "name": t.name, "description": t.description, "parameters": t.parameters }
                })
            })
            .collect(),
    )
}

/// Tool calls from a chat message (`message.tool_calls`); arguments may be an object (Ollama)
/// or a JSON string (OpenAI). Calls without an id get `call_<n>`.
fn parse_tool_calls(message: &serde_json::Value) -> Vec<ToolCall> {
    message
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|calls| {
            calls
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let f = c.get("function")?;
                    let name = f.get("name")?.as_str()?.to_string();
                    let arguments = match f.get("arguments") {
                        Some(serde_json::Value::String(s)) => serde_json::from_str(s)
                            .unwrap_or_else(|_| serde_json::json!({ "_raw": s })),
                        Some(v) => v.clone(),
                        None => serde_json::json!({}),
                    };
                    let id = c
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .unwrap_or_else(|| format!("call_{i}"));
                    Some(ToolCall { id, name, arguments })
                })
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub message: ChatMessage,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub time_to_first_token_ms: Option<u64>,
    pub tokens_per_second: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuredOutputRequest {
    pub prompt: String,
    pub schema_name: String,
    pub system: Option<String>,
    /// JSON Schema the answer must follow (Ollama `format`; OpenAI-compatible APIs get JSON mode)
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StreamChunk {
    pub delta: String,
    pub is_finished: bool,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    /// Tool calls the model made in this chunk
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
}

#[async_trait]
pub trait LLMProvider: Send + Sync {
    fn name(&self) -> &'static str;
    async fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse>;
    async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse>;
    /// Streams the assistant answer. The default sends the whole answer as one chunk.
    async fn chat_stream(
        &self,
        req: &ChatRequest,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<StreamChunk>>> {
        let res = self.chat(req).await?;
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let _ = tx
            .send(Ok(StreamChunk {
                delta: res.message.content,
                is_finished: true,
                prompt_tokens: Some(res.prompt_tokens),
                completion_tokens: Some(res.completion_tokens),
                tool_calls: res.message.tool_calls,
            }))
            .await;
        Ok(rx)
    }
    async fn stream(
        &self,
        req: &GenerateRequest,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<StreamChunk>>>;
    async fn structured_output(&self, req: &StructuredOutputRequest) -> Result<serde_json::Value>;
    async fn load_model(&self, model: &str) -> Result<()>;
    async fn unload_model(&self, model: &str) -> Result<()>;
    fn local_ollama_base_url(&self) -> Option<&str> {
        None
    }
    async fn model_residency(&self, _model: &str) -> Result<Option<bool>> {
        Ok(None)
    }
    /// Detects a configured model loaded on this host by a different Ludium process.
    async fn local_model_is_resident(&self, _model: &str) -> bool {
        false
    }
    async fn get_status(&self) -> Result<LLMStatus>;
    async fn get_model_status(&self, model: &str) -> Result<ModelStatus>;
    async fn get_context_usage(&self) -> Result<ContextUsage>;
    async fn get_memory_usage(&self) -> Result<LLMMemoryUsage>;
}

// ---------------- Ollama Provider Implementation ----------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaConfig {
    pub base_url: String,
    pub default_model: String,
    pub context_size: u32,
    pub kv_cache_type: String,
    pub flash_attention: bool,
    /// Ollama `think` flag for reasoning models. Qwen3.5 with thinking on spends ~1 min of
    /// hidden reasoning per answer, so Ludium turns it off unless configured otherwise.
    #[serde(default)]
    pub think: Option<bool>,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".into(),
            default_model: "qwen3.5:9b".into(),
            context_size: 262144,         // 256k+ target
            kv_cache_type: "q8_0".into(), // Q8 KV cache baseline
            flash_attention: true,
            think: Some(false),
        }
    }
}

pub struct OllamaProvider {
    config: OllamaConfig,
    client: reqwest::Client,
    current_model: tokio::sync::RwLock<Option<String>>,
}

impl OllamaProvider {
    pub fn new(config: OllamaConfig) -> Self {
        let client = super::shared_http_client(Duration::from_secs(120), &config.base_url);
        Self {
            config,
            client,
            current_model: tokio::sync::RwLock::new(None),
        }
    }

    pub fn default_provider() -> Self {
        Self::new(OllamaConfig::default())
    }

    fn chat_body(&self, req: &ChatRequest, model: String, stream: bool) -> serde_json::Value {
        let mut messages = Vec::new();
        if let Some(ref sys) = req.system {
            messages.push(serde_json::json!({ "role": "system", "content": sys }));
        }
        for m in &req.messages {
            let mut msg = serde_json::json!({ "role": m.role, "content": m.content });
            if !m.tool_calls.is_empty() {
                msg["tool_calls"] = m
                    .tool_calls
                    .iter()
                    .map(|c| serde_json::json!({ "function": { "name": c.name, "arguments": c.arguments } }))
                    .collect();
            }
            if let Some(ref name) = m.tool_name {
                msg["tool_name"] = serde_json::json!(name);
            }
            messages.push(msg);
        }
        let mut options = serde_json::json!({
            "num_ctx": self.config.context_size,
            "temperature": req.temperature.unwrap_or(0.7),
        });
        if let Some(max_tokens) = req.max_tokens {
            options["num_predict"] = serde_json::json!(max_tokens);
        }
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": options,
        });
        if let Some(think) = self.config.think {
            body["think"] = serde_json::json!(think);
        }
        if !req.tools.is_empty() {
            body["tools"] = tool_specs_json(&req.tools);
        }
        body
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{}", self.config.base_url.trim_end_matches('/'), path)
    }

    async fn active_model(&self) -> String {
        self.current_model
            .read()
            .await
            .clone()
            .unwrap_or_else(|| self.config.default_model.clone())
    }

    /// Sends a request to Ollama and returns the JSON body, turning transport failures,
    /// non-2xx statuses (e.g. "model not found") and malformed bodies into errors.
    async fn send_json(&self, request: reqwest::RequestBuilder, url: &str) -> Result<serde_json::Value> {
        let resp = request
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Ollama request to {url} failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Ollama returned {status} for {url}: {}",
                body.trim()
            )));
        }
        resp.json::<serde_json::Value>()
            .await
            .map_err(|e| LudiumError::Provider(format!("Invalid JSON from Ollama ({url}): {e}")))
    }

    async fn post_json(&self, path: &str, body: &serde_json::Value) -> Result<serde_json::Value> {
        let url = self.endpoint(path);
        self.send_json(self.client.post(&url).json(body), &url).await
    }

    async fn running_models(&self) -> Result<Vec<serde_json::Value>> {
        let url = self.endpoint("/api/ps");
        let response = self
            .send_json(self.client.get(&url).timeout(Duration::from_secs(3)), &url)
            .await?;
        let models = response
            .get("models")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                LudiumError::Provider(format!(
                    "Invalid Ollama model residency response from {url}: missing models array"
                ))
            })?;
        if models.iter().any(|entry| {
            !entry.is_object()
                || running_model_name(entry).is_none()
        }) {
            return Err(LudiumError::Provider(format!(
                "Invalid Ollama model residency response from {url}: model entry has no name"
            )));
        }
        Ok(models.clone())
    }

    /// Total VRAM (MB) currently held by models loaded in Ollama.
    async fn loaded_vram_mb(&self) -> Result<u64> {
        let bytes: u64 = self
            .running_models()
            .await?
            .iter()
            .filter_map(|model| model["size_vram"].as_u64())
            .sum();
        Ok(bytes / (1024 * 1024))
    }
}

#[derive(Debug, Default)]
struct OllamaMetrics {
    prompt_tokens: u32,
    completion_tokens: u32,
    model_load_ms: Option<u64>,
    prompt_eval_ms: Option<u64>,
    token_generation_ms: Option<u64>,
    tokens_per_second: Option<f64>,
}

fn duration_ms(json: &serde_json::Value, field: &str) -> Option<u64> {
    json.get(field)
        .and_then(serde_json::Value::as_u64)
        .map(|nanoseconds| nanoseconds / 1_000_000)
}

/// Token counts and stage durations reported by Ollama.
fn ollama_metrics(json: &serde_json::Value) -> OllamaMetrics {
    let field = |name: &str| json.get(name).and_then(|v| v.as_u64()).unwrap_or(0);
    let prompt_tokens = field("prompt_eval_count") as u32;
    let eval_count = field("eval_count") as u32;
    let eval_duration = field("eval_duration");
    let tokens_per_second = (eval_duration > 0 && eval_count > 0)
        .then(|| (eval_count as f64) / (eval_duration as f64 / 1_000_000_000.0));
    OllamaMetrics {
        prompt_tokens,
        completion_tokens: eval_count,
        model_load_ms: duration_ms(json, "load_duration"),
        prompt_eval_ms: duration_ms(json, "prompt_eval_duration"),
        token_generation_ms: duration_ms(json, "eval_duration"),
        tokens_per_second,
    }
}

fn record_ollama_metrics(
    timing: &Option<RuntimeTiming>,
    json: &serde_json::Value,
) -> OllamaMetrics {
    let metrics = ollama_metrics(json);
    if let Some(timing) = timing {
        if let Some(ms) = metrics.model_load_ms {
            timing.record_ms("model_load", ms);
        }
        if let Some(ms) = metrics.prompt_eval_ms {
            timing.record_ms("prompt_eval", ms);
        }
        if let Some(ms) = metrics.token_generation_ms {
            timing.record_ms("token_generation", ms);
        }
    }
    metrics
}

struct RuntimeTimingTimer {
    timing: Option<RuntimeTiming>,
    phase: &'static str,
    started_at: Instant,
}

impl RuntimeTimingTimer {
    fn new(timing: Option<RuntimeTiming>, phase: &'static str) -> Self {
        Self {
            timing,
            phase,
            started_at: Instant::now(),
        }
    }

    fn record_elapsed(&self) {
        if let Some(timing) = &self.timing {
            timing.record_ms(
                self.phase,
                self.started_at.elapsed().as_millis().min(u64::MAX as u128) as u64,
            );
        }
    }
}

impl Drop for RuntimeTimingTimer {
    fn drop(&mut self) {
        self.record_elapsed();
    }
}

fn running_model_name(entry: &serde_json::Value) -> Option<&str> {
    entry
        .get("name")
        .and_then(serde_json::Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .or_else(|| {
            entry
                .get("model")
                .and_then(serde_json::Value::as_str)
                .filter(|name| !name.trim().is_empty())
        })
}

fn model_names_match(running_name: &str, requested_name: &str) -> bool {
    running_name == requested_name || running_name.strip_suffix(":latest") == Some(requested_name)
}

async fn forward_ollama_stream_item(
    tx: &tokio::sync::mpsc::Sender<Result<StreamChunk>>,
    parsed: Option<Result<(StreamChunk, serde_json::Value)>>,
    timing: &Option<RuntimeTiming>,
    request_started_at: Instant,
    first_visible_content_recorded: &mut bool,
) -> bool {
    let Some(parsed) = parsed else {
        return false;
    };
    let (chunk, json) = match parsed {
        Ok(parsed) => parsed,
        Err(error) => {
            let _ = tx.send(Err(error)).await;
            return true;
        }
    };

    if chunk.is_finished {
        record_ollama_metrics(timing, &json);
    }
    if !*first_visible_content_recorded && !chunk.delta.is_empty() {
        if let Some(timing) = timing {
            timing.record_ms(
                "first_token",
                request_started_at
                    .elapsed()
                    .as_millis()
                    .min(u64::MAX as u128) as u64,
            );
        }
        *first_visible_content_recorded = true;
    }

    let is_finished = chunk.is_finished;
    tx.send(Ok(chunk)).await.is_err() || is_finished
}

#[async_trait]
impl LLMProvider for OllamaProvider {
    fn name(&self) -> &'static str {
        "OllamaProvider"
    }

    async fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        let timing = RuntimeTiming::current();
        let _total_timer = RuntimeTimingTimer::new(timing.clone(), "inference_total");
        let mut options = serde_json::json!({
            "num_ctx": self.config.context_size,
            "temperature": req.temperature.unwrap_or(0.7),
        });
        if let Some(max_tokens) = req.max_tokens {
            options["num_predict"] = serde_json::json!(max_tokens);
        }

        let mut body = serde_json::json!({
            "model": self.active_model().await,
            "prompt": req.prompt,
            "system": req.system,
            "stream": false,
            "options": options,
        });
        if let Some(think) = self.config.think {
            body["think"] = serde_json::json!(think);
        }

        let json = self.post_json("/api/generate", &body).await?;
        let metrics = record_ollama_metrics(&timing, &json);
        // Thinking tokens are intentionally not used as the answer.
        let text = json
            .get("response")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        Ok(GenerateResponse {
            text,
            prompt_tokens: metrics.prompt_tokens,
            completion_tokens: metrics.completion_tokens,
            // A non-streaming response does not reveal when its first content token was emitted.
            time_to_first_token_ms: None,
            tokens_per_second: metrics.tokens_per_second,
        })
    }

    async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let timing = RuntimeTiming::current();
        let _total_timer = RuntimeTimingTimer::new(timing.clone(), "inference_total");
        let body = self.chat_body(req, self.active_model().await, false);
        let json = self.post_json("/api/chat", &body).await?;
        let metrics = record_ollama_metrics(&timing, &json);
        let content = json
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        Ok(ChatResponse {
            message: ChatMessage {
                role: "assistant".into(),
                content,
                tool_calls: parse_tool_calls(&json["message"]),
                ..Default::default()
            },
            prompt_tokens: metrics.prompt_tokens,
            completion_tokens: metrics.completion_tokens,
            // A non-streaming response does not reveal when its first content token was emitted.
            time_to_first_token_ms: None,
            tokens_per_second: metrics.tokens_per_second,
        })
    }

    async fn stream(
        &self,
        req: &GenerateRequest,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<StreamChunk>>> {
        let timing = RuntimeTiming::current();
        let request_started_at = Instant::now();
        let total_timer = RuntimeTimingTimer::new(timing.clone(), "inference_total");
        let (tx, rx) = tokio::sync::mpsc::channel(64);

        let body = serde_json::json!({
            "model": self.active_model().await,
            "prompt": req.prompt,
            "system": req.system,
            "stream": true,
            "options": {
                "num_ctx": self.config.context_size,
                "temperature": req.temperature.unwrap_or(0.7),
            }
        });

        let url = self.endpoint("/api/generate");
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Ollama request to {url} failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Ollama returned {status} for {url}: {}",
                text.trim()
            )));
        }

        fn parse_line(
            line: &str,
            default_done: bool,
        ) -> Option<Result<(StreamChunk, serde_json::Value)>> {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let val = match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    return Some(Err(LudiumError::Provider(format!(
                        "Invalid stream chunk from Ollama: {e}"
                    ))));
                }
            };
            if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
                return Some(Err(LudiumError::Provider(format!("Ollama stream error: {err}"))));
            }
            Some(Ok((
                StreamChunk {
                    delta: val
                        .get("response")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    is_finished: val.get("done").and_then(|v| v.as_bool()).unwrap_or(default_done),
                    prompt_tokens: val
                        .get("prompt_eval_count")
                        .and_then(|v| v.as_u64())
                        .map(|u| u as u32),
                    tool_calls: vec![],
                    completion_tokens: val
                        .get("eval_count")
                        .and_then(|v| v.as_u64())
                        .map(|u| u as u32),
                },
                val,
            )))
        }

        tokio::spawn(async move {
            use futures_util::StreamExt;
            let _total_timer = total_timer;
            let mut first_visible_content_recorded = false;
            let mut stream = resp.bytes_stream();
            let mut byte_buffer: Vec<u8> = Vec::new();

            while let Some(chunk_res) = stream.next().await {
                let bytes = match chunk_res {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx
                            .send(Err(LudiumError::Provider(format!(
                                "Ollama stream interrupted: {e}"
                            ))))
                            .await;
                        return;
                    }
                };
                byte_buffer.extend_from_slice(&bytes);
                while let Some(pos) = byte_buffer.iter().position(|&b| b == b'\n') {
                    let line_bytes: Vec<u8> = byte_buffer.drain(..=pos).collect();
                    let parsed = parse_line(&String::from_utf8_lossy(&line_bytes), false);
                    if forward_ollama_stream_item(
                        &tx,
                        parsed,
                        &timing,
                        request_started_at,
                        &mut first_visible_content_recorded,
                    )
                    .await
                    {
                        return;
                    }
                }
            }

            // Flush a trailing line if EOF occurred without a newline
            let parsed = parse_line(&String::from_utf8_lossy(&byte_buffer), true);
            forward_ollama_stream_item(
                &tx,
                parsed,
                &timing,
                request_started_at,
                &mut first_visible_content_recorded,
            )
            .await;
        });

        Ok(rx)
    }

    async fn chat_stream(
        &self,
        req: &ChatRequest,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<StreamChunk>>> {
        let timing = RuntimeTiming::current();
        let request_started_at = Instant::now();
        let total_timer = RuntimeTimingTimer::new(timing.clone(), "inference_total");
        let body = self.chat_body(req, self.active_model().await, true);
        let url = self.endpoint("/api/chat");
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("Ollama request to {url} failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "Ollama returned {status} for {url}: {}",
                text.trim()
            )));
        }

        fn parse_line(line: &str) -> Option<Result<(StreamChunk, serde_json::Value)>> {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let val = match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    return Some(Err(LudiumError::Provider(format!(
                        "Invalid stream chunk from Ollama: {e}"
                    ))));
                }
            };
            if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
                return Some(Err(LudiumError::Provider(format!("Ollama stream error: {err}"))));
            }
            Some(Ok((
                StreamChunk {
                    // Only answer text; thinking tokens are not part of the reply.
                    delta: val["message"]["content"].as_str().unwrap_or("").to_string(),
                    is_finished: val.get("done").and_then(|v| v.as_bool()).unwrap_or(false),
                    prompt_tokens: val.get("prompt_eval_count").and_then(|v| v.as_u64()).map(|u| u as u32),
                    completion_tokens: val.get("eval_count").and_then(|v| v.as_u64()).map(|u| u as u32),
                    tool_calls: parse_tool_calls(&val["message"]),
                },
                val,
            )))
        }

        let (tx, rx) = tokio::sync::mpsc::channel(256);
        tokio::spawn(async move {
            use futures_util::StreamExt;
            let _total_timer = total_timer;
            let mut first_visible_content_recorded = false;
            let mut stream = resp.bytes_stream();
            let mut buffer: Vec<u8> = Vec::new();
            while let Some(chunk) = stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx
                            .send(Err(LudiumError::Provider(format!("Ollama stream interrupted: {e}"))))
                            .await;
                        return;
                    }
                };
                buffer.extend_from_slice(&bytes);
                while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = buffer.drain(..=pos).collect();
                    let parsed = parse_line(&String::from_utf8_lossy(&line));
                    if forward_ollama_stream_item(
                        &tx,
                        parsed,
                        &timing,
                        request_started_at,
                        &mut first_visible_content_recorded,
                    )
                    .await
                    {
                        return;
                    }
                }
            }
            let parsed = parse_line(&String::from_utf8_lossy(&buffer));
            forward_ollama_stream_item(
                &tx,
                parsed,
                &timing,
                request_started_at,
                &mut first_visible_content_recorded,
            )
            .await;
        });
        Ok(rx)
    }

    async fn structured_output(&self, req: &StructuredOutputRequest) -> Result<serde_json::Value> {
        let timing = RuntimeTiming::current();
        let _total_timer = RuntimeTimingTimer::new(timing.clone(), "inference_total");
        let mut body = serde_json::json!({
            "model": self.active_model().await,
            "prompt": req.prompt,
            "system": req.system,
            "stream": false,
            "format": req.schema.clone().unwrap_or_else(|| serde_json::json!("json")),
            "options": {
                "num_ctx": self.config.context_size,
                "temperature": 0.2,
            }
        });
        if let Some(think) = self.config.think {
            body["think"] = serde_json::json!(think);
        }

        let json = self.post_json("/api/generate", &body).await?;
        record_ollama_metrics(&timing, &json);
        let text = json
            .get("response")
            .and_then(|v| v.as_str())
            .ok_or_else(|| LudiumError::Provider("Ollama response has no 'response' field".into()))?;
        serde_json::from_str::<serde_json::Value>(text).map_err(|e| {
            LudiumError::Parse(format!(
                "Model output for '{}' is not valid JSON: {e}",
                req.schema_name
            ))
        })
    }

    async fn load_model(&self, model: &str) -> Result<()> {
        let body = serde_json::json!({
            "model": model,
            "keep_alive": -1,
            "stream": false,
            "options": {
                "num_ctx": self.config.context_size,
            }
        });
        let timing = RuntimeTiming::current();
        let response = self.post_json("/api/generate", &body).await?;
        record_ollama_metrics(&timing, &response);
        *self.current_model.write().await = Some(model.to_string());
        Ok(())
    }

    async fn unload_model(&self, model: &str) -> Result<()> {
        // keep_alive: 0 immediately unloads model from VRAM in Ollama
        let body = serde_json::json!({
            "model": model,
            "keep_alive": 0
        });
        let url = self.endpoint("/api/generate");
        let request = self
            .client
            .post(&url)
            .timeout(Duration::from_secs(10))
            .json(&body);
        self.send_json(request, &url).await?;
        let mut cur = self.current_model.write().await;
        if cur.as_deref() == Some(model) {
            *cur = None;
        }
        Ok(())
    }

    async fn local_model_is_resident(&self, model: &str) -> bool {
        if self.local_ollama_base_url().is_none() {
            return false;
        }
        self.running_models().await.is_ok_and(|running| running.iter().any(|entry| {
            entry["size_vram"].as_u64().unwrap_or_default() > 0
                && running_model_name(entry)
                    .is_some_and(|name| model_names_match(name, model))
        }))
    }

    fn local_ollama_base_url(&self) -> Option<&str> {
        let base = self.config.base_url.as_str();
        (super::http_endpoint(base).is_ok() && super::is_local_service_endpoint(base)).then_some(base)
    }

    async fn model_residency(&self, model: &str) -> Result<Option<bool>> {
        let running = self.running_models().await?;
        let is_resident = running.iter().any(|entry| {
            running_model_name(entry)
                .is_some_and(|name| model_names_match(name, model))
        });
        Ok(Some(is_resident))
    }

    async fn get_status(&self) -> Result<LLMStatus> {
        let url = self.endpoint("/api/tags");
        let tags = self
            .send_json(self.client.get(&url).timeout(Duration::from_secs(3)), &url)
            .await;

        let is_available = tags.is_ok();
        let models_available = tags
            .ok()
            .and_then(|json| {
                json.get("models").and_then(|v| v.as_array()).map(|arr| {
                    arr.iter()
                        .filter_map(|m| m.get("name").and_then(|n| n.as_str()).map(String::from))
                        .collect()
                })
            })
            .unwrap_or_default();
        let vram_used_mb = if is_available {
            self.loaded_vram_mb().await.ok()
        } else {
            None
        };

        Ok(LLMStatus {
            provider_name: "OllamaProvider".into(),
            is_available,
            active_model: self.current_model.read().await.clone(),
            models_available,
            vram_used_mb,
        })
    }

    async fn get_model_status(&self, model: &str) -> Result<ModelStatus> {
        let cur = self.current_model.read().await;
        let loaded = cur.as_deref() == Some(model);

        Ok(ModelStatus {
            model_name: model.to_string(),
            is_loaded: loaded,
            context_length: self.config.context_size,
            quantization: "Q4_K_M".into(),
            kv_cache_type: self.config.kv_cache_type.clone(),
            vram_required_mb: 6144, // ~6GB for Qwen 9B Q4_K_M + Q8 KV
        })
    }

    async fn get_context_usage(&self) -> Result<ContextUsage> {
        // Ollama does not expose live context usage; only the configured limit is known.
        Ok(ContextUsage {
            current_tokens: 0,
            max_tokens: self.config.context_size,
            system_tokens: 0,
            project_tokens: 0,
            code_tokens: 0,
            conversation_tokens: 0,
            retrieved_tokens: 0,
            reserved_output_tokens: 0,
        })
    }

    async fn get_memory_usage(&self) -> Result<LLMMemoryUsage> {
        // Ollama reports total VRAM per loaded model; weights and KV cache are not split out.
        let total = self.loaded_vram_mb().await?;
        Ok(LLMMemoryUsage {
            vram_model_mb: total,
            vram_kv_cache_mb: 0,
            vram_total_mb: total,
        })
    }
}

// ---------------- Mock LLM Provider for Testing ----------------

#[derive(Default)]
pub struct MockLLMProvider {
    pub current_model: tokio::sync::RwLock<Option<String>>,
}

#[async_trait]
impl LLMProvider for MockLLMProvider {
    fn name(&self) -> &'static str {
        "MockLLMProvider"
    }

    async fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        Ok(GenerateResponse {
            text: format!("Mock response for: {}", req.prompt),
            prompt_tokens: 16,
            completion_tokens: 16,
            time_to_first_token_ms: Some(10),
            tokens_per_second: Some(50.0),
        })
    }

    async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let last = req
            .messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or("hello");
        Ok(ChatResponse {
            message: ChatMessage::new("assistant", format!("Mock chat response for: {}", last)),
            prompt_tokens: 16,
            completion_tokens: 16,
            time_to_first_token_ms: Some(10),
            tokens_per_second: Some(50.0),
        })
    }

    async fn stream(
        &self,
        req: &GenerateRequest,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<StreamChunk>>> {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        let prompt_clone = req.prompt.clone();
        tokio::spawn(async move {
            let _ = tx
                .send(Ok(StreamChunk {
                    delta: format!("Mock stream for {}", prompt_clone),
                    is_finished: true,
                    prompt_tokens: Some(8),
                    completion_tokens: Some(8),
                    tool_calls: vec![],
                }))
                .await;
        });
        Ok(rx)
    }

    async fn structured_output(&self, req: &StructuredOutputRequest) -> Result<serde_json::Value> {
        Ok(serde_json::json!({
            "schema": req.schema_name,
            "mock": true,
            "status": "success"
        }))
    }

    async fn load_model(&self, model: &str) -> Result<()> {
        let mut cur = self.current_model.write().await;
        *cur = Some(model.to_string());
        Ok(())
    }

    async fn unload_model(&self, model: &str) -> Result<()> {
        let mut cur = self.current_model.write().await;
        if cur.as_deref() == Some(model) {
            *cur = None;
        }
        Ok(())
    }

    async fn model_residency(&self, model: &str) -> Result<Option<bool>> {
        let current = self.current_model.read().await;
        Ok(Some(current.as_deref() == Some(model)))
    }

    async fn get_status(&self) -> Result<LLMStatus> {
        let cur = self.current_model.read().await;
        Ok(LLMStatus {
            provider_name: "MockLLMProvider".into(),
            is_available: true,
            active_model: cur.clone(),
            models_available: vec!["qwen3.5:9b".into()],
            vram_used_mb: if cur.is_some() { Some(6144) } else { Some(0) },
        })
    }

    async fn get_model_status(&self, model: &str) -> Result<ModelStatus> {
        let cur = self.current_model.read().await;
        Ok(ModelStatus {
            model_name: model.to_string(),
            is_loaded: cur.as_deref() == Some(model),
            context_length: 262_144,
            quantization: "Q4_K_M".into(),
            kv_cache_type: "q8_0".into(),
            vram_required_mb: 6144,
        })
    }

    async fn get_context_usage(&self) -> Result<ContextUsage> {
        Ok(ContextUsage {
            current_tokens: 10_000,
            max_tokens: 262_144,
            system_tokens: 2_000,
            project_tokens: 5_000,
            code_tokens: 2_000,
            conversation_tokens: 1_000,
            retrieved_tokens: 0,
            reserved_output_tokens: 35_000,
        })
    }

    async fn get_memory_usage(&self) -> Result<LLMMemoryUsage> {
        let cur = self.current_model.read().await;
        Ok(LLMMemoryUsage {
            vram_model_mb: if cur.is_some() { 5120 } else { 0 },
            vram_kv_cache_mb: if cur.is_some() { 1024 } else { 0 },
            vram_total_mb: if cur.is_some() { 6144 } else { 0 },
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub default_model: String,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            api_key: None,
            default_model: "gpt-4o-mini".into(),
        }
    }
}

pub struct OpenAiProvider {
    config: OpenAiConfig,
    client: reqwest::Client,
}

impl OpenAiProvider {
    pub fn new(config: OpenAiConfig) -> Self {
        let client = super::shared_http_client(Duration::from_secs(120), &config.base_url);
        Self { config, client }
    }
}

#[async_trait]
impl LLMProvider for OpenAiProvider {
    fn name(&self) -> &'static str {
        "OpenAiProvider"
    }

    async fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        let chat_req = ChatRequest {
            messages: vec![ChatMessage::new("user", req.prompt.clone())],
            system: req.system.clone(),
            temperature: req.temperature,
            max_tokens: req.max_tokens,
            tools: vec![],
        };
        let chat_res = self.chat(&chat_req).await?;
        Ok(GenerateResponse {
            text: chat_res.message.content,
            prompt_tokens: chat_res.prompt_tokens,
            completion_tokens: chat_res.completion_tokens,
            time_to_first_token_ms: chat_res.time_to_first_token_ms,
            tokens_per_second: chat_res.tokens_per_second,
        })
    }

    async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let base = self.config.base_url.trim_end_matches('/');
        let url = if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{}/chat/completions", base)
        };

        let mut post = self.client.post(&url);
        if let Some(ref key) = self.config.api_key {
            post = post.bearer_auth(key);
        }

        let mut messages = Vec::new();
        if let Some(ref sys) = req.system {
            messages.push(serde_json::json!({
                "role": "system",
                "content": sys,
            }));
        }
        for m in &req.messages {
            let mut msg = serde_json::json!({
                "role": m.role,
                "content": m.content,
            });
            if !m.tool_calls.is_empty() {
                msg["tool_calls"] = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        serde_json::json!({
                            "id": c.id,
                            "type": "function",
                            "function": { "name": c.name, "arguments": c.arguments.to_string() }
                        })
                    })
                    .collect();
            }
            if let Some(ref id) = m.tool_call_id {
                msg["tool_call_id"] = serde_json::json!(id);
            }
            messages.push(msg);
        }

        let mut body = serde_json::json!({
            "model": self.config.default_model,
            "messages": messages,
            "temperature": req.temperature.unwrap_or(0.7),
        });
        if !req.tools.is_empty() {
            body["tools"] = tool_specs_json(&req.tools);
        }

        let resp = post.json(&body).send().await.map_err(|e| {
            ludium_core::error::LudiumError::Provider(format!("OpenAI request failed: {}", e))
        })?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(ludium_core::error::LudiumError::Provider(format!(
                "OpenAI-compatible API returned {status}: {}",
                body.trim()
            )));
        }

        let parsed = resp.json::<serde_json::Value>().await.map_err(|e| {
            ludium_core::error::LudiumError::Provider(format!("Failed to parse OpenAI JSON: {}", e))
        })?;

        let text = parsed["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();

        let prompt_tokens = parsed["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32;
        let completion_tokens = parsed["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32;

        Ok(ChatResponse {
            message: ChatMessage {
                role: "assistant".into(),
                content: text,
                tool_calls: parse_tool_calls(&parsed["choices"][0]["message"]),
                ..Default::default()
            },
            prompt_tokens,
            completion_tokens,
            time_to_first_token_ms: None,
            tokens_per_second: None,
        })
    }

    async fn stream(
        &self,
        req: &GenerateRequest,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<StreamChunk>>> {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        let resp = self.generate(req).await;
        tokio::spawn(async move {
            match resp {
                Ok(r) => {
                    let _ = tx
                        .send(Ok(StreamChunk {
                            delta: r.text,
                            is_finished: true,
                            prompt_tokens: Some(r.prompt_tokens),
                            completion_tokens: Some(r.completion_tokens),
                            tool_calls: vec![],
                        }))
                        .await;
                }
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                }
            }
        });
        Ok(rx)
    }

    async fn structured_output(&self, req: &StructuredOutputRequest) -> Result<serde_json::Value> {
        let base = self.config.base_url.trim_end_matches('/');
        let url = if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{}/chat/completions", base)
        };
        let mut system = req.system.clone().unwrap_or_default();
        if let Some(ref schema) = req.schema {
            system.push_str(&format!(
                "\n\nAnswer with a single JSON object that follows this JSON Schema:\n{}",
                schema
            ));
        }
        let body = serde_json::json!({
            "model": self.config.default_model,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": req.prompt },
            ],
            "temperature": 0.2,
            "response_format": { "type": "json_object" },
        });
        let mut post = self.client.post(&url);
        if let Some(ref key) = self.config.api_key {
            post = post.bearer_auth(key);
        }
        let resp = post
            .json(&body)
            .send()
            .await
            .map_err(|e| LudiumError::Provider(format!("OpenAI-compatible request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(LudiumError::Provider(format!(
                "OpenAI-compatible API returned {status}: {}",
                text.trim()
            )));
        }
        let parsed: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| LudiumError::Provider(format!("Failed to parse OpenAI JSON: {e}")))?;
        let text = parsed["choices"][0]["message"]["content"].as_str().unwrap_or("");
        serde_json::from_str(text).map_err(|e| {
            LudiumError::Parse(format!(
                "Model output for '{}' is not valid JSON: {e}",
                req.schema_name
            ))
        })
    }

    async fn load_model(&self, _model: &str) -> Result<()> {
        Ok(())
    }

    async fn unload_model(&self, _model: &str) -> Result<()> {
        Ok(())
    }

    async fn get_status(&self) -> Result<LLMStatus> {
        Ok(LLMStatus {
            provider_name: "OpenAiProvider".into(),
            is_available: true,
            active_model: Some(self.config.default_model.clone()),
            models_available: vec![self.config.default_model.clone()],
            vram_used_mb: Some(0),
        })
    }

    async fn get_model_status(&self, model: &str) -> Result<ModelStatus> {
        Ok(ModelStatus {
            model_name: model.to_string(),
            is_loaded: true,
            context_length: 128_000,
            quantization: "server".into(),
            kv_cache_type: "server".into(),
            vram_required_mb: 0,
        })
    }

    async fn get_context_usage(&self) -> Result<ContextUsage> {
        Ok(ContextUsage {
            current_tokens: 0,
            max_tokens: 128_000,
            system_tokens: 0,
            project_tokens: 0,
            code_tokens: 0,
            conversation_tokens: 0,
            retrieved_tokens: 0,
            reserved_output_tokens: 4096,
        })
    }

    async fn get_memory_usage(&self) -> Result<LLMMemoryUsage> {
        Ok(LLMMemoryUsage {
            vram_model_mb: 0,
            vram_kv_cache_mb: 0,
            vram_total_mb: 0,
        })
    }
}

pub struct LlamaCppProvider;
pub struct NativeRuntimeProvider;
pub struct CloudProvider;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ollama_config_defaults_rtx_4080() {
        let config = OllamaConfig::default();
        assert_eq!(config.default_model, "qwen3.5:9b");
        assert_eq!(config.context_size, 262_144);
        assert_eq!(config.kv_cache_type, "q8_0");
        assert!(config.flash_attention);
    }

    /// Minimal HTTP server answering one canned (status, body) response per connection.
    async fn fake_ollama(responses: Vec<(u16, &'static str)>) -> String {
        fake_ollama_recording_requests(responses).await.0
    }

    async fn fake_ollama_recording_requests(
        responses: Vec<(u16, &'static str)>,
    ) -> (String, tokio::sync::mpsc::UnboundedReceiver<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (request_tx, request_rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            for (status, body) in responses {
                let (mut sock, _) = listener.accept().await.unwrap();
                // Read the full request (headers + content-length body) before replying
                let mut req = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req).to_string();
                    if let Some(head_end) = text.find("\r\n\r\n") {
                        let content_length = text[..head_end]
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if req.len() >= head_end + 4 + content_length {
                            break;
                        }
                    }
                }
                let _ = request_tx.send(String::from_utf8_lossy(&req).to_string());
                let resp = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        (format!("http://{addr}"), request_rx)
    }

    fn provider_at(base_url: String) -> OllamaProvider {
        OllamaProvider::new(OllamaConfig {
            base_url,
            ..Default::default()
        })
    }

    #[test]
    fn test_parse_tool_calls_from_both_formats() {
        // Ollama: arguments are an object, no id
        let ollama = serde_json::json!({ "tool_calls": [
            { "function": { "name": "create_asset", "arguments": { "name": "Barrel" } } }
        ] });
        let calls = parse_tool_calls(&ollama);
        assert_eq!(calls, vec![ToolCall {
            id: "call_0".into(),
            name: "create_asset".into(),
            arguments: serde_json::json!({ "name": "Barrel" }),
        }]);
        // OpenAI: arguments are a JSON string, with an id
        let openai = serde_json::json!({ "tool_calls": [
            { "id": "call_abc", "type": "function", "function": { "name": "get_job", "arguments": "{\"job_id\":\"j1\"}" } },
            { "id": "call_bad", "type": "function", "function": { "name": "list_assets", "arguments": "not json" } }
        ] });
        let calls = parse_tool_calls(&openai);
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].arguments["job_id"], "j1");
        assert_eq!(calls[1].arguments["_raw"], "not json");
        assert!(parse_tool_calls(&serde_json::json!({ "content": "hi" })).is_empty());
    }

    fn user_chat(content: &str) -> ChatRequest {
        ChatRequest {
            messages: vec![ChatMessage::new("user", content)],
            system: None,
            temperature: None,
            max_tokens: None,
            tools: vec![],
        }
    }

    #[tokio::test]
    async fn test_ollama_provider_unreachable_reports_errors() {
        let provider = provider_at("http://127.0.0.1:0".into());
        let gen_req = GenerateRequest {
            prompt: "Summarize game lore".into(),
            system: None,
            max_tokens: Some(50),
            temperature: Some(0.7),
        };

        assert!(provider.generate(&gen_req).await.is_err());
        assert!(provider.chat(&user_chat("How should we design combat?")).await.is_err());
        assert!(provider.stream(&gen_req).await.is_err());
        assert!(
            provider
                .structured_output(&StructuredOutputRequest {
                    prompt: "x".into(),
                    schema_name: "asset_plan".into(),
                    system: None,
                    schema: None,
                })
                .await
                .is_err()
        );
        assert!(provider.load_model("qwen3.5:9b").await.is_err());
        assert!(provider.unload_model("qwen3.5:9b").await.is_err());

        let status = provider.get_status().await.unwrap();
        assert!(!status.is_available);
        assert!(status.models_available.is_empty());
        assert!(status.active_model.is_none());
        assert!(status.vram_used_mb.is_none());
    }

    #[tokio::test]
    async fn test_ollama_provider_chat_parses_answer_without_thinking() {
        let url = fake_ollama(vec![(
            200,
            r#"{"message":{"role":"assistant","content":"Add a night raid loop.","thinking":"internal"},"prompt_eval_count":12,"eval_count":6,"eval_duration":2000000000,"prompt_eval_duration":5000000}"#,
        )])
        .await;
        let res = provider_at(url).chat(&user_chat("Next step?")).await.unwrap();
        assert_eq!(res.message.content, "Add a night raid loop.");
        assert_eq!(res.prompt_tokens, 12);
        assert_eq!(res.completion_tokens, 6);
        assert_eq!(res.time_to_first_token_ms, None);
        assert_eq!(res.tokens_per_second, Some(3.0));
    }

    #[tokio::test]
    async fn ollama_non_stream_responses_record_server_stage_timings() {
        let url = fake_ollama(vec![
            (
                200,
                r#"{"response":"generated","prompt_eval_count":2,"eval_count":3,"load_duration":1000000,"prompt_eval_duration":4000000,"eval_duration":6000000}"#,
            ),
            (
                200,
                r#"{"message":{"role":"assistant","content":"chatted"},"prompt_eval_count":4,"eval_count":5,"load_duration":2000000,"prompt_eval_duration":5000000,"eval_duration":7000000}"#,
            ),
            (
                200,
                r#"{"response":"{\"ok\":true}","prompt_eval_count":6,"eval_count":7,"load_duration":3000000,"prompt_eval_duration":6000000,"eval_duration":8000000}"#,
            ),
        ])
        .await;
        let provider = provider_at(url);
        let request = GenerateRequest {
            prompt: "generate".into(),
            system: None,
            max_tokens: None,
            temperature: None,
        };
        let structured_request = StructuredOutputRequest {
            prompt: "return JSON".into(),
            schema_name: "test".into(),
            system: None,
            schema: None,
        };

        let ((generated, chatted, structured), report) = run_with_timing(async move {
            let generated = provider.generate(&request).await.unwrap();
            let chatted = provider.chat(&user_chat("chat")).await.unwrap();
            let structured = provider.structured_output(&structured_request).await.unwrap();
            (generated, chatted, structured)
        })
        .await;

        assert_eq!(generated.time_to_first_token_ms, None);
        assert_eq!(chatted.time_to_first_token_ms, None);
        assert_eq!(structured["ok"], true);
        assert_eq!(report["stages_ms"]["model_load"], 6);
        assert_eq!(report["stages_ms"]["prompt_eval"], 15);
        assert_eq!(report["stages_ms"]["token_generation"], 21);
        assert!(report["stages_ms"]["inference_total"].is_u64());
    }

    #[tokio::test]
    async fn test_ollama_chat_stream_yields_answer_tokens_only() {
        let url = fake_ollama(vec![(
            200,
            "{\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"hmm\"},\"done\":false}\n{\"message\":{\"role\":\"assistant\",\"content\":\"Night \"},\"done\":false}\n{\"message\":{\"role\":\"assistant\",\"content\":\"raids.\"},\"done\":false}\n{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"eval_count\":3}\n",
        )])
        .await;
        let mut rx = provider_at(url).chat_stream(&user_chat("Next?")).await.unwrap();
        let mut text = String::new();
        let mut finished = false;
        while let Some(chunk) = rx.recv().await {
            let chunk = chunk.unwrap();
            text.push_str(&chunk.delta);
            finished = chunk.is_finished;
        }
        assert_eq!(text, "Night raids.");
        assert!(finished);
    }

    #[tokio::test]
    async fn ollama_streams_record_first_visible_token_and_server_stage_timings() {
        let url = fake_ollama(vec![
            (
                200,
                "{\"response\":\"\",\"done\":false}\n{\"response\":\"generated\",\"done\":false}\n{\"response\":\"\",\"done\":true,\"prompt_eval_count\":2,\"eval_count\":3,\"load_duration\":1000000,\"prompt_eval_duration\":4000000,\"eval_duration\":6000000}\n",
            ),
            (
                200,
                "{\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"hidden\"},\"done\":false}\n{\"message\":{\"role\":\"assistant\",\"content\":\"chatted\"},\"done\":false}\n{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"prompt_eval_count\":4,\"eval_count\":5,\"load_duration\":2000000,\"prompt_eval_duration\":5000000,\"eval_duration\":7000000}\n",
            ),
        ])
        .await;
        let provider = provider_at(url);
        let request = GenerateRequest {
            prompt: "stream".into(),
            system: None,
            max_tokens: None,
            temperature: None,
        };

        let ((generated, chatted), report) = run_with_timing(async move {
            let mut generated_stream = provider.stream(&request).await.unwrap();
            let mut generated = String::new();
            while let Some(chunk) = generated_stream.recv().await {
                generated.push_str(&chunk.unwrap().delta);
            }

            let mut chat_stream = provider.chat_stream(&user_chat("stream chat")).await.unwrap();
            let mut chatted = String::new();
            while let Some(chunk) = chat_stream.recv().await {
                chatted.push_str(&chunk.unwrap().delta);
            }
            (generated, chatted)
        })
        .await;

        assert_eq!(generated, "generated");
        assert_eq!(chatted, "chatted");
        assert!(report["stages_ms"]["first_token"].is_u64());
        assert_eq!(report["stages_ms"]["model_load"], 3);
        assert_eq!(report["stages_ms"]["prompt_eval"], 9);
        assert_eq!(report["stages_ms"]["token_generation"], 13);
        assert!(report["stages_ms"]["inference_total"].is_u64());
    }

    #[tokio::test]
    async fn test_ollama_provider_surfaces_missing_model() {
        let url = fake_ollama(vec![(404, r#"{"error":"model 'qwen3.5:9b' not found"}"#)]).await;
        let err = provider_at(url).chat(&user_chat("hi")).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("404"), "{msg}");
        assert!(msg.contains("not found"), "{msg}");
    }

    #[tokio::test]
    async fn detects_local_ollama_model_loaded_by_another_process() {
        let url = fake_ollama(vec![
            (200, r#"{"models":[{"name":"qwen3.5:9b","size_vram":5506859006}]}"#),
        ]).await;
        assert!(provider_at(url).local_model_is_resident("qwen3.5:9b").await);
    }

    #[tokio::test]
    async fn model_residency_detects_cpu_loaded_models_and_valid_empty_list() {
        let url = fake_ollama(vec![
            (
                200,
                r#"{"models":[{"name":"qwen3.5:9b","size":6500000000,"size_vram":0}]}"#,
            ),
            (200, r#"{"models":[]}"#),
        ])
        .await;
        let provider = provider_at(url);

        assert_eq!(provider.model_residency("qwen3.5:9b").await.unwrap(), Some(true));
        assert_eq!(provider.model_residency("qwen3.5:9b").await.unwrap(), Some(false));
    }

    #[tokio::test]
    async fn model_residency_returns_error_for_invalid_response() {
        let url = fake_ollama(vec![
            (200, r#"{"unexpected":[]}"#),
            (200, r#"{"models":[{"size_vram":1000}]}"#),
        ])
        .await;
        let provider = provider_at(url);

        assert!(provider.model_residency("qwen3.5:9b").await.is_err());
        assert!(provider.model_residency("qwen3.5:9b").await.is_err());
    }

    #[test]
    fn local_ollama_base_url_tracks_local_hosts_for_unloading() {
        for base_url in [
            "http://127.0.0.1:11434",
            "http://localhost:11434",
            "http://[::1]:11434",
            "http://0.0.0.0:11434",
            "http://host.docker.internal:11434",
        ] {
            assert_eq!(provider_at(base_url.into()).local_ollama_base_url(), Some(base_url));
        }
        for base_url in [
            "http://192.168.1.10:11434",
            "http://user:pass@localhost:11434",
            "http://localhost:11434?query=value",
        ] {
            assert_eq!(provider_at(base_url.into()).local_ollama_base_url(), None);
        }
    }

    #[tokio::test]
    async fn ollama_load_uses_configured_context_size() {
        let (url, mut requests) = fake_ollama_recording_requests(vec![(
            200,
            r#"{"model":"qwen3.5:9b","done":true,"load_duration":1000000}"#,
        )])
        .await;
        provider_at(url).load_model("qwen3.5:9b").await.unwrap();
        let request = requests.recv().await.unwrap();
        let body = request.split_once("\r\n\r\n").unwrap().1;
        let body: serde_json::Value = serde_json::from_str(body).unwrap();

        assert_eq!(body["options"]["num_ctx"], 262_144);
        assert_eq!(body["keep_alive"], -1);
        assert_eq!(body["stream"], false);
    }

    #[tokio::test]
    async fn test_ollama_provider_lifecycle() {
        let url = fake_ollama(vec![
            (200, r#"{"model":"qwen3.5:9b","done":true}"#),
            (200, r#"{"models":[{"name":"qwen3.5:9b","size_vram":6442450944}]}"#),
            (200, r#"{"model":"qwen3.5:9b","done":true}"#),
            (200, r#"{"models":[]}"#),
        ])
        .await;
        let provider = provider_at(url);

        provider.load_model("qwen3.5:9b").await.unwrap();
        assert!(provider.get_model_status("qwen3.5:9b").await.unwrap().is_loaded);

        let mem = provider.get_memory_usage().await.unwrap();
        assert_eq!(mem.vram_total_mb, 6144);

        provider.unload_model("qwen3.5:9b").await.unwrap();
        assert!(!provider.get_model_status("qwen3.5:9b").await.unwrap().is_loaded);
        assert_eq!(provider.model_residency("qwen3.5:9b").await.unwrap(), Some(false));
    }

    #[tokio::test]
    async fn test_ollama_provider_structured_output_rejects_invalid_json() {
        let url = fake_ollama(vec![(200, r#"{"response":"not json at all","done":true}"#)]).await;
        let res = provider_at(url)
            .structured_output(&StructuredOutputRequest {
                prompt: "plan".into(),
                schema_name: "asset_plan".into(),
                system: None,
                schema: None,
            })
            .await;
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn test_mock_llm_provider() {
        let mock = MockLLMProvider::default();
        assert_eq!(mock.name(), "MockLLMProvider");

        let gen_req = GenerateRequest {
            prompt: "Hello".into(),
            system: None,
            max_tokens: None,
            temperature: None,
        };
        let gen_res = mock.generate(&gen_req).await.unwrap();
        assert!(gen_res.text.contains("Mock response"));

        mock.load_model("qwen3.5:9b").await.unwrap();
        let status = mock.get_status().await.unwrap();
        assert_eq!(status.active_model.as_deref(), Some("qwen3.5:9b"));
        assert_eq!(mock.model_residency("qwen3.5:9b").await.unwrap(), Some(true));

        mock.unload_model("qwen3.5:9b").await.unwrap();
        let status_after = mock.get_status().await.unwrap();
        assert!(status_after.active_model.is_none());
        assert_eq!(mock.model_residency("qwen3.5:9b").await.unwrap(), Some(false));
    }

    async fn run_with_timing<T>(
        action: impl std::future::Future<Output = T>,
    ) -> (T, serde_json::Value) {
        let run_id = uuid::Uuid::new_v4();
        let data_dir = std::env::temp_dir().join(format!("ludium-timing-test-{run_id}"));
        let timing = RuntimeTiming::new(run_id, "llm-provider-test");
        let result = timing.scope(action).await;
        timing.finish(&data_dir, "completed").await;
        let report_path = data_dir
            .join("runtime-timings")
            .join(format!("{run_id}.json"));
        let report: serde_json::Value =
            serde_json::from_slice(&tokio::fs::read(report_path).await.unwrap()).unwrap();
        let _ = tokio::fs::remove_dir_all(data_dir).await;
        (result, report)
    }
}
