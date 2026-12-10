use crate::protocol::{JsonRpcRequest, JsonRpcResponse};
use crate::tools::{call_tool, list_tools};
use ludium_api::app_state::AppState;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// MCP protocol revisions this server can speak, oldest first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];

pub struct McpServer {
    state: AppState,
}

impl McpServer {
    pub fn new(state: AppState) -> Self {
        Self { state }
    }

    pub fn app_state(&self) -> &AppState {
        &self.state
    }

    /// Handles an incoming JSON-RPC string message and returns the response string (or None if a notification)
    pub async fn handle_message(&self, raw_message: &str) -> Option<String> {
        let trimmed = raw_message.trim();
        if trimmed.is_empty() {
            return None;
        }

        let request: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(req) => req,
            Err(e) => {
                let err_resp =
                    JsonRpcResponse::error(None, -32700, format!("Parse error: {}", e), None);
                return Some(serde_json::to_string(&err_resp).unwrap_or_default());
            }
        };

        let response = self.handle_request(request).await;
        response.map(|r| serde_json::to_string(&r).unwrap_or_default())
    }

    /// Handles a typed JSON-RPC request
    pub async fn handle_request(&self, request: JsonRpcRequest) -> Option<JsonRpcResponse> {
        // Handle notifications (no id) per JSON-RPC 2.0:
        // "The Server MUST NOT reply to a Notification"
        let is_notification = request.id.is_none();

        match request.method.as_str() {
            "initialize" => {
                if is_notification {
                    return None;
                }
                // Answer with the client's version when it is one we speak (tools only:
                // tools/list and tools/call are the same in all of them), else our newest
                let requested = request
                    .params
                    .as_ref()
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(|v| v.as_str());
                let version = requested
                    .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
                    .unwrap_or(SUPPORTED_PROTOCOL_VERSIONS[SUPPORTED_PROTOCOL_VERSIONS.len() - 1]);
                let result = json!({
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": "ludium-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": "Ludium tools persist game projects, GDD sections, art direction, asset specifications and decisions in the desktop workspace. Use game.list_projects to resolve the requested project and pass its ID for writes. For content authored in this conversation, use the direct save or update tools. Read the stored record back to verify a write."
                });
                Some(JsonRpcResponse::success(request.id, result))
            }

            "notifications/initialized" => {
                // Client acknowledges initialization. No response needed for notification.
                None
            }

            "ping" => {
                if is_notification {
                    None
                } else {
                    Some(JsonRpcResponse::success(request.id, json!({})))
                }
            }

            "tools/list" => {
                if is_notification {
                    return None;
                }
                let tools = list_tools();
                let result = json!({
                    "tools": tools
                });
                Some(JsonRpcResponse::success(request.id, result))
            }

            "tools/call" => {
                let params = match request.params {
                    Some(Value::Object(map)) => Value::Object(map),
                    _ => json!({}),
                };
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                let arguments = match params.get("arguments") {
                    Some(Value::Object(map)) => Value::Object(map.clone()),
                    _ => json!({}),
                };

                let tool_res = call_tool(&self.state, name, &arguments).await;
                if is_notification {
                    None
                } else {
                    Some(JsonRpcResponse::success(request.id, json!(tool_res)))
                }
            }

            other => {
                if is_notification {
                    None
                } else {
                    Some(JsonRpcResponse::error(
                        request.id,
                        -32601,
                        format!("Method not found: {}", other),
                        None,
                    ))
                }
            }
        }
    }

    /// Runs the MCP server over standard I/O (JSON-RPC line by line)
    pub async fn run_stdio(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let stdin = tokio::io::stdin();
        let mut reader = BufReader::new(stdin).lines();
        let mut stdout = tokio::io::stdout();

        tracing::info!("Ludium MCP Server listening on stdio");

        loop {
            match reader.next_line().await {
                Ok(Some(line)) => {
                    if let Some(resp_str) = self.handle_message(&line).await {
                        if let Err(e) = stdout.write_all(resp_str.as_bytes()).await {
                            tracing::error!("Failed to write to stdout: {}", e);
                            break;
                        }
                        let _ = stdout.write_all(b"\n").await;
                        let _ = stdout.flush().await;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    tracing::warn!("Transient read error on stdio: {}", e);
                    continue;
                }
            }
        }

        Ok(())
    }
}
