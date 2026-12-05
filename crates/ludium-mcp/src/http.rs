//! MCP "Streamable HTTP" transport (POST JSON-RPC to one endpoint), loopback only.
//!
//! `POST /mcp` with a JSON-RPC message or batch returns `application/json`; a message made only
//! of notifications gets `202 Accepted`. The server pushes nothing on its own, so `GET` (the
//! optional server-to-client stream) is `405`. Requests whose `Origin` is not a local address
//! are refused (DNS rebinding protection, as the MCP spec requires); there is no other
//! authentication, which is why the listener must stay on a loopback address.

use crate::server::McpServer;
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub const MCP_PATH: &str = "/mcp";
/// Reference images travel as base64 inside tool arguments
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, PartialEq)]
pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl HttpResponse {
    fn new(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: body.into(),
        }
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        _ => "Error",
    }
}

/// Only pages served from this machine may call the server.
fn origin_allowed(origin: Option<&str>) -> bool {
    let Some(origin) = origin else {
        return true; // not a browser request
    };
    let host = origin
        .split("://")
        .nth(1)
        .unwrap_or(origin)
        .split('/')
        .next()
        .unwrap_or("");
    let host = if host.starts_with('[') {
        host.split(']').next().map(|h| &h[1..]).unwrap_or("")
    } else {
        host.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1" | "tauri.localhost")
        || origin.starts_with("tauri://")
}

/// Handles one HTTP request (method, path, Origin header, body).
pub async fn route(
    server: &McpServer,
    method: &str,
    path: &str,
    origin: Option<&str>,
    body: &str,
) -> HttpResponse {
    if !origin_allowed(origin) {
        return HttpResponse::new(403, r#"{"error":"Origin not allowed"}"#);
    }
    let path = path.split('?').next().unwrap_or(path);
    if path != MCP_PATH {
        return HttpResponse::new(404, format!(r#"{{"error":"Use {MCP_PATH}"}}"#));
    }
    match method {
        "POST" => {}
        "GET" | "DELETE" => {
            return HttpResponse::new(405, r#"{"error":"This server only answers POST requests"}"#);
        }
        _ => return HttpResponse::new(405, r#"{"error":"Method not allowed"}"#),
    }

    // A batch is answered with an array of the responses to its requests
    match serde_json::from_str::<Value>(body) {
        Ok(Value::Array(items)) => {
            if items.is_empty() {
                return HttpResponse::new(400, r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Empty batch"}}"#);
            }
            let mut responses = Vec::new();
            for item in items {
                if let Some(r) = server.handle_message(&item.to_string()).await {
                    responses.push(r);
                }
            }
            if responses.is_empty() {
                HttpResponse::new(202, "")
            } else {
                HttpResponse::new(200, format!("[{}]", responses.join(",")))
            }
        }
        _ => match server.handle_message(body).await {
            Some(r) => HttpResponse::new(200, r),
            None => HttpResponse::new(202, ""),
        },
    }
}

async fn handle_connection(server: Arc<McpServer>, mut stream: TcpStream) {
    let mut buf = Vec::with_capacity(8192);
    let mut chunk = [0u8; 16384];
    let response = loop {
        let n = match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        let Some(head_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            if buf.len() > MAX_HEADER_BYTES {
                break HttpResponse::new(413, r#"{"error":"Headers too large"}"#);
            }
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
        let mut lines = head.lines();
        let mut parts = lines.next().unwrap_or("").split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("").to_string();
        let mut content_length = 0usize;
        let mut origin = None;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let v = v.trim();
                if k.eq_ignore_ascii_case("content-length") {
                    content_length = v.parse().unwrap_or(0);
                } else if k.eq_ignore_ascii_case("origin") {
                    origin = Some(v.to_string());
                }
            }
        }
        if content_length > MAX_BODY_BYTES {
            break HttpResponse::new(413, r#"{"error":"Request too large"}"#);
        }
        let body_start = head_end + 4;
        if buf.len() < body_start + content_length {
            continue;
        }
        let body = String::from_utf8_lossy(&buf[body_start..body_start + content_length]).to_string();
        break route(&server, &method, &path, origin.as_deref(), &body).await;
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.status,
        reason(response.status),
        response.content_type,
        response.body.len()
    );
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream.write_all(response.body.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// Serves MCP on `addr` until the process exits. Refuses non-loopback addresses.
pub async fn serve(
    server: Arc<McpServer>,
    addr: SocketAddr,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if !addr.ip().is_loopback() {
        return Err(format!(
            "Refusing to listen on {addr}: the MCP HTTP server has no authentication; use a loopback address such as 127.0.0.1"
        )
        .into());
    }
    let listener = TcpListener::bind(addr).await?;
    tracing::info!("Ludium MCP Server listening on http://{}{MCP_PATH}", listener.local_addr()?);
    serve_on(server, listener).await
}

/// Serves MCP on an already bound listener.
pub async fn serve_on(
    server: Arc<McpServer>,
    listener: TcpListener,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    loop {
        let (stream, _) = listener.accept().await?;
        tokio::spawn(handle_connection(server.clone(), stream));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_origin_check() {
        assert!(origin_allowed(None));
        assert!(origin_allowed(Some("http://localhost:5173")));
        assert!(origin_allowed(Some("http://127.0.0.1")));
        assert!(origin_allowed(Some("http://[::1]:8080")));
        assert!(origin_allowed(Some("tauri://localhost")));
        assert!(!origin_allowed(Some("https://evil.example")));
        assert!(!origin_allowed(Some("http://localhost.evil.example")));
    }

    async fn test_server() -> McpServer {
        use ludium_api::AppState;
        use ludium_core::storage::sqlite::SqliteStorage;
        McpServer::new(AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap())))
    }

    const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#;
    const INITIALIZED: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;

    #[tokio::test]
    async fn test_routes() {
        let server = test_server().await;
        let r = route(&server, "POST", "/mcp", None, INIT).await;
        assert_eq!(r.status, 200);
        let v: Value = serde_json::from_str(&r.body).unwrap();
        assert_eq!(v["result"]["protocolVersion"], "2025-03-26");

        // Notifications get no body
        assert_eq!(route(&server, "POST", "/mcp", None, INITIALIZED).await.status, 202);

        // Batches are answered in order, notifications skipped
        let batch = format!(
            r#"[{INITIALIZED},{{"jsonrpc":"2.0","id":2,"method":"ping"}},{{"jsonrpc":"2.0","id":3,"method":"tools/list"}}]"#
        );
        let r = route(&server, "POST", "/mcp?x=1", Some("http://localhost:5173"), &batch).await;
        let v: Value = serde_json::from_str(&r.body).unwrap();
        assert_eq!(v.as_array().unwrap().len(), 2);
        assert_eq!(v[0]["id"], 2);
        assert!(v[1]["result"]["tools"].as_array().unwrap().len() > 20);

        assert_eq!(route(&server, "GET", "/mcp", None, "").await.status, 405);
        assert_eq!(route(&server, "POST", "/other", None, INIT).await.status, 404);
        assert_eq!(route(&server, "POST", "/mcp", Some("https://evil.example"), INIT).await.status, 403);
        let bad = route(&server, "POST", "/mcp", None, "{not json").await;
        assert_eq!(bad.status, 200);
        assert!(bad.body.contains("-32700"));

        // Unknown protocol versions get our newest
        let old = INIT.replace("2025-03-26", "1999-01-01");
        let v: Value = serde_json::from_str(&route(&server, "POST", "/mcp", None, &old).await.body).unwrap();
        assert_eq!(v["result"]["protocolVersion"], "2025-06-18");
    }

    #[tokio::test]
    async fn test_over_tcp_and_loopback_only() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve_on(Arc::new(test_server().await), listener));

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\n\r\n{INIT}",
            INIT.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        assert!(resp.contains("Content-Type: application/json"));
        assert!(resp.contains(r#""serverInfo""#));

        let err = serve(Arc::new(test_server().await), "0.0.0.0:0".parse().unwrap()).await.unwrap_err();
        assert!(err.to_string().contains("Refusing"));
    }
}
