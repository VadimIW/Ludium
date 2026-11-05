use ludium_api::AppState;
use ludium_core::storage::sqlite::SqliteStorage;
use ludium_mcp::server::McpServer;
use std::path::PathBuf;
use std::sync::Arc;

const DEFAULT_HTTP_ADDR: &str = "127.0.0.1:8765";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Write all logs to stderr so stdout remains exclusively JSON-RPC 2.0
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let db_path = if let Ok(custom_path) = std::env::var("LUDIUM_DB_PATH") {
        PathBuf::from(custom_path)
    } else if let Ok(app_data) = std::env::var("APPDATA") {
        let tauri_dir = PathBuf::from(&app_data).join("com.ludium.dev");
        let tauri_path = tauri_dir.join("ludium.db");
        let legacy_dir = PathBuf::from(&app_data).join("ludium");
        let legacy_path = legacy_dir.join("ludium.db");
        let local_db = PathBuf::from("ludium.db");

        if tauri_path.exists() {
            tauri_path
        } else if legacy_path.exists() {
            legacy_path
        } else if std::fs::create_dir_all(&tauri_dir).is_ok() {
            tauri_path
        } else {
            local_db
        }
    } else {
        let home_dir = std::env::var("HOME").ok().map(PathBuf::from);
        let unix_tauri_db = home_dir.as_ref().map(|h| {
            #[cfg(target_os = "macos")]
            {
                h.join("Library/Application Support/com.ludium.dev/ludium.db")
            }
            #[cfg(not(target_os = "macos"))]
            {
                std::env::var("XDG_DATA_HOME")
                    .ok()
                    .map(|x| PathBuf::from(x).join("com.ludium.dev/ludium.db"))
                    .unwrap_or_else(|| h.join(".local/share/com.ludium.dev/ludium.db"))
            }
        });
        let local_db = PathBuf::from("ludium.db");

        if let Some(unix_db) = unix_tauri_db {
            if unix_db.exists()
                || unix_db
                    .parent()
                    .map(|p| std::fs::create_dir_all(p).is_ok())
                    .unwrap_or(false)
            {
                unix_db
            } else {
                local_db
            }
        } else {
            local_db
        }
    };

    eprintln!("[ludium-mcp] Connecting to SQLite storage: {:?}", db_path);
    let storage = SqliteStorage::new(&db_path).await?;
    // Same data directory as the desktop app (next to the database): shared project files and
    // the global GPU lock, so agent-started generations never overlap with the app's
    let data_dir = std::env::var_os("LUDIUM_DATA_DIR")
        .map(PathBuf::from)
        .or_else(|| db_path.parent().map(|p| p.to_path_buf()))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("."));
    eprintln!("[ludium-mcp] Data directory: {:?}", data_dir);
    let state = AppState::new(Arc::new(storage)).with_data_dir(data_dir);
    let server = McpServer::new(state);

    // `--http [ADDR]` (or LUDIUM_MCP_HTTP=ADDR) serves Streamable HTTP; stdio otherwise
    let args: Vec<String> = std::env::args().skip(1).collect();
    let http_addr = match args.iter().position(|a| a == "--http") {
        Some(i) => Some(
            args.get(i + 1)
                .filter(|a| !a.starts_with("--"))
                .cloned()
                .unwrap_or_else(|| DEFAULT_HTTP_ADDR.to_string()),
        ),
        None => std::env::var("LUDIUM_MCP_HTTP").ok().filter(|a| !a.is_empty()),
    };
    if let Some(addr) = http_addr {
        let addr: std::net::SocketAddr = addr
            .parse()
            .map_err(|e| format!("Invalid --http address '{addr}': {e}"))?;
        eprintln!("[ludium-mcp] Server ready on http://{addr}{}", ludium_mcp::http::MCP_PATH);
        return ludium_mcp::http::serve(Arc::new(server), addr).await;
    }

    eprintln!("[ludium-mcp] Server ready. Listening for JSON-RPC 2.0 messages on stdio...");
    server.run_stdio().await?;

    Ok(())
}
