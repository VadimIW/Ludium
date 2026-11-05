//! Shared helpers for unit tests.

use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// HTTP server on 127.0.0.1 answering each incoming request, in order, with the next
/// `(status, body)` pair as JSON. Returns its base URL.
pub async fn fake_json_server(responses: Vec<(u16, String)>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for (status, body) in responses {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            // Read the full request (headers + content-length body) before replying
            let mut req = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&req).to_string();
                if let Some(head_end) = text.find("\r\n\r\n") {
                    let len = text[..head_end]
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())?
                        })
                        .unwrap_or(0);
                    if req.len() >= head_end + 4 + len {
                        break;
                    }
                }
            }
            let resp = format!(
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });
    format!("http://{addr}")
}

/// Ollama `/api/generate` response whose `response` field is `json` (structured output).
pub fn ollama_generate_body(json: &serde_json::Value) -> String {
    serde_json::json!({ "response": json.to_string(), "done": true }).to_string()
}

/// Response of [`fake_route_server`]: status, content type and body.
pub type FakeResponse = (u16, &'static str, Vec<u8>);

/// HTTP server on 127.0.0.1 that answers every request (concurrently, for as long as the test
/// runs) with `route(request_line)`, e.g. `route("GET /status HTTP/1.1")`. Returns its base URL.
pub async fn fake_route_server(
    route: std::sync::Arc<dyn Fn(&str) -> FakeResponse + Send + Sync>,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let route = route.clone();
            tokio::spawn(async move {
                let mut req = Vec::new();
                let mut buf = [0u8; 8192];
                loop {
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req).to_string();
                    if let Some(head_end) = text.find("\r\n\r\n") {
                        let len = text[..head_end]
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if req.len() >= head_end + 4 + len {
                            break;
                        }
                    }
                }
                let line = String::from_utf8_lossy(&req)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string();
                let (status, ctype, body) = route(&line);
                let head = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(&body).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    format!("http://{addr}")
}

/// Writes a stand-in `blender` executable into `dir` that answers Ludium's worker scripts
/// (analyze, repair, decimate, lod) without Blender: repair appends `REPAIRED` to a copy of the
/// input, decimate halves a reported 100 faces, lod writes one file per `--ratios` entry.
/// Point the `blender_path` setting at it to make Blender-dependent code deterministic.
#[cfg(unix)]
pub fn fake_blender(dir: &std::path::Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join("fake-blender");
    let script = r#"#!/bin/sh
# Called as: blender --background --python <script> -- <args>
script=$(basename "$3"); shift 4
in=""; out=""; outdir=""; ratios="1,0.5"
while [ $# -gt 0 ]; do
  case "$1" in
    --input) in="$2"; shift 2;;
    --output) out="$2"; shift 2;;
    --output-dir) outdir="$2"; shift 2;;
    --ratios) ratios="$2"; shift 2;;
    *) shift;;
  esac
done
case "$script" in
  analyze.py)
    echo '---LUDIUM_ANALYSIS_BEGIN---'
    echo '{"vertex_count":8,"triangle_count":12,"face_count":12,"non_manifold_edges":0,"holes":0,"duplicate_vertices":0,"degenerate_faces":0,"has_uv":true,"has_normals":true,"material_count":1,"overall_score":95,"status":"Healthy"}'
    echo '---LUDIUM_ANALYSIS_END---';;
  repair.py)
    cp "$in" "$out" && printf 'REPAIRED' >> "$out"
    echo '---LUDIUM_REPAIR_BEGIN---'
    echo '{"success":true,"repair_summary":{"doubles_removed":4,"degenerate_dissolved":1,"normals_recalculated":12,"processed_objects":1}}'
    echo '---LUDIUM_REPAIR_END---';;
  decimate.py)
    cp "$in" "$out"
    echo '---LUDIUM_DECIMATE_BEGIN---'
    echo '{"success":true,"decimate_summary":{"initial_faces":100,"final_faces":50}}'
    echo '---LUDIUM_DECIMATE_END---';;
  lod.py)
    mkdir -p "$outdir"
    items=""; i=0
    for r in $(echo "$ratios" | tr ',' ' '); do
      f="$outdir/lod$i.glb"; cp "$in" "$f"
      [ -n "$items" ] && items="$items,"
      items="$items{\"lod\":\"LOD$i\",\"ratio\":$r,\"filepath\":\"$f\",\"face_count\":$((100 / (i + 1))),\"vertex_count\":10}"
      i=$((i + 1))
    done
    echo '---LUDIUM_LOD_BEGIN---'
    echo "{\"success\":true,\"lods\":[$items]}"
    echo '---LUDIUM_LOD_END---';;
  *) echo "unexpected script $script" >&2; exit 2;;
esac
"#;
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}
