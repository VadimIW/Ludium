use chrono::Utc;
use ludium_api::AppState;
use ludium_api::providers::MockLLMProvider;
use ludium_api::services::{
    asset_service,
    generation_service::{self, GeometryMode},
    gpu_scheduler::VramMetrics,
    project_service,
    reference_service,
};
use ludium_core::domain::{
    asset::{Asset, AssetCategory, AssetType},
    job::{Job, JobStatus},
    project::{GameEngine, ProjectStage},
    reference::{AssetReference, ReferenceSource, ReferenceStatus, ReferenceView},
};
use ludium_core::storage::{
    repository::{JobRepository, ReferenceRepository, SettingsRepository},
    sqlite::SqliteStorage,
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use uuid::Uuid;

#[derive(Clone, Copy)]
enum WorkerBehavior {
    Complete,
    InvalidMetadata,
    NoMultiviewCapability,
}

#[derive(Default)]
struct WorkerCapture {
    multiview_submissions: Vec<Vec<u8>>,
    result_downloads: usize,
}

struct TestContext {
    state: AppState,
    asset: Asset,
    data_dir: PathBuf,
}

fn tiny_glb() -> Vec<u8> {
    let json = br#"{"asset":{"version":"2.0"},"accessors":[{"count":3,"type":"VEC3","componentType":5126},{"count":3,"type":"SCALAR","componentType":5123}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]}"#;
    let mut padded = json.to_vec();
    while padded.len() % 4 != 0 {
        padded.push(b' ');
    }
    let mut glb = Vec::new();
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&((12 + 8 + padded.len()) as u32).to_le_bytes());
    glb.extend_from_slice(&(padded.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&padded);
    glb
}

fn valid_multiview_metadata() -> Value {
    let mut reference_hashes = serde_json::Map::new();
    for (index, view) in ReferenceView::ORDER.into_iter().enumerate() {
        reference_hashes.insert(view.to_string(), Value::String(format!("{:064x}", index + 1)));
    }
    json!({
        "mode": "multiview_to_3d",
        "coarse_geometry_sha256": "a".repeat(64),
        "reference_sha256": reference_hashes,
    })
}

async fn read_http_request(stream: &mut TcpStream) -> Vec<u8> {
    let mut request = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let count = stream.read(&mut buffer).await.unwrap_or(0);
        if count == 0 {
            break;
        }
        request.extend_from_slice(&buffer[..count]);
        let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n") else {
            continue;
        };
        let headers = String::from_utf8_lossy(&request[..header_end]);
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())?
            })
            .unwrap_or(0);
        if request.len() >= header_end + 4 + content_length {
            break;
        }
    }
    request
}

async fn fake_multiview_worker(
    behavior: WorkerBehavior,
    capture: Arc<Mutex<WorkerCapture>>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let capture = capture.clone();
            tokio::spawn(async move {
                let request = read_http_request(&mut stream).await;
                let text = String::from_utf8_lossy(&request).to_string();
                let request_line = text.lines().next().unwrap_or_default();
                let (status, content_type, response): (u16, &str, Vec<u8>) =
                    if request_line.starts_with("GET /status") {
                        let supports_multiview = !matches!(behavior, WorkerBehavior::NoMultiviewCapability);
                        let body = json!({
                            "model_name": "fake-six-view-geometry",
                            "model_revision": "unit-test",
                            "model_loaded": false,
                            "supports_multiview_geometry": supports_multiview,
                        });
                        (200, "application/json", body.to_string().into_bytes())
                    } else if request_line.starts_with("POST /model/unload") {
                        (200, "application/json", br#"{"model_loaded":false}"#.to_vec())
                    } else if request_line.starts_with("POST /generate/multiview-to-3d") {
                        capture.lock().unwrap().multiview_submissions.push(request.clone());
                        (
                            200,
                            "application/json",
                            br#"{"job_id":"multiview-job","status":"queued","progress":0.0,"seed":37}"#.to_vec(),
                        )
                    } else if request_line.starts_with("GET /jobs/multiview-job/result") {
                        capture.lock().unwrap().result_downloads += 1;
                        (200, "model/gltf-binary", tiny_glb())
                    } else if request_line.starts_with("GET /jobs/multiview-job") {
                        let mut parameters = valid_multiview_metadata();
                        if matches!(behavior, WorkerBehavior::InvalidMetadata) {
                            parameters["coarse_geometry_sha256"] = json!("invalid-hash");
                        }
                        let body = json!({
                            "job_id": "multiview-job",
                            "status": "completed",
                            "progress": 1.0,
                            "seed": 37,
                            "model_name": "fake-six-view-geometry",
                            "model_revision": "unit-test",
                            "generation_parameters": parameters,
                        });
                        (200, "application/json", body.to_string().into_bytes())
                    } else if request_line.starts_with("DELETE /jobs/") {
                        (200, "application/json", br#"{"status":"cancelled"}"#.to_vec())
                    } else {
                        (404, "application/json", br#"{"detail":"not found"}"#.to_vec())
                    };
                let headers = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    response.len()
                );
                let _ = stream.write_all(headers.as_bytes()).await;
                let _ = stream.write_all(&response).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    format!("http://{address}")
}

async fn setup(worker_url: &str) -> TestContext {
    let data_dir = std::env::temp_dir().join(format!("ludium-multiview-test-{}", Uuid::new_v4()));
    let storage = SqliteStorage::new(":memory:").await.unwrap();
    let mut state = AppState::new(Arc::new(storage)).with_data_dir(data_dir.clone());
    state.llm_provider = Arc::new(MockLLMProvider::default());
    state
        .gpu_scheduler
        .set_simulated_vram(Some(VramMetrics {
            total_mb: 16384,
            used_mb: 1024,
            free_mb: 15360,
            queried_at: Utc::now(),
            is_hardware_reported: true,
        }))
        .await;
    SettingsRepository::set_setting(state.storage.as_ref(), "geometry_url", worker_url)
        .await
        .unwrap();
    SettingsRepository::set_setting(state.storage.as_ref(), "auto_repair", "false")
        .await
        .unwrap();
    let project = project_service::create_project(
        &state,
        "Multiview test".into(),
        "Fake worker regression coverage".into(),
        GameEngine::Godot,
        ProjectStage::Prototype,
    )
    .await
    .unwrap();
    let asset = asset_service::create_asset(
        &state,
        project.id,
        "Six-view prop".into(),
        AssetType::Prop,
        AssetCategory::Props,
    )
    .await
    .unwrap();
    TestContext { state, asset, data_dir }
}

async fn save_view_set(context: &TestContext, views: &[ReferenceView], set_id: Uuid) {
    let directory = context.data_dir.join("references");
    std::fs::create_dir_all(&directory).unwrap();
    let mut references = Vec::with_capacity(views.len());
    for view in views {
        let path = directory.join(format!("{view}.png"));
        std::fs::write(&path, format!("PNG-{view}-unique")).unwrap();
        references.push(AssetReference {
            id: Uuid::new_v4(),
            asset_id: context.asset.id,
            project_id: context.asset.project_id,
            file_path: path.to_string_lossy().into_owned(),
            source: ReferenceSource::Generated,
            status: ReferenceStatus::Candidate,
            prompt: "six-view test".into(),
            negative_prompt: String::new(),
            seed: Some(23),
            model: "fake-view-worker".into(),
            model_version: "unit-test".into(),
            job_id: Some(set_id),
            view: Some(*view),
            created_at: Utc::now(),
        });
    }
    if views.len() == ReferenceView::ORDER.len() {
        ReferenceRepository::save_reference_set(context.state.storage.as_ref(), &references)
            .await
            .unwrap();
        reference_service::approve_reference_views(&context.state, context.asset.id, set_id)
            .await
            .unwrap();
    } else {
        for reference in references {
            let mut reference = reference;
            reference.status = ReferenceStatus::Approved;
            ReferenceRepository::save_reference(context.state.storage.as_ref(), &reference)
                .await
                .unwrap();
        }
    }
}

async fn wait_terminal(state: &AppState, job_id: Uuid) -> Job {
    for _ in 0..400 {
        let job = JobRepository::get(state.storage.as_ref(), job_id).await.unwrap().unwrap();
        if job.status.is_terminal() {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("generation job {job_id} did not finish");
}

async fn start_multiview(context: &TestContext, set_id: Uuid) -> Job {
    generation_service::start_generation_with_mode(
        &context.state,
        generation_service::GenerateAssetRequest {
            asset_id: context.asset.id,
            images: vec![],
            seed: Some(37),
        },
        GeometryMode::Multiview,
        Some(set_id),
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn explicit_multiview_rejects_an_incomplete_set_without_creating_a_version() {
    let capture = Arc::new(Mutex::new(WorkerCapture::default()));
    let worker_url = fake_multiview_worker(WorkerBehavior::Complete, capture.clone()).await;
    let context = setup(&worker_url).await;
    let set_id = Uuid::new_v4();
    save_view_set(&context, &ReferenceView::ORDER[..5], set_id).await;

    let result = generation_service::start_generation_with_mode(
        &context.state,
        generation_service::GenerateAssetRequest {
            asset_id: context.asset.id,
            images: vec![],
            seed: Some(37),
        },
        GeometryMode::Multiview,
        Some(set_id),
    )
    .await;

    assert!(result.is_err());
    assert!(asset_service::list_asset_versions(&context.state, context.asset.id).await.unwrap().is_empty());
    assert!(capture.lock().unwrap().multiview_submissions.is_empty());
    let _ = std::fs::remove_dir_all(context.data_dir);
}

#[tokio::test]
async fn complete_approved_view_set_sends_six_images_and_records_provenance_hashes() {
    let capture = Arc::new(Mutex::new(WorkerCapture::default()));
    let worker_url = fake_multiview_worker(WorkerBehavior::Complete, capture.clone()).await;
    let context = setup(&worker_url).await;
    let set_id = Uuid::new_v4();
    save_view_set(&context, &ReferenceView::ORDER, set_id).await;

    let job = start_multiview(&context, set_id).await;
    let finished = wait_terminal(&context.state, job.id).await;
    assert_eq!(finished.status, JobStatus::Ready, "{:?}", finished.error);

    let captured = capture.lock().unwrap();
    assert_eq!(captured.multiview_submissions.len(), 1);
    assert_eq!(captured.result_downloads, 1);
    let request = String::from_utf8_lossy(&captured.multiview_submissions[0]);
    for view in ReferenceView::ORDER {
        assert!(request.contains(&format!("name=\"{view}\"; filename=\"{view}.png\"")), "missing {view} part");
        assert!(request.contains(&format!("PNG-{view}-unique")), "missing distinct {view} image");
    }
    drop(captured);

    let versions = asset_service::list_asset_versions(&context.state, context.asset.id).await.unwrap();
    assert_eq!(versions.len(), 1);
    let version = &versions[0];
    assert!(std::fs::read(&version.version.file_path).unwrap().starts_with(b"glTF"));
    let provenance = version.provenance.as_ref().unwrap();
    assert_eq!(provenance.generation_parameters["mode"], "multiview_to_3d");
    assert_eq!(provenance.generation_parameters["view_set_id"], set_id.to_string());
    assert_eq!(provenance.generation_parameters["reference_ids"].as_array().unwrap().len(), 6);
    assert_eq!(provenance.generation_parameters["reference_views"].as_array().unwrap().len(), 6);
    assert_eq!(provenance.reference_images.len(), 6);
    assert!(provenance.reference_images.iter().all(|path| std::path::Path::new(path).is_file()));
    assert_eq!(provenance.generation_parameters["worker_parameters"]["mode"], "multiview_to_3d");
    let worker_hashes = &provenance.generation_parameters["worker_parameters"]["reference_sha256"];
    for (index, view) in ReferenceView::ORDER.into_iter().enumerate() {
        let hash = worker_hashes[view.to_string()].as_str().unwrap();
        assert_eq!(hash, format!("{:064x}", index + 1));
    }
    let coarse_hash = provenance.generation_parameters["worker_parameters"]["coarse_geometry_sha256"]
        .as_str()
        .unwrap();
    assert_eq!(coarse_hash, "a".repeat(64));
    let _ = std::fs::remove_dir_all(context.data_dir);
}

#[tokio::test]
async fn worker_without_multiview_capability_fails_without_submitting_or_creating_a_version() {
    let capture = Arc::new(Mutex::new(WorkerCapture::default()));
    let worker_url = fake_multiview_worker(WorkerBehavior::NoMultiviewCapability, capture.clone()).await;
    let context = setup(&worker_url).await;
    let set_id = Uuid::new_v4();
    save_view_set(&context, &ReferenceView::ORDER, set_id).await;

    let job = start_multiview(&context, set_id).await;
    let finished = wait_terminal(&context.state, job.id).await;
    assert_eq!(finished.status, JobStatus::Failed);
    assert!(finished.error.unwrap().contains("six-view reconstruction"));
    assert!(capture.lock().unwrap().multiview_submissions.is_empty());
    assert!(asset_service::list_asset_versions(&context.state, context.asset.id).await.unwrap().is_empty());
    let _ = std::fs::remove_dir_all(context.data_dir);
}

#[tokio::test]
async fn worker_with_invalid_multiview_metadata_does_not_produce_a_successful_version() {
    let capture = Arc::new(Mutex::new(WorkerCapture::default()));
    let worker_url = fake_multiview_worker(WorkerBehavior::InvalidMetadata, capture.clone()).await;
    let context = setup(&worker_url).await;
    let set_id = Uuid::new_v4();
    save_view_set(&context, &ReferenceView::ORDER, set_id).await;

    let job = start_multiview(&context, set_id).await;
    let finished = wait_terminal(&context.state, job.id).await;
    assert_eq!(finished.status, JobStatus::Failed);
    assert!(finished.error.unwrap().contains("input fingerprints"));
    let captured = capture.lock().unwrap();
    assert_eq!(captured.multiview_submissions.len(), 1);
    assert_eq!(captured.result_downloads, 0);
    drop(captured);
    assert!(asset_service::list_asset_versions(&context.state, context.asset.id).await.unwrap().is_empty());
    let _ = std::fs::remove_dir_all(context.data_dir);
}
