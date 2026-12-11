use crate::{
    AppState,
    providers::MockLLMProvider,
    services::{
        asset_service,
        doctor_service::{self, MeshOptimization},
        generation_service::ReferenceImage,
        gpu_scheduler::VramMetrics,
        project_service, reference_service,
    },
    test_support::fake_route_server,
};
use chrono::Utc;
use ludium_core::{
    domain::{
        asset::{AssetCategory, AssetType},
        asset_version::VersionSource,
        project::{GameEngine, ProjectStage},
        reference::{AssetReference, ReferenceSource, ReferenceStatus, ReferenceView},
    },
    storage::{repository::SettingsRepository, sqlite::SqliteStorage},
};
use std::{
    env, fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use uuid::Uuid;

#[test]
fn texture_view_reference_selection_uses_matching_roles_and_primary_material_fallback() {
    use super::PaintReferences;

    let dir = tempfile::tempdir().unwrap();
    let asset_id = Uuid::new_v4();
    let job_id = Uuid::new_v4();
    let other_job_id = Uuid::new_v4();
    let path = |name: &str, exists: bool| {
        let path = dir.path().join(name);
        if exists {
            fs::write(&path, b"reference").unwrap();
        }
        path.to_string_lossy().into_owned()
    };
    let reference = |view, job_id, status, file_path: String| AssetReference {
        id: Uuid::new_v4(),
        asset_id,
        project_id: Uuid::new_v4(),
        file_path,
        source: ReferenceSource::Uploaded,
        status,
        prompt: String::new(),
        negative_prompt: String::new(),
        seed: None,
        model: String::new(),
        model_version: String::new(),
        job_id,
        view,
        created_at: Utc::now(),
    };

    let primary = reference(
        Some(ReferenceView::Left),
        Some(job_id),
        ReferenceStatus::Approved,
        path("left.png", true),
    );
    let front = reference(
        Some(ReferenceView::Front),
        Some(job_id),
        ReferenceStatus::Approved,
        path("front.png", true),
    );
    let unlabeled_sibling = reference(
        None,
        Some(job_id),
        ReferenceStatus::Approved,
        path("unlabeled-sibling.png", true),
    );
    let candidate = reference(
        Some(ReferenceView::Right),
        Some(job_id),
        ReferenceStatus::Candidate,
        path("candidate.png", true),
    );
    let foreign_job = reference(
        Some(ReferenceView::Back),
        Some(other_job_id),
        ReferenceStatus::Approved,
        path("foreign.png", true),
    );
    let missing = reference(
        Some(ReferenceView::Top),
        Some(job_id),
        ReferenceStatus::Approved,
        path("missing.png", false),
    );
    let selected = PaintReferences::assemble(
        primary.clone(),
        vec![
            primary.clone(),
            unlabeled_sibling,
            front.clone(),
            candidate,
            foreign_job,
            missing,
        ],
    )
    .unwrap();

    let (left, left_mode) = selected.for_view(ReferenceView::Left);
    assert_eq!(left.id, primary.id);
    assert_eq!(left_mode, "view");
    let (front_selected, front_mode) = selected.for_view(ReferenceView::Front);
    assert_eq!(front_selected.id, front.id);
    assert_eq!(front_mode, "view");
    let (back_fallback, back_mode) = selected.for_view(ReferenceView::Back);
    assert_eq!(back_fallback.id, primary.id);
    assert_eq!(back_mode, "material");

    // An ordinary explicitly selected image stays isolated from any other generated set.
    let ordinary = reference(
        None,
        None,
        ReferenceStatus::Approved,
        path("ordinary.png", true),
    );
    let isolated = PaintReferences::assemble(ordinary.clone(), vec![front]).unwrap();
    let (ordinary_front, ordinary_front_mode) = isolated.for_view(ReferenceView::Front);
    assert_eq!(ordinary_front.id, ordinary.id);
    assert_eq!(ordinary_front_mode, "view");
    let (ordinary_back, ordinary_back_mode) = isolated.for_view(ReferenceView::Back);
    assert_eq!(ordinary_back.id, ordinary.id);
    assert_eq!(ordinary_back_mode, "material");
}

#[tokio::test]
#[ignore = "CPU integration with a real Blender executable, LUDIUM_TEST_MESH, LUDIUM_TEST_REF and a 512px LUDIUM_TEST_PAINT PNG"]
async fn texture_with_flux_cpu_round_trip() {
    let input = |key| fs::read(env::var(key).unwrap()).unwrap();
    let original = input("LUDIUM_TEST_MESH");
    let paint = input("LUDIUM_TEST_PAINT");
    let posts = Arc::new(AtomicUsize::new(0));
    let count = posts.clone();
    let server = fake_route_server(Arc::new(move |request| {
        let line = request.lines().next().unwrap();
        let json = "application/json";
        if line.starts_with("GET /status ") {
            return (200, json, br#"{"supports_texture_views":true,"supports_material_guidance":true,"model_loaded":false}"#.to_vec());
        }
        if line.starts_with("POST /model/unload ") {
            return (200, json, br#"{"model_loaded":false,"active_jobs":0}"#.to_vec());
        }
        if line.starts_with("POST /generate/texture-view ") {
            if request.contains("test worker failure") {
                return (502, json, br#"{"detail":"test worker failure"}"#.to_vec());
            }
            let fields = ["image", "reference", "mask", "prompt", "seed", "view", "reference_mode"];
            if !fields.iter().all(|f| request.contains(&format!("name=\"{f}\"")))
                || !(request.contains("cobalt enamel") || request.contains("visible surface"))
            {
                return (422, json, b"missing texture inputs".to_vec());
            }
            count.fetch_add(1, Ordering::SeqCst);
            return (200, json, format!(r#"{{"job_id":"{}","status":"queued","progress":0.0}}"#, Uuid::new_v4()).into_bytes());
        }
        if line.starts_with("GET /jobs/") {
            if line.contains("/result/0 ") { return (200, "image/png", paint.clone()); }
            let id = line.split_whitespace().nth(1).unwrap().trim_start_matches("/jobs/");
            return (200, json, format!(r#"{{"job_id":"{id}","status":"completed","progress":1.0,"model_name":"test","model_revision":"fixture","generation_parameters":{{"reference_mode":"material_sample","silhouette_iou":0.91,"aspect_agreement":0.84}}}}"#).into_bytes());
        }
        (404, json, vec![])
    })).await;

    let keep = env::var_os("LUDIUM_TEST_OUTPUT").map(PathBuf::from);
    let dir = keep
        .clone()
        .unwrap_or_else(env::temp_dir)
        .join(format!("ludium-paint-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let mut state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()))
        .with_data_dir(dir.clone());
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
    SettingsRepository::set_setting(state.storage.as_ref(), "image_gen_url", &server)
        .await
        .unwrap();
    let project = project_service::create_project(
        &state,
        "CPU test".into(),
        String::new(),
        GameEngine::Godot,
        ProjectStage::Prototype,
    )
    .await
    .unwrap();
    let asset = asset_service::create_asset(
        &state,
        project.id,
        "Fixture".into(),
        AssetType::Prop,
        AssetCategory::Props,
    )
    .await
    .unwrap();
    let reference = ReferenceImage {
        bytes: input("LUDIUM_TEST_REF"),
        filename: "reference.png".into(),
    };
    let refs = reference_service::add_uploaded_references(&state, &asset, &[reference])
        .await
        .unwrap();
    let source = dir.join("source.glb");
    fs::write(&source, &original).unwrap();
    let first = asset_service::add_asset_version(
        &state,
        asset.id,
        VersionSource::Generated,
        source.to_string_lossy().into(),
        "glb".into(),
        None,
    )
    .await
    .unwrap();
    let operation = MeshOptimization::TextureWithFlux {
        prompt: Some("cobalt enamel".into()),
        seed: Some(731),
        resolution: Some(512),
        reference_id: None,
    };
    let result = doctor_service::optimize_mesh(&state, asset.id, operation)
        .await
        .unwrap();
    let details = result.details;
    let coverage = details["visible_uv_fraction"].as_f64().unwrap();
    let jobs = details["view_jobs"].as_array().unwrap();
    assert!(coverage > 0. && coverage <= 1. && !jobs.is_empty());
    assert_eq!(jobs.len(), posts.load(Ordering::SeqCst));
    assert_eq!(details["reference_id"], refs[0].id.to_string());
    assert!(
        jobs.iter()
            .all(|job| job["reference_id"].as_str().is_some())
    );
    assert!(jobs.iter().all(|job| {
        matches!(job["reference_mode"].as_str(), Some("view" | "material"))
            && job["accepted_reference_mode"].as_str() == Some("material_sample")
            && job["silhouette_iou"].as_f64().is_some()
            && job["aspect_agreement"].as_f64().is_some()
            && job.get("generation_parameters").is_none()
    }));
    let front_job = jobs.iter().find(|job| job["view"] == "front").unwrap();
    assert_eq!(front_job["reference_mode"], "view");
    assert!(
        jobs.iter()
            .filter(|job| job["view"] != "front")
            .all(|job| job["reference_mode"] == "material")
    );
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_ne!(first.id, result.version_id);
    let versions = asset_service::list_asset_versions(&state, asset.id)
        .await
        .unwrap();
    assert_eq!(versions.len(), 2);
    let saved = versions
        .iter()
        .find(|v| v.version_id == result.version_id)
        .unwrap();
    assert_eq!(
        saved
            .provenance
            .as_ref()
            .unwrap()
            .processing_pipeline
            .last()
            .unwrap(),
        "doctor.texture_with_flux"
    );
    assert_eq!(
        asset_service::get_asset(&state, asset.id)
            .await
            .unwrap()
            .unwrap()
            .current_version_id,
        Some(result.version_id)
    );
    let gltf = doctor_service::read_glb_json(&result.file_path).unwrap();
    for mesh in gltf["meshes"].as_array().unwrap() {
        for prim in mesh["primitives"].as_array().unwrap() {
            let material = prim["material"].as_u64().unwrap() as usize;
            let color = &gltf["materials"][material]["pbrMetallicRoughness"]["baseColorTexture"];
            let uv = format!("TEXCOORD_{}", color["texCoord"].as_u64().unwrap_or(0));
            assert!(prim["attributes"][uv].is_u64());
            let tex = &gltf["textures"][color["index"].as_u64().unwrap() as usize];
            assert!(
                gltf["images"][tex["source"].as_u64().unwrap() as usize]["bufferView"].is_u64()
            );
        }
    }
    let triangles = doctor_service::fallback_metrics(&source)
        .unwrap()
        .triangle_count
        .unwrap();
    assert_eq!(
        doctor_service::fallback_metrics(&result.file_path)
            .unwrap()
            .triangle_count,
        Some(triangles)
    );
    eprintln!(
        "Verified {} views, UV coverage {coverage:.4}, {triangles} triangles in both GLBs",
        jobs.len()
    );
    let failed = doctor_service::optimize_mesh(
        &state,
        asset.id,
        MeshOptimization::TextureWithFlux {
            prompt: Some("test worker failure".into()),
            seed: None,
            resolution: Some(512),
            reference_id: None,
        },
    )
    .await
    .unwrap_err();
    assert!(
        failed.to_string().contains("test worker failure"),
        "{failed}"
    );
    assert_eq!(
        asset_service::list_asset_versions(&state, asset.id)
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        asset_service::get_asset(&state, asset.id)
            .await
            .unwrap()
            .unwrap()
            .current_version_id,
        Some(result.version_id)
    );
    if keep.is_none() {
        fs::remove_dir_all(dir).unwrap();
    }
}
