//! End-to-end generation against the VecShape and Direct3D-V3 worker.
//!
//! Start the worker with `docker compose -f docker/docker-compose.yml up -d direct3d`.
//!
//!   LUDIUM_E2E_IMAGE=path/to/reference.png cargo test -p ludium-api --test direct3d_e2e -- --ignored --nocapture

use ludium_api::AppState;
use ludium_api::services::{asset_service, generation_service, project_service};
use ludium_core::domain::{
    asset::{AssetCategory, AssetStatus, AssetType},
    job::JobStatus,
    project::{GameEngine, ProjectStage},
};
use ludium_core::storage::{
    repository::{AssetRepository, JobRepository},
    sqlite::SqliteStorage,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[tokio::test]
#[ignore = "needs a running Direct3D-V3 worker and an NVIDIA GPU"]
async fn generate_asset_with_direct3d() {
    let image_path = std::env::var("LUDIUM_E2E_IMAGE").expect("set LUDIUM_E2E_IMAGE");
    let image = std::fs::read(&image_path).expect("read reference image");

    let data_dir = std::env::temp_dir().join(format!("ludium-e2e-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&data_dir).unwrap();
    let storage = SqliteStorage::new(data_dir.join("ludium.db")).await.unwrap();
    let state = AppState::new(Arc::new(storage)).with_data_dir(data_dir.clone());

    let project = project_service::create_project(
        &state,
        "E2E".into(),
        "End-to-end generation".into(),
        GameEngine::Godot,
        ProjectStage::Prototype,
    )
    .await
    .unwrap();
    let asset = asset_service::create_asset(
        &state,
        project.id,
        "Supply Crate".into(),
        AssetType::Prop,
        AssetCategory::Props,
    )
    .await
    .unwrap();

    let job = generation_service::start_generation(
        &state,
        generation_service::GenerateAssetRequest {
            asset_id: asset.id,
            images: vec![generation_service::ReferenceImage {
                bytes: image,
                filename: "crate.png".into(),
            }],
            seed: Some(1),
        },
    )
    .await
    .unwrap();

    let started = Instant::now();
    let mut last = String::new();
    let done = loop {
        let j = JobRepository::get(state.storage.as_ref(), job.id).await.unwrap().unwrap();
        let line = format!("{} {:.0}%", j.status, j.progress * 100.0);
        if line != last {
            println!("[{:>4}s] {line}", started.elapsed().as_secs());
            last = line;
        }
        if j.status.is_terminal() {
            break j;
        }
        assert!(started.elapsed() < Duration::from_secs(1800), "timed out");
        tokio::time::sleep(Duration::from_secs(2)).await;
    };
    assert_eq!(done.status, JobStatus::Ready, "job error: {:?}", done.error);

    let asset = AssetRepository::get(state.storage.as_ref(), asset.id).await.unwrap().unwrap();
    assert_eq!(asset.status, AssetStatus::Review);
    let versions = asset_service::list_asset_versions(&state, asset.id).await.unwrap();
    assert!(!versions.is_empty());
    let v = &versions[0];
    let glb = std::fs::read(&v.version.file_path).unwrap();
    assert_eq!(&glb[0..4], b"glTF");
    let prov = v.provenance.as_ref().unwrap();
    println!("model file: {} ({} bytes)", v.version.file_path, glb.len());
    println!(
        "provenance: {} @ {} seed={:?} pipeline={:?}",
        prov.model, prov.model_version, prov.seed, prov.processing_pipeline
    );
    assert_eq!(prov.seed, Some(1));
    assert_eq!(prov.model, "wushuang98/Direct3D-V3");
    assert_eq!(prov.generation_parameters["worker_parameters"]["resolution"], 512);

    // GPU released for others
    assert!(state.gpu_scheduler.try_acquire().unwrap().is_some());
}

