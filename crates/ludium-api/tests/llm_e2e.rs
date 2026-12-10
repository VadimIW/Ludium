//! Step-4 AI features against a real local LLM.
//!
//! Ignored by default. Run with Ollama up and the model pulled:
//!
//!   LUDIUM_E2E_OLLAMA=http://127.0.0.1:11434 LUDIUM_E2E_MODEL=qwen3.5:9b \
//!     cargo test -p ludium-api --test llm_e2e -- --ignored --nocapture

use ludium_api::AppState;
use ludium_api::providers::{ChatMessage, ChatRequest};
use ludium_api::services::{gdd_service, gpu_runtime, llm_config, llm_service, planner_service, project_service};
use ludium_core::domain::{
    asset::AssetCategory,
    project::{GameEngine, ProjectStage},
};
use ludium_core::storage::{repository::SettingsRepository, sqlite::SqliteStorage};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[tokio::test]
#[ignore = "needs a running Ollama with the model pulled"]
async fn ai_reads_the_project() {
    let url = std::env::var("LUDIUM_E2E_OLLAMA").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
    let model = std::env::var("LUDIUM_E2E_MODEL").unwrap_or_else(|_| "qwen3.5:9b".into());

    let storage = SqliteStorage::new(":memory:").await.unwrap();
    let state = AppState::new(Arc::new(storage));
    for (k, v) in [
        ("llm_provider", "ollama"),
        ("llm_base_url", url.as_str()),
        ("llm_model", model.as_str()),
        ("llm_context_size", "32768"),
    ] {
        SettingsRepository::set_setting(state.storage.as_ref(), k, v).await.unwrap();
    }

    let project = project_service::create_project(
        &state,
        "Таверна у леса".into(),
        "Хочу сделать 3D survival management игру. Игрок управляет маленькой таверной возле опасного \
         леса. Днём нужно развивать таверну, ночью защищаться от существ."
            .into(),
        GameEngine::Godot,
        ProjectStage::Prototype,
    )
    .await
    .unwrap();
    gdd_service::create_default_gdd(&state, project.id, &project.name).await.unwrap();

    // 1. Streamed chat turn
    let t = Instant::now();
    let tokens = Arc::new(Mutex::new(0usize));
    let counter = tokens.clone();
    let on_token = move |_: &str| *counter.lock().unwrap() += 1;
    let reply = llm_service::chat_ai_streaming(
        &state,
        llm_service::ChatAiRequest {
            project_id: project.id,
            message: "С чего начнём проработку дизайна?".into(),
            provider: None,
            model: None,
            base_url: None,
            api_key: None,
        },
        Some(&on_token),
    )
    .await
    .expect("chat");
    println!(
        "\n=== CHAT ({:?}, {} streamed chunks, provider {}) ===\n{}\n",
        t.elapsed(),
        tokens.lock().unwrap(),
        reply.provider_used,
        reply.assistant_message.content
    );
    assert!(*tokens.lock().unwrap() > 1, "answer should arrive in several chunks");

    // 2. Asset plan
    let t = Instant::now();
    let plan = planner_service::plan_assets_from_gdd(&state, project.id).await.expect("plan");
    println!("=== PLAN ({:?}, {} assets) ===", t.elapsed(), plan.len());
    for item in &plan {
        println!("- {} | {:?}/{:?} | {} | {}", item.name, item.asset_type, item.category, item.priority, item.reason);
    }
    assert!(!plan.is_empty());

    // 3. Spec for the first planned asset
    let created = planner_service::apply_asset_plan(&state, project.id, plan[..1].to_vec())
        .await
        .unwrap();
    let t = Instant::now();
    let spec = planner_service::generate_asset_spec(
        &state,
        project.id,
        Some(created[0].id),
        &created[0].name,
        created[0].category,
    )
    .await
    .expect("spec");
    println!(
        "\n=== SPEC ({:?}) {} ===\n{}\nstyle: {}\ntris: {:?} dims: {:?}",
        t.elapsed(),
        created[0].name,
        spec.description,
        spec.visual.style,
        spec.geometry.max_triangles,
        spec.dimensions.as_ref().map(|d| (d.height_m, d.width_m, d.depth_m))
    );
    let _ = AssetCategory::Props;

    // 4. AI critique
    let t = Instant::now();
    let audit = gdd_service::audit_gdd(&state, project.id).await.expect("audit");
    println!("\n=== CRITIQUE ({:?}) score {} ===\n{}", t.elapsed(), audit.overall_score, audit.summary);
    for gap in audit.gaps.iter().take(6) {
        println!("- [{:?}] {}: {}", gap.severity, gap.title, gap.description);
    }
    println!("orphans: {:?}", audit.orphan_entities);
}

#[tokio::test]
#[ignore = "needs an idle local Ollama and GPU with the model already pulled"]
async fn cold_chat_and_release_before_generation() {
    let url = std::env::var("LUDIUM_E2E_OLLAMA").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
    let model = std::env::var("LUDIUM_E2E_MODEL").unwrap_or_else(|_| "qwen3.5:9b".into());
    let dir = std::env::var_os("LUDIUM_E2E_TIMING_DIR").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("ludium-llm-timings-{}", uuid::Uuid::new_v4())));
    let storage = SqliteStorage::new(":memory:").await.unwrap();
    let state = AppState::new(Arc::new(storage)).with_data_dir(dir.clone());
    for (key, value) in [
        ("llm_provider", "ollama"),
        ("llm_base_url", url.as_str()),
        ("llm_model", model.as_str()),
        ("llm_context_size", "32768"),
    ] {
        SettingsRepository::set_setting(state.storage.as_ref(), key, value).await.unwrap();
    }
    let llm = llm_config::resolve_llm(&state).await;
    assert!(llm.uses_local_gpu, "expected a local Ollama endpoint");
    assert_eq!(llm.provider.model_residency(&model).await.unwrap(), Some(false), "test requires a cold model");

    let request = ChatRequest {
        messages: vec![ChatMessage::new("user", "Describe a game supply crate in exactly one short sentence.")],
        max_tokens: Some(24),
        temperature: Some(0.0),
        ..Default::default()
    };
    let answer = llm_config::run_llm(&state, &llm, async {
        let mut stream = llm.provider.chat_stream(&request).await?;
        let mut answer = String::new();
        while let Some(chunk) = stream.recv().await {
            answer.push_str(&chunk?.delta);
        }
        Ok(answer)
    }).await;
    let loaded = llm.provider.model_residency(&model).await;
    let gpu_memory = llm.provider.get_status().await.map(|status| status.vram_used_mb);
    let stopped = gpu_runtime::stop_local_runtime(&state).await;

    assert!(!answer.expect("chat succeeded").is_empty());
    assert_eq!(loaded.unwrap(), Some(true));
    assert!(gpu_memory.unwrap().is_some_and(|used| used > 0), "expected GPU inference");
    stopped.expect("switch to generation released Ollama");
    assert_eq!(llm.provider.model_residency(&model).await.unwrap(), Some(false));
    println!("Runtime timing reports: {}", dir.join("runtime-timings").display());
}
