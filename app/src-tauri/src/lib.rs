use ludium_api::AppState;
use ludium_core::storage::sqlite::SqliteStorage;
use std::sync::Arc;
use tauri::Manager;

pub mod commands;
use commands::*;

#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            if let Ok(resources) = app.path().resource_dir() {
                ludium_api::services::doctor_service::set_bundled_workers_dir(resources.join("workers"));
            }
            let app_data_dir = app
                .path()
                .app_data_dir()
                .or_else(|_| {
                    std::env::var_os("APPDATA")
                        .map(|a| std::path::PathBuf::from(a).join("com.ludium.dev"))
                        .ok_or(())
                })
                .unwrap_or_else(|_| {
                    std::env::current_exe()
                        .ok()
                        .and_then(|p| p.parent().map(|p| p.join("data")))
                        .unwrap_or_else(|| std::path::PathBuf::from("."))
                });
            if let Err(e) = std::fs::create_dir_all(&app_data_dir) {
                eprintln!(
                    "Failed to create app data directory {:?}: {}",
                    app_data_dir, e
                );
            }
            let db_path = app_data_dir.join("ludium.db");

            let storage =
                tauri::async_runtime::block_on(async { SqliteStorage::new(&db_path).await })
                    .expect("Failed to initialize SQLite storage");

            // Generated models live next to the database; the MCP server uses the same directory
            let app_state = AppState::new(Arc::new(storage)).with_data_dir(app_data_dir.clone());
            app.manage(app_state);

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            greet,
            create_project,
            get_project,
            list_projects,
            update_project,
            set_current_project,
            get_current_project_id,
            get_design,
            save_design,
            update_design,
            create_default_gdd,
            list_assets,
            get_asset,
            create_asset,
            update_asset,
            delete_asset,
            search_assets,
            get_style,
            update_style,
            plan_assets_from_gdd,
            compile_asset_prompt,
            generate_asset_spec,
            save_manual_asset_spec,
            detect_asset_reuse,
            list_jobs,
            get_job,
            create_job,
            cancel_job,
            check_worker_health,
            probe_worker_model,
            list_llm_models,
            generate_asset,
            generate_asset_references,
            generate_reference_views,
            prepare_front_reference,
            regenerate_reference_view,
            edit_reference_view,
            approve_reference_views,
            get_reference_prompts,
            list_asset_references,
            review_asset_reference,
            upload_asset_references,
            get_reference_image_data,
            get_asset_spec,
            set_current_asset_version,
            inspect_asset,
            repair_asset,
            chat_ai,
            list_messages,
            get_runtime_health,
            get_gpu_status,
            get_ai_memory,
            swap_model,
            export_asset,
            optimize_mesh,
            generate_collision,
            get_collision,
            delete_collision,
            mesh_paint,
            mesh_paint_artifact,
            decimate_asset,
            generate_lods,
            list_version_lods,
            get_asset_health,
            list_decisions,
            list_design_gaps,
            record_decision,
            delete_decision,
            list_spec_revisions,
            scan_project_assets,
            list_asset_versions,
            create_asset_variation,
            audit_gdd,
            get_asset_model_data,
            get_app_settings,
            save_app_settings,
            chat_ai_stream,
            apply_asset_plan,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
