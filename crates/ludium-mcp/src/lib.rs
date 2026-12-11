//! Ludium MCP Server
//!
//! Model Context Protocol (MCP) server implementing JSON-RPC 2.0 over stdio and Streamable
//! HTTP (`POST /mcp`, loopback only), connecting external AI agents directly to Ludium's
//! game design, asset planning, and 3D generation capabilities.

mod asset_workflow_tools;
mod design_tools;
pub mod http;
mod project_tools;
pub mod protocol;
pub mod server;
pub mod tools;

pub use protocol::{JsonRpcError, JsonRpcRequest, JsonRpcResponse, ToolCallResult, ToolDefinition};
pub use server::McpServer;

#[cfg(test)]
mod tests {
    use super::*;
    use ludium_api::app_state::AppState;
    use ludium_core::{
        domain::project::{CreateProjectRequest, GameEngine, ProjectStage},
        storage::{repository::ProjectRepository, sqlite::SqliteStorage},
    };
    use serde_json::json;
    use std::sync::Arc;

    async fn setup_test_server() -> (McpServer, uuid::Uuid) {
        let storage = SqliteStorage::new(":memory:").await.unwrap();
        let state = AppState::new(Arc::new(storage));

        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "MCP Test Project".into(),
                description: "Testing MCP protocol and tools".into(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();

        state.set_current_project(project.id).await;

        // Tests never reach a real LLM: point the provider at a closed port
        ludium_core::storage::repository::SettingsRepository::set_setting(
            state.storage.as_ref(),
            "llm_base_url",
            "http://127.0.0.1:9",
        )
        .await
        .unwrap();

        let _ = ludium_api::services::gdd_service::create_default_gdd(
            &state,
            project.id,
            &project.name,
        )
        .await;

        (McpServer::new(state), project.id)
    }

    #[tokio::test]
    async fn test_mcp_initialize() {
        let (server, _) = setup_test_server().await;

        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "clientInfo": { "name": "test-client", "version": "1.0.0" }
            }
        });

        let resp_str = server
            .handle_message(&req.to_string())
            .await
            .expect("response expected");
        let resp: serde_json::Value = serde_json::from_str(&resp_str).unwrap();

        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["serverInfo"]["name"], "ludium-mcp");
        assert!(resp["result"]["capabilities"]["tools"].is_object());
    }

    #[tokio::test]
    async fn test_mcp_tools_list() {
        let (server, _) = setup_test_server().await;

        let req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        });

        let resp_str = server.handle_message(&req.to_string()).await.unwrap();
        let resp: serde_json::Value = serde_json::from_str(&resp_str).unwrap();

        let tools = resp["result"]["tools"].as_array().expect("tools array");
        assert!(tools.len() >= 16);

        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"game.get_project"));
        assert!(names.contains(&"game.get_design"));
        assert!(names.contains(&"game.update_design"));
        assert!(names.contains(&"asset.list"));
        assert!(names.contains(&"asset.get"));
        assert!(names.contains(&"asset.create"));
        assert!(names.contains(&"asset.update"));
        assert!(names.contains(&"asset.search"));
        assert!(names.contains(&"asset.generate_spec"));
        assert!(names.contains(&"asset.generate"));
        assert!(names.contains(&"asset.optimize"));
        assert!(names.contains(&"asset.inspect"));
        assert!(names.contains(&"asset.export"));

        assert!(names.contains(&"asset.decimate"));
        assert!(names.contains(&"asset.lod"));
        assert!(names.contains(&"asset.scan"));
        assert!(names.contains(&"game.audit"));
        assert!(names.contains(&"style.get"));
        assert!(names.contains(&"style.update"));
        assert!(names.contains(&"jobs.list"));
        assert!(names.contains(&"jobs.get"));
        assert!(names.contains(&"asset.generate_reference"));
        assert!(names.contains(&"asset.regenerate_reference_view"));
        assert!(names.contains(&"asset.list_references"));
        assert!(names.contains(&"asset.review_reference"));
        assert!(names.contains(&"asset.history"));
        assert!(names.contains(&"asset.set_version"));
        assert!(names.contains(&"memory.record_decision"));
        assert!(names.contains(&"memory.list_decisions"));
        let regenerate_view = tools
            .iter()
            .find(|tool| tool["name"] == "asset.regenerate_reference_view")
            .unwrap();
        assert_eq!(
            regenerate_view["inputSchema"]["required"],
            json!(["asset_id", "reference_id"])
        );
        for name in [
            "game.list_projects", "game.create_project", "game.update_project",
            "game.create_section", "game.update_brief", "asset.apply_plan",
            "asset.get_spec", "asset.save_spec", "asset.upload_references",
            "asset.retopology", "asset.bake", "asset.resize_textures", "asset.texture_with_flux",
            "asset.scale_to_spec", "asset.collision", "asset.get_collision",
        ] {
            assert!(names.contains(&name), "{name} missing from MCP catalog");
        }
    }

    #[tokio::test]
    async fn codex_can_author_project_design_and_assets_without_inference() {
        async fn call(server: &McpServer, tool: &str, arguments: serde_json::Value) -> serde_json::Value {
            let request = json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": tool, "arguments": arguments}
            });
            let response = server.handle_message(&request.to_string()).await.unwrap();
            let response: serde_json::Value = serde_json::from_str(&response).unwrap();
            let result = &response["result"];
            assert_eq!(result["isError"], false, "{tool}: {response}");
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap()
        }

        let (server, original_id) = setup_test_server().await;
        let project = call(&server, "game.create_project", json!({
            "name": "Harbor Workshop", "description": "A game about restoring a small harbor"
        })).await;
        let id = &project["id"];
        assert_ne!(id, &json!(original_id));
        let projects = call(&server, "game.list_projects", json!({})).await;
        assert!(projects.as_array().unwrap().iter().any(|project| &project["id"] == id));
        let project = call(&server, "game.update_project", json!({
            "project_id": id, "stage": "MVP"
        })).await;
        assert_eq!(project["stage"], "MVP");

        let (brief, section) = tokio::join!(
            call(&server, "game.update_brief", json!({"project_id": id, "genre": "Cozy crafting"})),
            call(&server, "game.create_section", json!({
                "project_id": id, "title": "First delivery", "content": "Deliver a crate to the pier."
            })),
        );
        assert_eq!(brief["genre"], "Cozy crafting");
        call(&server, "game.update_design", json!({
            "project_id": id, "section_id": section["id"], "status": "Review"
        })).await;
        let gdd = call(&server, "game.get_design", json!({"project_id": id})).await;
        assert_eq!(gdd["genre"], "Cozy crafting");
        assert!(gdd["sections"].as_array().unwrap().iter().any(|item| {
            item["id"] == section["id"] && item["status"] == "Review"
                && item["content"] == "Deliver a crate to the pier."
        }));

        let plan = json!({"project_id": id, "items": [{
            "name": "Delivery crate", "asset_type": "Prop", "category": "Props",
            "reason": "First delivery container", "priority": "High", "suggested_style": "Painted oak"
        }]});
        let assets = call(&server, "asset.apply_plan", plan.clone()).await;
        let asset_id = &assets[0]["id"];
        assert_eq!(call(&server, "asset.apply_plan", plan).await, json!([]));
        assert!(call(&server, "asset.get_spec", json!({"asset_id": asset_id})).await.is_null());

        let spec = json!({
            "description": "Stackable painted oak delivery crate",
            "visual": {"style": "Painted oak", "references": []},
            "geometry": {"target": "GameReady", "max_triangles": 4000, "manifold_preferred": true},
            "textures": {"resolution": 1024, "pbr": true},
            "engine_targets": ["Godot"],
            "preferred_generation_mode": "ImageTo3D", "reference_image_ids": []
        });
        let written = call(&server, "asset.save_spec", json!({"asset_id": asset_id, "spec": spec})).await;
        assert_eq!(written["revision"], 1);
        let saved = call(&server, "asset.get_spec", json!({"asset_id": asset_id})).await;
        assert_eq!(saved["geometry"]["max_triangles"], 4000);
        let asset = call(&server, "asset.get", json!({"asset_id": asset_id})).await;
        assert_eq!(asset["status"], "SpecReady");
    }

    #[tokio::test]
    async fn test_mcp_project_memory() {
        let (server, project_id) = setup_test_server().await;
        let call = |name: &str, arguments: serde_json::Value| {
            json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": name, "arguments": arguments } })
                .to_string()
        };
        let res: serde_json::Value = serde_json::from_str(
            &server
                .handle_message(&call("memory.record_decision", json!({
                    "title": "Night raids every third day",
                    "rationale": "Keeps tension without exhausting players",
                    "alternatives": ["Every night"],
                })))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(res["result"]["isError"], false, "{res}");
        let res: serde_json::Value = serde_json::from_str(
            &server
                .handle_message(&call("memory.record_decision", json!({ "title": "  ", "rationale": "x" })))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(res["result"]["isError"], true);
        let res: serde_json::Value = serde_json::from_str(
            &server
                .handle_message(&call("memory.list_decisions", json!({ "project_id": project_id.to_string() })))
                .await
                .unwrap(),
        )
        .unwrap();
        let list: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(list.as_array().unwrap().len(), 1);
        assert_eq!(list[0]["alternatives"][0], "Every night");
    }

    #[tokio::test]
    async fn test_mcp_history_and_set_version() {
        use ludium_api::services::asset_service;
        use ludium_core::domain::{
            asset::{AssetCategory, AssetType},
            asset_version::VersionSource,
        };
        let dir = std::env::temp_dir().join(format!("ludium-mcp-history-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(Arc::new(SqliteStorage::new(":memory:").await.unwrap()));
        let project = state
            .storage
            .create(CreateProjectRequest {
                name: "History".into(),
                description: String::new(),
                stage: ProjectStage::Prototype,
                engine: GameEngine::Godot,
                project_path: None,
                assets_path: None,
            })
            .await
            .unwrap();
        let asset = asset_service::create_asset(&state, project.id, "Anvil".into(), AssetType::Prop, AssetCategory::Props)
            .await
            .unwrap();
        let mut ids = Vec::new();
        for (n, source) in [(1, VersionSource::Generated), (2, VersionSource::Optimized)] {
            let path = dir.join(format!("v{n}.glb"));
            std::fs::write(&path, b"glTF").unwrap();
            let v = asset_service::add_asset_version(&state, asset.id, source, path.to_string_lossy().into_owned(), "glb".into(), None)
                .await
                .unwrap();
            ids.push(v.id);
        }
        let server = McpServer::new(state.clone());
        let call = |name: &str, arguments: serde_json::Value| {
            json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": name, "arguments": arguments } })
                .to_string()
        };
        let result = |raw: String| -> (bool, String) {
            let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
            (v["result"]["isError"] == true, v["result"]["content"][0]["text"].as_str().unwrap_or("").to_string())
        };

        let (err, text) = result(server.handle_message(&call("asset.history", json!({ "asset_id": asset.id.to_string() }))).await.unwrap());
        assert!(!err, "{text}");
        let history: serde_json::Value = serde_json::from_str(&text).unwrap();
        let versions = history["versions"].as_array().unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[1]["current"], true);
        assert_eq!(versions[0]["source"], "Generated");
        assert!(history["spec_revisions"].as_array().unwrap().is_empty());

        let (err, text) = result(
            server
                .handle_message(&call("asset.set_version", json!({ "asset_id": asset.id.to_string(), "version_id": ids[0].to_string() })))
                .await
                .unwrap(),
        );
        assert!(!err, "{text}");
        let (_, text) = result(server.handle_message(&call("asset.history", json!({ "asset_id": asset.id.to_string() }))).await.unwrap());
        let history: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(history["current_version_id"], ids[0].to_string());

        let (err, _) = result(
            server
                .handle_message(&call("asset.set_version", json!({ "asset_id": asset.id.to_string(), "version_id": uuid::Uuid::new_v4().to_string() })))
                .await
                .unwrap(),
        );
        assert!(err);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn test_mcp_reference_tools() {
        let (server, project_id) = setup_test_server().await;
        let call = |id: u64, name: &str, arguments: serde_json::Value| {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            })
            .to_string()
        };
        let run = |req: String| {
            let server = &server;
            async move {
                let res: serde_json::Value =
                    serde_json::from_str(&server.handle_message(&req).await.unwrap()).unwrap();
                let text = res["result"]["content"][0]["text"].as_str().unwrap_or("").to_string();
                (res["result"]["isError"] == true, text)
            }
        };

        let (err, text) = run(call(
            1,
            "asset.create",
            json!({ "project_id": project_id.to_string(), "name": "Lantern", "asset_type": "Prop", "category": "Props" }),
        ))
        .await;
        assert!(!err, "{text}");
        let asset_id = serde_json::from_str::<serde_json::Value>(&text).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

        // Without approved references, generation explains what is missing
        let (err, text) = run(call(2, "asset.generate", json!({ "asset_id": asset_id }))).await;
        assert!(err);
        assert!(text.contains("no approved reference image"), "{text}");

        // Reference generation starts a job (the worker itself is not running in tests)
        let (err, text) = run(call(3, "asset.generate_reference", json!({ "asset_id": asset_id, "count": 2 }))).await;
        assert!(!err, "{text}");
        assert!(text.contains("GenerateReference"), "{text}");
        let (err, _) = run(call(4, "asset.generate_reference", json!({ "asset_id": asset_id, "count": 9 }))).await;
        assert!(err);

        // An image passed to asset.generate becomes an approved, uploaded reference
        let png = "data:image/png;base64,iVBORw0KGgo=";
        let (err, text) = run(call(5, "asset.generate", json!({ "asset_id": asset_id, "image_base64": png }))).await;
        assert!(!err, "{text}");
        let (err, text) = run(call(6, "asset.list_references", json!({ "asset_id": asset_id }))).await;
        assert!(!err, "{text}");
        let refs: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(refs.as_array().unwrap().len(), 1);
        assert_eq!(refs[0]["status"], "Approved");
        assert_eq!(refs[0]["source"], "Uploaded");
        let ref_id = refs[0]["id"].as_str().unwrap().to_string();

        let (err, text) = run(call(7, "asset.review_reference", json!({ "reference_id": ref_id, "decision": "reject" }))).await;
        assert!(!err, "{text}");
        assert!(text.contains("Rejected"));
        let (err, _) = run(call(8, "asset.review_reference", json!({ "reference_id": ref_id, "decision": "maybe" }))).await;
        assert!(err);
        let (err, text) = run(call(9, "asset.review_reference", json!({ "reference_id": ref_id, "decision": "delete" }))).await;
        assert!(!err, "{text}");
    }


    #[tokio::test]
    async fn test_mcp_game_and_asset_workflow() {
        let (server, project_id) = setup_test_server().await;

        // 1. game.get_project
        let get_proj_req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "game.get_project",
                "arguments": { "project_id": project_id.to_string() }
            }
        });
        let res_str = server
            .handle_message(&get_proj_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("MCP Test Project")
        );

        // 2. game.get_design
        let get_gdd_req = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "game.get_design",
                "arguments": { "project_id": project_id.to_string() }
            }
        });
        let res_str = server
            .handle_message(&get_gdd_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Core Loop")
        );

        // 3. asset.create
        let create_asset_req = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "asset.create",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "name": "Praetorian Shield",
                    "asset_type": "Weapon",
                    "category": "Weapons"
                }
            }
        });
        let res_str = server
            .handle_message(&create_asset_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let created_asset: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let asset_id = created_asset["id"].as_str().unwrap();

        // 4. asset.get
        let get_asset_req = json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "asset.get",
                "arguments": { "id": asset_id }
            }
        });
        let res_str = server
            .handle_message(&get_asset_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Praetorian Shield")
        );

        // 5. asset.search
        let search_req = json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "asset.search",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "query": "Shield"
                }
            }
        });
        let res_str = server
            .handle_message(&search_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Praetorian Shield")
        );

        // 6. asset.generate_spec
        let spec_req = json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "asset.generate_spec",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "title": "Praetorian Shield",
                    "category": "Weapons",
                    "asset_id": asset_id
                }
            }
        });
        let res_str = server.handle_message(&spec_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        // Spec writing needs the LLM; without one the agent gets a clear error
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("needs the LLM")
        );

        // 7. style.get and style.update
        let style_get_req = json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "style.get",
                "arguments": { "project_id": project_id.to_string() }
            }
        });
        let res_str = server
            .handle_message(&style_get_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);

        let style_upd_req = json!({
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": {
                "name": "style.update",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "style_description": "Imperial Gold and Blood Red aesthetic"
                }
            }
        });
        let res_str = server
            .handle_message(&style_upd_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Blood Red")
        );

        // 8. asset.export: the asset is neither approved nor generated, so export must fail
        // instead of writing a placeholder file
        let export_req = json!({
            "jsonrpc": "2.0",
            "id": 18,
            "method": "tools/call",
            "params": {
                "name": "asset.export",
                "arguments": {
                    "asset_id": asset_id,
                    "format": "glb"
                }
            }
        });
        let res_str = server
            .handle_message(&export_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Approve")
        );
    }

    #[tokio::test]
    async fn test_mcp_edge_cases_and_robustness() {
        let (server, project_id) = setup_test_server().await;

        // 1. JSON-RPC parse error MUST include "id": null
        let parse_err_resp = server
            .handle_message("{not-valid-json")
            .await
            .expect("error response");
        let parsed_err: serde_json::Value = serde_json::from_str(&parse_err_resp).unwrap();
        assert_eq!(parsed_err["jsonrpc"], "2.0");
        assert!(parsed_err.get("id").is_some());
        assert!(parsed_err["id"].is_null());
        assert_eq!(parsed_err["error"]["code"], -32700);

        // 2. asset.create with empty name should error
        let empty_name_req = json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "asset.create",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "name": "   "
                }
            }
        });
        let res_str = server
            .handle_message(&empty_name_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("empty")
        );

        // 3. Create an asset to test updates and lookups
        let create_req = json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "asset.create",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "name": "Heavy Ballista",
                    "asset_type": "prop",
                    "category": "props"
                }
            }
        });
        let res_str = server
            .handle_message(&create_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let created: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let asset_id = created["id"].as_str().unwrap();

        // 4. asset.get using 'asset_id' instead of 'id'
        let get_req = json!({
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "asset.get",
                "arguments": { "asset_id": asset_id }
            }
        });
        let res_str = server.handle_message(&get_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Heavy Ballista")
        );

        // 5. asset.update with flexible status "In Review" / "in_review" using 'asset_id'
        let upd_req = json!({
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": {
                "name": "asset.update",
                "arguments": {
                    "asset_id": asset_id,
                    "status": "In Review"
                }
            }
        });
        let res_str = server.handle_message(&upd_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Review")
        );

        // 6. asset.update with invalid status returns descriptive error
        let bad_upd_req = json!({
            "jsonrpc": "2.0",
            "id": 24,
            "method": "tools/call",
            "params": {
                "name": "asset.update",
                "arguments": {
                    "id": asset_id,
                    "status": "BogusStatus123"
                }
            }
        });
        let res_str = server
            .handle_message(&bad_upd_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Invalid status")
        );

        // 7. asset.list with category and status filter
        let list_req = json!({
            "jsonrpc": "2.0",
            "id": 25,
            "method": "tools/call",
            "params": {
                "name": "asset.list",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "category": "props",
                    "status": "review"
                }
            }
        });
        let res_str = server.handle_message(&list_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let list: Vec<serde_json::Value> =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["name"], "Heavy Ballista");

        // 8. asset.generate needs a target asset and at least one reference image
        let no_asset_req = json!({
            "jsonrpc": "2.0",
            "id": 26,
            "method": "tools/call",
            "params": {
                "name": "asset.generate",
                "arguments": { "prompt": "Test asset" }
            }
        });
        let res_str = server.handle_message(&no_asset_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("asset_id")
        );

        let no_image_req = json!({
            "jsonrpc": "2.0",
            "id": 260,
            "method": "tools/call",
            "params": {
                "name": "asset.generate",
                "arguments": { "asset_id": list[0]["id"] }
            }
        });
        let res_str = server.handle_message(&no_image_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("reference image")
        );

        // 9. game.get_project with invalid UUID
        let bad_proj_req = json!({
            "jsonrpc": "2.0",
            "id": 27,
            "method": "tools/call",
            "params": {
                "name": "game.get_project",
                "arguments": { "project_id": "not-a-valid-uuid" }
            }
        });
        let res_str = server
            .handle_message(&bad_proj_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Invalid project_id UUID")
        );

        // 10. asset.list with invalid category returns error
        let bad_cat_req = json!({
            "jsonrpc": "2.0",
            "id": 28,
            "method": "tools/call",
            "params": {
                "name": "asset.list",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "category": "totally_invalid_category"
                }
            }
        });
        let res_str = server
            .handle_message(&bad_cat_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Invalid category")
        );
    }

    #[tokio::test]
    async fn test_mcp_design_update_jobs_and_planner() {
        let (server, project_id) = setup_test_server().await;

        // 1. Fetch GDD to retrieve section ID
        let get_gdd_req = json!({
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": {
                "name": "game.get_design",
                "arguments": { "project_id": project_id.to_string() }
            }
        });
        let res_str = server
            .handle_message(&get_gdd_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let gdd_data: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let sections = gdd_data["sections"].as_array().expect("sections array");
        assert!(!sections.is_empty());
        let sec_id = sections[0]["id"].as_str().unwrap();

        // 2. game.update_design with flexible status "in_progress"
        let upd_sec_req = json!({
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": {
                "name": "game.update_design",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "section_id": sec_id,
                    "title": "Refined Gameplay Loop",
                    "content": "Updated loop mechanics and details.",
                    "status": "in_progress"
                }
            }
        });
        let res_str = server
            .handle_message(&upd_sec_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let sec_data: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(sec_data["title"], "Refined Gameplay Loop");
        assert_eq!(sec_data["status"], "InProgress");

        // 3. Create asset and update with flexible source "ai_planned"
        let create_asset_req = json!({
            "jsonrpc": "2.0",
            "id": 32,
            "method": "tools/call",
            "params": {
                "name": "asset.create",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "name": "Plasma Blade",
                    "category": "weapons"
                }
            }
        });
        let res_str = server
            .handle_message(&create_asset_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        let asset_data: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let asset_id = asset_data["id"].as_str().unwrap();

        let upd_asset_req = json!({
            "jsonrpc": "2.0",
            "id": 33,
            "method": "tools/call",
            "params": {
                "name": "asset.update",
                "arguments": {
                    "id": asset_id,
                    "source": "ai_planned"
                }
            }
        });
        let res_str = server
            .handle_message(&upd_asset_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let updated: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(updated["source"], "AiPlanned");

        // 4. jobs.list and jobs.get
        let jobs_list_req = json!({
            "jsonrpc": "2.0",
            "id": 34,
            "method": "tools/call",
            "params": {
                "name": "jobs.list",
                "arguments": { "project_id": project_id.to_string() }
            }
        });
        let res_str = server
            .handle_message(&jobs_list_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);

        // Create a job and test jobs.get
        let job = ludium_api::services::job_service::create_job(
            server.app_state(),
            project_id,
            Some(uuid::Uuid::parse_str(asset_id).unwrap()),
            ludium_core::domain::job::JobType::Generate3D,
        )
        .await
        .unwrap();
        let job_id = job.id;

        let job_get_req = json!({
            "jsonrpc": "2.0",
            "id": 35,
            "method": "tools/call",
            "params": {
                "name": "jobs.get",
                "arguments": { "id": job_id.to_string() }
            }
        });
        let res_str = server
            .handle_message(&job_get_req.to_string())
            .await
            .unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let fetched_job: serde_json::Value =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(fetched_job["id"], job_id.to_string());

        // 5. asset.plan
        let plan_req = json!({
            "jsonrpc": "2.0",
            "id": 36,
            "method": "tools/call",
            "params": {
                "name": "asset.plan",
                "arguments": { "project_id": project_id.to_string() }
            }
        });
        let res_str = server.handle_message(&plan_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], true);
        assert!(
            res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("needs the LLM")
        );

        // 6. asset.detect_reuse
        let reuse_req = json!({
            "jsonrpc": "2.0",
            "id": 37,
            "method": "tools/call",
            "params": {
                "name": "asset.detect_reuse",
                "arguments": {
                    "project_id": project_id.to_string(),
                    "proposed_names": ["Plasma Blade Mk2", "Golden Plasma Blade"]
                }
            }
        });
        let res_str = server.handle_message(&reuse_req.to_string()).await.unwrap();
        let res: serde_json::Value = serde_json::from_str(&res_str).unwrap();
        assert_eq!(res["result"]["isError"], false);
        let reuse_suggestions: Vec<serde_json::Value> =
            serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(!reuse_suggestions.is_empty());
    }

    #[test]
    fn test_validate_safe_input_path_security() {
        use crate::tools::validate_safe_input_path;

        // Valid safe relative and nested paths
        assert!(validate_safe_input_path("assets/textures/sword.png").is_ok());
        assert!(validate_safe_input_path("models/character.glb").is_ok());
        assert!(validate_safe_input_path("./exports/asset.obj").is_ok());

        // Path traversal
        assert!(validate_safe_input_path("../secret.txt").is_err());
        assert!(validate_safe_input_path("models/../../passwords.txt").is_err());

        // Windows UNC network shares and device namespaces
        assert!(validate_safe_input_path(r"\\attacker.com\share\payload.png").is_err());
        assert!(validate_safe_input_path("//evil-server/smb/file.glb").is_err());
        assert!(validate_safe_input_path(r"\\?\C:\Windows\System32").is_err());

        // Alternate Data Streams
        assert!(validate_safe_input_path("model.glb:hidden_stream").is_err());

        // Reserved DOS device names
        assert!(validate_safe_input_path("CON.png").is_err());
        assert!(validate_safe_input_path("path/to/NUL").is_err());
        assert!(validate_safe_input_path("aux.obj").is_err());
        assert!(validate_safe_input_path("COM1.txt").is_err());

        // Windows system directories
        assert!(validate_safe_input_path(r"C:\Windows\System32\cmd.exe").is_err());
        assert!(validate_safe_input_path("C:/Program Files/Game/test.png").is_err());

        // Unix system directories & sensitive files
        assert!(validate_safe_input_path("/etc/shadow").is_err());
        assert!(validate_safe_input_path("config/.env").is_err());
        assert!(validate_safe_input_path(".ssh/id_rsa").is_err());
    }
}
