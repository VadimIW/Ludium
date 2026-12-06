# Ludium Implementation Status

Current geometry runtime: FLUX concept approval → VecShape → Direct3D-V3 at 512 → Mesh Doctor → GLB export. See [the geometry worker documentation](README.md#vecshape-and-direct3d-v3-geometry) for setup. The dated milestones below record earlier implementations.

## Completed Epics & Features

- [x] **Epic 0: Project Setup & Monorepo Structure**
  - Cargo workspace with `ludium-core`, `ludium-api`, `ludium-mcp`, and `app/src-tauri`
  - React + TypeScript + Vite + Tailwind v4 frontend desktop app
- [x] **Epic 1: Living GDD Engine & Domain Storage**
  - SQLite schema and storage for `projects`, `gdds`, `gdd_sections`, `art_style_guides`, `assets`, `jobs`
  - Default GDD templates and versioning
  - `ArtStyleRepository` implementation in `ludium-core`
- [x] **Epic 2 & 6: AI Assistant & LLM Interview Engine**
  - `llm_service.rs` supporting Ollama (`/api/chat`) and OpenAI-compatible APIs
  - Contextual offline game design interview fallback engine
  - Structured GDD update proposals extraction (`GddProposal`)
  - Real-time GDD section updates directly from AI chat proposals
  - Conversation persistence in SQLite (`conversation_messages`)
  - Tauri commands: `chat_ai`, `list_messages`
- [x] **Epic 3: Asset Studio & Spec Pipeline**
  - Asset lifecycle management (`Planned`, `SpecReady`, `Generating`, `Processing`, `Approved`, `Exported`)
  - Filtering by category (Environment, Characters, Props, Weapons, Buildings, etc.)
  - Asset search, detail preview, and stage progression
- [x] **Epic 4: Prompt Compiler & AI Asset Planner**
  - `planner_service.rs`:
    - `plan_assets_from_gdd`: GDD section parser generating recommended assets scaled by `ProjectStage` (Prototype vs Production)
    - `detect_asset_reuse`: Asset deduplication engine suggesting texture/material variants instead of duplicate meshes
    - `generate_asset_spec`: Complete `AssetSpec` auto-generation matching art direction rules and polycount budgets
    - `compile_prompt`: Target prompt compiler for TRELLIS, Stable Fast 3D, and reference images
  - Tauri IPC commands & frontend bindings in `lib/api.ts`
- [x] **Epic 5: Asset Doctor & Headless Blender Mesh Processing**
  - Headless Blender scripts in `workers/blender/`:
    - `analyze.py`: vertex/face counts, non-manifold edges, holes, doubles, degenerate polygons
    - `repair.py`: remove doubles, recalculate face normals, dissolve degenerate topology
    - `decimate.py`: ratio and target face count decimation
    - `lod.py`: automated LOD0, LOD1, LOD2, LOD3 generation
    - `export.py`: format conversion between GLB, OBJ, and FBX
  - `doctor_service.rs`: Blender execution with graceful binary glTF/OBJ fallback parsing
  - Tauri commands: `inspect_asset`, `repair_asset`
  - Asset Doctor UI in Asset Studio with dynamic quality score and auto-repair trigger
- [x] **Epic 7: Model Context Protocol (MCP) Server & Agent Skill**
  - `crates/ludium-mcp`: JSON-RPC 2.0 MCP server over stdio and HTTP/SSE transports
  - Implemented MCP tools:
    - `game.get_project`, `game.get_design`, `game.update_design`
    - `asset.list`, `asset.get`, `asset.create`, `asset.update`, `asset.search`
    - `asset.generate_spec`, `asset.generate`, `asset.optimize`, `asset.inspect`, `asset.export`
    - `style.get`, `style.update`
    - `jobs.list`, `jobs.get`
  - Unit & integration tests in `crates/ludium-mcp/src/lib.rs`
  - Agent skill pack at `skills/game-studio/SKILL.md`
- [x] **Epic 9 UI Additions**:
  - **T-094 Kanban View** in `app/src/pages/assets.tsx`:
    - Grid ↔ Kanban toggle
    - 8 pipeline columns (*Planned, Spec Ready, Ready to Generate, Generating, Processing, In Review, Approved, Exported*)
    - HTML5 Drag-and-drop between columns & quick stage advance/revert buttons
  - **T-095 Art Direction Page** in `app/src/pages/art-direction.tsx`:
    - Full Art Style Guide interface (Visual identity, Geometry rules, Texture principles, Character rules, Environment motifs, Avoid/forbidden traits)
    - Filterable Reference Image gallery with add/remove actions
    - Connected to `api.style.get` and `api.style.update`
  - **T-096 Interactive 3D Model Viewer**:
    - Three.js viewer with wireframe toggle, orbit controls, statistics
- [x] **T-100: Tauri IPC Bridge**
  - Full end-to-end typed commands bridge in `app/src-tauri/src/commands.rs` and `app/src/lib/api.ts`
  - Seamless browser mock fallback mode for development

- [x] **Epic 11: Local LLM Runtime & 262k Long Context Manager**
  - Target hardware baseline: RTX 4080 16GB VRAM profile (`balanced`, 14.5GB ceiling, 1.5GB reserve)
  - `gpu_scheduler.rs`: Mutually exclusive VRAM admission control for 3D generation vs LLM inference with automated model unload/reload state machine and CUDA OOM recovery
  - `context_manager.rs`: Stable prefix preservation, prompt caching architecture, and 4-tier token budget degradation targeting 262,144 tokens
  - `llm_provider.rs`: Streaming channel support, Qwen 3.5 thinking tokens extraction, and loopback IPv4 `127.0.0.1` binding
  - Tauri IPC commands: `get_vram_metrics`, `run_runtime_health_check`
- [x] **Epic 12: Official Microsoft TRELLIS Distribution & Subprocess Isolation** (reworked 2026-10-13)
  - GPU smoke test passed on the RTX 4080: TRELLIS sample `typical_misc_crate.png` -> 2.6 MB GLB (44k triangles, UVs, baked base-color texture) in 108 s, peak device VRAM 14.7 GB, VRAM fully released after the process exits
  - Models are moved to the GPU one phase at a time (image encoder -> structure sampler -> latent sampler -> mesh decoder -> gaussian decoder); loading all at once (`pipeline.cuda()`) ran out of memory in the mesh decoder
  - Known gap: DINOv2 is fetched by TRELLIS via `torch.hub` from `facebookresearch/dinov2@main` (unpinned, cached in the models volume after first use). (Missing vertex normals are now added by the automatic repair, see below.)
  - Source: official `microsoft/TRELLIS` pinned to commit `442aa1e1afb9014e80681d3bf604e8d728a86ee7` (build fails if the commit is missing; submodules checked out)
  - Weights: `microsoft/TRELLIS-image-large` pinned to Hugging Face revision `25e0d31ffbebe4b5a97464dd851910efc3002d96`, downloaded on first job into the `trellis-models` volume via `snapshot_download`
    - The previously recorded pins (`434d2bb…`, `493c040…`) did not exist upstream
  - Dockerfile installs TRELLIS dependencies explicitly (xformers, spconv, kaolin, mip-splatting rasterizer, nvdiffrast, utils3d) because `setup.sh` installs nothing without a GPU at build time; a build-time import check fails fast
  - `generator.py`: each job runs in a spawned process (`spawn`-context queue) that loads TRELLIS, runs `run`/`run_multi_image`, exports with `postprocessing_utils.to_glb` and exits; the API process never imports torch
  - Cancel terminates the process; timeout (`GENERATION_TIMEOUT_SECS`), crashes and CUDA OOM (`CUDA_OOM:` prefix) are reported as job failures; the used seed is returned with every job
  - Text-to-3D is rejected (422): TRELLIS-image-large needs a reference image
  - VRAM figures come from `nvidia-smi`; `docker compose up` starts only TRELLIS (Stable Fast 3D is behind `--profile sf3d`)
  - Worker tests: `workers/trellis/tests` (12 tests, run in `python:3.11-slim` with stub workers, no GPU needed)
  - Network hardening: Service bound strictly to `127.0.0.1:8001:8001`
  - The VRAM lease covers the whole generation (see Generation Job Runner below)

- [x] **Generation Job Runner** (2026-10-13): `crates/ludium-api/src/services/generation_service.rs`
  - One backend path for the desktop app (`generate_asset` command) and MCP agents (`asset.generate`, `jobs.cancel`): job -> wait for GPU -> unload LLM + admission control -> TRELLIS (single or multi-image) -> download into `<data_dir>/projects/<project>/generated/<asset>/vN_<job>.glb` -> Asset Doctor -> new current version with provenance (model, pinned revision, seed, reference images, pipeline) -> asset `Review`
  - Failure or cancellation restores the asset's previous status; cancellation is stored in the jobs table so any process (app or MCP) can cancel, and also stops the TRELLIS process
  - The VRAM lease is held for the entire generation and is global across processes (OS file lock `<data_dir>/gpu.lock`); local LLM chat is refused while a generation owns the GPU
  - Jobs send heartbeats; jobs whose process stopped are marked Failed after 2 minutes; SQLite runs in WAL mode with a busy timeout for the app + MCP processes
  - Asset specs are persisted (one per asset, `asset_specs`); versions can be switched (`set_current_asset_version`)
  - Removed the old per-step commands (`trellis_generate_*`, `sf3d_generate_image_to_3d`, `get_worker_job_status`, `cancel_worker_job`, `download_and_save_asset`)
  - Real-hardware check: `LUDIUM_E2E_IMAGE=<png> cargo test -p ludium-api --test trellis_e2e -- --ignored --nocapture` (RTX 4080: 78 s, asset in Review with provenance)

- [x] **AI reads the project** (2026-10-13)
  - `llm_config.rs`: one resolver turns saved Settings (`llm_provider` ollama/llamacpp/openai, `llm_base_url`, `llm_model`, `llm_api_key`, `llm_context_size`, `llm_think`) into the provider used by chat, planner, specs, critic, health check and the GPU runner; local models hold the GPU lease while generating
  - `project_context.rs`: project, full GDD (with section status), Art Style Guide and Asset Registry, token-budgeted from the model's context size (UTF-8-safe truncation)
  - Chat: designer instructions (interview + critic, user's language, appendable GDD proposals) + project context + budgeted history; real token streaming from Ollama `/api/chat`; Ollama `think` off by default (qwen3.5: 1 s vs 59 s per answer)
  - Asset planner (`plan_assets_from_gdd`) and spec writer (`generate_asset_spec`) use schema-constrained structured output; category budgets stay the limits; accepted plan items are added with `apply_asset_plan`
  - AI Critic (`audit_gdd`): LLM review of the design + language-independent empty-section checks
  - New projects start from the PRD section template (only Overview pre-filled with the user's description) and an empty Art Style Guide; removed the canned Roman GDD/style, the auto-created "Imperial Conquest" project and other placeholder content
  - UI: Asset Studio "Plan from GDD" review modal and spec panel; Game Design critique on demand; Settings fixed (VRAM field was saved as the reserve), thinking + context size options
  - Real-LLM check: `cargo test -p ludium-api --test llm_e2e -- --ignored --nocapture` (qwen3.5:9b: chat 8 s, plan 7 s, spec 2 s, critique 7-11 s)

- [x] **Reference images** (2026-11-05): `workers/image_gen` (SDXL base by default, port 8003, same isolated-process model as TRELLIS; a branch revision is resolved to its exact commit on first download and recorded), `reference_service.rs` (`GenerateReference` job through the GPU lease with its own `image_vram_mb` budget; candidates from the spec + Art Style Guide prompt; approve / reject / delete / upload), `asset.generate` uses approved references when no image is passed. MCP: `asset.generate_reference`, `asset.list_references`, `asset.review_reference`. UI: Reference panel in Asset Studio, image worker in Settings, health check step 9.
- [x] **Processing steps are versions** (2026-11-05): repair / decimate write to `processed/<asset>` and become new current versions with inherited provenance (`asset_service::record_processing_step`); LODs stored per version (`asset_lods`, ratios from the `lod_ratios` setting); generation repairs the TRELLIS output automatically (`auto_repair` setting, on by default). Version history with "Make current" in the UI, `asset.history` / `asset.set_version` in MCP.
- [x] **Spec revisions and stored health reports** (2026-11-05): `asset_spec_revisions`, real `asset_spec_version` in provenance; inspections of a version are stored (`health_reports`) and shown on selection.
- [x] **Assistant tool calling and project memory** (2026-11-05): Ollama and OpenAI-compatible tool calls; `assistant_tools.rs` (list/create assets, write specs, start reference / 3D generation, inspect, jobs, record decisions), up to 5 tool rounds per turn, tools run between LLM rounds (no GPU-lease deadlock). `project_decisions` and `tool_executions` tables; decisions are part of every prompt. MCP `memory.record_decision` / `memory.list_decisions`. UI: tool runs in the chat, Decisions panel, real design gaps, `assistant_tools` toggle.
- [x] **Asset Doctor** (2026-11-05): `analyze.py` measures holes (boundary loops), non-manifold edges, true duplicates vs seam splits, degenerate / loose geometry, self-intersections, normals (missing, inconsistent winding, inverted), transforms and pivot, UV islands / overlap / out-of-range / texel density, textures and PBR maps. `doctor_checks.rs` turns them into six checks (geometry, normals, transform, UV, materials, polycount against the spec) and a weighted score; unmeasured checks are `NotChecked`. `repair.py` also applies transforms, centers the pivot at the bottom, removes loose parts, unwraps missing UVs and rebuilds shading while keeping the file's hard edges. Verified with Blender 4.0.2 (`workers/blender/tests/make_fixtures.py`).
- [x] **Static mesh optimization** (2026-12-06). Doctor and MCP create versioned QuadriFlow retopology with an editable quad `.blend`, bake five PBR maps from a source version through Cycles CPU, and downscale material textures. LODs from the current version export together as GLB or FBX with `lods.json`. FBX bundles include the embedded glTF texture images and channel mappings for material setup.
- [x] **MCP Streamable HTTP** (2026-11-05): `ludium-mcp --http [127.0.0.1:8765]`, POST `/mcp`, loopback only, Origin check, protocol version negotiation.
- [x] **UI polish** (2026-11-05): "Ask AI" panel on every page (shares the conversation and tools), stored LODs selectable in the viewer, statuses aligned with the backend (Home counters counted statuses the backend never sends), invented figures removed (health score 92, AI memory 184k, model labels, design gaps).

## Still open
- Variations of an existing asset (`create_asset_variation` returns an error).
- Rigging and animation data model (PRD §26-27); model benchmarks (PRD §20, LLM requirements §49).
- Project Memory beyond decisions and tool runs: scenes, scripts, code retrieval and dependency graph (LLM requirements §23-25, §44); hardware detection and Lite / Quality profiles.
- Approved check before export and automatic setup of LOD switching in game engines.
- DINOv2 revision used by TRELLIS is not pinned.

## Verification
- Workspace cargo test: `cargo test --workspace` -> **103 passed, 0 failures** (`ludium-api`: 84, `ludium-mcp`: 12, `ludium_app_lib`: 4, `ludium-core`: 3); ignored: two hardware end-to-end tests (TRELLIS, LLM) and two real-Blender tests (`cargo test -p ludium-api real_blender -- --ignored`: 2 passed with Blender 4.0.2)
- Python worker tests (`just test-workers`): TRELLIS 12 passed, image worker 14 passed
- Frontend build: `npm run build` -> **Clean TypeScript & Vite compilation (0 errors)**
