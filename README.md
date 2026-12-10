# Ludium

**AI-native workspace for game design and asset production.**

> From Ideas to Legendary Worlds

---

## Architecture

```
Ludium/
├── crates/
│   ├── ludium-core/       # Domain model, storage, business logic
│   ├── ludium-api/        # Application API (used by Tauri & MCP)
│   └── ludium-mcp/        # MCP Server for AI agents
├── app/                   # Desktop app (Tauri v2 + React)
│   ├── src/               # React frontend (TypeScript)
│   └── src-tauri/         # Tauri Rust backend
├── workers/               # Python AI workers (run in Docker)
│   ├── direct3d/          # VecShape coarse mesh + Direct3D-V3 geometry refinement
│   ├── image_gen/         # Reference images for image-to-3D (FLUX.2 Klein 4B and CRM views)
│   ├── stable_fast_3d/    # Stable Fast 3D generation (optional)
│   └── blender/           # Headless Blender mesh scripts (Asset Doctor)
├── docker/                # Docker Compose & configs
├── skills/                # Agent skill for the MCP server
└── docs/                  # PRD & design guides
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Core | Rust |
| Desktop | Tauri v2 |
| Frontend | React + TypeScript + Tailwind CSS |
| 3D Viewer | Three.js (React Three Fiber) |
| Database | SQLite (via sqlx) |
| AI Workers | Python + FastAPI + PyTorch (Docker) |
| 3D Processing | Blender (headless) |
| LLM | Ollama / llama.cpp / OpenAI-compatible |

## Prerequisites

- **Rust** ≥ 1.85 (edition 2024)
- **Node.js** ≥ 20 with npm
- **Tauri CLI**: `cargo install tauri-cli --version "^2"`
- **Docker** with NVIDIA Container Toolkit (for GPU workers)
- **Blender** ≥ 4.0 (optional, for Asset Doctor repair/decimate/LOD)
- **Ollama** or another OpenAI-compatible LLM server (optional, for the AI assistant)
- NVIDIA GPU with ≥ 16 GB VRAM (RTX 4080 recommended) for 3D generation

## Getting Started

```bash
# Install frontend dependencies
cd app && npm install && cd ..

# Run the desktop app in dev mode (starts Vite + Tauri)
cargo tauri dev

# Configure and start the AI workers
cp docker/.env.example docker/.env
docker compose -f docker/docker-compose.yml up -d

# Run tests
cargo test --workspace
cd app && npx tsc --noEmit
just test-workers   # Python worker supervisors, no GPU needed
```

A [`justfile`](justfile) wraps the common commands (`just --list`).

## Connect existing model services

In **Settings → AI & LLM**, choose Ollama or an OpenAI-compatible provider and enter the
address reachable from Ludium. **Fetch models** reads the server's catalog. Select a model
from the list or enter its ID manually, then save.

In **Settings → Generation Workers**, enter the published HTTP address for your reference
image or 3D geometry worker. **Check model** shows its configured checkpoint and revision.
Saved addresses can be selected again. New jobs use the saved address, and queued jobs keep
their selected worker.

The default Docker runtime starts FLUX.2 Klein 4B for concept images on
`http://127.0.0.1:8005`. In **Settings → Generation Workers**, set **Reference image worker**
to that address and save.

```bash
docker compose -f docker/docker-compose.yml up -d
```

The worker caches the pinned BF16 Diffusers weights on first use and moves each
pipeline component onto the GPU for its own step. The distilled checkpoint uses four
steps by default and takes composition constraints from the main prompt.

### VecShape and Direct3D-V3 geometry

Ludium's 3D worker takes one approved RGB reference. VecShape builds a coarse mesh at 512,
then Direct3D-V3 refines that mesh from the same view at 512. The tested starting settings
are 4,096 VecShape latents, 50 sampling steps and CFG 5. Direct3D-V3 uses 15 steps, CFG 4,
and a 75,000-token cap. Its raw geometry is saved to GLB with generator and revision
provenance, then passed to the Asset Doctor. The worker emits a high-density preview mesh
with an initial target of 100,000 triangles; **Mesh Doctor → Retopology** sets the
game-ready budget. Change the raw target with `DIRECT3D_TARGET_FACES`.

Start the local image and geometry workers with Docker:

```bash
docker compose -f docker/docker-compose.yml up -d direct3d flux2_klein
```

Model weights are cached in persistent Docker volumes. The geometry cache takes about 26 GiB
and includes the pinned VecShape, Direct3D-V3, DINOv2 and DINOv3 checkpoints. The worker
rechecks the DINOv3 weights, configuration and license by SHA-256 before use. The geometry
and FLUX workers pin Transformers 5.26 and load local weights in Safetensors format.
The stages use the GPU one at a time. The tested 512 pipeline fits an RTX 4080 with 16 GiB of VRAM.
Direct3D-V3 512 exports mesh geometry. To paint the current static GLB, approve a color
reference and choose **Mesh Doctor → Texture with FLUX**. An optional surface description
overrides the asset spec. Blender unwraps the mesh and the configured FLUX.2 Klein worker
paints visible surfaces through six orthographic cameras. The command saves an embedded
512 or 1024 px base color texture in a new asset version and reports camera coverage.
Occluded texels get a fallback color. Existing roughness, metallic and normal inputs are
preserved. The same operation is available to agents as `asset.texture_with_flux`.
Existing installations need the updated image worker, which advertises `supports_texture_views`.

Desktop and MCP share a GPU lease. Image and geometry jobs release the previous local
Ollama model before generation. The next chat starts its model on demand. See the
[runtime benchmark](docs/runtime-benchmark.md) for phase timings and the comparison table.

To download and verify the geometry weights before starting your first asset:

```bash
curl -X POST http://127.0.0.1:8001/model/load
```

### Six-view concept references

The built-in workers produce front, back, left, right, top and bottom as six 768 px
orthographic views of one aligned mesh. Ludium reuses a generated GLB from the selected
concept or builds a VecShape guide on demand. FLUX.2 Klein refines the material colors
inside each rendered silhouette. A single-view regeneration reuses its set's camera guides.
Direct3D-V3 uses the front image if you approve the six-view set as your reference.

Leave **Six-view image worker override** blank to use the **Reference image worker**.
Enter a separate address to use another compatible view worker. For example, the optional
[CRM worker](https://github.com/thu-ml/CRM/tree/4964e36a593070a3045eb0f300935a771ff5c172)
is available at `http://127.0.0.1:8004` after starting its profile.

```bash
docker compose -f docker/docker-compose.yml --profile multiview up -d crm_views
```

In **Asset Studio**, choose **6 views** on a concept reference, then **Use front for 3D**
on the completed set. From MCP, use
`asset.generate_views`, `jobs.get`, `asset.approve_views` and `asset.generate`.

## Work on a Ludium project from Codex

The trusted repository config registers a local `ludium` MCP server over stdio. The server
uses the same project storage as the desktop app. Codex loads the project configuration
when it starts a chat for this workspace. Reload its MCP configuration after adding the
server to an already open client.

Ask Codex to find or create a project, write the design brief and sections, update the art
guide, or apply an asset plan. It can save authored asset specs directly, attach local
reference images, record decisions, and start and inspect generation jobs. A request to
save work is recorded in Ludium when the relevant write tool succeeds.

For example, ask Codex to create a project called Harbor Workshop, add a First Delivery
section to the GDD, and plan a delivery crate with a 4,000-triangle specification. Ask it to
read back the saved records. In an open Ludium window, use the refresh button in the project
selector to see projects added by Codex.

## License

[Apache-2.0](LICENSE)
