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

In Asset Studio, **Референс рельефа** selects the image used for surface refinement.
**RGB** uses the approved image. **Белая глина через FLUX** edits that image into
matte white clay before the Direct3D-V3 pass. VecShape still builds the coarse shape
from the original RGB. With an explicitly approved set of six views, the six silhouettes
build the shape and FLUX edits its frontal view. Each stage releases the GPU before the
next stage starts. The version history records the choice, seed, model revisions and
input hashes. MCP callers can set `surface_reference` to `rgb` or `flux_white_clay` on
`asset.generate`. Omitting it selects RGB.

With automatic repair enabled, a GameReady or LowPoly specification can request a
closed surface and a triangle budget. When a generated Direct3D mesh exceeds that
budget, Blender builds a separate static version, centers the base, applies the
specified height and unwraps UVs. Asset Doctor reads the exported GLB and checks
its budget and topology before making it current. The detailed original remains in
the version history.

For a single approved RGB reference, VecShape builds a coarse mesh at 512,
then Direct3D-V3 refines that mesh from the same view at 512. The tested starting settings
are 4,096 VecShape latents, 50 sampling steps and CFG 5. Direct3D-V3 uses 15 steps, CFG 4,
and a 75,000-token cap. Its raw geometry is saved to GLB with generator and revision
provenance, then passed to the Asset Doctor. The worker emits a high-density preview mesh
with an initial target of 100,000 triangles; **Mesh Doctor → Retopology** sets the
game-ready budget. Change the raw target with `DIRECT3D_TARGET_FACES`.

With automatic repair enabled, Ludium keeps the raw GLB, processes a copy in Blender and
inspects the exported version. Set `geometry.manifold_preferred` in the asset specification
for a static solid. Asset Doctor can remove a triangle attached to an otherwise joined
edge and close simple planar triangular or quadrilateral openings. It verifies connectivity,
boundary edges, winding and intersections. For registered GLBs, a cleanup that worsens measured
topology is retried at a smaller welding distance. If that still worsens the mesh, Ludium retains
the source version and records both rejected attempts. Open-surface specifications preserve intentional
outlines such as foliage cards. The version history records applied and rejected edits.
The built-in assistant can invoke the same operation through `repair_asset`.

Start the local image and geometry workers with Docker:

```bash
docker compose -f docker/docker-compose.yml up -d direct3d flux2_klein
```

Model weights are cached in persistent Docker volumes. The geometry cache takes about 26 GiB
and includes the pinned VecShape, Direct3D-V3, DINOv2 and DINOv3 checkpoints. The worker
rechecks the DINOv3 weights, configuration and license by SHA-256 before use. The geometry
and FLUX workers pin Transformers 5.26 and load local weights in Safetensors format.
The stages use the GPU one at a time. The tested 512 pipeline fits an RTX 4080 with 16 GiB of VRAM.
Direct3D-V3 512 exports mesh geometry. Select a static opaque GLB within its triangle
budget and choose **Doctor → Paint mesh**. The CPU worker validates UV0 and prepares
an atlas with xatlas when needed. It saves six calibrated 768 px mesh cameras with
their neutral guides, masks and nearest-surface depths. FLUX paints the four elevations
using the selected concept and surface description. Inspect each guide and result,
accept or exclude it, or regenerate that camera. Add the top and bottom as needed.

**Preview GLB** projects the accepted frames into UV0 using visibility and surface
orientation. It compares paint with local depth and mesh creases to align compact
accents on raised features. Overlapping views provide matching material tones. On a
rounded handle, agreeing elevations can supply one continuous material around the
circumference. An approved concept with matching silhouette and colors supplies surface
detail. When a complete approved six-view set belongs to that concept, each camera
uses its own reference. A missing accent can be recovered when the matching view
shows it on a raised part of the mesh. Front and back are checked independently.
Inspect both Base Color and coverage on the mesh. Green marks observed
texels, red marks conflicting observations and grey marks fill. **Save painted version**
publishes the inspected preview as a new version with an embedded sRGB texture.
A draft persists on the geometry worker's output volume across application restarts.
The desktop and MCP use the same staged operation, `asset.paint_mesh`. The previous
one-step `asset.texture_with_flux` remains available to existing MCP callers.

For CPU-only repainting from previously accepted frames, run `uvicorn app.paint_api:app`
from the Direct3D worker environment with the existing `OUTPUT_DIR/paint-drafts` volume.
Point the desktop or MCP process's `LUDIUM_PAINT_URL` at that service and set
`LUDIUM_PAINT_CPU_ONLY=1`. This mode supports preparing, previewing and publishing a
new version from the reviewed images while GPU workers run other jobs.

Desktop and MCP share a GPU lease. Image and geometry jobs release the previous local
Ollama model before generation. The next chat starts its model on demand. See the
[runtime benchmark](docs/runtime-benchmark.md) for phase timings and the comparison table.

To download and verify the geometry weights before starting your first asset:

```bash
curl -X POST http://127.0.0.1:8001/model/load
```

### Six-view concept references

Keep the three-quarter artwork as the selected concept. In **Asset Studio**, **Object views from concept**
derives its front-view instructions from the asset specification. An optional landmark overrides
that choice. FLUX prepares an internal frontal guide, CRM predicts six camera images,
and Ludium builds one silhouette proxy. It estimates the original camera pose and projects visible colors
and details from the full concept onto that proxy. Six orthographic cameras render the object at a common
scale. Surfaces hidden in the concept rely on the prediction. Inspect their appearance before selecting the set.
**Concept angle** can identify the visible side of an asymmetric object.

New object-view sets check enclosed gaps such as an open handle against both the concept
and the frontal guide. The worker clears background-colored fill only when both opposed
predictions support the gap. It records the recovery revision and changed pixel counts in
the camera metadata. Existing sets retain their saved scene and original replay behavior.

For a building with two visible straight wall planes, a continuous base, and a simple gabled roof,
the worker can rectify the observed facades directly from the artwork. It checks the fitted shape
by rendering it back into the original image, then uses the same surfaces for all six cameras.
The predicted hidden walls carry the siding material, and the underside uses the visible base trim.
The reference provenance records the source landmarks, source-camera fit and six output axes.
Buildings that do not support this fit keep the silhouette-based projection.

The object-view set retains its calibrated mesh, materials and six camera axes. The circular arrow
renders the chosen camera again on the CPU. Other camera slots and the selected concept retain
their images. The pencil opens explicit FLUX edits. Older object sets recover their original
inputs from the other members of the set when a legacy client has replaced one camera.

When a facade contains a recognizable framed louver, the worker measures the blade fronts and the
projecting trim separately. The orthographic side then shows their front faces, while adjacent
cameras can see their thickness.
Visible wall artwork and service openings are sampled from the original three-quarter concept.
The predicted frontal guide can assist with depth and roof material. It cannot add a second
copy of a side-wall feature to an observed front wall.

**Render a mesh guide** uses the axes of an existing mesh or a VecShape proxy.
**Reference-relative CRM views** produces six angles relative to the source camera.
**FLUX only (experimental)** sends the concept directly to the configured FLUX.2 image
worker (`asset.generate_views` with `source="flux"`). It needs neither CRM nor a mesh.
Each direction is a prompt request. Inspect opposite sides, the top and the underside
before approving a set for reconstruction. The circular arrow reuses the concept, FLUX
route and seed and replaces only the selected slot.

After approval, the geometry worker aligns the six orthographic masks, intersects their
silhouette distance fields on a 128³ grid, and extracts a coarse surface. Direct3D-V3 then
refines that surface with the front reference. The coarse geometry fingerprint, camera
calibration, six image hashes, view roles and reference set ID are stored in provenance.
An internal recess invisible in every silhouette is constrained only by the learned refinement.

The geometry worker accepts an optional `refinement` form field on
`POST /generate/multiview-to-3d`. Check `GET /status` for `multiview_refinement_modes`
before using the experimental modes. Existing desktop and MCP requests keep the
default `front` behavior.

| Value | Coarse shape | Input to each Direct3D-V3 step |
|---|---|---|
| `front` | Six silhouettes | One frontal image |
| `six` | Six silhouettes | All six images, weighted by surface orientation and visibility |
| `concept_and_six` | VecShape from the separate `concept` file | Original concept plus six directionally weighted images |

All three modes take six square files named `front`, `back`, `left`, `right`, `top` and
`bottom`. The two experimental modes use the same local 512 checkpoint. Each direction
runs a separate conditional pass over a shared field. This can increase inference
time substantially. The optional concept must be provided exactly for
`concept_and_six`. That mode preserves at least 65% of the original conditioning,
checks the four upright quarter turns against the silhouettes and downweights poorly
aligned views. The job reports per-view call counts and mean weights under
`generation_parameters.multiview_refinement`. Neither mode uses an existing asset mesh.

For static unpainted Direct3D output the Blender worker additionally supports
`geometry_budget` before UVs and painting. Provide a separate output GLB, a triangle
limit and optionally a height in meters. This operation rebuilds the surface, then
checks the reduced mesh for non-manifold vertices and edges, inverted adjacency,
degenerate faces and self-intersections. Review small protrusions, components and
openings visually. A valid topology alone does not establish visual fidelity.

```bash
blender --background --factory-startup --python-exit-code 1 --python workers/blender/optimize.py -- geometry_budget --input high.glb --output reduced.glb --size 5000 --target-m 0.32
```

Leave **Six-view image worker override** blank to use the **Reference image worker**.
Enter a separate address to use another compatible view worker. For example, the optional
[CRM worker](https://github.com/thu-ml/CRM/tree/4964e36a593070a3045eb0f300935a771ff5c172)
is available at `http://127.0.0.1:8004` after starting its profile.

```bash
docker compose -f docker/docker-compose.yml --profile multiview up -d crm_views
```

In **Asset Studio**, generate **6 views**, inspect the images, then select **Use six views for 3D**.
The original concept and its selected camera set keep their own approvals. In MCP use
`asset.generate_views` with `source="object"`, the original `reference_id`, and an optional
`front_landmark` or `source_pose`. Poll `jobs.get` and call
`asset.approve_views`. Pass `geometry_mode="multiview"` and the approved `view_set_id` to
`asset.generate`. Explicit multiview requires a compatible worker and all six images.
For a front-only control use `geometry_mode="single"`. The independent worker defaults
to `http://127.0.0.1:8004`; installations can set `independent_view_url` or
`LUDIUM_INDEPENDENT_VIEWS_URL`.

### Real-world scale and collision

Generated geometry has no real-world size. When the asset spec sets a height, width or depth
in meters, generation scales the repaired mesh uniformly about its pivot to match, as a new
version. **Mesh Doctor → Scale to spec** (MCP `asset.scale_to_spec`) does the same on demand.
The viewer shows the model's size in meters.

**Mesh Doctor → Collision** (MCP `asset.collision`) builds convex hulls for the current version
with Blender: several hulls that follow concave shapes (voxelized, split where the cross-section
changes), one convex hull, or one box. Each hull has at most 64 vertices and contains the mesh it
covers. Hulls are stored per version under `collision/<asset>/` in the project folder and shown
as a wireframe in the viewer. Export embeds them as `UCX_<name>_NN` (Unreal) or
`<name>_col_NN-convcolonly` (Godot) objects, including in LOD0 of an LOD bundle, and writes a
separate `<name>_collision` file for Unity, Custom engines and OBJ. A new version needs its own
collision, so build it after scaling and optimization.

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
