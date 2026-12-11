---
name: game-studio
description: AI Game Studio Agent Skill for Ludium. Exposes game design document editing, art direction management, asset planning, and 3D generation/optimization pipelines via the Model Context Protocol (MCP).
---

# Ludium Game Studio — Agent Skill Pack

This skill equips AI agents (such as Codex, Claude Code, Antigravity, and custom LLM copilots) to collaborate directly with game developers using **Ludium Studio**.

Through standard **MCP (Model Context Protocol)** over JSON-RPC 2.0 (stdio or Streamable HTTP), agents can inspect and modify Game Design Documents (GDDs), govern Art Direction, plan production assets scaled by project stage, trigger local VecShape and Direct3D-V3 geometry generation, run the Asset Doctor repair pipeline, and export game-ready assets into Godot, Unreal, or Unity.

---

## 1. Connecting to the MCP Server

### Stdio Configuration
In your client configuration (e.g. `claude_desktop_config.json` or MCP agent config):
```json
{
  "mcpServers": {
    "ludium": {
      "command": "cargo",
      "args": ["run", "-p", "ludium-mcp", "--quiet"],
      "cwd": "/path/to/Ludium"
    }
  }
}
```

### Streamable HTTP
For clients that connect by URL, run the server with `--http` (or set `LUDIUM_MCP_HTTP`):
```bash
cargo run -p ludium-mcp -- --http 127.0.0.1:8765
```
and point the client at `http://127.0.0.1:8765/mcp`:
```json
{ "mcpServers": { "ludium": { "type": "http", "url": "http://127.0.0.1:8765/mcp" } } }
```
JSON-RPC messages (and batches) are POSTed to `/mcp` and answered with JSON. The server never pushes messages, so progress is read by polling `jobs.get`. It only listens on loopback addresses and refuses browser requests from other origins: it has no authentication.

---

## 2. MCP Tool Reference

### Game & Design Documents

#### `game.get_project`
Retrieves project details, current engine targets, and production stage (`Prototype`, `MVP`, `VerticalSlice`, `Production`).
- **Arguments**:
  - `project_id` *(string, optional)*: Project UUID. If omitted, uses the currently active project.

#### `game.get_design`
Retrieves the Living GDD containing all hierarchical sections, status badges, and gameplay mechanics.
- **Arguments**:
  - `project_id` *(string, optional)*: Project UUID.

#### `game.update_design`
Updates or appends content to a specific GDD section.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.
  - `section_id` *(string, required)*: Section UUID.
  - `title` *(string, optional)*: Section title.
  - `content` *(string, optional)*: Markdown content.
  - `status` *(string, optional)*: `"Draft"` | `"InProgress"` | `"Review"` | `"Approved"`.

---

### Project Memory

#### `memory.record_decision`
Records a design decision the user agreed on. Decisions are part of the context of every later conversation, for you, for the built-in assistant and for other agents, so record settled questions instead of re-asking them.
- **Arguments**:
  - `title`, `rationale` *(string, required)*
  - `alternatives` *(string[], optional)*: Rejected options.
  - `impact` *(string, optional)*: Systems, assets or scope it affects.
  - `project_id` *(string, optional)*: Defaults to the active project.

#### `memory.list_decisions`
Decisions recorded for the project, oldest first. Read them before proposing changes to the design.
- **Arguments**: `project_id` *(string, optional)*.

---

### Art Direction & Style Guide

#### `style.get`
Fetches the Art Style Guide for the project.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.
- **Returns**: `ArtStyleGuide` with `style_description`, `geometry`, `textures`, `characters`, `environment`, `avoid`, and reference image IDs.

#### `style.update`
Refines the project's art direction guidelines.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.
  - `style_description` *(string, optional)*: Visual theme, color palette, lighting.
  - `geometry` *(string, optional)*: Topology, edge rules, polycount budgets.
  - `textures` *(string, optional)*: PBR material standards.
  - `characters` *(string, optional)*: Silhouettes, armor, proportions.
  - `environment` *(string, optional)*: Architecture and landscape motifs.
  - `avoid` *(string, optional)*: Negative guidance (e.g. "no flat shading, no modern plastics").

---

### Asset Planning & Registry

#### `asset.list`
Lists all assets in the project registry.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.

#### `asset.get`
Fetches details of a single asset.
- **Arguments**:
  - `id` *(string, required)*: Asset UUID.

#### `asset.create`
Registers a planned asset.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.
  - `name` *(string, required)*: Asset name.
  - `asset_type` *(string, optional)*: `"Model3D"`, `"Prop"`, `"Weapon"`, `"Character"`, `"Building"`, `"Environment"`.
  - `category` *(string, optional)*: `"Characters"`, `"Weapons"`, `"Props"`, `"Buildings"`, `"Environment"`.

#### `asset.update`
Updates an asset's state, status, or properties.
- **Arguments**:
  - `id` *(string, required)*: Asset UUID.
  - `name` *(string, optional)*
  - `status` *(string, optional)*: `"Planned"` | `"SpecReady"` | `"ReadyToGenerate"` | `"Generating"` | `"Generated"` | `"Processing"` | `"Review"` | `"Approved"` | `"Exported"`
  - `reusable` *(boolean, optional)*
  - `style` *(string, optional)*

#### `asset.search`
Fuzzy searches assets by name or visual style.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.
  - `query` *(string, required)*: Keyword query.

---

### Generation, Optimization & Export

#### `asset.generate_spec`
Auto-generates a complete `AssetSpec` (polycount target, bounding box dimensions, PBR texture resolution, generation mode) based on category rules and art style guide.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.
  - `title` *(string, required)*: Asset concept name.
  - `category` *(string, optional)*: Asset category.
  - `asset_id` *(string, optional)*: Target asset ID. When given, the spec is saved as the asset's specification (a new revision; earlier ones stay in `asset.history`) and a `Planned` asset moves to `SpecReady`. Generated versions record the spec revision they were made from.

#### `asset.generate_reference`
Generates candidate reference images for an asset with the local FLUX.2 Klein 4B image model. The prompt is compiled from the asset spec and the Art Style Guide: one object, three-quarter view, plain background. Returns a job; the candidates appear as `Candidate` references when it is `Ready`.
- **Arguments**:
  - `asset_id` *(string, required)*: Asset UUID.
  - `count` *(integer, optional)*: Number of candidates, 1-4 (default 4).
  - `seed` *(integer, optional)*: Base seed; candidate *i* uses `seed + i`. Always recorded.
  - `prompt`, `negative_prompt` *(string, optional)*: Replace the compiled prompts.

#### `asset.list_references`
Lists an asset's reference images: `status` (`Candidate` / `Approved` / `Rejected`), `source` (`Generated` / `Uploaded`), `file_path`, prompt, seed, model and exact model revision.
- **Arguments**: `asset_id` *(string, required)*.

#### `asset.review_reference`
Approves, rejects or deletes a reference. Approving a generated candidate makes it the selected design and moves the asset to `ReadyToGenerate`. Use `asset.approve_views` for one complete camera set.
- **Arguments**:
  - `reference_id` *(string, required)*
  - `decision` *(string, required)*: `"approve"` | `"reject"` | `"delete"`.

#### `asset.generate`
Generates a 3D model and runs Asset Doctor. A single image uses VecShape followed by Direct3D-V3. A complete approved camera set reconstructs a coarse surface from all six silhouettes and refines it with Direct3D-V3 at 512. For object axes call `asset.generate_views` with `source="object"`, the original three-quarter concept, and a description of the front landmark. Review the front and both sides against identifiable features in the concept before selecting the views. The job records the input roles, fingerprints, seed and model revision. The generated asset moves to `Review`.
- **Arguments**:
  - `asset_id` *(string, required)*: Asset UUID (create it with `asset.create` first).
  - `geometry_mode` may be `auto`, `single` or `multiview`. For multiview use an approved set of six labelled views. `view_set_id` selects its exact job.
  - `image_path` or `image_base64` supplies one RGB reference. With unlabelled `image_paths`, single-image generation uses the first image.
  - `seed` *(integer, optional)*: Random seed; the seed actually used is always recorded.

#### `asset.inspect`
Runs the Asset Doctor and returns a health score (0-100) with six checks, each `Ok`, `Fixed`, `Warning`, `Fail` or `NotChecked`:
- `geometry`: non-manifold edges, holes, duplicate vertices (seam splits are not counted), zero-area faces, loose parts, self-intersections
- `normals`: missing normals, inconsistent winding, inverted (closed meshes)
- `transform`: unapplied rotation/scale, pivot away from the bottom center, size against the spec's dimensions
- `uv`: missing UVs, overlaps, coordinates outside 0..1, islands, texel density
- `materials`: base color texture, PBR maps (when the spec asks for PBR), texture resolution against the spec
- `polycount`: triangles against the spec's `max_triangles`

`metrics` holds the measurements. Without Blender only GLB/OBJ counts are available: the other checks are `NotChecked` (not scored, and the score stays at most 90). Reports on the current version are stored with it (see `asset.history`).
- **Arguments**:
  - `asset_id` *(string, required)*: Asset UUID.
  - `file_path` *(string, optional)*: Optional local file path.

#### `asset.history`
An asset's history: every version (source, file, provenance with its processing pipeline, latest health score, LODs, which one is `current`), every saved revision of its specification, and the stored Asset Doctor report of the current version.
- **Arguments**: `asset_id` *(string, required)*.

#### `asset.set_version`
Makes a version the asset's current one, e.g. to undo a repair or decimation by switching back to its parent. Export, inspection and processing always use the current version.
- **Arguments**: `asset_id`, `version_id` *(strings, required)*.

#### `asset.optimize`
For a static mesh with `geometry.manifold_preferred` enabled, Blender also removes verified extra
triangles and caps simple planar three- or four-edge openings. Open-surface specifications preserve
intentional boundaries. After reimport, the report and version history show which topology edits
were applied or rejected and which defects remain.
For registered GLBs, a regression triggers a second pass with a smaller weld distance.
If both passes fail validation, `metrics.repair_summary.source_retained` is true and
`version_id` identifies the retained source.
Repairs the asset's current version: applies rotation/scale, moves the pivot to the bottom center, welds vertices, dissolves degenerate faces and loose geometry, makes winding consistent and outward, rebuilds shading (keeps the file's hard edges; models without normals get smooth shading with hard edges above 30°) and unwraps UVs if there are none. The repaired mesh becomes a **new current version** with the parent's provenance plus a `doctor.repair` step (`report.version_id`); the previous version is kept, so switching back undoes it. With a `file_path` outside the asset's versions, a `<name>.repaired.<ext>` copy is written next to it instead.
- **Arguments**:
  - `asset_id` *(string, required)*: Asset UUID.
  - `file_path` *(string, optional)*: Optional local file path.

#### `asset.decimate` / `asset.lod`
`asset.decimate` reduces the current version to a ratio or target face count; the result is a new current version (`version_id`). `asset.lod` generates LOD levels for the current version (ratios from the `lod_ratios` setting, default `1, 0.5, 0.25, 0.1`) and stores them with that version. Both need Blender.

#### `asset.scale_to_spec`
Scales the current mesh uniformly about its pivot so it matches the asset spec's real-world `dimensions` in meters (height first, then width, then depth; or pass `axis`). Saves a new current version unless the size already matches within 0.5%. Generation runs it automatically after repair when the spec has dimensions. Needs Blender.

#### `asset.collision` / `asset.get_collision`
`asset.collision` builds convex collision hulls for the **current version** (`method`: `decomposed` (default, up to `max_hulls`, default 8), `convex` or `box`; at most 64 vertices per hull) and stores them with that version. `asset.export` then embeds them as `UCX_<name>_NN` meshes (Unreal) or `<name>_col_NN-convcolonly` meshes (Godot), or writes a separate `<name>_collision.<format>` file (Unity, Custom, OBJ). Any later processing step creates a new version without collision, so scale and optimize first. `asset.get_collision` reads what is stored. Needs Blender.

#### `asset.export`
Exports an approved asset to game-ready formats (`glb`, `obj`, `fbx`) and updates pipeline status to `Exported`. Fails unless the asset is `Approved` (or already `Exported`); set the status with `asset.update` after the user approves the model. Exports the current version's own file and fails if it is missing.
- **Arguments**:
  - `asset_id` *(string, required)*: Asset UUID.
  - `format` *(string, optional)*: `"glb"` | `"obj"` | `"fbx"` (default: `"glb"`).
  - `target_path` *(string, optional)*: Destination directory.

---

### Job Queue

#### `jobs.list`
Lists generation and optimization jobs for a project.
- **Arguments**:
  - `project_id` *(string, required)*: Project UUID.

#### `jobs.get`
Checks progress and status of a specific job. Geometry jobs go `Queued` → `DownloadingModel` (first run only) → `GeneratingGeometry` → `Processing` → `Validating` → `Processing` (automatic repair) → `Ready`, or end as `Failed` (see `error`) / `Cancelled`. The raw VecShape and Direct3D-V3 output is kept as one version and, unless the `auto_repair` setting is `false`, the repaired mesh is the next (current) version. Reference jobs (`GenerateReference`) go `Queued` → `DownloadingModel` (first run only) → `GeneratingReference` → `Processing` → `Ready`.
- **Arguments**:
  - `id` *(string, required)*: Job UUID.

#### `jobs.cancel`
Cancels a queued or running job and stops its active model process.
- **Arguments**:
  - `id` *(string, required)*: Job UUID.

---

## 3. End-to-End Agent Workflow Pattern

When assisting a developer with game design and asset production:

```
+-------------------------------------------------------------------+
| 1. Game Design & Analysis                                         |
|    - Call `game.get_project` to determine Stage & Engine.          |
|    - Call `game.get_design` to examine current mechanics.          |
|    - Call `memory.list_decisions`; record new ones as you agree. |
|    - Update sections or resolve gaps via `game.update_design`.     |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 2. Art Direction & Asset Planning                                 |
|    - Inspect Art Style Guide with `style.get`.                     |
|    - Call `asset.create`, then `asset.generate_spec` with its id  |
|      (saves the spec, asset moves to 'SpecReady').                |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 3. Reference Image, Local 3D Generation & Quality Assurance      |
|    - `asset.generate_reference`, poll `jobs.get` until Ready.     |
|    - `asset.list_references`; show the candidates to the user    |
|      and approve the chosen one with `asset.review_reference`.   |
|      (Or pass the user's own image to `asset.generate`.)         |
|    - Dispatch generation with `asset.generate` (asset only).      |
|    - Poll `jobs.get` every few seconds until Ready / Failed.      |
|    - On Ready the asset is in 'Review'; check `asset.inspect`.    |
|    - Generated models are repaired automatically; if the health  |
|      score is still < 90, run `asset.decimate` / `asset.optimize`.|
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 4. Review & Game Engine Export                                    |
|    - Build collision with `asset.collision` (last mesh step).     |
|    - Transition status to 'Approved' with `asset.update`.         |
|    - Export asset with `asset.export`.                            |
+-------------------------------------------------------------------+
```
