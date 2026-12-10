# VecShape + Direct3D-V3 Source and Model Distribution

## Runtime decision

The default local geometry worker runs **VecShape followed by Direct3D-V3**. It accepts a single approved reference image and saves a raw geometry GLB with the sampler settings, seed and pinned model revisions in provenance. Ludium then sends the GLB through Asset Doctor.

The first version uses the 512 voxel stage in each model. VecShape uses 4,096 latents, 50 steps, CFG 5, and seed equal to the asset geometry seed. Direct3D-V3 uses 15 steps, CFG 4, and `max_tokens=75,000` with the same seed. The worker emits a preview mesh targeting 100,000 faces. Asset Doctor retopology applies the asset's game-ready face budget. `DIRECT3D_TARGET_FACES` changes the raw preview target.

The default 512 mesh refiner outputs geometry. Asset Doctor can bake or resize texture maps when its source mesh and materials provide the required inputs. FLUX.2 Klein creates the concept image and can produce a labelled six-view candidate set. Geometry generation selects the approved `front` reference when a six-view set is approved.

## Official model checkpoints

Use the following immutable Hugging Face model revisions:

| Stage | Repository | Revision | Files used |
|---|---|---|---|
| VecShape coarse mesh | `wushuang98/VecShape` | `91ce3b055dd3564e5db9f519e5a63195ce640050` | `config.json`, `model_index.json`, `dit/model.safetensors`, `vae_decoder/model.safetensors` |
| VecShape image encoder | `facebook/dinov2-large` | `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c` | `config.json`, `model.safetensors` |
| Direct3D-V3 geometry 512 | `wushuang98/Direct3D-V3` | `eb07ea6f671a7424d365b41ca0119cb981c158b3` | `config.json`, `model_index.json`, `shape_transformers_512/config.json`, `shape_transformers_512/model.safetensors` |
| Direct3D-V3 image encoder | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | `c807c9eeea853df70aec4069e6f56b28ddc82acc` | `config.json`, `model.safetensors`, `LICENSE.md` |

Do not bake model weights into the Docker image. Cache each pinned checkpoint under the persistent Direct3D model volume and verify files with hashes before accepting the model-complete marker. The Direct3D model repository is [MIT](https://huggingface.co/wushuang98/Direct3D-V3/blob/eb07ea6f671a7424d365b41ca0119cb981c158b3/LICENSE). DINOv3 uses [Meta's DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Its 3,362,432,800-byte `model.safetensors` file has SHA-256 `3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d`.

The official DINOv3 Hub repository requires account approval. The worker fetches its checkpoint, config and license from [the pinned public copy](https://huggingface.co/cocktailpeanut/dinov3-vith16plus-pretrain-lvd1689m/tree/2d7afabdb47f9219bc0de332edd3e78ed00c79b8) and rechecks the SHA-256 of all three files before each generation. The pinned config and license match Meta's Git blobs `136174e19cf92f5af441d1b42b4534a81e831b97` and `f531b1e6b5ab2318957bbf8ad1bda9f800a23e17`. The runtime uses Transformers 5.26 with the built-in DINOv3 class and an explicit Safetensors load.

## VecShape implementation

VecShape weights come from the pinned official repository. The inference implementation uses the standalone `vecshape/` package from [`Mstafa-awad/VecShape-ComfyUI-nodes`](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes/tree/3afe2c5b9dfb72bb77a5b35ee727d23457c8b9a8) at commit `3afe2c5b9dfb72bb77a5b35ee727d23457c8b9a8`. The image includes that package's MIT license and requires no ComfyUI installation.

The 512 worker uses CUDA SDPA attention and sequential GPU placement of DINOv2, the DiT, decoder and field. The pinned DiT and decoder files store F32 tensors. VecShape casts DiT linear modules to FP16 at runtime. The optional prepared DiT applies the same cast once at preparation and preserves the other dtypes. See the [benchmark and preparation commands](runtime-benchmark.md). The workstation run used 4,096 latents and 50 steps. The worker removes an opaque reference's background with U²-Net and uses an existing alpha channel when present.

## Direct3D-V3 implementation

Use the [official DreamTechAI source](https://github.com/DreamTechAI/Direct3D-V3/tree/d18f498943257c430258dca739fa99824a43fb5a) at commit `d18f498943257c430258dca739fa99824a43fb5a`. Include only the `direct3d/`, `third_party/voxelization/`, `third_party/fill_holes/`, official MIT licence, and package requirements files in the runtime image. Verify each copied file against its Git blob. Exclude demonstrations and example input images.

The 512 Direct3D model is an image-conditioned sparse voxel geometry refiner. It consumes VecShape's mesh and the same aligned reference in memory. The image uses PyTorch SDPA to implement the checkpoint's packed attention operations. Both generators receive the same seed.

Use the default sampling values as the reproducible baseline: 15 steps, CFG 4, `max_tokens=75,000`, target resolution 512, and `target_faces=100,000`. Increasing token count can preserve finer surface detail but uses additional VRAM. Compare sampler changes independently with a fixed input image, mask, coarse mesh, seed, checkpoint revisions, and postprocessing configuration.

## Deployment and lazy loading

Start the geometry and image workers on loopback:

```powershell
docker compose -f docker/docker-compose.yml up -d direct3d flux2_klein
```

Ludium's default geometry endpoint is `http://127.0.0.1:8001`; configure it through **Settings → Generation Workers** or the persisted `geometry_url` setting. FLUX reference generation stays at `http://127.0.0.1:8005`. An explicit six-view override may use a compatible worker. New jobs use the configured endpoint; queued jobs retain their selected endpoint.

The HTTP supervisors stay idle with their model processes stopped. Ludium acquires its exclusive GPU lease and confirms that the previous local Ollama model has unloaded before generation, including models resident only in RAM. VecShape loads its encoder, DiT and decoder in phases, then releases memory before Direct3D-V3 starts. The geometry subprocess exits after writing the GLB. The next chat initializes Ollama on demand. See the [runtime benchmark](runtime-benchmark.md) for timing fields and comparison results.

For six-view generation the worker renders orthographic camera guides from the GLB of the current concept. If the concept has no matching mesh, VecShape supplies a coarse guide. FLUX receives each camera image and refines the colors within the rendered mask. A single-camera regeneration reuses its set's saved guides. Geometry and color on previously unseen surfaces are estimates from the reconstructed mesh.

## Mesh handoff and validation

Direct3D-V3 emits raw geometry without production textures. The worker returns a GLB and records the shared seed, both model and encoder revisions, sampler settings, target and actual face counts. Ludium adds the worker URL and selected reference ID. The reference record carries its FLUX model revision and seed.

The standard Ludium path records the raw generated version and an `image_to_3d` provenance mode, then runs the existing Mesh Doctor pipeline. Doctor repair creates a new version while retaining the raw mesh. Retopology enforces the AssetSpec face target, baking and texture resize remain explicit Doctor steps, and LOD/export operate on the selected processed version.

Validate every stage with a fixed project asset before replacing a production worker. Inspect the raw and repaired meshes for disconnected components, open boundaries, non-manifold edges, small details, and reference silhouette. Verify LOD geometry, texture maps, export and provenance by reimporting each exported file. Preserve the seed, checkpoint hashes, sampler values, peak VRAM and output report for repeatability.
