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
│   ├── trellis/           # TRELLIS-image-large 3D generation
│   ├── image_gen/         # Reference images for image-to-3D (Stable Diffusion XL)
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

## License

[Apache-2.0](LICENSE)
