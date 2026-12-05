# Justfile for Ludium development commands

# Default recipe
default:
    @just --list

# --- Development ---

# Run full dev stack (Tauri + frontend)
dev:
    cargo tauri dev

# Run frontend only (no Tauri)
dev-web:
    cd app && npm run dev

# --- Build ---

# Build everything
build:
    cargo build --release
    cd app && npm run build

# Build Tauri desktop app
build-app:
    cargo tauri build

# --- Docker AI Workers ---

# Start AI workers
docker-up:
    docker compose -f docker/docker-compose.yml up -d

# Stop AI workers
docker-down:
    docker compose -f docker/docker-compose.yml down

# Rebuild AI worker images
docker-build:
    docker compose -f docker/docker-compose.yml build

# Show AI worker logs
docker-logs:
    docker compose -f docker/docker-compose.yml logs -f

# --- Testing ---

# Run all Rust tests
test-rust:
    cargo test --workspace

# Type-check frontend (no JS test runner yet)
test-web:
    cd app && npx tsc --noEmit

# Run Python worker tests (stub workers, no GPU or model weights needed).
# Needs fastapi, pillow, pydantic, uvicorn, python-multipart and workers/*/requirements-test.txt
test-workers:
    cd workers/trellis && python -m pytest -q
    cd workers/image_gen && python -m pytest -q

# Run all tests
test: test-rust test-web

# --- Linting ---

# Lint Rust code
lint-rust:
    cargo clippy --workspace -- -D warnings
    cargo fmt --check

# Lint frontend code
lint-web:
    cd app && npm run lint

# Lint everything
lint: lint-rust lint-web

# Format all code
fmt:
    cargo fmt
    cd app && npx prettier --write src

# --- Database ---

# Create a new SQLite migration
migrate-new name:
    cd crates/ludium-core && sqlx migrate add {{name}}

# Run migrations
migrate-run:
    cd crates/ludium-core && sqlx migrate run
