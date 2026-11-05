-- Projects
CREATE TABLE projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    stage TEXT NOT NULL,
    engine TEXT NOT NULL,
    project_path TEXT,
    assets_path TEXT,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL
);

-- Game Design Documents
CREATE TABLE gdds (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    tagline TEXT,
    description TEXT,
    genre TEXT,
    style TEXT,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

-- Game Design Document Sections
CREATE TABLE gdd_sections (
    id TEXT PRIMARY KEY,
    gdd_id TEXT NOT NULL,
    parent_id TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT NOT NULL,
    "order" INTEGER NOT NULL,
    FOREIGN KEY(parent_id) REFERENCES gdd_sections(id) ON DELETE CASCADE,
    FOREIGN KEY(gdd_id) REFERENCES gdds(id) ON DELETE CASCADE
);

-- Design Gaps
CREATE TABLE design_gaps (
    id TEXT PRIMARY KEY,
    gdd_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    severity TEXT NOT NULL,
    category TEXT,
    suggested_fix TEXT,
    FOREIGN KEY(gdd_id) REFERENCES gdds(id) ON DELETE CASCADE
);

-- Art Style Guides
CREATE TABLE art_style_guides (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    style_description TEXT NOT NULL,
    geometry TEXT NOT NULL,
    textures TEXT NOT NULL,
    characters TEXT NOT NULL,
    environment TEXT NOT NULL,
    avoid TEXT NOT NULL,
    reference_image_ids TEXT NOT NULL, -- JSON array
    updated_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

-- Assets
CREATE TABLE assets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL,
    source TEXT NOT NULL,
    reusable BOOLEAN NOT NULL DEFAULT 0,
    style TEXT NOT NULL,
    current_version_id TEXT,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

-- Asset Specs
CREATE TABLE asset_specs (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL,
    description TEXT NOT NULL,
    visual_style TEXT NOT NULL,
    visual_references TEXT NOT NULL, -- JSON array
    geometry_target TEXT NOT NULL,
    geometry_max_triangles INTEGER,
    geometry_manifold_preferred BOOLEAN NOT NULL DEFAULT 0,
    dimensions_height REAL,
    dimensions_width REAL,
    dimensions_depth REAL,
    textures_resolution INTEGER NOT NULL,
    textures_pbr BOOLEAN NOT NULL DEFAULT 1,
    engine_targets TEXT NOT NULL, -- JSON array
    preferred_generation_mode TEXT NOT NULL,
    reference_image_ids TEXT NOT NULL, -- JSON array
    FOREIGN KEY(asset_id) REFERENCES assets(id) ON DELETE CASCADE
);

-- Asset Versions
CREATE TABLE asset_versions (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    source TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_format TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(asset_id) REFERENCES assets(id) ON DELETE CASCADE
);

-- Provenance
CREATE TABLE provenance (
    id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL,
    generator TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    seed INTEGER,
    prompt TEXT NOT NULL,
    asset_spec_version INTEGER NOT NULL,
    reference_images TEXT NOT NULL, -- JSON array
    generation_parameters TEXT NOT NULL, -- JSON object
    processing_pipeline TEXT NOT NULL, -- JSON array
    created_at DATETIME NOT NULL,
    FOREIGN KEY(version_id) REFERENCES asset_versions(id) ON DELETE CASCADE
);

-- Jobs
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    asset_id TEXT,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    error TEXT,
    created_at DATETIME NOT NULL,
    started_at DATETIME,
    completed_at DATETIME,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY(asset_id) REFERENCES assets(id) ON DELETE SET NULL
);

-- Health Reports
CREATE TABLE health_reports (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    overall_score INTEGER NOT NULL,
    geometry_status TEXT NOT NULL,
    geometry_details TEXT NOT NULL,
    normals_status TEXT NOT NULL,
    normals_details TEXT NOT NULL,
    uv_status TEXT NOT NULL,
    uv_details TEXT NOT NULL,
    materials_status TEXT NOT NULL,
    materials_details TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    FOREIGN KEY(version_id) REFERENCES asset_versions(id) ON DELETE CASCADE
);

-- Conversation Messages
CREATE TABLE conversation_messages (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata TEXT, -- JSON object
    created_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
);

-- Foreign Key & Query Indexes
CREATE INDEX IF NOT EXISTS idx_gdds_project_id ON gdds(project_id);
CREATE INDEX IF NOT EXISTS idx_gdd_sections_gdd_id ON gdd_sections(gdd_id);
CREATE INDEX IF NOT EXISTS idx_gdd_sections_parent_id ON gdd_sections(parent_id);
CREATE INDEX IF NOT EXISTS idx_art_style_guides_project_id ON art_style_guides(project_id);
CREATE INDEX IF NOT EXISTS idx_assets_project_id ON assets(project_id);
CREATE INDEX IF NOT EXISTS idx_asset_specs_asset_id ON asset_specs(asset_id);
CREATE INDEX IF NOT EXISTS idx_asset_versions_asset_id ON asset_versions(asset_id);
CREATE INDEX IF NOT EXISTS idx_provenance_version_id ON provenance(version_id);
CREATE INDEX IF NOT EXISTS idx_jobs_project_id ON jobs(project_id);
CREATE INDEX IF NOT EXISTS idx_jobs_asset_id ON jobs(asset_id);
CREATE INDEX IF NOT EXISTS idx_health_reports_asset_id ON health_reports(asset_id);
CREATE INDEX IF NOT EXISTS idx_health_reports_version_id ON health_reports(version_id);
CREATE INDEX IF NOT EXISTS idx_conversation_messages_project_id ON conversation_messages(project_id);
CREATE INDEX IF NOT EXISTS idx_conversation_messages_created_at ON conversation_messages(created_at);
CREATE INDEX IF NOT EXISTS idx_design_gaps_gdd_id ON design_gaps(gdd_id);
