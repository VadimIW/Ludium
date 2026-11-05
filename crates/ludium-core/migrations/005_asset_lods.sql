-- LOD meshes generated from an asset version (LOD0 = the version itself)
CREATE TABLE IF NOT EXISTS asset_lods (
    id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL,
    level INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    ratio REAL NOT NULL,
    face_count INTEGER NOT NULL,
    vertex_count INTEGER NOT NULL,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(version_id) REFERENCES asset_versions(id) ON DELETE CASCADE,
    UNIQUE(version_id, level)
);
