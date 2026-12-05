-- Every saved version of an asset's specification (the current one also lives in asset_specs)
CREATE TABLE IF NOT EXISTS asset_spec_revisions (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    spec_json TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(asset_id) REFERENCES assets(id) ON DELETE CASCADE,
    UNIQUE(asset_id, version)
);

CREATE INDEX IF NOT EXISTS idx_health_reports_created ON health_reports(asset_id, created_at);
