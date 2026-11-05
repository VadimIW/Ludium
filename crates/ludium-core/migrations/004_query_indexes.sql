-- Composite indexes matching the ordered list queries, so SQLite reads rows already sorted
-- instead of sorting the result (they replace the single-column indexes they start with).
CREATE INDEX IF NOT EXISTS idx_jobs_project_created ON jobs(project_id, created_at);
DROP INDEX IF EXISTS idx_jobs_project_id;

CREATE INDEX IF NOT EXISTS idx_conversation_messages_project_created
    ON conversation_messages(project_id, created_at);
DROP INDEX IF EXISTS idx_conversation_messages_project_id;
DROP INDEX IF EXISTS idx_conversation_messages_created_at;

CREATE INDEX IF NOT EXISTS idx_asset_versions_asset_version
    ON asset_versions(asset_id, version_number);
DROP INDEX IF EXISTS idx_asset_versions_asset_id;

CREATE INDEX IF NOT EXISTS idx_gdd_sections_gdd_order ON gdd_sections(gdd_id, "order");
DROP INDEX IF EXISTS idx_gdd_sections_gdd_id;

-- Stale-job detection runs on every job listing (the UI polls it); index only the few
-- non-terminal jobs so it never scans the job history.
CREATE INDEX IF NOT EXISTS idx_jobs_active ON jobs(status)
    WHERE status NOT IN ('Ready', 'Failed', 'Cancelled');

-- Duplicated by idx_asset_specs_asset_unique (003)
DROP INDEX IF EXISTS idx_asset_specs_asset_id;
