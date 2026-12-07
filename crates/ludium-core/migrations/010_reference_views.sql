-- Assign camera roles to generated reference images that form a multi-view set.
ALTER TABLE asset_references ADD COLUMN view TEXT;

-- A generation job can produce at most one image for each camera role.
CREATE UNIQUE INDEX IF NOT EXISTS idx_asset_references_job_view
    ON asset_references(job_id, view)
    WHERE view IS NOT NULL;
