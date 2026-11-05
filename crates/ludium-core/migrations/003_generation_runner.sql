-- Generation job runner: the worker-side job id (for cancellation) and a heartbeat so jobs
-- abandoned by a closed Ludium process can be detected and marked failed.
ALTER TABLE jobs ADD COLUMN worker_job_id TEXT;
ALTER TABLE jobs ADD COLUMN heartbeat_at DATETIME;

-- One specification per asset (the spec is the asset's source of truth)
CREATE UNIQUE INDEX IF NOT EXISTS idx_asset_specs_asset_unique ON asset_specs(asset_id);
