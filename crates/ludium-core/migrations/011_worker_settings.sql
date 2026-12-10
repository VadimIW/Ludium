-- The TRELLIS worker setting became the geometry worker setting.
INSERT INTO app_settings (key, value, updated_at)
SELECT 'geometry_url', value, CURRENT_TIMESTAMP
FROM app_settings
WHERE key = 'trellis_url'
  AND trim(value) <> ''
  AND NOT EXISTS (SELECT 1 FROM app_settings WHERE key = 'geometry_url');

-- Earlier Settings screens saved the SDXL worker's default port on every save.
-- The FLUX.2 Klein worker is published on host port 8005.
UPDATE app_settings
SET value = 'http://127.0.0.1:8005', updated_at = CURRENT_TIMESTAMP
WHERE key = 'image_gen_url'
  AND rtrim(trim(value), '/') IN ('http://127.0.0.1:8003', 'http://localhost:8003');
