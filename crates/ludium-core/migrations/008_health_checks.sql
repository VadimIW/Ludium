-- Asset Doctor: transform and polycount checks, and the measurements behind a report
ALTER TABLE health_reports ADD COLUMN transform_status TEXT;
ALTER TABLE health_reports ADD COLUMN transform_details TEXT;
ALTER TABLE health_reports ADD COLUMN polycount_status TEXT;
ALTER TABLE health_reports ADD COLUMN polycount_details TEXT;
ALTER TABLE health_reports ADD COLUMN metrics TEXT;
