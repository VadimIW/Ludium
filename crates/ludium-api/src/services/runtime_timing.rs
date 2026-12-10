use chrono::{DateTime, Utc};
use serde::Serialize;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use uuid::Uuid;

tokio::task_local! {
    static ACTIVE_TIMING: RuntimeTiming;
}

#[derive(Clone)]
pub(crate) struct RuntimeTiming {
    run_id: Uuid,
    operation: &'static str,
    started_at: DateTime<Utc>,
    started: Instant,
    measurements: Arc<Mutex<Measurements>>,
}

#[derive(Clone, Default, Serialize)]
struct Measurements {
    stages_ms: BTreeMap<String, u64>,
    details: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct TimingReport {
    schema_version: u32,
    run_id: Uuid,
    operation: &'static str,
    status: &'static str,
    started_at: DateTime<Utc>,
    total_ms: u64,
    #[serde(flatten)]
    measurements: Measurements,
}

impl RuntimeTiming {
    pub(crate) fn new(run_id: Uuid, operation: &'static str) -> Self {
        Self {
            run_id,
            operation,
            started_at: Utc::now(),
            started: Instant::now(),
            measurements: Arc::new(Mutex::new(Measurements::default())),
        }
    }

    pub(crate) fn current() -> Option<Self> {
        ACTIVE_TIMING.try_with(Clone::clone).ok()
    }

    pub(crate) async fn scope<T>(&self, action: impl Future<Output = T>) -> T {
        ACTIVE_TIMING.scope(self.clone(), action).await
    }

    pub(crate) fn record_ms(&self, phase: &str, ms: u64) {
        if let Ok(mut measurements) = self.measurements.lock() {
            let total = measurements.stages_ms.entry(phase.to_owned()).or_default();
            *total = total.saturating_add(ms);
        }
    }

    pub(crate) fn record_elapsed(&self, phase: &str, start: Instant) {
        self.record_ms(phase, millis(start.elapsed()));
    }

    pub(crate) fn detail(&self, name: &str, value: impl Into<String>) {
        if let Ok(mut measurements) = self.measurements.lock() {
            measurements.details.insert(name.to_owned(), value.into());
        }
    }

    pub(crate) fn record_worker(&self, prefix: &str, dispatched: Instant, stages: &BTreeMap<String, u64>) {
        let dispatch_ms = millis(dispatched.saturating_duration_since(self.started));
        for (stage, duration) in stages {
            self.record_ms(&format!("{prefix}.{stage}"), *duration);
            if let Some(phase) = stage.strip_prefix("request_to_") {
                self.record_ms(
                    &format!("{prefix}.operation_to_{phase}_estimate"),
                    dispatch_ms.saturating_add(*duration),
                );
            }
        }
    }

    pub(crate) async fn finish(&self, data_dir: &Path, status: &'static str) {
        if let Err(error) = self.save(data_dir, status).await {
            tracing::warn!(run_id = %self.run_id, "Could not save runtime timings: {error}");
        }
    }

    async fn save(&self, data_dir: &Path, status: &'static str) -> anyhow::Result<()> {
        let measurements = self
            .measurements
            .lock()
            .map_err(|_| anyhow::anyhow!("runtime timing lock poisoned"))?
            .clone();
        let report = TimingReport {
            schema_version: 1,
            run_id: self.run_id,
            operation: self.operation,
            status,
            started_at: self.started_at,
            total_ms: millis(self.started.elapsed()),
            measurements,
        };
        let directory = data_dir.join("runtime-timings");
        tokio::fs::create_dir_all(&directory).await?;
        let partial = directory.join(format!("{}.partial", self.run_id));
        tokio::fs::write(&partial, serde_json::to_vec_pretty(&report)?).await?;
        tokio::fs::rename(partial, directory.join(format!("{}.json", self.run_id))).await?;
        if let Err(error) = prune_reports(&directory, KEPT_REPORTS).await {
            tracing::debug!("Could not prune runtime timings: {error}");
        }
        Ok(())
    }
}

/// Reports kept in `runtime-timings`: every LLM call and job writes one.
const KEPT_REPORTS: usize = 500;

/// Deletes the oldest reports so that at most `keep` remain.
async fn prune_reports(directory: &Path, keep: usize) -> std::io::Result<()> {
    let mut reports = Vec::new();
    let mut entries = tokio::fs::read_dir(directory).await?;
    while let Some(entry) = entries.next_entry().await? {
        let path = entry.path();
        if path.extension().is_some_and(|extension| extension == "json") {
            let modified = entry.metadata().await?.modified()?;
            reports.push((modified, path));
        }
    }
    if reports.len() <= keep {
        return Ok(());
    }
    reports.sort();
    for (_, path) in &reports[..reports.len() - keep] {
        // Another process may delete the same file at the same time.
        let _ = tokio::fs::remove_file(path).await;
    }
    Ok(())
}

pub(crate) fn record_elapsed(phase: &str, start: Instant) {
    if let Some(timing) = RuntimeTiming::current() {
        timing.record_elapsed(phase, start);
    }
}

fn millis(duration: Duration) -> u64 {
    duration.as_millis().min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn keeps_only_the_newest_reports() {
        let directory = std::env::temp_dir().join(format!("ludium-timings-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&directory).unwrap();
        let start = std::time::SystemTime::now() - Duration::from_secs(60);
        for index in 0..5u64 {
            let file = std::fs::File::create(directory.join(format!("{index}.json"))).unwrap();
            file.set_modified(start + Duration::from_secs(index)).unwrap();
        }
        std::fs::write(directory.join("notes.txt"), b"").unwrap();
        prune_reports(&directory, 3).await.unwrap();
        let mut left: Vec<_> = std::fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["2.json", "3.json", "4.json", "notes.txt"]);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn preserves_worker_timings_and_offsets_inference_starts_from_dispatch() {
        let timing = RuntimeTiming::new(Uuid::new_v4(), "image");
        let stages = BTreeMap::from([
            ("request_to_text_encode".to_string(), 24),
            ("request_to_image_pipeline".to_string(), 31),
            ("inference".to_string(), 8),
        ]);
        timing.record_worker("image", timing.started + Duration::from_millis(15), &stages);
        let recorded = &timing.measurements.lock().unwrap().stages_ms;
        assert_eq!(recorded["image.request_to_text_encode"], 24);
        assert_eq!(recorded["image.operation_to_text_encode_estimate"], 39);
        assert_eq!(recorded["image.operation_to_image_pipeline_estimate"], 46);
        assert_eq!(recorded["image.inference"], 8);
        assert!(!recorded.contains_key("image.operation_to_inference_estimate"));
    }
}
