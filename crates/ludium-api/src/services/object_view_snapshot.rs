use ludium_core::error::{LudiumError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use uuid::Uuid;

const CACHE_DIRECTORY: &str = "camera-scenes";
const MANIFEST_VERSION: u32 = 1;
const MAX_SCENE_BYTES: usize = 32 * 1024 * 1024;
const MAX_LANDMARK_BYTES: usize = 16 * 1024;
const MAX_PROJECTION_BYTES: usize = 96 * 1024;
const MAX_MANIFEST_BYTES: usize = 128 * 1024;
const SHA256_HEX_LENGTH: usize = 64;

/// A durable copy of the exact scene used to render one object-view set.
///
/// This stores geometry and materials, not the generated camera images.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ObjectViewSnapshot {
    pub concept_id: Uuid,
    pub landmark: String,
    pub projection: Value,
    pub scene: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotManifest {
    version: u32,
    set_id: Uuid,
    concept_id: Uuid,
    landmark: String,
    projection: Value,
    scene_sha256: String,
    scene_bytes: u64,
}

pub(super) async fn save(dir: &Path, set_id: Uuid, snapshot: &ObjectViewSnapshot) -> Result<()> {
    let scene_sha256 = sha256_hex(&snapshot.scene);
    validate_snapshot(set_id, snapshot, &scene_sha256)?;

    // A set UUID names an immutable publication. Check it before writing any
    // new content so retries cannot silently replace an earlier scene.
    if let Some(existing) = load(dir, set_id).await? {
        return if existing == *snapshot {
            Ok(())
        } else {
            Err(LudiumError::InvalidState(format!(
                "Object-view set {set_id} already has a different scene snapshot"
            )))
        };
    }

    let scene_path = scene_path(dir, &scene_sha256);
    tokio::fs::create_dir_all(cache_dir(dir)).await?;
    publish_scene_if_missing(&scene_path, &snapshot.scene).await?;

    let manifest = SnapshotManifest {
        version: MANIFEST_VERSION,
        set_id,
        concept_id: snapshot.concept_id,
        landmark: snapshot.landmark.clone(),
        projection: snapshot.projection.clone(),
        scene_sha256,
        scene_bytes: snapshot.scene.len() as u64,
    };
    validate_manifest(&manifest, set_id)?;
    let manifest_bytes = serde_json::to_vec(&manifest).map_err(|error| {
        LudiumError::Parse(format!("Could not serialize object-view snapshot: {error}"))
    })?;
    if manifest_bytes.len() > MAX_MANIFEST_BYTES {
        return Err(LudiumError::ValidationError(format!(
            "Object-view snapshot manifest exceeds {MAX_MANIFEST_BYTES} bytes"
        )));
    }

    let manifest_path = manifest_path(dir, set_id);
    if publish_if_missing(&manifest_path, &manifest_bytes).await? {
        return Ok(());
    }

    // Another writer may have won the no-clobber race. It is an idempotent
    // success only if that writer published exactly this snapshot.
    match load(dir, set_id).await? {
        Some(existing) if existing == *snapshot => Ok(()),
        Some(_) => Err(LudiumError::InvalidState(format!(
            "Object-view set {set_id} was concurrently published with a different snapshot"
        ))),
        None => Err(LudiumError::InvalidState(format!(
            "Object-view set {set_id} manifest disappeared during publication"
        ))),
    }
}

pub(super) async fn load(dir: &Path, set_id: Uuid) -> Result<Option<ObjectViewSnapshot>> {
    if set_id.is_nil() {
        return Err(LudiumError::ValidationError(
            "Object-view set UUID must not be nil".into(),
        ));
    }

    let path = manifest_path(dir, set_id);
    let file = match tokio::fs::File::open(&path).await {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let bytes = read_limited(file, MAX_MANIFEST_BYTES, "snapshot manifest").await?;
    let manifest: SnapshotManifest = serde_json::from_slice(&bytes).map_err(|error| {
        LudiumError::Parse(format!("Object-view snapshot manifest is invalid: {error}"))
    })?;
    validate_manifest(&manifest, set_id)?;

    // The path is derived only from a validated lowercase SHA-256 digest.
    // The manifest never supplies a filesystem path.
    let scene_file = tokio::fs::File::open(scene_path(dir, &manifest.scene_sha256))
        .await
        .map_err(|error| match error.kind() {
            ErrorKind::NotFound => LudiumError::InvalidState(format!(
                "Scene content for object-view set {set_id} is missing"
            )),
            _ => error.into(),
        })?;
    let scene = read_limited(scene_file, MAX_SCENE_BYTES, "scene content").await?;
    if scene.len() as u64 != manifest.scene_bytes {
        return Err(LudiumError::InvalidState(format!(
            "Scene content length does not match the manifest for set {set_id}"
        )));
    }
    if sha256_hex(&scene) != manifest.scene_sha256 {
        return Err(LudiumError::InvalidState(format!(
            "Scene content hash does not match the manifest for set {set_id}"
        )));
    }

    Ok(Some(ObjectViewSnapshot {
        concept_id: manifest.concept_id,
        landmark: manifest.landmark,
        projection: manifest.projection,
        scene,
    }))
}

fn validate_snapshot(
    set_id: Uuid,
    snapshot: &ObjectViewSnapshot,
    scene_sha256: &str,
) -> Result<()> {
    if set_id.is_nil() {
        return Err(LudiumError::ValidationError(
            "Object-view set UUID must not be nil".into(),
        ));
    }
    if snapshot.concept_id.is_nil() {
        return Err(LudiumError::ValidationError(
            "Object-view concept UUID must not be nil".into(),
        ));
    }
    validate_landmark(&snapshot.landmark)?;
    validate_projection(&snapshot.projection)?;
    validate_projection_scene_sha(&snapshot.projection, scene_sha256)?;
    validate_scene_size(snapshot.scene.len())
}

fn validate_manifest(manifest: &SnapshotManifest, expected_set_id: Uuid) -> Result<()> {
    if manifest.version != MANIFEST_VERSION {
        return Err(LudiumError::InvalidState(format!(
            "Unsupported object-view snapshot manifest version {}",
            manifest.version
        )));
    }
    if manifest.set_id != expected_set_id {
        return Err(LudiumError::InvalidState(format!(
            "Object-view snapshot manifest UUID does not match {expected_set_id}"
        )));
    }
    if manifest.set_id.is_nil() || manifest.concept_id.is_nil() {
        return Err(LudiumError::InvalidState(
            "Object-view snapshot manifest has a nil UUID".into(),
        ));
    }
    validate_landmark(&manifest.landmark)?;
    validate_projection(&manifest.projection)?;
    validate_sha256(&manifest.scene_sha256)?;
    validate_projection_scene_sha(&manifest.projection, &manifest.scene_sha256)?;
    if manifest.scene_bytes == 0 || manifest.scene_bytes > MAX_SCENE_BYTES as u64 {
        return Err(LudiumError::InvalidState(format!(
            "Object-view snapshot manifest has an invalid scene size: {}",
            manifest.scene_bytes
        )));
    }
    Ok(())
}

fn validate_landmark(landmark: &str) -> Result<()> {
    let size = landmark.len();
    if landmark.trim().is_empty() || size > MAX_LANDMARK_BYTES {
        return Err(LudiumError::ValidationError(format!(
            "Object-view landmark must be nonempty and at most {MAX_LANDMARK_BYTES} UTF-8 bytes"
        )));
    }
    Ok(())
}

fn validate_projection(projection: &Value) -> Result<()> {
    let serialized = serde_json::to_vec(projection).map_err(|error| {
        LudiumError::Parse(format!("Could not serialize projection metadata: {error}"))
    })?;
    if !projection
        .as_object()
        .is_some_and(|object| !object.is_empty())
        || serialized.len() > MAX_PROJECTION_BYTES
    {
        return Err(LudiumError::ValidationError(format!(
            "Object-view projection must be a nonempty JSON object of at most {MAX_PROJECTION_BYTES} bytes"
        )));
    }
    Ok(())
}

fn validate_scene_size(size: usize) -> Result<()> {
    if size == 0 || size > MAX_SCENE_BYTES {
        return Err(LudiumError::ValidationError(format!(
            "Object-view scene must be nonempty and at most {MAX_SCENE_BYTES} bytes"
        )));
    }
    Ok(())
}

fn validate_projection_scene_sha(projection: &Value, scene_sha256: &str) -> Result<()> {
    if let Some(value) = projection.get("render_scene_sha256")
        && value.as_str() != Some(scene_sha256)
    {
        return Err(LudiumError::InvalidState(
            "Projection render_scene_sha256 does not match the scene payload".into(),
        ));
    }
    Ok(())
}

fn validate_sha256(hash: &str) -> Result<()> {
    if hash.len() != SHA256_HEX_LENGTH
        || !hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(LudiumError::InvalidState(
            "Object-view snapshot manifest has an invalid SHA-256 value".into(),
        ));
    }
    Ok(())
}

async fn publish_scene_if_missing(path: &Path, scene: &[u8]) -> Result<()> {
    if publish_if_missing(path, scene).await? {
        return Ok(());
    }
    let file = tokio::fs::File::open(path).await?;
    let existing = read_limited(file, MAX_SCENE_BYTES, "scene content").await?;
    if existing != scene {
        return Err(LudiumError::InvalidState(
            "Existing content-addressed scene is corrupt or mismatched".into(),
        ));
    }
    Ok(())
}

async fn publish_if_missing(path: &Path, bytes: &[u8]) -> Result<bool> {
    let directory = path.parent().ok_or_else(|| {
        LudiumError::InvalidState("Object-view snapshot path has no parent directory".into())
    })?;
    tokio::fs::create_dir_all(directory).await?;

    let temporary = tempfile::NamedTempFile::new_in(directory)?;
    {
        let standard_file = temporary.reopen()?;
        let mut file = tokio::fs::File::from_std(standard_file);
        file.write_all(bytes).await?;
        file.sync_all().await?;
    }

    match temporary.persist_noclobber(path) {
        Ok(_) => Ok(true),
        Err(error) if error.error.kind() == ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error.error.into()),
    }
}

async fn read_limited(file: tokio::fs::File, limit: usize, description: &str) -> Result<Vec<u8>> {
    let mut limited = file.take(limit as u64 + 1);
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes).await?;
    if bytes.len() > limit {
        return Err(LudiumError::InvalidState(format!(
            "Object-view {description} exceeds its {limit}-byte limit"
        )));
    }
    Ok(bytes)
}

fn cache_dir(dir: &Path) -> PathBuf {
    dir.join(CACHE_DIRECTORY)
}

fn manifest_path(dir: &Path, set_id: Uuid) -> PathBuf {
    cache_dir(dir).join(format!("{set_id}.json"))
}

fn scene_path(dir: &Path, digest: &str) -> PathBuf {
    cache_dir(dir).join(format!("scene-{digest}.npz"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot(scene: &[u8]) -> ObjectViewSnapshot {
        ObjectViewSnapshot {
            concept_id: Uuid::parse_str("42efb612-3e5c-495c-83a8-b00d3b23a26c").unwrap(),
            landmark: "Broad teal wall with the service window is the front".into(),
            projection: serde_json::json!({
                "camera_basis": "ludium_orthographic_v2",
                "source_pose": "three_quarter",
                "camera_seed": 173044,
                "render_scene_sha256": sha256_hex(scene),
            }),
            scene: scene.to_vec(),
        }
    }

    #[tokio::test]
    async fn save_is_idempotent_and_load_round_trips_the_scene_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let set_id = Uuid::new_v4();
        let snapshot = sample_snapshot(b"NPZ mesh, UV, and material scene bytes");

        assert!(load(directory.path(), set_id).await.unwrap().is_none());
        save(directory.path(), set_id, &snapshot).await.unwrap();
        save(directory.path(), set_id, &snapshot).await.unwrap();
        assert_eq!(
            load(directory.path(), set_id).await.unwrap(),
            Some(snapshot.clone())
        );

        let different = sample_snapshot(b"different scene bytes");
        assert!(save(directory.path(), set_id, &different).await.is_err());
        assert_eq!(
            load(directory.path(), set_id).await.unwrap(),
            Some(snapshot)
        );
    }

    #[tokio::test]
    async fn load_rejects_corrupt_scene_content() {
        let directory = tempfile::tempdir().unwrap();
        let set_id = Uuid::new_v4();
        let snapshot = sample_snapshot(b"NPZ mesh, UV, and material scene bytes");
        save(directory.path(), set_id, &snapshot).await.unwrap();

        let digest = sha256_hex(&snapshot.scene);
        tokio::fs::write(scene_path(directory.path(), &digest), b"corrupt scene")
            .await
            .unwrap();

        assert!(load(directory.path(), set_id).await.is_err());
    }

    #[tokio::test]
    async fn load_rejects_corrupt_or_unexpected_manifest_data() {
        let directory = tempfile::tempdir().unwrap();
        let set_id = Uuid::new_v4();
        let snapshot = sample_snapshot(b"NPZ mesh, UV, and material scene bytes");
        save(directory.path(), set_id, &snapshot).await.unwrap();
        tokio::fs::write(
            manifest_path(directory.path(), set_id),
            br#"{"version":1,"set_id":"11111111-1111-4111-8111-111111111111","concept_id":"42efb612-3e5c-495c-83a8-b00d3b23a26c","landmark":"x","projection":{},"scene_sha256":"../../outside","scene_bytes":5,"scene_path":"../../outside"}"#,
        )
        .await
        .unwrap();

        assert!(load(directory.path(), set_id).await.is_err());
        assert!(
            tokio::fs::metadata(directory.path().join("outside"))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn save_rejects_incomplete_or_oversized_snapshot_data() {
        let directory = tempfile::tempdir().unwrap();
        let set_id = Uuid::new_v4();
        let mut snapshot = sample_snapshot(b"scene");
        snapshot.landmark.clear();
        assert!(save(directory.path(), set_id, &snapshot).await.is_err());

        snapshot = sample_snapshot(b"scene");
        snapshot.projection = Value::Object(Default::default());
        assert!(save(directory.path(), set_id, &snapshot).await.is_err());

        snapshot = sample_snapshot(b"");
        assert!(save(directory.path(), set_id, &snapshot).await.is_err());

        snapshot = sample_snapshot(b"NPZ scene");
        snapshot.projection["render_scene_sha256"] = serde_json::json!(sha256_hex(b"other scene"));
        assert!(save(directory.path(), set_id, &snapshot).await.is_err());
    }

    #[tokio::test]
    async fn load_rejects_projection_hash_that_does_not_match_scene_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let set_id = Uuid::new_v4();
        let snapshot = sample_snapshot(b"NPZ mesh, UV, and material scene bytes");
        save(directory.path(), set_id, &snapshot).await.unwrap();

        let path = manifest_path(directory.path(), set_id);
        let bytes = tokio::fs::read(&path).await.unwrap();
        let mut manifest: Value = serde_json::from_slice(&bytes).unwrap();
        manifest["projection"]["render_scene_sha256"] =
            serde_json::json!(sha256_hex(b"different NPZ bytes"));
        tokio::fs::write(path, serde_json::to_vec(&manifest).unwrap())
            .await
            .unwrap();

        assert!(load(directory.path(), set_id).await.is_err());
    }

    #[tokio::test]
    async fn save_load_allow_projection_without_optional_scene_hash() {
        let directory = tempfile::tempdir().unwrap();
        let set_id = Uuid::new_v4();
        let mut snapshot = sample_snapshot(b"legacy NPZ scene bytes");
        snapshot
            .projection
            .as_object_mut()
            .unwrap()
            .remove("render_scene_sha256");

        save(directory.path(), set_id, &snapshot).await.unwrap();
        assert_eq!(
            load(directory.path(), set_id).await.unwrap(),
            Some(snapshot)
        );
    }
}
