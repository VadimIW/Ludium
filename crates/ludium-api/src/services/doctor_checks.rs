//! Asset Doctor policy (PRD §21): turns mesh measurements into health checks and a score.
//!
//! Measurements come from `workers/blender/analyze.py` or, without Blender, from parsing the
//! GLB / OBJ file (fewer of them). What could not be measured is `NotChecked` and does not count
//! towards the score. The asset's spec, when there is one, supplies the triangle budget, the
//! intended size and the texture resolution.

use chrono::Utc;
use ludium_core::domain::{
    asset_spec::AssetSpec,
    health::{AssetHealthReport, HealthCheck, HealthStatus},
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq)]
pub struct Dimensions {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq)]
pub struct PbrMaps {
    #[serde(default)]
    pub base_color: bool,
    #[serde(default)]
    pub normal: bool,
    #[serde(default)]
    pub roughness: bool,
    #[serde(default)]
    pub metallic: bool,
    #[serde(default)]
    pub ambient_occlusion: bool,
}

/// Measurements of a model file. `None` = not measured.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MeshMetrics {
    pub vertex_count: Option<u64>,
    pub triangle_count: Option<u64>,
    pub face_count: Option<u64>,
    pub edge_count: Option<u64>,
    /// Vertices split at UV seams / hard edges (expected, not a defect)
    pub split_vertices: Option<u64>,
    pub duplicate_vertices: Option<u64>,
    pub non_manifold_edges: Option<u64>,
    /// Boundary patches, retained for worker and report compatibility.
    pub holes: Option<u64>,
    pub boundary_edges: Option<u64>,
    pub boundary_loops: Option<u64>,
    pub boundary_chains: Option<u64>,
    pub connected_components: Option<u64>,
    pub degenerate_faces: Option<u64>,
    pub loose_vertices: Option<u64>,
    pub loose_edges: Option<u64>,
    /// Pairs of faces that cross each other (None: mesh too large to test)
    pub self_intersections: Option<u64>,
    pub self_intersection_check_complete: Option<bool>,
    pub inconsistent_normal_edges: Option<u64>,
    pub has_normals: Option<bool>,
    pub closed: Option<bool>,
    pub inverted_normals: Option<bool>,
    pub unapplied_transforms: Option<Vec<String>>,
    /// Width (x), depth (y), height (z) in meters
    pub dimensions: Option<Dimensions>,
    /// Distance of the pivot from the bottom center, relative to the model's diagonal
    pub pivot_offset_relative: Option<f64>,
    pub has_uv: Option<bool>,
    pub uv_islands: Option<u64>,
    /// Share of the 0..1 UV square used
    pub uv_coverage: Option<f64>,
    /// Share of the used UV space covered more than once
    pub uv_overlap: Option<f64>,
    pub uv_out_of_bounds: Option<f64>,
    /// Texels per meter of surface at the largest texture's resolution
    pub texel_density: Option<f64>,
    pub material_count: Option<u64>,
    pub texture_count: Option<u64>,
    pub max_texture_resolution: Option<u64>,
    pub pbr_maps: Option<PbrMaps>,
    /// "blender", or the format parsed without Blender ("gltf", "obj")
    pub analyzer: Option<String>,
    pub error: Option<String>,
}

/// What the spec expects of the model.
#[derive(Debug, Clone, Default)]
pub struct DoctorBudget {
    pub max_triangles: Option<u32>,
    pub width_m: Option<f32>,
    pub depth_m: Option<f32>,
    pub height_m: Option<f32>,
    pub texture_resolution: Option<u32>,
    pub pbr: bool,
    /// Whether the asset specification explicitly prefers closed geometry.
    pub manifold_preferred: Option<bool>,
}

impl DoctorBudget {
    pub fn from_spec(spec: Option<&AssetSpec>) -> Self {
        let Some(spec) = spec else {
            return Self::default();
        };
        let dims = spec.dimensions.as_ref();
        Self {
            max_triangles: spec.geometry.max_triangles,
            width_m: dims.and_then(|d| d.width_m),
            depth_m: dims.and_then(|d| d.depth_m),
            height_m: dims.and_then(|d| d.height_m),
            texture_resolution: Some(spec.textures.resolution).filter(|r| *r > 0),
            pbr: spec.textures.pbr,
            manifold_preferred: Some(spec.geometry.manifold_preferred),
        }
    }
}

/// Weight of each check in the score (sums to 100).
const WEIGHTS: [u32; 6] = [25, 15, 10, 20, 15, 15];

fn check(status: HealthStatus, details: String) -> HealthCheck {
    HealthCheck::new(status, details)
}

fn status_of(fail: bool, issues: &[String]) -> HealthStatus {
    if fail {
        HealthStatus::Fail
    } else if issues.is_empty() {
        HealthStatus::Ok
    } else {
        HealthStatus::Warning
    }
}

fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

fn geometry(m: &MeshMetrics, b: &DoctorBudget) -> HealthCheck {
    let Some(tris) = m.triangle_count else {
        return HealthCheck::not_checked();
    };
    if tris == 0 {
        return check(HealthStatus::Fail, "The file contains no faces".into());
    }
    let counts = format!("{} vertices, {} triangles.", m.vertex_count.unwrap_or(0), tris);
    let Some(non_manifold) = m.non_manifold_edges else {
        return check(
            HealthStatus::NotChecked,
            format!("{counts} Topology not checked. Blender is required before release."),
        );
    };
    let edges = m.edge_count.unwrap_or(tris * 3 / 2).max(1);
    let faces = m.face_count.unwrap_or(tris).max(1);
    let verts = m.vertex_count.unwrap_or(1).max(1);
    let mut issues = Vec::new();
    let mut observations = Vec::new();
    let mut fail = false;
    if non_manifold > 0 {
        issues.push(format!("{non_manifold} non-manifold edges"));
        fail |= non_manifold * 100 > edges;
    }

    let boundary_classification_complete = m.boundary_edges.is_some()
        && m.boundary_loops.is_some()
        && m.boundary_chains.is_some();
    if let (Some(loops), Some(chains)) = (m.boundary_loops, m.boundary_chains) {
        if loops > 0 {
            let label = if loops == 1 { "open boundary loop" } else { "open boundary loops" };
            if b.manifold_preferred == Some(false) {
                observations.push(format!("{loops} {label} allowed by the asset specification"));
            } else {
                issues.push(format!("{loops} {label}"));
            }
        }
        if chains > 0 {
            let label = if chains == 1 { "open boundary chain" } else { "open boundary chains" };
            issues.push(format!("{chains} {label}"));
        }
        if let Some(boundary_edges) = m.boundary_edges
            && boundary_edges > 0
            && loops == 0
            && chains == 0
        {
            issues.push(format!("{boundary_edges} boundary edges without a loop or chain classification"));
        }
    } else if let Some(h) = m.holes.filter(|h| *h > 0) {
        issues.push(format!("{h} boundary patches (loop and chain types unavailable)"));
    }
    if !boundary_classification_complete || m.connected_components.is_none() {
        issues.push("topology classification is incomplete".into());
    }
    if let Some(d) = m.duplicate_vertices.filter(|d| *d > 0) {
        issues.push(format!("{d} duplicate vertices"));
        fail |= d * 20 > verts;
    }
    if let Some(d) = m.degenerate_faces.filter(|d| *d > 0) {
        issues.push(format!("{d} zero-area faces"));
        fail |= d * 100 > faces;
    }
    let loose = m.loose_vertices.unwrap_or(0) + m.loose_edges.unwrap_or(0);
    if loose > 0 {
        issues.push(format!("{loose} loose vertices/edges"));
    }
    match m.self_intersections {
        Some(n) if n > 0 => issues.push(format!("{n} self-intersecting face pairs")),
        Some(_) => {}
        None => issues.push("self-intersection test has no result".into()),
    }
    if m.self_intersection_check_complete != Some(true) {
        issues.push("self-intersection check incomplete".into());
    }
    if let Some(components) = m.connected_components {
        let label = if components == 1 { "connected component" } else { "connected components" };
        observations.push(format!("{components} {label}"));
    }
    let mut details = if issues.is_empty() {
        let surface = if m.boundary_edges.is_some_and(|edges| edges > 0) {
            "Open surface accepted by the asset specification."
        } else {
            "Manifold."
        };
        format!("{counts} {surface} No duplicate, degenerate or loose geometry.")
    } else {
        format!("{counts} {}.", issues.join(", "))
    };
    if !observations.is_empty() {
        details.push_str(&format!(" {}.", observations.join(", ")));
    }
    check(status_of(fail, &issues), details)
}

fn normals(m: &MeshMetrics) -> HealthCheck {
    if m.has_normals.is_none() && m.inverted_normals.is_none() {
        return HealthCheck::not_checked();
    }
    if m.inverted_normals == Some(true) {
        return check(
            HealthStatus::Fail,
            "Normals point inward (the closed mesh has negative volume).".into(),
        );
    }
    let mut issues = Vec::new();
    if let Some(n) = m.inconsistent_normal_edges.filter(|n| *n > 0) {
        issues.push(format!("{n} edges between faces with opposite winding"));
    }
    if m.has_normals == Some(false) {
        issues.push("the file has no normals, so shading is left to the importer".into());
    }
    let mut details = if issues.is_empty() {
        "Normals present, winding consistent".to_string()
    } else {
        let mut d = issues.join("; ");
        d[..1].make_ascii_uppercase();
        d
    };
    if m.inconsistent_normal_edges.is_none() {
        details.push_str(". Winding not checked without Blender");
    } else if m.closed == Some(true) && issues.is_empty() {
        details.push_str(", facing outward");
    }
    details.push('.');
    check(status_of(false, &issues), details)
}

fn transform(m: &MeshMetrics, b: &DoctorBudget) -> HealthCheck {
    if m.unapplied_transforms.is_none() && m.dimensions.is_none() {
        return check(HealthStatus::NotChecked, "Transforms need Blender.".into());
    }
    let mut issues = Vec::new();
    if let Some(names) = m.unapplied_transforms.as_ref().filter(|n| !n.is_empty()) {
        issues.push(format!("unapplied rotation/scale on {}", names.join(", ")));
    }
    if let Some(off) = m.pivot_offset_relative.filter(|o| *o > 0.25) {
        issues.push(format!(
            "pivot is {:.0}% of the model's size away from its bottom center",
            off * 100.0
        ));
    }
    let mut size = String::new();
    if let Some(d) = m.dimensions {
        size = format!("Size {:.2} × {:.2} × {:.2} m (W × D × H).", d.x, d.y, d.z);
        for (label, actual, wanted) in [
            ("width", d.x, b.width_m),
            ("depth", d.y, b.depth_m),
            ("height", d.z, b.height_m),
        ] {
            if let Some(w) = wanted.filter(|w| *w > 0.0) {
                let ratio = actual / w as f64;
                if !(0.5..=2.0).contains(&ratio) {
                    issues.push(format!("{label} {actual:.2} m, spec {w:.2} m"));
                }
            }
        }
    }
    let details = if issues.is_empty() {
        format!("{size} Rotation and scale applied, pivot at the bottom center.")
    } else {
        format!("{size} {}.", capitalize(&issues.join("; ")))
    };
    check(status_of(false, &issues), details.trim().to_string())
}

fn uv(m: &MeshMetrics) -> HealthCheck {
    match m.has_uv {
        None => return HealthCheck::not_checked(),
        Some(false) => {
            return check(
                HealthStatus::Fail,
                "No UV coordinates: textures cannot be applied.".into(),
            );
        }
        Some(true) => {}
    }
    let Some(overlap) = m.uv_overlap else {
        return check(
            HealthStatus::Ok,
            "UV coordinates present. Overlaps not checked without Blender.".into(),
        );
    };
    let mut issues = Vec::new();
    if overlap > 0.05 {
        issues.push(format!("{} of the used UV space is shared by several faces", pct(overlap)));
    }
    if let Some(oob) = m.uv_out_of_bounds.filter(|o| *o > 0.01) {
        issues.push(format!("{} of UV coordinates outside 0..1", pct(oob)));
    }
    let mut details = format!(
        "{} islands, {} of the UV space used",
        m.uv_islands.unwrap_or(0),
        pct(m.uv_coverage.unwrap_or(0.0))
    );
    if let Some(t) = m.texel_density {
        details.push_str(&format!(", {t:.0} px/m texel density"));
    }
    details.push('.');
    if !issues.is_empty() {
        details = format!("{details} {}.", capitalize(&issues.join("; ")));
    }
    check(status_of(false, &issues), details)
}

fn materials(m: &MeshMetrics, b: &DoctorBudget) -> HealthCheck {
    let Some(count) = m.material_count else {
        return HealthCheck::not_checked();
    };
    if count == 0 {
        return check(HealthStatus::Warning, "No materials.".into());
    }
    let Some(maps) = m.pbr_maps else {
        return check(
            HealthStatus::Ok,
            format!("{count} materials. Textures not checked without Blender."),
        );
    };
    let max_res = m.max_texture_resolution.unwrap_or(0);
    let mut issues = Vec::new();
    if !maps.base_color {
        issues.push("no base color texture".to_string());
    }
    if b.pbr {
        let missing: Vec<&str> = [
            ("normal", maps.normal),
            ("roughness", maps.roughness),
            ("metallic", maps.metallic),
        ]
        .into_iter()
        .filter(|(_, present)| !present)
        .map(|(name, _)| name)
        .collect();
        if !missing.is_empty() {
            issues.push(format!("PBR maps missing: {}", missing.join(", ")));
        }
    }
    if let Some(res) = b.texture_resolution
        && max_res > 0
        && max_res < res as u64
    {
        issues.push(format!("textures {max_res} px, spec {res} px"));
    }
    let textures = match m.texture_count.unwrap_or(0) {
        0 => "no textures".to_string(),
        n => format!("{n} textures up to {max_res} px"),
    };
    let mut details = format!("{count} materials, {textures}.");
    if !issues.is_empty() {
        details = format!("{details} {}.", capitalize(&issues.join("; ")));
    }
    check(status_of(false, &issues), details)
}

fn polycount(m: &MeshMetrics, b: &DoctorBudget) -> HealthCheck {
    let Some(tris) = m.triangle_count else {
        return HealthCheck::not_checked();
    };
    let Some(budget) = b.max_triangles.filter(|b| *b > 0) else {
        return check(
            HealthStatus::NotChecked,
            format!("{tris} triangles; no budget to compare with (write a spec)."),
        );
    };
    let budget = budget as u64;
    let status = if tris <= budget {
        HealthStatus::Ok
    } else if tris * 2 <= budget * 3 {
        HealthStatus::Warning
    } else {
        HealthStatus::Fail
    };
    let mut details = format!(
        "{tris} of {budget} triangles ({:.0}%).",
        tris as f64 * 100.0 / budget as f64
    );
    if status != HealthStatus::Ok {
        details.push_str(" Decimate to fit the budget.");
    }
    check(status, details)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Weighted score of the checks that ran: Ok/Fixed count fully, Warning half, Fail nothing.
pub fn score(checks: &[&HealthCheck; 6]) -> u32 {
    let (mut got, mut total) = (0.0, 0.0);
    for (c, w) in checks.iter().zip(WEIGHTS) {
        let w = w as f64;
        let value = match c.status {
            HealthStatus::Ok | HealthStatus::Fixed => 1.0,
            HealthStatus::Warning => 0.5,
            HealthStatus::Fail => 0.0,
            HealthStatus::NotChecked => continue,
        };
        got += value * w;
        total += w;
    }
    if total == 0.0 {
        0
    } else {
        (got * 100.0 / total).round() as u32
    }
}

/// Highest score while the topology is unmeasured: a model is never "perfect" unchecked.
const UNCHECKED_TOPOLOGY_CAP: u32 = 90;

/// Recomputes the score after statuses changed (e.g. checks marked Fixed by a repair).
pub fn rescore(report: &mut AssetHealthReport) {
    let s = score(&[
        &report.geometry,
        &report.normals,
        &report.transform,
        &report.uv,
        &report.materials,
        &report.polycount,
    ]);
    let topology_is_fully_checked = [
        "non_manifold_edges",
        "boundary_edges",
        "boundary_loops",
        "boundary_chains",
        "connected_components",
        "self_intersections",
    ]
    .into_iter()
    .all(|metric| report.metrics[metric].as_u64().is_some())
        && report.metrics["self_intersection_check_complete"].as_bool() == Some(true);
    report.overall_score = if report.geometry.status == HealthStatus::NotChecked || !topology_is_fully_checked {
        s.min(UNCHECKED_TOPOLOGY_CAP)
    } else {
        s
    };
}

pub fn build_report(asset_id: Uuid, m: &MeshMetrics, budget: &DoctorBudget) -> AssetHealthReport {
    let mut report = AssetHealthReport {
        id: Uuid::new_v4(),
        asset_id,
        version_id: Uuid::nil(),
        overall_score: 0,
        geometry: geometry(m, budget),
        normals: normals(m),
        uv: uv(m),
        materials: materials(m, budget),
        transform: transform(m, budget),
        polycount: polycount(m, budget),
        metrics: serde_json::to_value(m).unwrap_or_default(),
        created_at: Utc::now(),
    };
    rescore(&mut report);
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean() -> MeshMetrics {
        MeshMetrics {
            vertex_count: Some(24),
            triangle_count: Some(12),
            face_count: Some(6),
            edge_count: Some(12),
            split_vertices: Some(16),
            duplicate_vertices: Some(0),
            non_manifold_edges: Some(0),
            holes: Some(0),
            boundary_edges: Some(0),
            boundary_loops: Some(0),
            boundary_chains: Some(0),
            connected_components: Some(1),
            degenerate_faces: Some(0),
            loose_vertices: Some(0),
            loose_edges: Some(0),
            self_intersections: Some(0),
            self_intersection_check_complete: Some(true),
            inconsistent_normal_edges: Some(0),
            has_normals: Some(true),
            closed: Some(true),
            inverted_normals: Some(false),
            unapplied_transforms: Some(vec![]),
            dimensions: Some(Dimensions { x: 1.0, y: 1.0, z: 1.1 }),
            pivot_offset_relative: Some(0.0),
            has_uv: Some(true),
            uv_islands: Some(6),
            uv_coverage: Some(0.6),
            uv_overlap: Some(0.0),
            uv_out_of_bounds: Some(0.0),
            texel_density: Some(512.0),
            material_count: Some(1),
            texture_count: Some(1),
            max_texture_resolution: Some(1024),
            pbr_maps: Some(PbrMaps { base_color: true, ..Default::default() }),
            analyzer: Some("blender".into()),
            error: None,
        }
    }

    fn budget() -> DoctorBudget {
        DoctorBudget {
            max_triangles: Some(100),
            height_m: Some(1.0),
            texture_resolution: Some(1024),
            ..Default::default()
        }
    }

    #[test]
    fn test_clean_mesh_scores_full() {
        let r = build_report(Uuid::nil(), &clean(), &budget());
        for c in [&r.geometry, &r.normals, &r.transform, &r.uv, &r.materials, &r.polycount] {
            assert_eq!(c.status, HealthStatus::Ok, "{}", c.details);
        }
        assert_eq!(r.overall_score, 100);
        assert!(r.transform.details.contains("1.00 × 1.00 × 1.10 m"));
        assert!(r.uv.details.contains("512 px/m"));
        assert_eq!(r.metrics["split_vertices"], 16);
    }

    #[test]
    fn test_defects_map_to_statuses() {
        let mut m = clean();
        m.holes = Some(1);
        m.boundary_loops = Some(1);
        m.inverted_normals = Some(true);
        m.unapplied_transforms = Some(vec!["Cube".into()]);
        m.dimensions = Some(Dimensions { x: 1.0, y: 1.0, z: 3.0 });
        m.uv_overlap = Some(0.2);
        m.pbr_maps = Some(PbrMaps::default());
        m.triangle_count = Some(400);
        let r = build_report(Uuid::nil(), &m, &budget());
        assert_eq!(r.geometry.status, HealthStatus::Warning);
        assert!(r.geometry.details.contains("1 open boundary loop"));
        assert_eq!(r.normals.status, HealthStatus::Fail);
        assert_eq!(r.transform.status, HealthStatus::Warning);
        assert!(r.transform.details.contains("height 3.00 m, spec 1.00 m"), "{}", r.transform.details);
        assert!(r.transform.details.contains("Unapplied rotation/scale on Cube"), "{}", r.transform.details);
        assert_eq!(r.uv.status, HealthStatus::Warning);
        assert_eq!(r.materials.status, HealthStatus::Warning);
        assert!(r.materials.details.contains("No base color texture"), "{}", r.materials.details);
        assert_eq!(r.polycount.status, HealthStatus::Fail);
        assert!(r.overall_score < 50, "{}", r.overall_score);
    }

    #[test]
    fn test_heavy_defects_fail_geometry_and_budget_tiers() {
        let mut m = clean();
        m.non_manifold_edges = Some(5); // > 1% of 12 edges
        assert_eq!(build_report(Uuid::nil(), &m, &budget()).geometry.status, HealthStatus::Fail);

        let mut m = clean();
        m.triangle_count = Some(140); // within 150%
        assert_eq!(build_report(Uuid::nil(), &m, &budget()).polycount.status, HealthStatus::Warning);
    }

    #[test]
    fn test_sheet_boundary_loop_is_allowed_only_by_explicit_false_spec() {
        let mut m = clean();
        m.holes = Some(1);
        m.boundary_edges = Some(4);
        m.boundary_loops = Some(1);
        m.closed = Some(false);

        let unspecified = build_report(Uuid::nil(), &m, &budget());
        assert_eq!(unspecified.geometry.status, HealthStatus::Warning);
        assert!(unspecified.geometry.details.contains("1 open boundary loop"));

        let mut open_surface_budget = budget();
        open_surface_budget.manifold_preferred = Some(false);
        let allowed = build_report(Uuid::nil(), &m, &open_surface_budget);
        assert_eq!(allowed.geometry.status, HealthStatus::Ok, "{}", allowed.geometry.details);
        assert!(allowed.geometry.details.contains("allowed by the asset specification"));
        assert!(allowed.geometry.details.contains("Open surface accepted"));

        open_surface_budget.manifold_preferred = Some(true);
        let preferred_closed = build_report(Uuid::nil(), &m, &open_surface_budget);
        assert_eq!(preferred_closed.geometry.status, HealthStatus::Warning);
    }

    #[test]
    fn test_open_boundary_chains_remain_warning_even_when_false() {
        let mut m = clean();
        m.holes = Some(1);
        m.boundary_edges = Some(4);
        m.boundary_chains = Some(1);
        m.closed = Some(false);
        let mut open_surface_budget = budget();
        open_surface_budget.manifold_preferred = Some(false);

        let report = build_report(Uuid::nil(), &m, &open_surface_budget);
        assert_eq!(report.geometry.status, HealthStatus::Warning);
        assert!(report.geometry.details.contains("1 open boundary chain"));
    }

    #[test]
    fn test_boundary_loops_are_reported_separately_from_open_chains() {
        let mut m = clean();
        m.holes = Some(2);
        m.boundary_edges = Some(8);
        m.boundary_loops = Some(1);
        m.boundary_chains = Some(1);

        let report = build_report(Uuid::nil(), &m, &budget());
        assert_eq!(report.geometry.status, HealthStatus::Warning);
        assert!(report.geometry.details.contains("1 open boundary loop"));
        assert!(report.geometry.details.contains("1 open boundary chain"));
    }

    #[test]
    fn test_unverified_topology_and_intersection_checks_remain_warning() {
        let mut m = clean();
        m.self_intersection_check_complete = Some(false);

        let incomplete_intersections = build_report(Uuid::nil(), &m, &budget());
        assert_eq!(incomplete_intersections.geometry.status, HealthStatus::Warning);
        assert!(incomplete_intersections.geometry.details.contains("self-intersection check incomplete"));
        assert!(incomplete_intersections.overall_score <= UNCHECKED_TOPOLOGY_CAP);

        m.boundary_chains = None;
        let incomplete_boundaries = build_report(Uuid::nil(), &m, &budget());
        assert_eq!(incomplete_boundaries.geometry.status, HealthStatus::Warning);
        assert!(incomplete_boundaries.geometry.details.contains("topology classification is incomplete"));
    }

    #[test]
    fn test_legacy_holes_are_kept_as_unclassified_boundary_patches() {
        let mut m = clean();
        m.boundary_edges = None;
        m.boundary_loops = None;
        m.boundary_chains = None;
        m.holes = Some(1);

        let report = build_report(Uuid::nil(), &m, &budget());
        assert_eq!(report.geometry.status, HealthStatus::Warning);
        assert!(report.geometry.details.contains("1 boundary patches"));
    }

    #[test]
    fn test_pbr_and_resolution_follow_the_spec() {
        let mut b = budget();
        b.pbr = true;
        b.texture_resolution = Some(2048);
        let r = build_report(Uuid::nil(), &clean(), &b);
        assert!(r.materials.details.contains("PBR maps missing: normal, roughness, metallic"));
        assert!(r.materials.details.contains("textures 1024 px, spec 2048 px"));
    }

    #[test]
    fn test_unmeasured_checks_are_not_scored() {
        // What the GLB parser can tell without Blender
        let m = MeshMetrics {
            vertex_count: Some(100),
            triangle_count: Some(50),
            has_uv: Some(true),
            has_normals: Some(false),
            material_count: Some(1),
            analyzer: Some("gltf".into()),
            ..Default::default()
        };
        let r = build_report(Uuid::nil(), &m, &DoctorBudget::default());
        assert_eq!(r.geometry.status, HealthStatus::NotChecked);
        assert_eq!(r.transform.status, HealthStatus::NotChecked);
        assert_eq!(r.polycount.status, HealthStatus::NotChecked);
        assert_eq!(r.normals.status, HealthStatus::Warning);
        assert!(r.normals.details.contains("Winding not checked"));
        assert!(r.geometry.details.contains("Topology not checked"));
        assert_eq!(r.overall_score, 85);
        // Without the topology a model never scores as perfect
        let mut perfect = m.clone();
        perfect.has_normals = Some(true);
        assert_eq!(build_report(Uuid::nil(), &perfect, &DoctorBudget::default()).overall_score, 90);

        let empty = build_report(Uuid::nil(), &MeshMetrics::default(), &DoctorBudget::default());
        assert_eq!(empty.overall_score, 0);
    }
}
