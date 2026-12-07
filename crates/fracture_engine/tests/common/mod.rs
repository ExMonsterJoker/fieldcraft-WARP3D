//! Shared verification utilities for `crates/fracture_engine` integration tests:
//! - `observed_order_p` (ASME V&V 10.1 §7.1)
//! - `three_grid_gci` (ASME V&V 10.1 §7.2 / Celik et al. 2008)
//! - `ring_spread_pct`
//! - Procedural straight Hex8 and Hex20 mesh builders
//! - Workspace-root `.json` / `.json.gz` fixture loader with SHA-256 verification

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use model::{
    ElementKind, Formulation, HardeningPoint, Integration, Material, Model, Plastic, Section,
    SectionKind, Set,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Observed spatial order of accuracy `p_obs` (ASME V&V 10.1 §7.1) from two meshes
/// with refinement ratio `r = h_coarse / h_fine > 1.0` and exact solution `w_exact`.
pub fn observed_order_p(w_h1: f64, w_h2: f64, w_exact: f64, r: f64) -> f64 {
    let e_coarse = (w_h2 - w_exact).abs();
    let e_fine = (w_h1 - w_exact).abs().max(1e-30);
    (e_coarse / e_fine).ln() / r.ln()
}

/// 3-grid Grid Convergence Index (GCI) result per ASME V&V 10.1 §7.2 / Celik et al. (2008).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GciResult {
    pub p: f64,
    pub gci_fine: f64,
    pub gci_coarse: f64,
    pub extrapolated: f64,
    pub asymptotic_ratio: f64,
}

/// Compute 3-grid GCI where `w1` is finest, `w2` is medium, `w3` is coarse,
/// `r21 = h2 / h1 > 1.0`, `r32 = h3 / h2 > 1.0`, and `fs` is the safety factor (typically `1.25`).
pub fn three_grid_gci(
    w1: f64,
    w2: f64,
    w3: f64,
    r21: f64,
    r32: f64,
    fs: f64,
) -> Option<GciResult> {
    let eps21 = w2 - w1;
    let eps32 = w3 - w2;
    if eps21.abs() <= 1e-30 || eps32.abs() <= 1e-30 || r21 <= 1.0 || r32 <= 1.0 {
        return None;
    }
    let s = if (eps32 / eps21) < 0.0 { -1.0 } else { 1.0 };
    let ratio = (eps32 / eps21).abs();

    let mut p = ratio.ln() / r21.ln();
    if !p.is_finite() || p <= 0.0 {
        p = 1.0;
    }
    for _ in 0..100 {
        let q = ((r21.powf(p) - s) / (r32.powf(p) - s)).ln();
        let p_next = (ratio.ln() + q) / r21.ln();
        if !p_next.is_finite() || p_next <= 0.0 {
            return None;
        }
        if (p_next - p).abs() < 1e-12 {
            p = p_next;
            break;
        }
        p = p_next;
    }

    let r21_p = r21.powf(p);
    let r32_p = r32.powf(p);
    let extrapolated = (r21_p * w1 - w2) / (r21_p - 1.0);
    let e21 = ((w1 - w2) / w1.abs().max(1e-30)).abs();
    let e32 = ((w2 - w3) / w2.abs().max(1e-30)).abs();
    let gci_fine = fs * e21 / (r21_p - 1.0);
    let gci_coarse = fs * e32 / (r32_p - 1.0);
    let asymptotic_ratio = if gci_fine > 1e-30 {
        gci_coarse / (r21_p * gci_fine)
    } else {
        1.0
    };

    Some(GciResult {
        p,
        gci_fine,
        gci_coarse,
        extrapolated,
        asymptotic_ratio,
    })
}

/// Percentage spread `100 * (max - min) / |mean|` across rings.
/// Returns `None` if fewer than 2 values or `|mean| <= f64::EPSILON`.
pub fn ring_spread_pct(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = values.iter().sum::<f64>() / (values.len() as f64);
    if mean.abs() <= f64::EPSILON {
        return None;
    }
    Some(100.0 * (max - min) / mean.abs())
}

/// Build a regular `nx * ny * nz` Hex8 block on `[0, lx] x [0, ly] x [0, lz]`.
pub fn build_hex8_block(
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    mat: Material,
) -> (Model, BTreeMap<(usize, usize, usize), u32>) {
    let mut m = Model::default();
    let mut node_map = BTreeMap::new();
    let mut next_node = 1_u32;
    for ix in 0..=nx {
        let x = lx * (ix as f64) / (nx as f64);
        for iy in 0..=ny {
            let y = ly * (iy as f64) / (ny as f64);
            for iz in 0..=nz {
                let z = lz * (iz as f64) / (nz as f64);
                let _ = m.set_node(next_node, [x, y, z]);
                node_map.insert((ix, iy, iz), next_node);
                next_node += 1;
            }
        }
    }

    let mut elems = Vec::new();
    let mut next_el = 1_u32;
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let conn = vec![
                    node_map[&(ix, iy, iz)],
                    node_map[&(ix + 1, iy, iz)],
                    node_map[&(ix + 1, iy + 1, iz)],
                    node_map[&(ix, iy + 1, iz)],
                    node_map[&(ix, iy, iz + 1)],
                    node_map[&(ix + 1, iy, iz + 1)],
                    node_map[&(ix + 1, iy + 1, iz + 1)],
                    node_map[&(ix, iy + 1, iz + 1)],
                ];
                let _ = m.set_element(next_el, ElementKind::Hex8, conn);
                elems.push(next_el);
                next_el += 1;
            }
        }
    }
    let _ = m.add_set("all", Set { elements: elems, ..Set::default() });
    let _ = m.add_material("Mat", mat);
    let _ = m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "Mat".into(),
            kind: SectionKind::Solid {},
            formulation: model::Formulation::default(),
            reference_point: None,
        },
    );
    (m, node_map)
}

/// Build a single Hex20 brick on `[0, lx] x [0, ly] x [0, lz]`.
pub fn build_single_hex20_brick(lx: f64, ly: f64, lz: f64, mat: Material) -> Model {
    let mut m = Model::default();
    let coords = [
        [0.0, 0.0, 0.0],
        [lx, 0.0, 0.0],
        [lx, ly, 0.0],
        [0.0, ly, 0.0],
        [0.0, 0.0, lz],
        [lx, 0.0, lz],
        [lx, ly, lz],
        [0.0, ly, lz],
        [0.5 * lx, 0.0, 0.0],
        [lx, 0.5 * ly, 0.0],
        [0.5 * lx, ly, 0.0],
        [0.0, 0.5 * ly, 0.0],
        [0.5 * lx, 0.0, lz],
        [lx, 0.5 * ly, lz],
        [0.5 * lx, ly, lz],
        [0.0, 0.5 * ly, lz],
        [0.0, 0.0, 0.5 * lz],
        [lx, 0.0, 0.5 * lz],
        [lx, ly, 0.5 * lz],
        [0.0, ly, 0.5 * lz],
    ];
    for (i, xyz) in coords.iter().enumerate() {
        let _ = m.set_node((i + 1) as u32, *xyz);
    }
    let conn: Vec<u32> = (1..=20).collect();
    let _ = m.set_element(1, ElementKind::Hex20, conn);
    let _ = m.add_set("all", Set { elements: vec![1], ..Set::default() });
    let _ = m.add_material("Mat", mat);
    let _ = m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "Mat".into(),
            kind: SectionKind::Solid {},
            formulation: model::Formulation::default(),
            reference_point: None,
        },
    );
    m
}

/// Fixture manifest schema (`test/fixtures/*/manifest.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureManifest {
    pub schema_version: u32,
    #[serde(default)]
    pub max_total_bytes: Option<u64>,
    pub entries: Vec<FixtureEntry>,
}

/// Single entry in a fixture manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureEntry {
    pub name: String,
    pub path: String,
    pub sha256: String,
    #[serde(default)]
    pub bytes: Option<u64>,
}

/// Resolve the repository root from `CARGO_MANIFEST_DIR` (`crates/fracture_engine` -> `../..`).
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/fracture_engine is two levels below workspace root")
        .to_path_buf()
}

/// Load a [`FixtureManifest`] from a path relative to the workspace root.
pub fn load_manifest(rel_path: &str) -> Result<FixtureManifest, String> {
    let full_path = workspace_root().join(rel_path);
    let raw = fs::read_to_string(&full_path)
        .map_err(|e| format!("failed to read manifest {}: {e}", full_path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse manifest {}: {e}", full_path.display()))
}

/// Verify lowercase hex SHA-256 digest of `bytes` against `expected_hex`.
pub fn verify_sha256(bytes: &[u8], expected_hex: &str) -> Result<(), String> {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let actual_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if actual_hex.eq_ignore_ascii_case(expected_hex) {
        Ok(())
    } else {
        Err(format!(
            "SHA-256 mismatch: expected {expected_hex}, got {actual_hex}"
        ))
    }
}

/// Load and SHA-256-verify a `.json.gz` fixture listed in `manifest_rel`.
pub fn load_gzip_json_verified<T: DeserializeOwned>(
    manifest_rel: &str,
    entry_name: &str,
) -> Result<T, String> {
    let manifest = load_manifest(manifest_rel)?;
    let entry = manifest
        .entries
        .iter()
        .find(|e| e.name == entry_name)
        .ok_or_else(|| format!("fixture `{entry_name}` not found in {manifest_rel}"))?;
    let manifest_dir = workspace_root()
        .join(manifest_rel)
        .parent()
        .ok_or_else(|| format!("invalid manifest path {manifest_rel}"))?
        .to_path_buf();
    let file_path = manifest_dir.join(&entry.path);
    let compressed = fs::read(&file_path)
        .map_err(|e| format!("failed to read {}: {e}", file_path.display()))?;
    verify_sha256(&compressed, &entry.sha256)?;
    let mut decoder = GzDecoder::new(compressed.as_slice());
    let mut json_bytes = Vec::new();
    decoder
        .read_to_end(&mut json_bytes)
        .map_err(|e| format!("gzip decode failed for {}: {e}", file_path.display()))?;
    serde_json::from_slice(&json_bytes)
        .map_err(|e| format!("JSON parse failed for {}: {e}", file_path.display()))
}

/// Load and SHA-256-verify a plain `.json` fixture listed in `manifest_rel`.
pub fn load_json_verified<T: DeserializeOwned>(
    manifest_rel: &str,
    entry_name: &str,
) -> Result<T, String> {
    let manifest = load_manifest(manifest_rel)?;
    let entry = manifest
        .entries
        .iter()
        .find(|e| e.name == entry_name)
        .ok_or_else(|| format!("fixture `{entry_name}` not found in {manifest_rel}"))?;
    let manifest_dir = workspace_root()
        .join(manifest_rel)
        .parent()
        .ok_or_else(|| format!("invalid manifest path {manifest_rel}"))?
        .to_path_buf();
    let file_path = manifest_dir.join(&entry.path);
    let raw = fs::read(&file_path)
        .map_err(|e| format!("failed to read {}: {e}", file_path.display()))?;
    verify_sha256(&raw, &entry.sha256)?;
    serde_json::from_slice(&raw)
        .map_err(|e| format!("JSON parse failed for {}: {e}", file_path.display()))
}

/// Helper to create a `File` for test-only temporary artifacts.
pub fn _touch_unused(_f: File) {}

/// Neutral `.json.gz` crack-mesh fixture schema (`crates/fracture_engine/tests/fixtures/meshes/*.json.gz`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrackMeshFixture {
    pub schema_version: u32,
    pub name: String,
    pub description: String,
    pub geometry: BTreeMap<String, f64>,
    pub closed_loop: bool,
    pub n_rings: usize,
    pub ring_outer_radii: Vec<f64>,
    pub nodes: Vec<[f64; 3]>,
    pub elements: Vec<[u32; 20]>,
    pub front_nodes: Vec<u32>,
    pub node_sets: BTreeMap<String, Vec<u32>>,
    pub face_sets: BTreeMap<String, Vec<(u32, u8)>>,
}

impl CrackMeshFixture {
    /// Convert this fixture into a `fieldcraft_model::Model` with `"all"` set and `"solid"` section.
    pub fn to_model(&self, mat: Material) -> Model {
        self.to_model_with_formulation(mat, Formulation::default())
    }

    /// Convert this fixture into a `fieldcraft_model::Model` with explicit [`Formulation`].
    pub fn to_model_with_formulation(&self, mat: Material, formulation: Formulation) -> Model {
        let mut m = Model::default();
        for (i, &xyz) in self.nodes.iter().enumerate() {
            let _ = m.set_node((i + 1) as u32, xyz);
        }
        let mut all_elems = Vec::with_capacity(self.elements.len());
        for (i, conn) in self.elements.iter().enumerate() {
            let lbl = (i + 1) as u32;
            let _ = m.set_element(lbl, ElementKind::Hex20, conn.to_vec());
            all_elems.push(lbl);
        }
        let _ = m.add_set("all", Set { elements: all_elems, ..Set::default() });
        for (name, nodes) in &self.node_sets {
            let _ = m.add_set(name, Set { nodes: nodes.clone(), ..Set::default() });
        }
        for (name, faces) in &self.face_sets {
            let ef: Vec<model::ElementFace> = faces
                .iter()
                .map(|&(element, face)| model::ElementFace { element, face })
                .collect();
            if m.set(name).is_some() {
                let mut existing = m.set(name).cloned().unwrap_or_default();
                existing.faces = ef;
                let _ = m.replace_set(name, existing);
            } else {
                let _ = m.add_set(name, Set { faces: ef, ..Set::default() });
            }
        }
        let _ = m.add_material("Mat", mat);
        let _ = m.add_section(
            "solid",
            Section {
                set: "all".into(),
                material: "Mat".into(),
                kind: SectionKind::Solid {},
                formulation,
                reference_point: None,
            },
        );
        m
    }

    /// Convert this fixture into a `fieldcraft_model::Model` with separate
    /// `"plastic_body"` and `"roller_pad"` sections sharing `formulation`.
    pub fn to_model_with_split_sections(
        &self,
        body_mat: Material,
        pad_mat: Material,
        pad_pred: impl Fn(&[u32; 20]) -> bool,
        formulation: Formulation,
    ) -> Model {
        let mut m = Model::default();
        for (i, &xyz) in self.nodes.iter().enumerate() {
            let _ = m.set_node((i + 1) as u32, xyz);
        }
        let mut body_elems = Vec::new();
        let mut pad_elems = Vec::new();
        for (i, conn) in self.elements.iter().enumerate() {
            let lbl = (i + 1) as u32;
            let _ = m.set_element(lbl, ElementKind::Hex20, conn.to_vec());
            if pad_pred(conn) {
                pad_elems.push(lbl);
            } else {
                body_elems.push(lbl);
            }
        }
        let _ = m.add_set("plastic_body", Set { elements: body_elems, ..Set::default() });
        let _ = m.add_set("roller_pad", Set { elements: pad_elems, ..Set::default() });
        for (name, nodes) in &self.node_sets {
            let _ = m.add_set(name, Set { nodes: nodes.clone(), ..Set::default() });
        }
        for (name, faces) in &self.face_sets {
            let ef: Vec<model::ElementFace> = faces
                .iter()
                .map(|&(element, face)| model::ElementFace { element, face })
                .collect();
            if m.set(name).is_some() {
                let mut existing = m.set(name).cloned().unwrap_or_default();
                existing.faces = ef;
                let _ = m.replace_set(name, existing);
            } else {
                let _ = m.add_set(name, Set { faces: ef, ..Set::default() });
            }
        }
        let _ = m.add_material("MatBody", body_mat);
        let _ = m.add_material("MatPad", pad_mat);
        let _ = m.add_section(
            "solid_body",
            Section {
                set: "plastic_body".into(),
                material: "MatBody".into(),
                kind: SectionKind::Solid {},
                formulation,
                reference_point: None,
            },
        );
        let _ = m.add_section(
            "solid_pad",
            Section {
                set: "roller_pad".into(),
                material: "MatPad".into(),
                kind: SectionKind::Solid {},
                formulation,
                reference_point: None,
            },
        );
        m
    }

    /// Verify `det(J) > 0` at all 27 `Rule::Hex(3)` Gauss points on every Hex20 element.
    pub fn verify_positive_jacobians(&self) -> Result<(), String> {
        let pts = fem::quadrature::Rule::Hex(3).points();
        for (e_idx, conn) in self.elements.iter().enumerate() {
            let mut xyz = [[0.0_f64; 3]; 20];
            for (a, &nid) in conn.iter().enumerate() {
                xyz[a] = *self
                    .nodes
                    .get((nid as usize).saturating_sub(1))
                    .ok_or_else(|| format!("element {} references missing node {nid}", e_idx + 1))?;
            }
            for (gp_idx, pt) in pts.iter().enumerate() {
                let sh = fem::shape::hex20(pt.xi);
                let mut jac = [[0.0_f64; 3]; 3];
                for (a, &dn) in sh.derivatives().iter().enumerate() {
                    for k in 0..3 {
                        for m in 0..3 {
                            jac[k][m] += xyz[a][k] * dn[m];
                        }
                    }
                }
                let det_j = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
                    - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
                    + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
                if !det_j.is_finite() || det_j <= 0.0 {
                    return Err(format!(
                        "element {} GP {gp_idx} has non-positive det(J) = {det_j}",
                        e_idx + 1
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Per-station golden record from WARP3D 18.5.0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Warp3dStationGolden {
    pub station_index: usize,
    pub phi_deg: f64,
    pub ring_j: BTreeMap<usize, f64>,
    pub j_avg: f64,
    pub k_i: f64,
    #[serde(default)]
    pub k_ii: Option<f64>,
    #[serde(default)]
    pub k_iii: Option<f64>,
    #[serde(default)]
    pub t_11: Option<f64>,
    #[serde(default)]
    pub t_33: Option<f64>,
    #[serde(default)]
    pub ring_ki: BTreeMap<usize, f64>,
    #[serde(default)]
    pub ring_kii: BTreeMap<usize, f64>,
    #[serde(default)]
    pub ring_kiii: BTreeMap<usize, f64>,
    #[serde(default)]
    pub ring_t11: BTreeMap<usize, f64>,
    #[serde(default)]
    pub ring_t33: BTreeMap<usize, f64>,
}

/// WARP3D 18.5.0 golden output fixture (`crates/fracture_engine/tests/fixtures/warp3d_golden/*.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Warp3dGoldenFixture {
    pub schema_version: u32,
    pub warp3d_version: String,
    pub mesh_fixture: String,
    pub mesh_sha256: String,
    pub young: f64,
    pub poisson: f64,
    pub sigma_0: f64,
    #[serde(default)]
    pub sigma_t: Option<f64>,
    #[serde(default)]
    pub sigma_b: Option<f64>,
    #[serde(default)]
    pub load_kind: Option<String>,
    pub rings: Vec<usize>,
    pub stations: Vec<Warp3dStationGolden>,
}

/// Build a compact 3D plane-strain half-symmetry Hex20 SECP (`x in [0, w]`, `y in [0, half_h]`,
/// `z in [0, t]`, 1 layer in `z`) with `n_rings` focused polar rings around `(a, 0)`.
pub fn build_secp_hex20(
    w: f64,
    half_h: f64,
    t: f64,
    a: f64,
    n_rings: usize,
) -> CrackMeshFixture {
    assert!(n_rings >= 2, "n_rings must be >= 2");
    let r_box = 0.6 * a.min(w - a);
    let n_theta = 12_usize;

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern_opt = |nodes: &mut Vec<[f64; 3]>,
                      node_map: &mut BTreeMap<(i64, i64, i64), u32>,
                      xyz: [f64; 3]|
     -> u32 {
        let key = (
            (xyz[0] * 1.0e9).round() as i64,
            (xyz[1] * 1.0e9).round() as i64,
            (xyz[2] * 1.0e9).round() as i64,
        );
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };
    let intern_tip = |nodes: &mut Vec<[f64; 3]>,
                      tip_map: &mut BTreeMap<(usize, usize), u32>,
                      z_slot: usize,
                      ang_slot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        if let Some(&id) = tip_map.get(&(z_slot, ang_slot)) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        tip_map.insert((z_slot, ang_slot), id);
        id
    };

    let mut elements: Vec<[u32; 20]> = Vec::new();
    let mut crack_face: Vec<(u32, u8)> = Vec::new();
    let mut load_end: Vec<(u32, u8)> = Vec::new();

    let push_hex20 = |elements: &mut Vec<[u32; 20]>,
                      intern: &mut dyn FnMut([f64; 3]) -> u32,
                      c: [[f64; 2]; 4],
                      m: [[f64; 2]; 4]|
     -> u32 {
        let mid = |p0: [f64; 2], p1: [f64; 2]| [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
        let mut conn = [0_u32; 20];
        for i in 0..4 {
            conn[i] = intern([c[i][0], c[i][1], 0.0]);
            conn[4 + i] = intern([c[i][0], c[i][1], t]);
            conn[8 + i] = intern([m[i][0], m[i][1], 0.0]);
            conn[12 + i] = intern([m[i][0], m[i][1], t]);
            conn[16 + i] = intern([c[i][0], c[i][1], 0.5 * t]);
        }
        let _ = mid;
        elements.push(conn);
        elements.len() as u32
    };

    // Polar point on ring `ir` (0..=n_rings) and angle index `it2` (0..=2*n_theta)
    let box_pt = |it2: usize| -> [f64; 2] {
        let s = (it2 as f64) / 2.0; // 0..=12
        if s <= 3.0 {
            [a + r_box, r_box * (s / 3.0)]
        } else if s <= 9.0 {
            [a + r_box * (1.0 - (s - 3.0) / 3.0), r_box]
        } else {
            [a - r_box, r_box * (1.0 - (s - 9.0) / 3.0)]
        }
    };
    let polar_pt = |ir2: usize, it2: usize| -> [f64; 2] {
        if ir2 == 0 {
            return [a, 0.0];
        }
        let frac = (ir2 as f64) / ((2 * n_rings) as f64);
        let r = r_box * frac.powf(1.25);
        let th = std::f64::consts::PI * (it2 as f64) / ((2 * n_theta) as f64);
        let p_circ = [a + r * th.cos(), r * th.sin()];
        if ir2 == 2 * n_rings {
            box_pt(it2)
        } else if ir2 == 2 * n_rings - 1 {
            let p_in = {
                let f_in = ((ir2 - 1) as f64) / ((2 * n_rings) as f64);
                let r_in = r_box * f_in.powf(1.25);
                [a + r_in * th.cos(), r_in * th.sin()]
            };
            let p_out = box_pt(it2);
            [0.5 * (p_in[0] + p_out[0]), 0.5 * (p_in[1] + p_out[1])]
        } else {
            p_circ
        }
    };

    for ir in 0..n_rings {
        let ir2 = 2 * ir;
        for it in 0..n_theta {
            let it2 = 2 * it;
            let p0 = polar_pt(ir2, it2);
            let p1 = polar_pt(ir2 + 2, it2);
            let p2 = polar_pt(ir2 + 2, it2 + 2);
            let p3 = polar_pt(ir2, it2 + 2);
            let m0 = polar_pt(ir2 + 1, it2);
            let m1 = polar_pt(ir2 + 2, it2 + 1);
            let m2 = polar_pt(ir2 + 1, it2 + 2);
            let m3 = polar_pt(ir2, it2 + 1);
            let eid = if ir == 0 {
                let mut conn = [0_u32; 20];
                conn[0] = intern_tip(&mut nodes, &mut tip_map, 0, it2, [p0[0], p0[1], 0.0]);
                conn[1] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], 0.0]);
                conn[2] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], 0.0]);
                conn[3] = intern_tip(&mut nodes, &mut tip_map, 0, it2 + 2, [p3[0], p3[1], 0.0]);
                conn[4] = intern_tip(&mut nodes, &mut tip_map, 2, it2, [p0[0], p0[1], t]);
                conn[5] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], t]);
                conn[6] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], t]);
                conn[7] = intern_tip(&mut nodes, &mut tip_map, 2, it2 + 2, [p3[0], p3[1], t]);
                conn[8] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], 0.0]);
                conn[9] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], 0.0]);
                conn[10] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], 0.0]);
                conn[11] = intern_tip(&mut nodes, &mut tip_map, 0, it2 + 1, [m3[0], m3[1], 0.0]);
                conn[12] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], t]);
                conn[13] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], t]);
                conn[14] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], t]);
                conn[15] = intern_tip(&mut nodes, &mut tip_map, 2, it2 + 1, [m3[0], m3[1], t]);
                conn[16] = intern_tip(&mut nodes, &mut tip_map, 1, it2, [p0[0], p0[1], 0.5 * t]);
                conn[17] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], 0.5 * t]);
                conn[18] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], 0.5 * t]);
                conn[19] = intern_tip(&mut nodes, &mut tip_map, 1, it2 + 2, [p3[0], p3[1], 0.5 * t]);
                elements.push(conn);
                elements.len() as u32
            } else {
                push_hex20(
                    &mut elements,
                    &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz),
                    [p0, p1, p2, p3],
                    [m0, m1, m2, m3],
                )
            };
            if it + 1 == n_theta {
                // Edge p2->p3 lies on y=0, x <= a (local face 3: nodes 3,2,6,7 -> 1-based face 5)
                crack_face.push((eid, 5));
            }
        }
    }

    // Outer structured grid: x-columns covering [0, a - r_box] + [a - r_box, a + r_box] + [a + r_box, w]
    let mut x_cols: Vec<f64> = (0..=3)
        .map(|i| (a - r_box) * (i as f64) / 3.0)
        .collect();
    let n_x_box_start = x_cols.len() - 1;
    for k in 1..=6 {
        x_cols.push(a - r_box + 2.0 * r_box * (k as f64) / 6.0);
    }
    let n_x_box_end = x_cols.len() - 1;
    let rem = w - (a + r_box);
    for i in 1..=12 {
        x_cols.push(a + r_box + rem * (i as f64) / 12.0);
    }

    let dy = half_h - r_box;
    let y_rows: Vec<f64> = vec![
        0.0,
        r_box / 3.0,
        2.0 * r_box / 3.0,
        r_box,
        r_box + 0.04 * dy,
        r_box + 0.12 * dy,
        r_box + 0.28 * dy,
        r_box + 0.55 * dy,
        half_h,
    ];
    let n_y_box_end = 3_usize; // index of r_box

    for iy in 0..(y_rows.len() - 1) {
        let y0 = y_rows[iy];
        let y1 = y_rows[iy + 1];
        for ix in 0..(x_cols.len() - 1) {
            if iy < n_y_box_end && ix >= n_x_box_start && ix < n_x_box_end {
                continue; // occupied by polar spider-web
            }
            let x0 = x_cols[ix];
            let x1 = x_cols[ix + 1];
            let xm = 0.5 * (x0 + x1);
            let ym = 0.5 * (y0 + y1);
            let eid = push_hex20(
                &mut elements,
                &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz),
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                [[xm, y0], [x1, ym], [xm, y1], [x0, ym]],
            );
            if iy == 0 && x1 <= a - r_box + 1e-9 {
                crack_face.push((eid, 3)); // y = y0 = 0 (eta = -1 -> 1-based face 3)
            }
            if iy + 2 == y_rows.len() {
                load_end.push((eid, 5)); // y = y1 = half_h (eta = +1 -> 1-based face 5)
            }
        }
    }

    let front_nodes = vec![elements[0][0], elements[0][16], elements[0][4]];

    let mut ligament = Vec::new();
    let mut all_z = Vec::new();
    let mut pin_x = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        all_z.push(nid);
        if xyz[1].abs() < 1e-9 && xyz[0] >= a - 1e-9 {
            ligament.push(nid);
        }
        if (xyz[0] - w).abs() < 1e-9 && xyz[1].abs() < 1e-9 {
            pin_x.push(nid);
        }
    }

    let mut geometry = BTreeMap::new();
    geometry.insert("w".into(), w);
    geometry.insert("half_h".into(), half_h);
    geometry.insert("t".into(), t);
    geometry.insert("a".into(), a);
    geometry.insert("r_box".into(), r_box);

    let mut node_sets = BTreeMap::new();
    node_sets.insert("ligament".into(), ligament);
    node_sets.insert("all_z".into(), all_z);
    node_sets.insert("pin_x".into(), pin_x);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("crack_face".into(), crack_face);
    face_sets.insert("load_end".into(), load_end);

    let fix = CrackMeshFixture {
        schema_version: 1,
        name: format!("secp_aw{:.2}", a / w),
        description: "Procedural focused Hex20 SECP mesh".into(),
        geometry,
        closed_loop: false,
        n_rings,
        ring_outer_radii: (1..=n_rings)
            .map(|k| r_box * ((k as f64) / (n_rings as f64)).powf(1.25))
            .collect(),
        nodes,
        elements,
        front_nodes,
        node_sets,
        face_sets,
    };
    fix.verify_positive_jacobians()
        .expect("SECP Hex20 mesh must have positive Jacobians");
    fix
}

/// Assign nodal temperatures to `model` and `step`, grouping nodes with identical
/// quantized temperature (`1e-9`) into shared `Set` + `Load::Temperature` items.
pub fn add_grouped_nodal_temperatures(
    model: &mut Model,
    step: &mut model::Step,
    temp_fn: impl Fn([f64; 3]) -> f64,
) {
    let mut groups: BTreeMap<i64, (f64, Vec<u32>)> = BTreeMap::new();
    for (&nid, node) in model.nodes() {
        let t_val = temp_fn(node.xyz);
        let key = (t_val * 1.0e9).round() as i64;
        groups
            .entry(key)
            .and_modify(|(_, v)| v.push(nid))
            .or_insert_with(|| (t_val, vec![nid]));
    }
    for (idx, (_, (t_val, nids))) in groups.into_iter().enumerate() {
        let sname = format!("tgrp_{idx}");
        model
            .add_set(&sname, Set { nodes: nids, ..Set::default() })
            .unwrap();
        model
            .add_load(
                &sname,
                model::Load::Temperature {
                    target: model::Target::Set(sname.clone()),
                    value: t_val,
                },
            )
            .unwrap();
        step.loads.insert(sname);
    }
}

/// Multi-step EPFM WARP3D 18.5.0 golden step record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Warp3dEpfmStepGolden {
    pub step_index: usize,
    pub load_ratio: f64,
    pub summary_rings: Vec<usize>,
    pub stations: Vec<Warp3dStationGolden>,
    #[serde(default)]
    pub lld: Option<f64>,
    #[serde(default)]
    pub ctod_mid: Option<f64>,
    #[serde(default)]
    pub ctod_surf: Option<f64>,
    #[serde(default)]
    pub eta_pl: Option<f64>,
}

/// Multi-step EPFM WARP3D 18.5.0 golden output fixture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Warp3dEpfmGoldenFixture {
    pub schema_version: u32,
    pub warp3d_version: String,
    pub mesh_fixture: String,
    pub mesh_sha256: String,
    pub young: f64,
    pub poisson: f64,
    pub sigma_0: f64,
    pub n_hardening: f64,
    pub load_kind: String,
    pub steps: Vec<Warp3dEpfmStepGolden>,
}

/// Build an isotropic elastic + Ramberg-Osgood `Plastic::Table` material
/// matching `bm00g.rs` (`N >= 50` log-spaced points starting at `0.50 * sig0`).
pub fn ramberg_osgood_material(
    e: f64,
    nu: f64,
    sig0: f64,
    alpha: f64,
    n: f64,
    eps_p_max: f64,
    n_pts: usize,
) -> Material {
    let eps_0 = sig0 / e;
    let s_start = 0.50 * sig0;
    let sig_max = sig0 * (eps_p_max / (alpha * eps_0)).powf(1.0 / n);
    let mut points = Vec::with_capacity(n_pts + 1);
    points.push(HardeningPoint {
        strain: 0.0,
        stress: s_start,
    });
    for i in 1..=n_pts {
        let frac = (i as f64) / (n_pts as f64);
        let sig = s_start * (sig_max / s_start).powf(frac);
        let ep = alpha * eps_0 * (sig / sig0).powf(n);
        points.push(HardeningPoint {
            strain: ep,
            stress: sig,
        });
    }
    Material {
        elastic: Some(model::Elastic::Isotropic {
            young: e,
            poisson: nu,
        }),
        plastic: Some(Plastic::Table { points }),
        ..Material::default()
    }
}

/// Build a 2D-extruded plane-strain half-symmetry Hex20 1T C(T) specimen:
/// `x in [-0.25*w, w]`, `y in [0, 0.6*w]`, `z in [0, t_ps]`, crack tip at `(a_over_w * w, 0)`.
pub fn build_ct_plane_strain_hex20(
    w: f64,
    a_over_w: f64,
    t_ps: f64,
    k_refine: usize,
) -> CrackMeshFixture {
    assert!(k_refine >= 1, "k_refine must be >= 1");
    let x_min = -0.25 * w;
    let half_h = 0.6 * w;
    let a = a_over_w * w;
    let r_box = 0.55 * (a - x_min).min(w - a);
    let n_rings = 4 * k_refine;
    let n_theta = 4 * k_refine;

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern_opt = |nodes: &mut Vec<[f64; 3]>,
                      node_map: &mut BTreeMap<(i64, i64, i64), u32>,
                      xyz: [f64; 3]|
     -> u32 {
        let key = (
            (xyz[0] * 1.0e9).round() as i64,
            (xyz[1] * 1.0e9).round() as i64,
            (xyz[2] * 1.0e9).round() as i64,
        );
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };
    let intern_tip = |nodes: &mut Vec<[f64; 3]>,
                      tip_map: &mut BTreeMap<(usize, usize), u32>,
                      z_slot: usize,
                      ang_slot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        if let Some(&id) = tip_map.get(&(z_slot, ang_slot)) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        tip_map.insert((z_slot, ang_slot), id);
        id
    };

    let mut elements: Vec<[u32; 20]> = Vec::new();
    let mut crack_face: Vec<(u32, u8)> = Vec::new();
    let mut load_pad: Vec<(u32, u8)> = Vec::new();

    let push_hex20 = |elements: &mut Vec<[u32; 20]>,
                      intern: &mut dyn FnMut([f64; 3]) -> u32,
                      c: [[f64; 2]; 4],
                      m: [[f64; 2]; 4]|
     -> u32 {
        let mut conn = [0_u32; 20];
        for i in 0..4 {
            conn[i] = intern([c[i][0], c[i][1], 0.0]);
            conn[4 + i] = intern([c[i][0], c[i][1], t_ps]);
            conn[8 + i] = intern([m[i][0], m[i][1], 0.0]);
            conn[12 + i] = intern([m[i][0], m[i][1], t_ps]);
            conn[16 + i] = intern([c[i][0], c[i][1], 0.5 * t_ps]);
        }
        elements.push(conn);
        elements.len() as u32
    };

    let box_pt = |it2: usize| -> [f64; 2] {
        let f = (it2 as f64) / ((2 * n_theta) as f64); // 0..=1
        if f <= 0.25 {
            [a + r_box, r_box * (f / 0.25)]
        } else if f <= 0.75 {
            [a + r_box * (1.0 - (f - 0.25) / 0.25), r_box]
        } else {
            [a - r_box, r_box * (1.0 - (f - 0.75) / 0.25)]
        }
    };
    let r_ring = |ir: usize| -> f64 { r_box * ((ir as f64) / (n_rings as f64)).powi(2) };
    let polar_pt = |ir2: usize, it2: usize| -> [f64; 2] {
        if ir2 == 0 {
            return [a, 0.0];
        }
        let ir = ir2 / 2;
        let r = if ir2.is_multiple_of(2) {
            r_ring(ir)
        } else {
            0.5 * (r_ring(ir) + r_ring(ir + 1))
        };
        let th = std::f64::consts::PI * (it2 as f64) / ((2 * n_theta) as f64);
        let p_circ = [a + r * th.cos(), r * th.sin()];
        if ir2 == 2 * n_rings {
            box_pt(it2)
        } else if ir2 == 2 * n_rings - 1 {
            let r_in = r_ring(n_rings - 1);
            let p_in = [a + r_in * th.cos(), r_in * th.sin()];
            let p_out = box_pt(it2);
            [0.5 * (p_in[0] + p_out[0]), 0.5 * (p_in[1] + p_out[1])]
        } else {
            p_circ
        }
    };

    for ir in 0..n_rings {
        let ir2 = 2 * ir;
        for it in 0..n_theta {
            let it2 = 2 * it;
            let p0 = polar_pt(ir2, it2);
            let p1 = polar_pt(ir2 + 2, it2);
            let p2 = polar_pt(ir2 + 2, it2 + 2);
            let p3 = polar_pt(ir2, it2 + 2);
            let m0 = polar_pt(ir2 + 1, it2);
            let m1 = polar_pt(ir2 + 2, it2 + 1);
            let m2 = polar_pt(ir2 + 1, it2 + 2);
            let m3 = polar_pt(ir2, it2 + 1);
            let eid = if ir == 0 {
                let mut conn = [0_u32; 20];
                conn[0] = intern_tip(&mut nodes, &mut tip_map, 0, it2, [p0[0], p0[1], 0.0]);
                conn[1] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], 0.0]);
                conn[2] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], 0.0]);
                conn[3] = intern_tip(&mut nodes, &mut tip_map, 0, it2 + 2, [p3[0], p3[1], 0.0]);
                conn[4] = intern_tip(&mut nodes, &mut tip_map, 2, it2, [p0[0], p0[1], t_ps]);
                conn[5] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], t_ps]);
                conn[6] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], t_ps]);
                conn[7] = intern_tip(&mut nodes, &mut tip_map, 2, it2 + 2, [p3[0], p3[1], t_ps]);
                conn[8] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], 0.0]);
                conn[9] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], 0.0]);
                conn[10] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], 0.0]);
                conn[11] = intern_tip(&mut nodes, &mut tip_map, 0, it2 + 1, [m3[0], m3[1], 0.0]);
                conn[12] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], t_ps]);
                conn[13] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], t_ps]);
                conn[14] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], t_ps]);
                conn[15] = intern_tip(&mut nodes, &mut tip_map, 2, it2 + 1, [m3[0], m3[1], t_ps]);
                conn[16] = intern_tip(&mut nodes, &mut tip_map, 1, it2, [p0[0], p0[1], 0.5 * t_ps]);
                conn[17] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], 0.5 * t_ps]);
                conn[18] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], 0.5 * t_ps]);
                conn[19] = intern_tip(&mut nodes, &mut tip_map, 1, it2 + 2, [p3[0], p3[1], 0.5 * t_ps]);
                elements.push(conn);
                elements.len() as u32
            } else {
                push_hex20(
                    &mut elements,
                    &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz),
                    [p0, p1, p2, p3],
                    [m0, m1, m2, m3],
                )
            };
            if it + 1 == n_theta {
                crack_face.push((eid, 5));
            }
        }
    }

    // Outer structured grid matching the box boundary (n_theta/4 on each vertical side, n_theta/2 on top)
    let n_side = n_theta / 4;
    let n_top = n_theta / 2;
    let mut x_cols: Vec<f64> = Vec::new();
    // [x_min, -0.10*w] -> [-0.10*w, +0.10*w] -> [0.10*w, a - r_box] -> [a - r_box, a + r_box] -> [a + r_box, w]
    let x_pad_l = -0.10 * w;
    let x_pad_r = 0.10 * w;
    let n_l1 = k_refine;
    let n_pad = 2 * k_refine;
    let n_l2 = k_refine.max(((a - r_box - x_pad_r) / (0.10 * w)).round() as usize);
    for i in 0..=n_l1 {
        x_cols.push(x_min + (x_pad_l - x_min) * (i as f64) / (n_l1 as f64));
    }
    for i in 1..=n_pad {
        x_cols.push(x_pad_l + (x_pad_r - x_pad_l) * (i as f64) / (n_pad as f64));
    }
    for i in 1..=n_l2 {
        x_cols.push(x_pad_r + (a - r_box - x_pad_r) * (i as f64) / (n_l2 as f64));
    }
    let n_x_box_start = x_cols.len() - 1;
    for k in 1..=n_top {
        x_cols.push(a - r_box + 2.0 * r_box * (k as f64) / (n_top as f64));
    }
    let n_x_box_end = x_cols.len() - 1;
    let n_r = 2 * k_refine;
    for i in 1..=n_r {
        x_cols.push(a + r_box + (w - a - r_box) * (i as f64) / (n_r as f64));
    }

    let mut y_rows: Vec<f64> = Vec::new();
    for i in 0..=n_side {
        y_rows.push(r_box * (i as f64) / (n_side as f64));
    }
    let n_y_box_end = n_side;
    let n_y_outer = 2 * k_refine;
    for i in 1..=n_y_outer {
        y_rows.push(r_box + (half_h - r_box) * (i as f64) / (n_y_outer as f64));
    }

    for iy in 0..(y_rows.len() - 1) {
        let (y0, y1) = (y_rows[iy], y_rows[iy + 1]);
        let ym = 0.5 * (y0 + y1);
        for ix in 0..(x_cols.len() - 1) {
            if iy < n_y_box_end && ix >= n_x_box_start && ix < n_x_box_end {
                continue;
            }
            let (x0, x1) = (x_cols[ix], x_cols[ix + 1]);
            let xm = 0.5 * (x0 + x1);
            let eid = push_hex20(
                &mut elements,
                &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz),
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                [[xm, y0], [x1, ym], [xm, y1], [x0, ym]],
            );
            if iy == 0 && x1 <= a - r_box + 1e-9 {
                crack_face.push((eid, 3));
            }
            if iy + 2 == y_rows.len() && x0 >= x_pad_l - 1e-9 && x1 <= x_pad_r + 1e-9 {
                load_pad.push((eid, 5));
            }
        }
    }

    let front_nodes = vec![elements[0][0], elements[0][16], elements[0][4]];
    let front_set: std::collections::BTreeSet<u32> = front_nodes.iter().copied().collect();
    let mut ligament = Vec::new();
    let mut all_z = Vec::new();
    let mut pin_x = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        all_z.push(nid);
        if (xyz[1].abs() < 1e-9 && xyz[0] > a + 1e-9) || front_set.contains(&nid) {
            ligament.push(nid);
        }
        if (xyz[0] - w).abs() < 1e-9 && xyz[1].abs() < 1e-9 {
            pin_x.push(nid);
        }
    }

    let mut geometry = BTreeMap::new();
    geometry.insert("w".into(), w);
    geometry.insert("half_h".into(), half_h);
    geometry.insert("t".into(), t_ps);
    geometry.insert("a".into(), a);
    geometry.insert("r_box".into(), r_box);

    let mut node_sets = BTreeMap::new();
    node_sets.insert("ligament".into(), ligament);
    node_sets.insert("all_z".into(), all_z);
    node_sets.insert("pin_x".into(), pin_x);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("crack_face".into(), crack_face);
    face_sets.insert("load_pad".into(), load_pad);

    let fix = CrackMeshFixture {
        schema_version: 1,
        name: format!("bm06_ct_aw{:.3}_k{k_refine}", a_over_w),
        description: "Plane-strain 1T C(T) Hex20 mesh".into(),
        geometry,
        closed_loop: false,
        n_rings,
        ring_outer_radii: (1..=n_rings)
            .map(|k| r_box * ((k as f64) / (n_rings as f64)).powi(2))
            .collect(),
        nodes,
        elements,
        front_nodes,
        node_sets,
        face_sets,
    };
    fix.verify_positive_jacobians()
        .expect("1T C(T) Hex20 mesh must have positive Jacobians");
    fix
}

/// Build a 2D-extruded plane-strain half-symmetry Hex20 1T SE(B) specimen:
/// `x in [0, w]`, `y in [0, 1.1*half_span]`, `z in [0, t_ps]`, crack tip at `(a_over_w * w, 0)`.
pub fn build_seb_plane_strain_hex20(
    w: f64,
    half_span: f64,
    a_over_w: f64,
    t_ps: f64,
    n_rings: usize,
) -> CrackMeshFixture {
    assert!(n_rings >= 4, "n_rings must be >= 4");
    let a = a_over_w * w;
    let r_box = 0.40 * a.min(w - a);
    let n_theta = 12_usize;
    let y_max = 1.1 * half_span;

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern_opt = |nodes: &mut Vec<[f64; 3]>,
                      node_map: &mut BTreeMap<(i64, i64, i64), u32>,
                      xyz: [f64; 3]|
     -> u32 {
        let key = (
            (xyz[0] * 1.0e9).round() as i64,
            (xyz[1] * 1.0e9).round() as i64,
            (xyz[2] * 1.0e9).round() as i64,
        );
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };
    let intern_tip = |nodes: &mut Vec<[f64; 3]>,
                      tip_map: &mut BTreeMap<(usize, usize), u32>,
                      z_slot: usize,
                      ang_slot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        if let Some(&id) = tip_map.get(&(z_slot, ang_slot)) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        tip_map.insert((z_slot, ang_slot), id);
        id
    };

    let mut elements: Vec<[u32; 20]> = Vec::new();
    let mut crack_face: Vec<(u32, u8)> = Vec::new();
    let mut load_pad: Vec<(u32, u8)> = Vec::new();

    let push_hex20 = |elements: &mut Vec<[u32; 20]>,
                      intern: &mut dyn FnMut([f64; 3]) -> u32,
                      c: [[f64; 2]; 4],
                      m: [[f64; 2]; 4]|
     -> u32 {
        let mut conn = [0_u32; 20];
        for i in 0..4 {
            conn[i] = intern([c[i][0], c[i][1], 0.0]);
            conn[4 + i] = intern([c[i][0], c[i][1], t_ps]);
            conn[8 + i] = intern([m[i][0], m[i][1], 0.0]);
            conn[12 + i] = intern([m[i][0], m[i][1], t_ps]);
            conn[16 + i] = intern([c[i][0], c[i][1], 0.5 * t_ps]);
        }
        elements.push(conn);
        elements.len() as u32
    };

    let box_pt = |it2: usize| -> [f64; 2] {
        let s = (it2 as f64) / 2.0;
        if s <= 3.0 {
            [a + r_box, r_box * (s / 3.0)]
        } else if s <= 9.0 {
            [a + r_box * (1.0 - (s - 3.0) / 3.0), r_box]
        } else {
            [a - r_box, r_box * (1.0 - (s - 9.0) / 3.0)]
        }
    };
    let r_ring = |ir: usize| -> f64 { r_box * ((ir as f64) / (n_rings as f64)).powi(2) };
    let polar_pt = |ir2: usize, it2: usize| -> [f64; 2] {
        if ir2 == 0 {
            return [a, 0.0];
        }
        let ir = ir2 / 2;
        let r = if ir2.is_multiple_of(2) {
            r_ring(ir)
        } else {
            0.5 * (r_ring(ir) + r_ring(ir + 1))
        };
        let th = std::f64::consts::PI * (it2 as f64) / ((2 * n_theta) as f64);
        let p_circ = [a + r * th.cos(), r * th.sin()];
        if ir2 == 2 * n_rings {
            box_pt(it2)
        } else if ir2 == 2 * n_rings - 1 {
            let r_in = r_ring(n_rings - 1);
            let p_in = [a + r_in * th.cos(), r_in * th.sin()];
            let p_out = box_pt(it2);
            [0.5 * (p_in[0] + p_out[0]), 0.5 * (p_in[1] + p_out[1])]
        } else {
            p_circ
        }
    };

    for ir in 0..n_rings {
        let ir2 = 2 * ir;
        for it in 0..n_theta {
            let it2 = 2 * it;
            let p0 = polar_pt(ir2, it2);
            let p1 = polar_pt(ir2 + 2, it2);
            let p2 = polar_pt(ir2 + 2, it2 + 2);
            let p3 = polar_pt(ir2, it2 + 2);
            let m0 = polar_pt(ir2 + 1, it2);
            let m1 = polar_pt(ir2 + 2, it2 + 1);
            let m2 = polar_pt(ir2 + 1, it2 + 2);
            let m3 = polar_pt(ir2, it2 + 1);
            let eid = if ir == 0 {
                let mut conn = [0_u32; 20];
                conn[0] = intern_tip(&mut nodes, &mut tip_map, 0, it2, [p0[0], p0[1], 0.0]);
                conn[1] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], 0.0]);
                conn[2] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], 0.0]);
                conn[3] = intern_tip(&mut nodes, &mut tip_map, 0, it2 + 2, [p3[0], p3[1], 0.0]);
                conn[4] = intern_tip(&mut nodes, &mut tip_map, 2, it2, [p0[0], p0[1], t_ps]);
                conn[5] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], t_ps]);
                conn[6] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], t_ps]);
                conn[7] = intern_tip(&mut nodes, &mut tip_map, 2, it2 + 2, [p3[0], p3[1], t_ps]);
                conn[8] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], 0.0]);
                conn[9] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], 0.0]);
                conn[10] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], 0.0]);
                conn[11] = intern_tip(&mut nodes, &mut tip_map, 0, it2 + 1, [m3[0], m3[1], 0.0]);
                conn[12] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], t_ps]);
                conn[13] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], t_ps]);
                conn[14] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], t_ps]);
                conn[15] = intern_tip(&mut nodes, &mut tip_map, 2, it2 + 1, [m3[0], m3[1], t_ps]);
                conn[16] = intern_tip(&mut nodes, &mut tip_map, 1, it2, [p0[0], p0[1], 0.5 * t_ps]);
                conn[17] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], 0.5 * t_ps]);
                conn[18] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], 0.5 * t_ps]);
                conn[19] = intern_tip(&mut nodes, &mut tip_map, 1, it2 + 2, [p3[0], p3[1], 0.5 * t_ps]);
                elements.push(conn);
                elements.len() as u32
            } else {
                push_hex20(
                    &mut elements,
                    &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz),
                    [p0, p1, p2, p3],
                    [m0, m1, m2, m3],
                )
            };
            if it + 1 == n_theta {
                crack_face.push((eid, 5));
            }
        }
    }

    let mut x_cols: Vec<f64> = (0..=2)
        .map(|i| (a - r_box) * (i as f64) / 2.0)
        .collect();
    let n_x_box_start = x_cols.len() - 1;
    for k in 1..=6 {
        x_cols.push(a - r_box + 2.0 * r_box * (k as f64) / 6.0);
    }
    let n_x_box_end = x_cols.len() - 1;
    let rem_x = w - (a + r_box);
    for i in 1..=8 {
        x_cols.push(a + r_box + rem_x * (i as f64) / 8.0);
    }

    let mut y_rows: Vec<f64> = vec![0.0, r_box / 3.0, 2.0 * r_box / 3.0, r_box];
    let n_y_box_end = 3_usize;
    let dy_span = half_span - r_box;
    for frac in [0.06, 0.16, 0.32, 0.52, 0.76, 1.0] {
        y_rows.push(r_box + frac * dy_span);
    }
    y_rows.push(y_max);

    for iy in 0..(y_rows.len() - 1) {
        let (y0, y1) = (y_rows[iy], y_rows[iy + 1]);
        let ym = 0.5 * (y0 + y1);
        for ix in 0..(x_cols.len() - 1) {
            if iy < n_y_box_end && ix >= n_x_box_start && ix < n_x_box_end {
                continue;
            }
            let (x0, x1) = (x_cols[ix], x_cols[ix + 1]);
            let xm = 0.5 * (x0 + x1);
            let eid = push_hex20(
                &mut elements,
                &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz),
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                [[xm, y0], [x1, ym], [xm, y1], [x0, ym]],
            );
            if iy == 0 && x1 <= a - r_box + 1e-9 {
                crack_face.push((eid, 3));
            }
            if ix + 2 == x_cols.len() && iy == 0 {
                load_pad.push((eid, 4)); // x = w (xi = +1 -> 1-based face 4)
            }
        }
    }

    let front_nodes = vec![elements[0][0], elements[0][16], elements[0][4]];
    let front_set: std::collections::BTreeSet<u32> = front_nodes.iter().copied().collect();
    let tip_open_elem = n_theta - 1;
    let tip_open_z = vec![
        elements[tip_open_elem][3],
        elements[tip_open_elem][19],
        elements[tip_open_elem][7],
    ];
    let mut ligament = Vec::new();
    let mut all_z = Vec::new();
    let mut support_x = Vec::new();
    let mut load_line_x_w: Vec<(f64, u32)> = Vec::new();
    let mut lld_node = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        all_z.push(nid);
        if (xyz[1].abs() < 1e-9 && xyz[0] > a + 1e-9) || front_set.contains(&nid) {
            ligament.push(nid);
        }
        if xyz[0].abs() < 1e-9 && (xyz[1] - half_span).abs() < 1e-9 {
            support_x.push(nid);
        }
        if (xyz[0] - w).abs() < 1e-9 && xyz[1].abs() < 1e-9 {
            load_line_x_w.push((xyz[2], nid));
            if xyz[2].abs() < 1e-9 {
                lld_node.push(nid);
            }
        }
    }
    load_line_x_w.sort_by(|a, b| a.0.total_cmp(&b.0));
    let load_line_x_w: Vec<u32> = load_line_x_w.into_iter().map(|(_, id)| id).collect();

    let mut geometry = BTreeMap::new();
    geometry.insert("w".into(), w);
    geometry.insert("half_span".into(), half_span);
    geometry.insert("t".into(), t_ps);
    geometry.insert("a".into(), a);
    geometry.insert("r_box".into(), r_box);

    let mut node_sets = BTreeMap::new();
    node_sets.insert("ligament".into(), ligament);
    node_sets.insert("all_z".into(), all_z);
    node_sets.insert("support_x".into(), support_x);
    node_sets.insert("load_line_x_w".into(), load_line_x_w);
    node_sets.insert("tip_open_z".into(), tip_open_z);
    node_sets.insert("lld_node".into(), lld_node);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("crack_face".into(), crack_face);
    face_sets.insert("load_pad".into(), load_pad);

    let fix = CrackMeshFixture {
        schema_version: 1,
        name: format!("bm06_seb_aw{:.3}", a_over_w),
        description: "Plane-strain 1T SE(B) Hex20 mesh".into(),
        geometry,
        closed_loop: false,
        n_rings,
        ring_outer_radii: (1..=n_rings)
            .map(|k| r_box * ((k as f64) / (n_rings as f64)).powi(2))
            .collect(),
        nodes,
        elements,
        front_nodes,
        node_sets,
        face_sets,
    };
    fix.verify_positive_jacobians()
        .expect("1T SE(B) Hex20 mesh must have positive Jacobians");
    fix
}

/// Identify SE(B) roller-pad elements (under the load line at `x=W, y=0` or
/// support line at `x=0, y=half_span`) so they can be assigned a purely elastic
/// section matching WARP3D `testL` without affecting the crack-tip domain.
pub fn is_seb_roller_pad_elem(
    fix: &CrackMeshFixture,
    conn: &[u32; 20],
    load_set: &std::collections::BTreeSet<u32>,
    sup_set: &std::collections::BTreeSet<u32>,
) -> bool {
    if conn.iter().any(|n| load_set.contains(n) || sup_set.contains(n)) {
        return true;
    }
    let w = fix.geometry["w"];
    let half_span = fix.geometry.get("half_span").copied().unwrap_or(100.0);
    let mut xc = 0.0_f64;
    let mut yc = 0.0_f64;
    for &nid in &conn[..8] {
        let xyz = fix.nodes[(nid as usize) - 1];
        xc += xyz[0];
        yc += xyz[1];
    }
    xc /= 8.0;
    yc /= 8.0;
    (xc >= w - 5.5 && yc <= 4.0) || (xc <= 5.5 && (yc - half_span).abs() <= 6.0)
}

/// 2x2 in-plane subdivide a 1-layer-in-z Hex20 `CrackMeshFixture` into Hex8 elements,
/// preserving curved boundaries via `hex20` face-center interpolation.
/// Returns `(model, front_nodes_hex8, notch_surface_hex8, ligament_hex8, outer_arc_hex8)`.
pub fn hex20_fixture_to_subdivided_hex8_model(
    fix: &CrackMeshFixture,
    mat: Material,
    hybrid: bool,
) -> (Model, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut intern = |xyz: [f64; 3]| -> u32 {
        let key = (
            (xyz[0] * 1.0e9).round() as i64,
            (xyz[1] * 1.0e9).round() as i64,
            (xyz[2] * 1.0e9).round() as i64,
        );
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };

    let mut m = Model::default();
    let mut elem_conns: Vec<(u32, Vec<u32>)> = Vec::with_capacity(fix.elements.len() * 4);
    let mut el_lbl = 1_u32;

    for conn in &fix.elements {
        let mut xyz20 = [[0.0_f64; 3]; 20];
        for (a, &nid) in conn.iter().enumerate() {
            xyz20[a] = fix.nodes[(nid as usize) - 1];
        }
        let eval_at = |xi: [f64; 3]| -> [f64; 3] {
            let sh = fem::shape::hex20(xi);
            let mut p = [0.0_f64; 3];
            for (a, &na) in sh.values().iter().enumerate() {
                for k in 0..3 {
                    p[k] += na * xyz20[a][k];
                }
            }
            p
        };
        let mut grid = [[0_u32; 9]; 2]; // [z_idx][3x3 in-plane]
        for (iz, &zeta) in [-1.0_f64, 1.0_f64].iter().enumerate() {
            let coords9 = [
                xyz20[iz * 4],           // (-1, -1)
                xyz20[8 + iz * 4],       // ( 0, -1)
                xyz20[1 + iz * 4],       // (+1, -1)
                xyz20[11 + iz * 4],      // (-1,  0)
                eval_at([0.0, 0.0, zeta]), // ( 0,  0)
                xyz20[9 + iz * 4],       // (+1,  0)
                xyz20[3 + iz * 4],       // (-1, +1)
                xyz20[10 + iz * 4],      // ( 0, +1)
                xyz20[2 + iz * 4],       // (+1, +1)
            ];
            for j in 0..9 {
                grid[iz][j] = intern(coords9[j]);
            }
        }
        for iy in 0..2 {
            for ix in 0..2 {
                let i00 = iy * 3 + ix;
                let i10 = iy * 3 + ix + 1;
                let i11 = (iy + 1) * 3 + ix + 1;
                let i01 = (iy + 1) * 3 + ix;
                let h8 = vec![
                    grid[0][i00],
                    grid[0][i10],
                    grid[0][i11],
                    grid[0][i01],
                    grid[1][i00],
                    grid[1][i10],
                    grid[1][i11],
                    grid[1][i01],
                ];
                elem_conns.push((el_lbl, h8));
                el_lbl += 1;
            }
        }
    }

    let rho0 = fix.geometry.get("rho0").copied().unwrap_or(0.5);
    let r_outer = fix.geometry.get("r_outer").copied().unwrap_or(5000.0);
    let mut front_nodes = Vec::new();
    let mut notch_surface = Vec::new();
    let mut ligament = Vec::new();
    let mut outer_arc = Vec::new();
    let mut all_z = Vec::with_capacity(nodes.len());

    for (i, &xyz) in nodes.iter().enumerate() {
        let nid = (i + 1) as u32;
        let _ = m.set_node(nid, xyz);
        all_z.push(nid);
        let r = (xyz[0] * xyz[0] + xyz[1] * xyz[1]).sqrt();
        if (r - rho0).abs() < 1.0e-6 {
            notch_surface.push(nid);
        }
        if (r - r_outer).abs() < 1.0e-3 * r_outer {
            outer_arc.push(nid);
        }
        if xyz[1].abs() < 1.0e-9 && xyz[0] >= rho0 - 1.0e-9 {
            ligament.push(nid);
            if (xyz[0] - rho0).abs() < 1.0e-6 {
                front_nodes.push((xyz[2], nid));
            }
        }
    }
    let mut all_elems = Vec::with_capacity(elem_conns.len());
    for (lbl, h8) in elem_conns {
        let _ = m.set_element(lbl, ElementKind::Hex8, h8);
        all_elems.push(lbl);
    }
    front_nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let front_nodes_hex8: Vec<u32> = front_nodes.into_iter().map(|(_, id)| id).collect();

    let _ = m.add_set("all", Set { elements: all_elems, ..Set::default() });
    let _ = m.add_set("all_z", Set { nodes: all_z, ..Set::default() });
    let _ = m.add_set("ligament", Set { nodes: ligament.clone(), ..Set::default() });
    let _ = m.add_set("outer_arc", Set { nodes: outer_arc.clone(), ..Set::default() });
    let _ = m.add_material("Mat", mat);
    let _ = m.add_section(
        "solid",
        Section {
            set: "all".into(),
            material: "Mat".into(),
            kind: SectionKind::Solid {},
            formulation: Formulation {
                integration: Integration::Full,
                hybrid,
                ..Formulation::default()
            },
            reference_point: None,
        },
    );

    (m, front_nodes_hex8, notch_surface, ligament, outer_arc)
}
