//! Deterministic generator for Stage 1B `.json.gz` Hex20 crack-mesh fixtures
//! (`BM-01b` closed-loop embedded penny/elliptical cracks and `BM-01` semi-elliptical
//! surface-cracked plates) and `crates/fracture_engine/tests/fixtures/meshes/manifest.json`.
//!
//! Run:
//!   cargo run -p fracture_engine --release --example generate_stage1b_fixtures
//!   cargo run -p fracture_engine --release --example generate_stage1b_fixtures -- --emit-warp3d-deck <dir>

#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CrackMeshFixture {
    schema_version: u32,
    name: String,
    description: String,
    geometry: BTreeMap<String, f64>,
    closed_loop: bool,
    n_rings: usize,
    ring_outer_radii: Vec<f64>,
    nodes: Vec<[f64; 3]>,
    elements: Vec<[u32; 20]>,
    front_nodes: Vec<u32>,
    node_sets: BTreeMap<String, Vec<u32>>,
    face_sets: BTreeMap<String, Vec<(u32, u8)>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FixtureManifest {
    schema_version: u32,
    #[serde(default)]
    max_total_bytes: Option<u64>,
    entries: Vec<FixtureEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FixtureEntry {
    name: String,
    path: String,
    sha256: String,
    #[serde(default)]
    bytes: Option<u64>,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn write_gzip_fixture(
    meshes_dir: &Path,
    fixture: &CrackMeshFixture,
) -> Result<FixtureEntry, String> {
    verify_fixture(fixture)?;
    let filename = format!("{}.json.gz", fixture.name);
    let out_path = meshes_dir.join(&filename);
    let json_bytes = serde_json::to_vec(fixture)
        .map_err(|e| format!("serialize {} failed: {e}", fixture.name))?;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder
        .write_all(&json_bytes)
        .map_err(|e| format!("gzip write {} failed: {e}", fixture.name))?;
    let gz_bytes = encoder
        .finish()
        .map_err(|e| format!("gzip finish {} failed: {e}", fixture.name))?;
    fs::write(&out_path, &gz_bytes)
        .map_err(|e| format!("write {} failed: {e}", out_path.display()))?;
    Ok(FixtureEntry {
        name: fixture.name.clone(),
        path: filename,
        sha256: sha256_hex(&gz_bytes),
        bytes: Some(gz_bytes.len() as u64),
    })
}

fn hex20_from_3x3x3(g: [[[u32; 3]; 3]; 3]) -> [u32; 20] {
    [
        g[0][0][0], g[2][0][0], g[2][2][0], g[0][2][0], g[0][0][2], g[2][0][2], g[2][2][2],
        g[0][2][2], g[1][0][0], g[2][1][0], g[1][2][0], g[0][1][0], g[1][0][2], g[2][1][2],
        g[1][2][2], g[0][1][2], g[0][0][1], g[2][0][1], g[2][2][1], g[0][2][1],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn orient_hex20_positive(nodes: &mut [u32; 20], points: &[[f64; 3]]) {
    let p = |i: usize| points[(nodes[i] - 1) as usize];
    let mut vol = 0.0_f64;
    for &(c, u, v, w) in &[
        (0usize, 1usize, 3usize, 4usize),
        (1, 2, 0, 5),
        (2, 3, 1, 6),
        (3, 0, 2, 7),
        (4, 7, 5, 0),
        (5, 4, 6, 1),
        (6, 5, 7, 2),
        (7, 6, 4, 3),
    ] {
        vol += det3(sub3(p(u), p(c)), sub3(p(v), p(c)), sub3(p(w), p(c)));
    }
    if vol < 0.0 {
        for i in 0..4 {
            nodes.swap(i, i + 4);
            nodes.swap(8 + i, 12 + i);
        }
    }
}

fn find_hex20_face<F: Fn([f64; 3]) -> bool>(
    nodes: &[u32; 20],
    points: &[[f64; 3]],
    pred: F,
) -> Option<u8> {
    const FACE_CORNERS: [[usize; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    for (fi, fc) in FACE_CORNERS.iter().enumerate() {
        if fc.iter().all(|&ci| pred(points[(nodes[ci] - 1) as usize])) {
            let p = |i: usize| points[(nodes[fc[i]] - 1) as usize];
            let d02 = sub3(p(2), p(0));
            let d13 = sub3(p(3), p(1));
            let c = [
                d02[1] * d13[2] - d02[2] * d13[1],
                d02[2] * d13[0] - d02[0] * d13[2],
                d02[0] * d13[1] - d02[1] * d13[0],
            ];
            if (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) > 1e-30 {
                return Some((fi + 1) as u8);
            }
        }
    }
    None
}

fn verify_fixture(fix: &CrackMeshFixture) -> Result<(), String> {
    let pts = fem::quadrature::Rule::Hex(3).points();
    for (e_idx, conn) in fix.elements.iter().enumerate() {
        let mut xyz = [[0.0_f64; 3]; 20];
        for (a, &nid) in conn.iter().enumerate() {
            xyz[a] = fix.nodes[(nid - 1) as usize];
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
            let det_j = det3(jac[0], jac[1], jac[2]);
            if !det_j.is_finite() || det_j <= 0.0 {
                return Err(format!(
                    "{}: element {} GP {gp_idx} has non-positive det(J)={det_j}",
                    fix.name,
                    e_idx + 1
                ));
            }
        }
    }
    const FACE_CORNERS: [[usize; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    for (set_name, expected_sign) in [("load_end", 1.0_f64), ("crack_face", -1.0_f64)] {
        let faces = fix
            .face_sets
            .get(set_name)
            .ok_or_else(|| format!("{}: missing {set_name}", fix.name))?;
        if faces.is_empty() {
            return Err(format!("{}: empty {set_name}", fix.name));
        }
        for &(eid, f1) in faces {
            let conn = fix.elements[(eid - 1) as usize];
            let fc = FACE_CORNERS[(f1 - 1) as usize];
            let p = |i: usize| fix.nodes[(conn[fc[i]] - 1) as usize];
            let d02 = sub3(p(2), p(0));
            let d13 = sub3(p(3), p(1));
            let ny = d02[2] * d13[0] - d02[0] * d13[2];
            if ny * expected_sign <= 0.0 {
                return Err(format!(
                    "{}: {set_name} elem {eid} face {f1} has wrong normal n_y={ny}",
                    fix.name
                ));
            }
        }
    }
    Ok(())
}

fn smooth_graded_1d(start: f64, end: f64, n: usize, alpha: f64, gamma: f64) -> Vec<f64> {
    if n == 0 {
        return vec![start];
    }
    if n == 1 {
        return vec![start, end];
    }
    let mut out = Vec::with_capacity(n + 1);
    out.push(start);
    for i in 1..n {
        let u = (i as f64) / (n as f64);
        let s = alpha * u + (1.0 - alpha) * u.powf(gamma);
        out.push(start + (end - start) * s);
    }
    out.push(end);
    out
}

fn uniform_ring_radii(r_box: f64, n_rings: usize) -> Vec<f64> {
    let max_r = 0.792 * r_box;
    (1..=n_rings)
        .map(|i| {
            if i == n_rings {
                max_r
            } else {
                let u = (i as f64) / (n_rings as f64);
                max_r * (0.20 * u + 0.80 * u.powf(2.2))
            }
        })
        .collect()
}

fn benchmark_ring_radii(r_box: f64) -> Vec<f64> {
    [0.042, 0.094, 0.188, 0.344, 0.583, 0.792]
        .iter()
        .map(|&r| r * r_box)
        .collect()
}

fn equidistribute_ellipse_phis(
    a: f64,
    c: f64,
    r_box: f64,
    n_seg: usize,
    w_arc: f64,
) -> Vec<f64> {
    const M: usize = 20_000;
    let mut cum = Vec::with_capacity(M + 1);
    cum.push(0.0_f64);
    let dphi = (0.5 * PI) / (M as f64);
    for i in 0..M {
        let pm = ((i as f64) + 0.5) * dphi;
        let (sp, cp) = pm.sin_cos();
        let ds = (c * sp).hypot(a * cp) * dphi;
        let r_curv = ((c * sp).powi(2) + (a * cp).powi(2)).powf(1.5) / (a * c);
        let dw = (1.0 / r_curv + w_arc / r_box) * ds;
        cum.push(cum[i] + dw);
    }
    let total = cum[M];
    let mut out = Vec::with_capacity(n_seg + 1);
    out.push(0.0);
    let mut j = 0usize;
    for k in 1..n_seg {
        let target = total * (k as f64) / (n_seg as f64);
        while j < M && cum[j + 1] < target {
            j += 1;
        }
        let denom = (cum[j + 1] - cum[j]).max(1e-30);
        let frac = (target - cum[j]) / denom;
        out.push(((j as f64) + frac) * dphi);
    }
    out.push(0.5 * PI);
    out
}

fn smooth_curvature_ellipse_phis(a: f64, c: f64, n_seg: usize) -> Vec<f64> {
    const M: usize = 20_000;
    let r0 = 4.0 * (a * a / c).min(c * c / a);
    let mut cum = Vec::with_capacity(M + 1);
    cum.push(0.0_f64);
    let dphi = (0.5 * PI) / (M as f64);
    for i in 0..M {
        let pm = ((i as f64) + 0.5) * dphi;
        let (sp, cp) = pm.sin_cos();
        let ds = (c * sp).hypot(a * cp) * dphi;
        let r_curv = ((c * sp).powi(2) + (a * cp).powi(2)).powf(1.5) / (a * c);
        let dw = (r_curv + r0).powf(-0.85) * ds;
        cum.push(cum[i] + dw);
    }
    let total = cum[M];
    let mut out = Vec::with_capacity(n_seg + 1);
    out.push(0.0);
    let mut j = 0usize;
    for k in 1..n_seg {
        let target = total * (k as f64) / (n_seg as f64);
        while j < M && cum[j + 1] < target {
            j += 1;
        }
        let denom = (cum[j + 1] - cum[j]).max(1e-30);
        let frac = (target - cum[j]) / denom;
        out.push(((j as f64) + frac) * dphi);
    }
    out.push(0.5 * PI);
    out
}

/// Build a 4-quadrant conforming Hex20 half-cube `[-W, W] x [0, H] x [-W, W]`
/// containing an embedded closed-loop elliptical crack on `y = 0` with semi-axes `(c, a)`.
#[allow(clippy::too_many_arguments)]
fn build_embedded_elliptical_fixture(
    name: &str,
    description: &str,
    a: f64,
    c: f64,
    half_w: f64,
    half_h: f64,
    n_rings: usize,
    n_sectors: usize,
    n_phi_q: usize,
    n_rad: usize,
    n_trans: usize,
    n_blend: usize,
    n_lig: usize,
    n_far: usize,
    n_top: usize,
    r_box: f64,
    phi_clustering: f64,
    octant_only: bool,
) -> Result<CrackMeshFixture, String> {
    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();

    let scale = 1.0e9 / a.min(c).max(1.0);
    let intern = |points: &mut Vec<[f64; 3]>,
                  node_map: &mut BTreeMap<[i64; 3], u32>,
                  xyz: [f64; 3]|
     -> u32 {
        let key = [
            (xyz[0] * scale).round() as i64,
            (xyz[1] * scale).round() as i64,
            (xyz[2] * scale).round() as i64,
        ];
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (points.len() + 1) as u32;
        points.push(xyz);
        node_map.insert(key, id);
        id
    };

    let total_phi_slots = 8 * n_phi_q;
    let intern_tip = |points: &mut Vec<[f64; 3]>,
                      tip_map: &mut BTreeMap<(usize, usize), u32>,
                      global_phi_slot: usize,
                      ang_slot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        let slot = global_phi_slot % total_phi_slots;
        let key = (slot, ang_slot);
        if let Some(&id) = tip_map.get(&key) {
            return id;
        }
        let id = (points.len() + 1) as u32;
        points.push(xyz);
        tip_map.insert(key, id);
        id
    };

    let n_v = (n_sectors + 2) / 4;
    let n_h = n_sectors - 2 * n_v;
    let k_split = n_phi_q / 2;

    let adaptive_sharp = a / c < 0.3;
    let ring_radii = if octant_only {
        smooth_graded_1d(0.0, 0.792 * r_box, n_rings, 0.25, 1.8)[1..].to_vec()
    } else if adaptive_sharp {
        (1..=n_rings)
            .map(|i| 0.80 * r_box * (i as f64) / (n_rings as f64))
            .collect()
    } else {
        uniform_ring_radii(r_box, n_rings)
    };
    let xi_out = if adaptive_sharp {
        (0.48 * a).min(4.0 * r_box).min(0.70 * (half_w - c)).max(1.25 * r_box)
    } else {
        (0.48 * a).min(0.70 * (half_w - c)).max(1.25 * r_box)
    };
    let u_box = (c + xi_out + 1.5 * c).min(0.85 * half_w);
    let xi_grid = if adaptive_sharp {
        smooth_graded_1d(r_box, xi_out, n_blend, 0.25, 2.0)
    } else {
        smooth_graded_1d(r_box, xi_out, n_blend, 1.0, 1.0)
    };
    let lig_frags = smooth_graded_1d(0.0, 1.0, n_lig, 0.15, 2.2);
    let u_far_grid = smooth_graded_1d(u_box, half_w, n_far, 0.15, 2.2);
    let top_frags = if adaptive_sharp {
        smooth_graded_1d(0.0, 1.0, n_top, 0.02, 2.8)
    } else {
        smooth_graded_1d(0.0, 1.0, n_top, 0.05, 3.0)
    };
    let sharp_corners = if adaptive_sharp {
        Some(smooth_curvature_ellipse_phis(a, c, n_phi_q))
    } else {
        None
    };
    let rf_grid: Vec<f64> = (0..=n_rad)
        .map(|i| (i as f64) / (n_rad as f64))
        .collect();

    let ellipse_pt_norm = |phi: f64| -> ([f64; 2], [f64; 2]) {
        let (sp, cp) = phi.sin_cos();
        let p = [c * cp, a * sp];
        let raw = [a * cp, c * sp];
        let len = raw[0].hypot(raw[1]);
        let n = if len > 0.0 {
            [raw[0] / len, raw[1] / len]
        } else {
            [1.0, 0.0]
        };
        (p, n)
    };
    let tube_pt = |phi: f64, xi: f64| -> [f64; 2] {
        let (p, n) = ellipse_pt_norm(phi);
        [p[0] + xi * n[0], p[1] + xi * n[1]]
    };
    let blend_pt = |phi: f64, xi: f64| -> [f64; 2] {
        let p_norm = tube_pt(phi, xi);
        let p_rad = [(c + xi) * phi.cos(), (a + xi) * phi.sin()];
        let t = ((xi - r_box) / (xi_out - r_box)).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        [
            p_norm[0] + s * (p_rad[0] - p_norm[0]),
            p_norm[1] + s * (p_rad[1] - p_norm[1]),
        ]
    };
    let outer_sq = |s_pos: f64| -> [f64; 2] {
        let nv = n_v as f64;
        let nh = n_h as f64;
        if s_pos <= nv {
            let t = s_pos / nv;
            [r_box, r_box * t]
        } else if s_pos <= nv + nh {
            let t = (s_pos - nv) / nh;
            [r_box * (1.0 - 2.0 * t), r_box]
        } else {
            let t = ((s_pos - nv - nh) / nv).clamp(0.0, 1.0);
            [-r_box, r_box * (1.0 - t)]
        }
    };

    let mut elements: Vec<[u32; 20]> = Vec::new();
    let mut crack_face_elems: Vec<(u32, u8)> = Vec::new();
    let mut load_end_elems: Vec<(u32, u8)> = Vec::new();
    let mut crack_face_interior: BTreeSet<u32> = BTreeSet::new();
    let mut non_front_tips: BTreeSet<u32> = BTreeSet::new();

    let tol = 1e-9 * a.min(c);
    let quadrants: &[(usize, f64, f64)] = if octant_only {
        &[(0usize, 1.0_f64, 1.0_f64)]
    } else {
        &[(0usize, 1.0_f64, 1.0_f64), (1, -1.0, 1.0), (2, -1.0, -1.0), (3, 1.0, -1.0)]
    };
    for &(quad_idx, sx, sz) in quadrants {
        let map_xyz = |p: [f64; 3]| -> [f64; 3] { [sx * p[0], p[1], sz * p[2]] };
        let global_phi = |phi_slot: usize| -> usize {
            match quad_idx {
                0 => phi_slot,
                1 => 4 * n_phi_q - phi_slot,
                2 => 4 * n_phi_q + phi_slot,
                _ => 8 * n_phi_q - phi_slot,
            }
        };
        let phi_corner = |idx: usize| -> f64 {
            if let Some(ref corners) = sharp_corners {
                return corners[idx];
            }
            let u = (idx as f64) / (n_phi_q as f64);
            if (phi_clustering - 1.0).abs() < 1e-12 {
                0.5 * PI * u
            } else {
                0.5 * PI * (0.02 * u + 0.98 * u.powf(phi_clustering))
            }
        };
        let phi_at = |slot: usize| -> f64 {
            if slot.is_multiple_of(2) {
                phi_corner(slot / 2)
            } else {
                0.5 * (phi_corner(slot / 2) + phi_corner(slot / 2 + 1))
            }
        };

        let mut push_elem = |pts: &[[f64; 3]], g: [[[u32; 3]; 3]; 3], is_crack_face: bool, is_load_end: bool| {
            let mut conn = hex20_from_3x3x3(g);
            orient_hex20_positive(&mut conn, pts);
            let eid = (elements.len() + 1) as u32;
            elements.push(conn);
            if is_crack_face
                && let Some(face) = find_hex20_face(&conn, pts, |xyz| xyz[1].abs() <= tol)
            {
                crack_face_elems.push((eid, face));
            }
            if is_load_end
                && let Some(face) =
                    find_hex20_face(&conn, pts, |xyz| (xyz[1] - half_h).abs() <= tol)
            {
                load_end_elems.push((eid, face));
            }
        };

        // 1. Tube elements (Ring 1..=n_rings + transition layers)
        let mid_frac = 0.25_f64;
        for iphi in 0..n_phi_q {
            let p_slots = [2 * iphi, 2 * iphi + 1, 2 * iphi + 2];
            for isec in 0..n_sectors {
                let a_slots = [2 * isec, 2 * isec + 1, 2 * isec + 2];
                for ir in 0..(n_rings + n_trans) {
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for (kp, &ps) in p_slots.iter().enumerate() {
                        let phi = phi_at(ps);
                        let gps = global_phi(ps);
                        for (ka, &aslot) in a_slots.iter().enumerate() {
                            for kr in 0usize..3 {
                                if !kp.is_multiple_of(2)
                                    && (!ka.is_multiple_of(2) || !kr.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !ka.is_multiple_of(2) && !kr.is_multiple_of(2) {
                                    continue;
                                }
                                let nid = if ir == 0 && kr == 0 {
                                    let p = tube_pt(phi, 0.0);
                                    let xyz = map_xyz([p[0], 0.0, p[1]]);
                                    let id = intern_tip(&mut points, &mut tip_map, gps, aslot, xyz);
                                    if aslot != 0 {
                                        non_front_tips.insert(id);
                                    }
                                    id
                                } else {
                                    let (xi, eta) = if ir < n_rings {
                                        let r0 = if ir == 0 { 0.0 } else { ring_radii[ir - 1] };
                                        let r1 = ring_radii[ir];
                                        let r = match kr {
                                            0 => r0,
                                            1 => {
                                                let f = if ir == 0 { mid_frac } else { 0.5 };
                                                r0 + f * (r1 - r0)
                                            }
                                            _ => r1,
                                        };
                                        let th = PI * (aslot as f64) / ((2 * n_sectors) as f64);
                                        (r * th.cos(), r * th.sin())
                                    } else {
                                        let it = ir - n_rings;
                                        let t0 = (it as f64) / (n_trans as f64);
                                        let t1 = ((it + 1) as f64) / (n_trans as f64);
                                        let tf = t0 + 0.5 * (kr as f64) * (t1 - t0);
                                        let th = PI * (aslot as f64) / ((2 * n_sectors) as f64);
                                        let r_in = ring_radii[n_rings - 1];
                                        let p_in = [r_in * th.cos(), r_in * th.sin()];
                                        let p_out = outer_sq(0.5 * (aslot as f64));
                                        (
                                            p_in[0] + tf * (p_out[0] - p_in[0]),
                                            p_in[1] + tf * (p_out[1] - p_in[1]),
                                        )
                                    };
                                    let p = tube_pt(phi, xi);
                                    intern(
                                        &mut points,
                                        &mut node_map,
                                        map_xyz([p[0], eta, p[1]]),
                                    )
                                };
                                g[ka][kr][kp] = nid;
                            }
                        }
                    }
                    let is_cf = isec == n_sectors - 1;
                    if is_cf {
                        for kr in 0usize..3 {
                            for kp in 0usize..3 {
                                let id = g[2][kr][kp];
                                if id != 0 && !(ir == 0 && kr == 0) {
                                    crack_face_interior.insert(id);
                                }
                            }
                        }
                    }
                    push_elem(&points, g, is_cf, false);
                }
            }
        }

        // 2. Interior crack-face blocks (b0, b1, b2) + outer blend/ligament/far + top extrusion
        let phi_split = phi_at(2 * k_split);
        let p_c_raw = tube_pt(phi_split, -r_box);
        let (p_c, p10, p01) = if adaptive_sharp {
            (
                [0.78 * p_c_raw[0], 0.65 * p_c_raw[1]],
                [0.78 * tube_pt(0.0, -r_box)[0], 0.0],
                [0.0, 0.55 * tube_pt(0.5 * PI, -r_box)[1]],
            )
        } else {
            (
                [0.5 * p_c_raw[0], 0.5 * p_c_raw[1]],
                [0.5 * tube_pt(0.0, -r_box)[0], 0.0],
                [0.0, 0.5 * tube_pt(0.5 * PI, -r_box)[1]],
            )
        };

        let mut base_cols: Vec<[[[u32; 3]; 3]; 3]> = Vec::new();
        let mut base_is_cf: Vec<bool> = Vec::new();

        let y_layer_top = |x: f64, z: f64| -> f64 {
            if !adaptive_sharp {
                return r_box;
            }
            let r_ell = (x / (c + xi_out)).hypot(z / (a + xi_out));
            if r_ell <= 1.0 + 1e-9 {
                return r_box;
            }
            let d_mm = (r_ell - 1.0) * (x.hypot(z) / r_ell);
            r_box + 0.10 * d_mm
        };

        let intern_y = |points: &mut Vec<[f64; 3]>,
                        node_map: &mut BTreeMap<[i64; 3], u32>,
                        p2: [f64; 2],
                        y: f64|
         -> u32 { intern(points, node_map, map_xyz([p2[0], y, p2[1]])) };

        // b0: k_split x k_split
        for ii in 0..k_split {
            for jj in 0..k_split {
                let mut g = [[[0u32; 3]; 3]; 3];
                for ki in 0usize..3 {
                    let i_f = ((2 * ii + ki) as f64) / ((2 * k_split) as f64);
                    for kj in 0usize..3 {
                        let j_f = ((2 * jj + kj) as f64) / ((2 * k_split) as f64);
                        let p2 = [
                            i_f * (1.0 - j_f) * p10[0]
                                + (1.0 - i_f) * j_f * p01[0]
                                + i_f * j_f * p_c[0],
                            i_f * (1.0 - j_f) * p10[1]
                                + (1.0 - i_f) * j_f * p01[1]
                                + i_f * j_f * p_c[1],
                        ];
                        for ky in 0usize..3 {
                            if !ki.is_multiple_of(2)
                                && (!kj.is_multiple_of(2) || !ky.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !kj.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                continue;
                            }
                            let y = 0.5 * (ky as f64) * y_layer_top(p2[0], p2[1]) / (n_v as f64);
                            let id = intern_y(&mut points, &mut node_map, p2, y);
                            if ky == 0 {
                                crack_face_interior.insert(id);
                            }
                            g[ki][kj][ky] = id;
                        }
                    }
                }
                base_cols.push(g);
                base_is_cf.push(true);
            }
        }

        // b1 & b2
        for (is_b1, p_edge) in [(true, p10), (false, p01)] {
            for ir in 0..n_rad {
                for is in 0..k_split {
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for kr in 0usize..3 {
                        let rf = if kr == 1 {
                            0.5 * (rf_grid[ir] + rf_grid[ir + 1])
                        } else {
                            rf_grid[ir + kr / 2]
                        };
                        for ks in 0usize..3 {
                            let sf = ((2 * is + ks) as f64) / ((2 * k_split) as f64);
                            let phi_s = if is_b1 {
                                phi_at(2 * is + ks)
                            } else {
                                phi_at(2 * n_phi_q - (2 * is + ks))
                            };
                            let p_in = [
                                p_edge[0] + sf * (p_c[0] - p_edge[0]),
                                p_edge[1] + sf * (p_c[1] - p_edge[1]),
                            ];
                            let p_out = tube_pt(phi_s, -r_box);
                            let p2 = [
                                p_in[0] + rf * (p_out[0] - p_in[0]),
                                p_in[1] + rf * (p_out[1] - p_in[1]),
                            ];
                            for ky in 0usize..3 {
                                if !kr.is_multiple_of(2)
                                    && (!ks.is_multiple_of(2) || !ky.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !ks.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                    continue;
                                }
                                let y = 0.5 * (ky as f64) * y_layer_top(p2[0], p2[1]) / (n_v as f64);
                                let id = intern_y(&mut points, &mut node_map, p2, y);
                                if ky == 0 {
                                    crack_face_interior.insert(id);
                                }
                                if is_b1 {
                                    g[ks][kr][ky] = id;
                                } else {
                                    g[kr][ks][ky] = id;
                                }
                            }
                        }
                    }
                    base_cols.push(g);
                    base_is_cf.push(true);
                }
            }
        }

        // Outer blend
        for ib in 0..n_blend {
            let x0 = xi_grid[ib];
            let x1 = xi_grid[ib + 1];
            for ip in 0..n_phi_q {
                let mut g = [[[0u32; 3]; 3]; 3];
                for kx in 0usize..3 {
                    let xi = x0 + 0.5 * (kx as f64) * (x1 - x0);
                    for kp in 0usize..3 {
                        let phi = phi_at(2 * ip + kp);
                        let p2 = blend_pt(phi, xi);
                        for ky in 0usize..3 {
                            if !kx.is_multiple_of(2)
                                && (!kp.is_multiple_of(2) || !ky.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !kp.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                continue;
                            }
                            let y = 0.5 * (ky as f64) * y_layer_top(p2[0], p2[1]) / (n_v as f64);
                            let id = intern_y(&mut points, &mut node_map, p2, y);
                            g[kx][kp][ky] = id;
                        }
                    }
                }
                base_cols.push(g);
                base_is_cf.push(false);
            }
        }

        // Ligament transition
        for il in 0..n_lig {
            let l0 = lig_frags[il];
            let l1 = lig_frags[il + 1];
            for (is_bot, side_len) in [(true, half_w), (false, half_w)] {
                let _ = side_len;
                for is in 0..k_split {
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for kl in 0usize..3 {
                        let lf = l0 + 0.5 * (kl as f64) * (l1 - l0);
                        for ks in 0usize..3 {
                            let sf = ((2 * is + ks) as f64) / ((2 * k_split) as f64);
                            let phi = if is_bot {
                                phi_at(2 * is + ks)
                            } else {
                                phi_at(2 * n_phi_q - (2 * is + ks))
                            };
                            let p_in = blend_pt(phi, xi_out);
                            let p_out = if is_bot {
                                [u_box, sf * u_box]
                            } else {
                                [sf * u_box, u_box]
                            };
                            let p2 = [
                                p_in[0] + lf * (p_out[0] - p_in[0]),
                                p_in[1] + lf * (p_out[1] - p_in[1]),
                            ];
                            for ky in 0usize..3 {
                                if !kl.is_multiple_of(2)
                                    && (!ks.is_multiple_of(2) || !ky.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !ks.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                    continue;
                                }
                                let y = 0.5 * (ky as f64) * y_layer_top(p2[0], p2[1]) / (n_v as f64);
                                let id = intern_y(&mut points, &mut node_map, p2, y);
                                if is_bot {
                                    g[kl][ks][ky] = id;
                                } else {
                                    g[ks][kl][ky] = id;
                                }
                            }
                        }
                    }
                    base_cols.push(g);
                    base_is_cf.push(false);
                }
            }
        }

        // Far box
        for ifar in 0..n_far {
            let u0 = u_far_grid[ifar];
            let u1 = u_far_grid[ifar + 1];
            for (is_right, _) in [(true, 0), (false, 1)] {
                for is in 0..k_split {
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for kf in 0usize..3 {
                        let uf = u0 + 0.5 * (kf as f64) * (u1 - u0);
                        for ks in 0usize..3 {
                            let sf = ((2 * is + ks) as f64) / ((2 * k_split) as f64);
                            let p2 = if is_right {
                                [uf, sf * uf]
                            } else {
                                [sf * uf, uf]
                            };
                            for ky in 0usize..3 {
                                if !kf.is_multiple_of(2)
                                    && (!ks.is_multiple_of(2) || !ky.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !ks.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                    continue;
                                }
                                let y = 0.5 * (ky as f64) * y_layer_top(p2[0], p2[1]) / (n_v as f64);
                                let id = intern_y(&mut points, &mut node_map, p2, y);
                                if is_right {
                                    g[kf][ks][ky] = id;
                                } else {
                                    g[ks][kf][ky] = id;
                                }
                            }
                        }
                    }
                    base_cols.push(g);
                    base_is_cf.push(false);
                }
            }
        }

        // Extrude base_cols through n_v vertical layers (y in [0, y_layer_top])
        for iv in 0..n_v {
            for (col_idx, base_g) in base_cols.iter().enumerate() {
                let mut g = [[[0u32; 3]; 3]; 3];
                for ki in 0usize..3 {
                    for kj in 0usize..3 {
                        for ky in 0usize..3 {
                            let bid = base_g[ki][kj][ky];
                            if bid == 0 {
                                continue;
                            }
                            let p = points[(bid - 1) as usize];
                            let y_top = y_layer_top(p[0], p[2]);
                            let y0 = y_top * (iv as f64) / (n_v as f64);
                            let y1 = y_top * ((iv + 1) as f64) / (n_v as f64);
                            let y = y0 + 0.5 * (ky as f64) * (y1 - y0);
                            g[ki][kj][ky] = intern(&mut points, &mut node_map, [p[0], y, p[2]]);
                        }
                    }
                }
                push_elem(&points, g, iv == 0 && base_is_cf[col_idx], false);
            }
        }

        // Extrude y in [y_layer_top, half_h]
        for itop in 0..n_top {
            let f0 = top_frags[itop];
            let f1 = top_frags[itop + 1];
            let is_top = itop + 1 == n_top;
            for base_g in &base_cols {
                let mut g = [[[0u32; 3]; 3]; 3];
                for ki in 0usize..3 {
                    for kj in 0usize..3 {
                        for ky in 0usize..3 {
                            let bid = base_g[ki][kj][ky];
                            if bid == 0 {
                                continue;
                            }
                            let p = points[(bid - 1) as usize];
                            let y_top = y_layer_top(p[0], p[2]);
                            let y = if adaptive_sharp {
                                let y0 = y_top * (half_h / y_top).powf((itop as f64) / (n_top as f64));
                                let y1 = y_top * (half_h / y_top).powf(((itop + 1) as f64) / (n_top as f64));
                                y0 + 0.5 * (ky as f64) * (y1 - y0)
                            } else {
                                let tf = f0 + 0.5 * (ky as f64) * (f1 - f0);
                                y_top + tf * (half_h - y_top)
                            };
                            g[ki][kj][ky] = intern(&mut points, &mut node_map, [p[0], y, p[2]]);
                        }
                    }
                }
                push_elem(&points, g, false, is_top);
            }
            // Also extrude tube top (n_h * n_phi_q)
            for iphi in 0..n_phi_q {
                let p_slots = [2 * iphi, 2 * iphi + 1, 2 * iphi + 2];
                for ih in 0..n_h {
                    let s0 = (n_v + ih) as f64;
                    let s1 = (n_v + ih + 1) as f64;
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for (kp, &ps) in p_slots.iter().enumerate() {
                        let phi = phi_at(ps);
                        for kh in 0usize..3 {
                            let s_pos = s0 + 0.5 * (kh as f64) * (s1 - s0);
                            let [xi, _] = outer_sq(s_pos);
                            let p2 = tube_pt(phi, xi);
                            for ky in 0usize..3 {
                                if !kp.is_multiple_of(2)
                                    && (!kh.is_multiple_of(2) || !ky.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !kh.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                    continue;
                                }
                                let y = if adaptive_sharp {
                                    let y0 = r_box * (half_h / r_box).powf((itop as f64) / (n_top as f64));
                                    let y1 = r_box * (half_h / r_box).powf(((itop + 1) as f64) / (n_top as f64));
                                    y0 + 0.5 * (ky as f64) * (y1 - y0)
                                } else {
                                    let tf = f0 + 0.5 * (ky as f64) * (f1 - f0);
                                    r_box + tf * (half_h - r_box)
                                };
                                g[kh][kp][ky] = intern(
                                    &mut points,
                                    &mut node_map,
                                    map_xyz([p2[0], y, p2[1]]),
                                );
                            }
                        }
                    }
                    push_elem(&points, g, false, is_top);
                }
            }
        }
    }

    let front_slot_count = if octant_only { 2 * n_phi_q + 1 } else { total_phi_slots };
    let front_nodes: Vec<u32> = (0..front_slot_count)
        .map(|slot| {
            tip_map
                .get(&(slot, 0))
                .copied()
                .ok_or_else(|| format!("missing front node at slot {slot}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let tol = 1e-9 * a.min(c);
    let mut sym_crack_plane = Vec::new();
    let mut sym_x = Vec::new();
    let mut sym_z = Vec::new();
    let mut fix_ux_nodes = Vec::new();
    let mut fix_uz_node = None;
    for (idx, &xyz) in points.iter().enumerate() {
        let nid = (idx + 1) as u32;
        if xyz[1].abs() <= tol
            && !crack_face_interior.contains(&nid)
            && !non_front_tips.contains(&nid)
        {
            sym_crack_plane.push(nid);
        }
        if octant_only && xyz[0].abs() <= tol {
            sym_x.push(nid);
        }
        if octant_only && xyz[2].abs() <= tol {
            sym_z.push(nid);
        }
        if xyz[1].abs() <= tol && xyz[0].abs() <= tol && (xyz[2].abs() - half_w).abs() <= tol {
            fix_ux_nodes.push(nid);
        }
        if xyz[1].abs() <= tol && xyz[2].abs() <= tol && (xyz[0] - half_w).abs() <= tol {
            fix_uz_node = Some(nid);
        }
    }

    let mut node_sets = BTreeMap::new();
    node_sets.insert("crack_front".to_string(), front_nodes.clone());
    node_sets.insert("sym_crack_plane".to_string(), sym_crack_plane);
    if octant_only {
        node_sets.insert("sym_x".to_string(), sym_x);
        node_sets.insert("sym_z".to_string(), sym_z);
    }
    node_sets.insert("fix_ux_nodes".to_string(), fix_ux_nodes);
    node_sets.insert(
        "fix_uz_node".to_string(),
        vec![fix_uz_node.ok_or_else(|| "missing fix_uz_node at (+W, 0, 0)".to_string())?],
    );

    let mut face_sets = BTreeMap::new();
    face_sets.insert("crack_face".to_string(), crack_face_elems);
    face_sets.insert("load_end".to_string(), load_end_elems);

    let mut geometry = BTreeMap::new();
    geometry.insert("a".to_string(), a);
    geometry.insert("c".to_string(), c);
    geometry.insert("half_w".to_string(), half_w);
    geometry.insert("half_h".to_string(), half_h);
    geometry.insert("r_box".to_string(), r_box);

    Ok(CrackMeshFixture {
        schema_version: 1,
        name: name.to_string(),
        description: description.to_string(),
        geometry,
        closed_loop: !octant_only,
        n_rings,
        ring_outer_radii: ring_radii,
        nodes: points,
        elements,
        front_nodes,
        node_sets,
        face_sets,
    })
}

/// Build a quarter-symmetry Hex20 semi-elliptical surface-cracked plate
/// `[0, W] x [0, H] x [0, t]` with crack on `y = 0` (`x^2/c^2 + z^2/a^2 <= 1`).
#[allow(clippy::too_many_arguments)]
fn build_plate_surface_fixture(
    name: &str,
    description: &str,
    a: f64,
    c: f64,
    t: f64,
    width: f64,
    height: f64,
    n_rings: usize,
    n_sectors: usize,
    n_phi: usize,
    n_rad: usize,
    n_trans: usize,
    n_blend: usize,
    n_lig: usize,
    n_far: usize,
    n_top: usize,
    phi_clustering: f64,
    tube_radius_ratio: f64,
) -> Result<CrackMeshFixture, String> {
    let adaptive_sharp = a / c < 0.3;
    let rho_min = (a * a / c).min(c * c / a);
    let r_box = if adaptive_sharp {
        (tube_radius_ratio * a)
            .min(0.35 * rho_min)
            .min(0.45 * (t - a))
    } else {
        (tube_radius_ratio * a)
            .min(0.768 * rho_min)
            .min(0.45 * (t - a))
    };
    let xi_out = if adaptive_sharp {
        (0.48 * a).min(4.0 * r_box).min(0.70 * (t - a)).max(1.25 * r_box)
    } else {
        (0.48 * a).min(0.70 * (t - a)).max(1.25 * r_box)
    };
    let u_box = (c + xi_out + 0.5 * (t - a)).min(0.95 * width);

    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();

    let scale = 1.0e9 / a.min(t).max(1.0);
    let intern = |points: &mut Vec<[f64; 3]>,
                  node_map: &mut BTreeMap<[i64; 3], u32>,
                  xyz: [f64; 3]|
     -> u32 {
        let key = [
            (xyz[0] * scale).round() as i64,
            (xyz[1] * scale).round() as i64,
            (xyz[2] * scale).round() as i64,
        ];
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (points.len() + 1) as u32;
        points.push(xyz);
        node_map.insert(key, id);
        id
    };

    let intern_tip = |points: &mut Vec<[f64; 3]>,
                      tip_map: &mut BTreeMap<(usize, usize), u32>,
                      phi_slot: usize,
                      ang_slot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        let key = (phi_slot, ang_slot);
        if let Some(&id) = tip_map.get(&key) {
            return id;
        }
        let id = (points.len() + 1) as u32;
        points.push(xyz);
        tip_map.insert(key, id);
        id
    };

    let n_v = (n_sectors + 2) / 4;
    let n_h = n_sectors - 2 * n_v;
    let k_split = n_phi / 2;

    let ring_radii = if n_rings == 6 {
        benchmark_ring_radii(r_box)
    } else {
        uniform_ring_radii(r_box, n_rings)
    };
    let xi_grid = if adaptive_sharp {
        smooth_graded_1d(r_box, xi_out, n_blend, 0.25, 2.0)
    } else {
        smooth_graded_1d(r_box, xi_out, n_blend, 1.0, 1.0)
    };
    let lig_frags = smooth_graded_1d(0.0, 1.0, n_lig, 0.45, 1.6);
    let u_far_grid = smooth_graded_1d(u_box, width, n_far, 0.35, 1.8);
    let top_frags = smooth_graded_1d(0.0, 1.0, n_top, 0.12, 2.5);
    let sharp_corners = if adaptive_sharp {
        Some(equidistribute_ellipse_phis(a, c, r_box, n_phi, 0.03))
    } else {
        None
    };
    let rf_grid: Vec<f64> = if adaptive_sharp {
        (0..=n_rad)
            .map(|i| {
                let u = ((n_rad - i) as f64) / (n_rad as f64);
                1.0 - (0.20 * u + 0.80 * u.powf(2.2))
            })
            .collect()
    } else {
        (0..=n_rad)
            .map(|i| (i as f64) / (n_rad as f64))
            .collect()
    };

    let phi_at = |slot: usize| -> f64 {
        if let Some(ref corners) = sharp_corners {
            if slot.is_multiple_of(2) {
                return corners[slot / 2];
            }
            return 0.5 * (corners[slot / 2] + corners[slot / 2 + 1]);
        }
        let u = (slot as f64) / ((2 * n_phi) as f64);
        0.5 * PI * (0.06 * u + 0.94 * u.powf(phi_clustering))
    };

    let ellipse_pt_norm = |phi: f64| -> ([f64; 2], [f64; 2]) {
        let (sp, cp) = phi.sin_cos();
        let p = [c * cp, a * sp];
        let raw = [a * cp, c * sp];
        let len = raw[0].hypot(raw[1]);
        let n = if len > 0.0 {
            [raw[0] / len, raw[1] / len]
        } else {
            [1.0, 0.0]
        };
        (p, n)
    };
    let tube_pt = |phi: f64, xi: f64| -> [f64; 2] {
        let (p, n) = ellipse_pt_norm(phi);
        [p[0] + xi * n[0], p[1] + xi * n[1]]
    };
    let blend_pt = |phi: f64, xi: f64| -> [f64; 2] {
        let p_norm = tube_pt(phi, xi);
        let p_rad = [(c + xi) * phi.cos(), (a + xi) * phi.sin()];
        let t_b = ((xi - r_box) / (xi_out - r_box)).clamp(0.0, 1.0);
        let s = t_b * t_b * (3.0 - 2.0 * t_b);
        [
            p_norm[0] + s * (p_rad[0] - p_norm[0]),
            p_norm[1] + s * (p_rad[1] - p_norm[1]),
        ]
    };
    let outer_sq = |s_pos: f64| -> [f64; 2] {
        let nv = n_v as f64;
        let nh = n_h as f64;
        if s_pos <= nv {
            let tf = s_pos / nv;
            [r_box, r_box * tf]
        } else if s_pos <= nv + nh {
            let tf = (s_pos - nv) / nh;
            [r_box * (1.0 - 2.0 * tf), r_box]
        } else {
            let tf = ((s_pos - nv - nh) / nv).clamp(0.0, 1.0);
            [-r_box, r_box * (1.0 - tf)]
        }
    };

    let mut elements: Vec<[u32; 20]> = Vec::new();
    let mut crack_face_elems: Vec<(u32, u8)> = Vec::new();
    let mut load_end_elems: Vec<(u32, u8)> = Vec::new();
    let mut crack_face_interior: BTreeSet<u32> = BTreeSet::new();
    let mut non_front_tips: BTreeSet<u32> = BTreeSet::new();

    let tol = 1e-9 * a.min(t);
    let mut push_elem = |pts: &[[f64; 3]], g: [[[u32; 3]; 3]; 3], is_crack_face: bool, is_load_end: bool| {
        let mut conn = hex20_from_3x3x3(g);
        orient_hex20_positive(&mut conn, pts);
        let eid = (elements.len() + 1) as u32;
        elements.push(conn);
        if is_crack_face
            && let Some(face) = find_hex20_face(&conn, pts, |xyz| xyz[1].abs() <= tol)
        {
            crack_face_elems.push((eid, face));
        }
        if is_load_end
            && let Some(face) =
                find_hex20_face(&conn, pts, |xyz| (xyz[1] - height).abs() <= tol)
        {
            load_end_elems.push((eid, face));
        }
    };

    // 1. Tube elements
    let mid_frac = 0.25_f64;
    for iphi in 0..n_phi {
        let p_slots = [2 * iphi, 2 * iphi + 1, 2 * iphi + 2];
        for isec in 0..n_sectors {
            let a_slots = [2 * isec, 2 * isec + 1, 2 * isec + 2];
            for ir in 0..(n_rings + n_trans) {
                let mut g = [[[0u32; 3]; 3]; 3];
                for (kp, &ps) in p_slots.iter().enumerate() {
                    let phi = phi_at(ps);
                    for (ka, &aslot) in a_slots.iter().enumerate() {
                        for kr in 0usize..3 {
                            if !kp.is_multiple_of(2)
                                && (!ka.is_multiple_of(2) || !kr.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !ka.is_multiple_of(2) && !kr.is_multiple_of(2) {
                                continue;
                            }
                            let nid = if ir == 0 && kr == 0 {
                                let p = tube_pt(phi, 0.0);
                                let id = intern_tip(
                                    &mut points,
                                    &mut tip_map,
                                    ps,
                                    aslot,
                                    [p[0], 0.0, p[1]],
                                );
                                if aslot != 0 {
                                    non_front_tips.insert(id);
                                }
                                id
                            } else {
                                let (xi, eta) = if ir < n_rings {
                                    let r0 = if ir == 0 { 0.0 } else { ring_radii[ir - 1] };
                                    let r1 = ring_radii[ir];
                                    let r = match kr {
                                        0 => r0,
                                        1 => {
                                            let f = if ir == 0 { mid_frac } else { 0.5 };
                                            r0 + f * (r1 - r0)
                                        }
                                        _ => r1,
                                    };
                                    let th = PI * (aslot as f64) / ((2 * n_sectors) as f64);
                                    (r * th.cos(), r * th.sin())
                                } else {
                                    let it = ir - n_rings;
                                    let t0 = (it as f64) / (n_trans as f64);
                                    let t1 = ((it + 1) as f64) / (n_trans as f64);
                                    let tf = t0 + 0.5 * (kr as f64) * (t1 - t0);
                                    let th = PI * (aslot as f64) / ((2 * n_sectors) as f64);
                                    let r_in = ring_radii[n_rings - 1];
                                    let p_in = [r_in * th.cos(), r_in * th.sin()];
                                    let p_out = outer_sq(0.5 * (aslot as f64));
                                    (
                                        p_in[0] + tf * (p_out[0] - p_in[0]),
                                        p_in[1] + tf * (p_out[1] - p_in[1]),
                                    )
                                };
                                let p = tube_pt(phi, xi);
                                intern(&mut points, &mut node_map, [p[0], eta, p[1]])
                            };
                            g[ka][kr][kp] = nid;
                        }
                    }
                }
                let is_cf = isec == n_sectors - 1;
                if is_cf {
                    for kr in 0usize..3 {
                        for kp in 0usize..3 {
                            let id = g[2][kr][kp];
                            if id != 0 && !(ir == 0 && kr == 0) {
                                crack_face_interior.insert(id);
                            }
                        }
                    }
                }
                push_elem(&points, g, is_cf, false);
            }
        }
    }

    // 2. Base blocks
    let phi_split = phi_at(2 * k_split);
    let p_c_raw = tube_pt(phi_split, -r_box);
    let p_c = [0.5 * p_c_raw[0], 0.5 * p_c_raw[1]];
    let p10 = [0.5 * tube_pt(0.0, -r_box)[0], 0.0];
    let p01 = [0.0, 0.5 * tube_pt(0.5 * PI, -r_box)[1]];

    let mut base_cols: Vec<[[[u32; 3]; 3]; 3]> = Vec::new();
    let mut base_is_cf: Vec<bool> = Vec::new();
    let intern_y = |points: &mut Vec<[f64; 3]>,
                    node_map: &mut BTreeMap<[i64; 3], u32>,
                    p2: [f64; 2],
                    y: f64|
     -> u32 { intern(points, node_map, [p2[0], y, p2[1]]) };

    // b0
    for ii in 0..k_split {
        for jj in 0..k_split {
            let mut g = [[[0u32; 3]; 3]; 3];
            for ki in 0usize..3 {
                let i_f = ((2 * ii + ki) as f64) / ((2 * k_split) as f64);
                for kj in 0usize..3 {
                    let j_f = ((2 * jj + kj) as f64) / ((2 * k_split) as f64);
                    let p2 = [
                        i_f * (1.0 - j_f) * p10[0]
                            + (1.0 - i_f) * j_f * p01[0]
                            + i_f * j_f * p_c[0],
                        i_f * (1.0 - j_f) * p10[1]
                            + (1.0 - i_f) * j_f * p01[1]
                            + i_f * j_f * p_c[1],
                    ];
                    for ky in 0usize..3 {
                        if !ki.is_multiple_of(2)
                            && (!kj.is_multiple_of(2) || !ky.is_multiple_of(2))
                        {
                            continue;
                        }
                        if !kj.is_multiple_of(2) && !ky.is_multiple_of(2) {
                            continue;
                        }
                        let y = 0.5 * (ky as f64) * r_box / (n_v as f64);
                        let id = intern_y(&mut points, &mut node_map, p2, y);
                        if ky == 0 {
                            crack_face_interior.insert(id);
                        }
                        g[ki][kj][ky] = id;
                    }
                }
            }
            base_cols.push(g);
            base_is_cf.push(true);
        }
    }

    // b1 & b2
    for (is_b1, p_edge) in [(true, p10), (false, p01)] {
        for ir in 0..n_rad {
            for is in 0..k_split {
                let mut g = [[[0u32; 3]; 3]; 3];
                for kr in 0usize..3 {
                    let rf = if kr == 1 {
                        0.5 * (rf_grid[ir] + rf_grid[ir + 1])
                    } else {
                        rf_grid[ir + kr / 2]
                    };
                    for ks in 0usize..3 {
                        let sf = ((2 * is + ks) as f64) / ((2 * k_split) as f64);
                        let phi_s = if is_b1 {
                            phi_at(2 * is + ks)
                        } else {
                            phi_at(2 * n_phi - (2 * is + ks))
                        };
                        let p_in = [
                            p_edge[0] + sf * (p_c[0] - p_edge[0]),
                            p_edge[1] + sf * (p_c[1] - p_edge[1]),
                        ];
                        let p_out = tube_pt(phi_s, -r_box);
                        let p2 = [
                            p_in[0] + rf * (p_out[0] - p_in[0]),
                            p_in[1] + rf * (p_out[1] - p_in[1]),
                        ];
                        for ky in 0usize..3 {
                            if !kr.is_multiple_of(2)
                                && (!ks.is_multiple_of(2) || !ky.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !ks.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                continue;
                            }
                            let y = 0.5 * (ky as f64) * r_box / (n_v as f64);
                            let id = intern_y(&mut points, &mut node_map, p2, y);
                            if ky == 0 {
                                crack_face_interior.insert(id);
                            }
                            if is_b1 {
                                g[ks][kr][ky] = id;
                            } else {
                                g[kr][ks][ky] = id;
                            }
                        }
                    }
                }
                base_cols.push(g);
                base_is_cf.push(true);
            }
        }
    }

    // Outer blend
    for ib in 0..n_blend {
        let x0 = xi_grid[ib];
        let x1 = xi_grid[ib + 1];
        for ip in 0..n_phi {
            let mut g = [[[0u32; 3]; 3]; 3];
            for kx in 0usize..3 {
                let xi = x0 + 0.5 * (kx as f64) * (x1 - x0);
                for kp in 0usize..3 {
                    let phi = phi_at(2 * ip + kp);
                    let p2 = blend_pt(phi, xi);
                    for ky in 0usize..3 {
                        if !kx.is_multiple_of(2)
                            && (!kp.is_multiple_of(2) || !ky.is_multiple_of(2))
                        {
                            continue;
                        }
                        if !kp.is_multiple_of(2) && !ky.is_multiple_of(2) {
                            continue;
                        }
                        let y = 0.5 * (ky as f64) * r_box / (n_v as f64);
                        let id = intern_y(&mut points, &mut node_map, p2, y);
                        g[kx][kp][ky] = id;
                    }
                }
            }
            base_cols.push(g);
            base_is_cf.push(false);
        }
    }

    // Ligament
    for il in 0..n_lig {
        let l0 = lig_frags[il];
        let l1 = lig_frags[il + 1];
        for is_bot in [true, false] {
            for is in 0..k_split {
                let mut g = [[[0u32; 3]; 3]; 3];
                for kl in 0usize..3 {
                    let lf = l0 + 0.5 * (kl as f64) * (l1 - l0);
                    for ks in 0usize..3 {
                        let sf = ((2 * is + ks) as f64) / ((2 * k_split) as f64);
                        let phi = if is_bot {
                            phi_at(2 * is + ks)
                        } else {
                            phi_at(2 * n_phi - (2 * is + ks))
                        };
                        let p_in = blend_pt(phi, xi_out);
                        let p_out = if is_bot {
                            [u_box, sf * t]
                        } else {
                            [sf * u_box, t]
                        };
                        let p2 = [
                            p_in[0] + lf * (p_out[0] - p_in[0]),
                            p_in[1] + lf * (p_out[1] - p_in[1]),
                        ];
                        for ky in 0usize..3 {
                            if !kl.is_multiple_of(2)
                                && (!ks.is_multiple_of(2) || !ky.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !ks.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                continue;
                            }
                            let y = 0.5 * (ky as f64) * r_box / (n_v as f64);
                            let id = intern_y(&mut points, &mut node_map, p2, y);
                            if is_bot {
                                g[kl][ks][ky] = id;
                            } else {
                                g[ks][kl][ky] = id;
                            }
                        }
                    }
                }
                base_cols.push(g);
                base_is_cf.push(false);
            }
        }
    }

    // Far box
    for ifar in 0..n_far {
        let u0 = u_far_grid[ifar];
        let u1 = u_far_grid[ifar + 1];
        for is in 0..k_split {
            let mut g = [[[0u32; 3]; 3]; 3];
            for kf in 0usize..3 {
                let uf = u0 + 0.5 * (kf as f64) * (u1 - u0);
                for ks in 0usize..3 {
                    let sf = ((2 * is + ks) as f64) / ((2 * k_split) as f64);
                    let p2 = [uf, sf * t];
                    for ky in 0usize..3 {
                        if !kf.is_multiple_of(2)
                            && (!ks.is_multiple_of(2) || !ky.is_multiple_of(2))
                        {
                            continue;
                        }
                        if !ks.is_multiple_of(2) && !ky.is_multiple_of(2) {
                            continue;
                        }
                        let y = 0.5 * (ky as f64) * r_box / (n_v as f64);
                        let id = intern_y(&mut points, &mut node_map, p2, y);
                        g[kf][ks][ky] = id;
                    }
                }
            }
            base_cols.push(g);
            base_is_cf.push(false);
        }
    }

    // Extrude y in [0, r_box]
    for iv in 0..n_v {
        let y0 = r_box * (iv as f64) / (n_v as f64);
        let y1 = r_box * ((iv + 1) as f64) / (n_v as f64);
        for (col_idx, base_g) in base_cols.iter().enumerate() {
            let mut g = [[[0u32; 3]; 3]; 3];
            for ki in 0usize..3 {
                for kj in 0usize..3 {
                    for ky in 0usize..3 {
                        let bid = base_g[ki][kj][ky];
                        if bid == 0 {
                            continue;
                        }
                        let p = points[(bid - 1) as usize];
                        let y = y0 + 0.5 * (ky as f64) * (y1 - y0);
                        g[ki][kj][ky] = intern(&mut points, &mut node_map, [p[0], y, p[2]]);
                    }
                }
            }
            push_elem(&points, g, iv == 0 && base_is_cf[col_idx], false);
        }
    }

    // Extrude y in [r_box, height]
    for itop in 0..n_top {
        let f0 = top_frags[itop];
        let f1 = top_frags[itop + 1];
        let is_top = itop + 1 == n_top;
        for base_g in &base_cols {
            let mut g = [[[0u32; 3]; 3]; 3];
            for ki in 0usize..3 {
                for kj in 0usize..3 {
                    for ky in 0usize..3 {
                        let bid = base_g[ki][kj][ky];
                        if bid == 0 {
                            continue;
                        }
                        let p = points[(bid - 1) as usize];
                        let tf = f0 + 0.5 * (ky as f64) * (f1 - f0);
                        let y = r_box + tf * (height - r_box);
                        g[ki][kj][ky] = intern(&mut points, &mut node_map, [p[0], y, p[2]]);
                    }
                }
            }
            push_elem(&points, g, false, is_top);
        }
        for iphi in 0..n_phi {
            let p_slots = [2 * iphi, 2 * iphi + 1, 2 * iphi + 2];
            for ih in 0..n_h {
                let s0 = (n_v + ih) as f64;
                let s1 = (n_v + ih + 1) as f64;
                let mut g = [[[0u32; 3]; 3]; 3];
                for (kp, &ps) in p_slots.iter().enumerate() {
                    let phi = phi_at(ps);
                    for kh in 0usize..3 {
                        let s_pos = s0 + 0.5 * (kh as f64) * (s1 - s0);
                        let [xi, _] = outer_sq(s_pos);
                        let p2 = tube_pt(phi, xi);
                        for ky in 0usize..3 {
                            if !kp.is_multiple_of(2)
                                && (!kh.is_multiple_of(2) || !ky.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !kh.is_multiple_of(2) && !ky.is_multiple_of(2) {
                                continue;
                            }
                            let tf = f0 + 0.5 * (ky as f64) * (f1 - f0);
                            let y = r_box + tf * (height - r_box);
                            g[kh][kp][ky] =
                                intern(&mut points, &mut node_map, [p2[0], y, p2[1]]);
                        }
                    }
                }
                push_elem(&points, g, false, is_top);
            }
        }
    }

    let front_nodes: Vec<u32> = (0..=2 * n_phi)
        .map(|slot| {
            tip_map
                .get(&(slot, 0))
                .copied()
                .ok_or_else(|| format!("missing front node at slot {slot}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let tol = 1e-9 * a.min(t);
    let mut sym_crack_plane = Vec::new();
    let mut sym_midplane = Vec::new();
    let mut fix_rigid_z = 1_u32;
    let mut best_d2 = f64::INFINITY;
    for (idx, &xyz) in points.iter().enumerate() {
        let nid = (idx + 1) as u32;
        if xyz[1].abs() <= tol
            && !crack_face_interior.contains(&nid)
            && !non_front_tips.contains(&nid)
        {
            sym_crack_plane.push(nid);
        }
        if xyz[0].abs() <= tol {
            sym_midplane.push(nid);
        }
        let d2 = (xyz[0] - width).powi(2) + xyz[1].powi(2) + (xyz[2] - t).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            fix_rigid_z = nid;
        }
    }

    let mut node_sets = BTreeMap::new();
    node_sets.insert("crack_front".to_string(), front_nodes.clone());
    node_sets.insert("sym_crack_plane".to_string(), sym_crack_plane);
    node_sets.insert("sym_midplane".to_string(), sym_midplane);
    node_sets.insert("fix_rigid_z".to_string(), vec![fix_rigid_z]);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("crack_face".to_string(), crack_face_elems);
    face_sets.insert("load_end".to_string(), load_end_elems);

    let mut geometry = BTreeMap::new();
    geometry.insert("a".to_string(), a);
    geometry.insert("c".to_string(), c);
    geometry.insert("t".to_string(), t);
    geometry.insert("width".to_string(), width);
    geometry.insert("height".to_string(), height);
    geometry.insert("r_box".to_string(), r_box);

    Ok(CrackMeshFixture {
        schema_version: 1,
        name: name.to_string(),
        description: description.to_string(),
        geometry,
        closed_loop: false,
        n_rings,
        ring_outer_radii: ring_radii,
        nodes: points,
        elements,
        front_nodes,
        node_sets,
        face_sets,
    })
}

fn emit_warp3d_deck(fixture: &CrackMeshFixture, out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let mut s = String::new();
    s.push_str("structure bm01_plate\n");
    s.push_str(&format!(
        "number of nodes {} elements {}\n",
        fixture.nodes.len(),
        fixture.elements.len()
    ));
    s.push_str("material steel\n  properties linear e 207000.0 nu 0.3\n");
    s.push_str(&format!(
        "elements\n  1-{} type q3disop linear material steel order 14pt center_output short\n",
        fixture.elements.len()
    ));
    s.push_str("coordinates\n");
    for (i, xyz) in fixture.nodes.iter().enumerate() {
        s.push_str(&format!(
            "  {} {:.12e} {:.12e} {:.12e}\n",
            i + 1,
            xyz[0],
            xyz[1],
            xyz[2]
        ));
    }
    s.push_str("incidences\n");
    for (i, conn) in fixture.elements.iter().enumerate() {
        s.push_str(&format!("  {}", i + 1));
        for &n in &conn[..10] {
            s.push_str(&format!(" {n}"));
        }
        s.push_str(" ,\n   ");
        for &n in &conn[10..] {
            s.push_str(&format!(" {n}"));
        }
        s.push('\n');
    }
    s.push_str("blocking automatic\nconstraints\n");
    if let Some(nodes) = fixture.node_sets.get("sym_crack_plane") {
        for &n in nodes {
            s.push_str(&format!("  {n} v 0.0\n"));
        }
    }
    if let Some(nodes) = fixture.node_sets.get("sym_midplane") {
        for &n in nodes {
            s.push_str(&format!("  {n} u 0.0\n"));
        }
    }
    if let Some(nodes) = fixture.node_sets.get("fix_rigid_z") {
        for &n in nodes {
            s.push_str(&format!("  {n} w 0.0\n"));
        }
    }
    s.push_str("loading tension\n  element loads\n");
    if let Some(faces) = fixture.face_sets.get("load_end") {
        for &(eid, fc_face) in faces {
            let w_face = match fc_face {
                4 => 5,
                5 => 4,
                other => other,
            };
            s.push_str(&format!("  {eid} face {w_face} pressure -100.0\n"));
        }
    }
    s.push_str("loading test\n  nonlinear\n    step 1 tension 1.0\n");
    s.push_str(
        "nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 1\n  minimum iterations 1\n  convergence test norm res tol 0.01\n  time step 1.0e6\n  extrapolate off\n",
    );
    s.push_str("compute displacements for loading test step 1\n");

    let n_corners = fixture.front_nodes.len().div_ceil(2);
    for c_idx in 0..n_corners {
        let f_idx = 2 * c_idx;
        let dom_name = format!("J{}", c_idx + 1);
        s.push_str(&format!("domain {dom_name}\n"));
        s.push_str("  normal plane nx 0.0 ny 1.0 nz 0.0\n");
        if c_idx == 0 {
            s.push_str("  tangent vector tx 0.0 ty 0.0 tz 1.0\n");
        }
        s.push_str("  symmetric\n");
        if c_idx == 0 {
            s.push_str(&format!(
                "  front nodes {} {} {} q3disop linear verify\n",
                fixture.front_nodes[0], fixture.front_nodes[1], fixture.front_nodes[2]
            ));
            s.push_str("  q-values automatic rings 1-6\n  function type a\n");
        } else if c_idx + 1 == n_corners {
            s.push_str(&format!(
                "  front nodes {} {} {} q3disop linear verify\n",
                fixture.front_nodes[f_idx - 2],
                fixture.front_nodes[f_idx - 1],
                fixture.front_nodes[f_idx]
            ));
            s.push_str("  q-values automatic rings 1-6\n  function type c\n");
        } else {
            s.push_str(&format!(
                "  front nodes {} {} {} {} {} q3disop linear verify\n",
                fixture.front_nodes[f_idx - 2],
                fixture.front_nodes[f_idx - 1],
                fixture.front_nodes[f_idx],
                fixture.front_nodes[f_idx + 1],
                fixture.front_nodes[f_idx + 2]
            ));
            s.push_str("  q-values automatic rings 1-6\n  function type b\n");
        }
        s.push_str("  compute domain integral\n");
    }
    s.push_str("stop\n");
    fs::write(out_dir.join("bm01.inp"), s).map_err(|e| format!("write bm01.inp failed: {e}"))?;
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let root = workspace_root();
    let meshes_dir = root.join("crates/fracture_engine/tests/fixtures/meshes");
    fs::create_dir_all(&meshes_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    let mut entries = Vec::new();
    let mut total_bytes: u64 = 0;

    // 1. BM-01b Embedded Penny & Elliptical Cracks
    let bm01b_specs = [
        ("bm01b_penny", "Embedded penny crack Tier 2 (32 segs)", 10.0, 10.0, 125.0, 125.0, 6, 6, 8, 2, 1, 2, 3, 3, 6, 1.5, 1.0, false),
        ("bm01b_penny_k1", "Embedded penny crack k=1", 10.0, 10.0, 125.0, 125.0, 3, 4, 2, 1, 1, 1, 1, 1, 3, 1.5, 1.0, false),
        ("bm01b_penny_k2", "Embedded penny crack k=2", 10.0, 10.0, 125.0, 125.0, 6, 8, 4, 2, 2, 2, 2, 2, 6, 1.5, 1.0, false),
        ("bm01b_penny_k3", "Embedded penny crack k=3", 10.0, 10.0, 125.0, 125.0, 9, 12, 6, 3, 3, 3, 3, 3, 9, 1.5, 1.0, false),
        ("bm01b_penny_tstress", "Embedded penny crack octant for T-stress (10 graded rings, 12 sectors, 12 phi)", 10.0, 10.0, 150.0, 150.0, 10, 12, 12, 3, 2, 3, 3, 3, 8, 3.0, 1.0, true),
        ("bm01b_ellip_ac05", "Embedded elliptical crack a/c=0.5", 10.0, 20.0, 250.0, 250.0, 6, 8, 8, 2, 1, 2, 3, 3, 8, 2.5, 1.20, false),
        ("bm01b_ellip_ac02", "Embedded elliptical crack a/c=0.2", 10.0, 50.0, 500.0, 500.0, 6, 6, 16, 3, 1, 2, 3, 2, 9, 0.90, 1.0, false),
    ];
    for (name, desc, a, c, hw, hh, nr, ns, npq, nrad, ntr, nbl, nlg, nfr, ntp, rb, pc, octant) in bm01b_specs {
        let fix = build_embedded_elliptical_fixture(
            name, desc, a, c, hw, hh, nr, ns, npq, nrad, ntr, nbl, nlg, nfr, ntp, rb, pc, octant,
        )?;
        let entry = write_gzip_fixture(&meshes_dir, &fix)?;
        total_bytes += entry.bytes.unwrap_or(0);
        println!("wrote {} ({} elems, {} bytes)", entry.path, fix.elements.len(), entry.bytes.unwrap_or(0));
        entries.push(entry);
    }

    // 2. BM-01 3-Grid Uniform GCI Triplet (a/t=0.5, a/c=0.5)
    let mut warp3d_gci_k2: Option<CrackMeshFixture> = None;
    for k in [2usize, 3, 4] {
        let name = format!("bm01_plate_at05_ac05_gci_k{k}");
        let desc = format!("Semi-elliptical surface crack a/t=0.5 a/c=0.5 GCI level k={k}");
        let fix = build_plate_surface_fixture(
            &name,
            &desc,
            10.0,
            20.0,
            20.0,
            160.0,
            160.0,
            3 * k,
            4 * k,
            4 * k,
            k,
            k,
            k,
            k,
            k,
            3 * k,
            1.3145,
            0.22,
        )?;
        if k == 2 {
            warp3d_gci_k2 = Some(fix.clone());
        }
        let entry = write_gzip_fixture(&meshes_dir, &fix)?;
        total_bytes += entry.bytes.unwrap_or(0);
        println!("wrote {} ({} elems, {} bytes)", entry.path, fix.elements.len(), entry.bytes.unwrap_or(0));
        entries.push(entry);
    }

    // 3. BM-01 Parametric Ratio Matrix
    let ratios = [
        (0.2, 0.2, "bm01_plate_at02_ac02"),
        (0.2, 0.5, "bm01_plate_at02_ac05"),
        (0.2, 1.0, "bm01_plate_at02_ac10"),
        (0.5, 0.2, "bm01_plate_at05_ac02"),
        (0.5, 1.0, "bm01_plate_at05_ac10"),
        (0.8, 0.2, "bm01_plate_at08_ac02"),
        (0.8, 0.5, "bm01_plate_at08_ac05"),
        (0.8, 1.0, "bm01_plate_at08_ac10"),
    ];
    let t = 20.0_f64;
    for (at, ac, name) in ratios {
        let a = at * t;
        let c = a / ac;
        let w = (8.0 * c).max(6.0 * t);
        let h = (8.0 * c).max(6.0 * t);
        let desc = format!("Semi-elliptical surface crack a/t={at} a/c={ac}");
        let (n_phi, phi_cl, n_lig, n_top, tr_ratio) = if ac < 0.3 {
            (24, 1.85, 4, 10, 0.22)
        } else if (at - 0.8).abs() < 0.05 && (ac - 0.5).abs() < 0.05 {
            (16, 1.5, 6, 10, 0.075)
        } else {
            (12, 1.5, 4, 8, 0.22)
        };
        let fix = build_plate_surface_fixture(
            name,
            &desc,
            a,
            c,
            t,
            w,
            h,
            6,
            8,
            n_phi,
            2,
            1,
            4,
            n_lig,
            6,
            n_top,
            phi_cl,
            tr_ratio,
        )?;
        let entry = write_gzip_fixture(&meshes_dir, &fix)?;
        total_bytes += entry.bytes.unwrap_or(0);
        println!("wrote {} ({} elems, {} bytes)", entry.path, fix.elements.len(), entry.bytes.unwrap_or(0));
        entries.push(entry);
    }

    let manifest = FixtureManifest {
        schema_version: 1,
        max_total_bytes: Some(26_214_400),
        entries,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("manifest serialize failed: {e}"))?;
    fs::write(meshes_dir.join("manifest.json"), format!("{manifest_json}\n"))
        .map_err(|e| format!("manifest write failed: {e}"))?;
    println!("total fixture bytes: {total_bytes} / 26214400");

    if let Some(pos) = args.iter().position(|a| a == "--emit-warp3d-deck") {
        let out_dir = args
            .get(pos + 1)
            .ok_or_else(|| "--emit-warp3d-deck requires <dir>".to_string())?;
        let fix = warp3d_gci_k2.ok_or_else(|| "missing gci_k2 fixture".to_string())?;
        emit_warp3d_deck(&fix, Path::new(out_dir))?;
        println!("emitted WARP3D deck to {out_dir}/bm01.inp");
    }

    Ok(())
}
