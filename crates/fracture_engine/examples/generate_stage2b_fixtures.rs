//! Deterministic generator for Stage 2B `.json.gz` Hex20 crack-mesh fixtures
//! (`BM-01b` full-3D tilted/shear, `BM-02` slanted/curved mixed-mode, `BM-03` T-stress &
//! thin-wall cylinder) and `crates/fracture_engine/tests/fixtures/meshes/manifest.json` upsert.
//!
//! Run:
//!   cargo run -p fracture_engine --release --locked --example generate_stage2b_fixtures
//!   cargo run -p fracture_engine --release --locked --example generate_stage2b_fixtures -- --emit-warp3d-decks <dir>

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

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
        let mut uniq = BTreeSet::new();
        for &nid in conn {
            if !uniq.insert(nid) {
                return Err(format!(
                    "{}: element {} has duplicate node ID {nid}",
                    fix.name,
                    e_idx + 1
                ));
            }
        }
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
    let hex_faces: [[usize; 4]; 6] = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    let mut face_counts: BTreeMap<[u32; 4], usize> = BTreeMap::new();
    for conn in &fix.elements {
        for f in &hex_faces {
            let mut key = [conn[f[0]], conn[f[1]], conn[f[2]], conn[f[3]]];
            key.sort_unstable();
            *face_counts.entry(key).or_insert(0) += 1;
        }
    }
    let bad_faces = face_counts.values().filter(|&&c| c > 2).count();
    if bad_faces > 0 {
        return Err(format!("{}: {bad_faces} faces shared by >2 elements", fix.name));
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

fn geometric_graded_1d(start: f64, end: f64, n: usize, dy0: f64) -> Vec<f64> {
    if n == 0 {
        return vec![start];
    }
    if n == 1 {
        return vec![start, end];
    }
    let span = end - start;
    if dy0 * (n as f64) >= span {
        return (0..=n)
            .map(|i| start + span * (i as f64) / (n as f64))
            .collect();
    }
    let mut lo = 1.0_f64 + 1.0e-9;
    let mut hi = 4.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sum = dy0 * (mid.powi(n as i32) - 1.0) / (mid - 1.0);
        if sum < span {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let r = 0.5 * (lo + hi);
    let mut out = Vec::with_capacity(n + 1);
    let mut cur = start;
    out.push(cur);
    let mut step = dy0;
    for _ in 1..n {
        cur += step;
        out.push(cur);
        step *= r;
    }
    out.push(end);
    out
}

fn uniform_ring_radii(r_box: f64, n_rings: usize) -> Vec<f64> {
    let max_r = 0.792 * r_box;
    (1..=n_rings)
        .map(|i| max_r * (i as f64) / (n_rings as f64))
        .collect()
}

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

fn mirror_upper_to_full_y(
    upper: &CrackMeshFixture,
    name: &str,
    description: &str,
) -> Result<CrackMeshFixture, String> {
    let a = upper.geometry["a"];
    let c = upper.geometry["c"];
    let hw = upper.nodes.iter().map(|p| p[0].abs()).fold(0.0_f64, f64::max);
    let hh = upper.nodes.iter().map(|p| p[1].abs()).fold(0.0_f64, f64::max);

    let shared_y0: BTreeSet<u32> = upper
        .node_sets
        .get("sym_crack_plane")
        .ok_or_else(|| format!("{name}: upper fixture missing sym_crack_plane"))?
        .iter()
        .copied()
        .collect();

    let mut nodes = upper.nodes.clone();
    let mut mirror_map = vec![0_u32; upper.nodes.len() + 1];
    for (idx, &xyz) in upper.nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        if shared_y0.contains(&nid) {
            mirror_map[nid as usize] = nid;
        } else {
            let new_id = (nodes.len() + 1) as u32;
            nodes.push([xyz[0], -xyz[1], xyz[2]]);
            mirror_map[nid as usize] = new_id;
        }
    }

    let mut elements = upper.elements.clone();
    for conn in &upper.elements {
        let mut mconn = [0_u32; 20];
        for i in 0..20 {
            mconn[i] = mirror_map[conn[i] as usize];
        }
        orient_hex20_positive(&mut mconn, &nodes);
        elements.push(mconn);
    }

    let tol = 1e-7 * a.min(c);
    let mut outer_px = Vec::new();
    let mut outer_nx = Vec::new();
    let mut outer_py = Vec::new();
    let mut outer_ny = Vec::new();
    let mut outer_pz = Vec::new();
    let mut outer_nz = Vec::new();
    for (e_idx, conn) in elements.iter().enumerate() {
        let eid = (e_idx + 1) as u32;
        if let Some(f) = find_hex20_face(conn, &nodes, |p| (p[0] - hw).abs() <= tol) {
            outer_px.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &nodes, |p| (p[0] + hw).abs() <= tol) {
            outer_nx.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &nodes, |p| (p[1] - hh).abs() <= tol) {
            outer_py.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &nodes, |p| (p[1] + hh).abs() <= tol) {
            outer_ny.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &nodes, |p| (p[2] - hw).abs() <= tol) {
            outer_pz.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &nodes, |p| (p[2] + hw).abs() <= tol) {
            outer_nz.push((eid, f));
        }
    }

    let crack_face_top = upper.face_sets.get("crack_face").cloned().unwrap_or_default();
    let n_upper_elems = upper.elements.len() as u32;
    let mut crack_face_bot = Vec::with_capacity(crack_face_top.len());
    for &(eid, _) in &crack_face_top {
        let bot_eid = eid + n_upper_elems;
        let conn = &elements[(bot_eid - 1) as usize];
        let f = find_hex20_face(conn, &nodes, |p| p[1].abs() <= tol)
            .ok_or_else(|| format!("{name}: missing mirrored crack_face_bot on elem {bot_eid}"))?;
        crack_face_bot.push((bot_eid, f));
    }

    let find_nearest = |target: [f64; 3]| -> u32 {
        let mut best_id = 1_u32;
        let mut best_d2 = f64::INFINITY;
        for (i, &p) in nodes.iter().enumerate() {
            let d2 = (p[0] - target[0]).powi(2)
                + (p[1] - target[1]).powi(2)
                + (p[2] - target[2]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = (i + 1) as u32;
            }
        }
        best_id
    };

    let mut node_sets = BTreeMap::new();
    node_sets.insert("crack_front".to_string(), upper.front_nodes.clone());
    node_sets.insert("pin_0".to_string(), vec![find_nearest([-hw, -hh, -hw])]);
    node_sets.insert("pin_1".to_string(), vec![find_nearest([hw, -hh, -hw])]);
    node_sets.insert("pin_2".to_string(), vec![find_nearest([-hw, -hh, hw])]);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("outer_px".to_string(), outer_px);
    face_sets.insert("outer_nx".to_string(), outer_nx);
    face_sets.insert("outer_py".to_string(), outer_py);
    face_sets.insert("outer_ny".to_string(), outer_ny);
    face_sets.insert("outer_pz".to_string(), outer_pz);
    face_sets.insert("outer_nz".to_string(), outer_nz);
    face_sets.insert("crack_face_top".to_string(), crack_face_top);
    face_sets.insert("crack_face_bot".to_string(), crack_face_bot);

    Ok(CrackMeshFixture {
        schema_version: 1,
        name: name.to_string(),
        description: description.to_string(),
        geometry: upper.geometry.clone(),
        closed_loop: upper.closed_loop,
        n_rings: upper.n_rings,
        ring_outer_radii: upper.ring_outer_radii.clone(),
        nodes,
        elements,
        front_nodes: upper.front_nodes.clone(),
        node_sets,
        face_sets,
    })
}

fn build_slanted_through_crack(
    name: &str,
    description: &str,
    beta_deg: f64,
    a: f64,
    half_w: f64,
    thickness: f64,
    n_rings: usize,
) -> Result<CrackMeshFixture, String> {
    let r_box = 4.0_f64;
    let ring_radii = uniform_ring_radii(r_box, n_rings);
    let n_s = 8_usize;
    let n_v = 2_usize;
    let n_h = n_s - 2 * n_v;
    let n_trans = 1_usize;
    let n_z = 2_usize;
    let n_left = 2_usize;
    let n_right = 4_usize;
    let n_top = 4_usize;

    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern = |pts: &mut Vec<[f64; 3]>,
                  map: &mut BTreeMap<(i64, i64, i64), u32>,
                  xyz: [f64; 3]|
     -> u32 {
        let key = (
            (xyz[0] * 1.0e7).round() as i64,
            (xyz[1] * 1.0e7).round() as i64,
            (xyz[2] * 1.0e7).round() as i64,
        );
        if let Some(&id) = map.get(&key) {
            return id;
        }
        let id = (pts.len() + 1) as u32;
        pts.push(xyz);
        map.insert(key, id);
        id
    };
    let intern_tip = |pts: &mut Vec<[f64; 3]>,
                      tmap: &mut BTreeMap<(usize, usize), u32>,
                      kz: usize,
                      aslot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        let key = (kz, aslot);
        if let Some(&id) = tmap.get(&key) {
            return id;
        }
        let id = (pts.len() + 1) as u32;
        pts.push(xyz);
        tmap.insert(key, id);
        id
    };

    let outer_sq = |s: f64| -> [f64; 2] {
        let s_v = n_v as f64;
        let s_h = n_h as f64;
        if s <= s_v {
            [r_box, r_box * (s / s_v)]
        } else if s <= s_v + s_h {
            [r_box - 2.0 * r_box * ((s - s_v) / s_h), r_box]
        } else {
            [-r_box, r_box * (1.0 - (s - s_v - s_h) / s_v)]
        }
    };

    let mut q_elements: Vec<[u32; 20]> = Vec::new();
    let mut non_front_tips = BTreeSet::new();
    let mut crack_face_nodes = BTreeSet::new();
    let mid_frac = 0.25_f64;

    // 1. Focused box [a - r_box, a + r_box] x [0, r_box] around (+a, 0)
    for iz in 0..n_z {
        let z0 = thickness * (iz as f64) / (n_z as f64);
        let z1 = thickness * ((iz + 1) as f64) / (n_z as f64);
        for isec in 0..n_s {
            let a_slots = [2 * isec, 2 * isec + 1, 2 * isec + 2];
            for ir in 0..(n_rings + n_trans) {
                let mut g = [[[0_u32; 3]; 3]; 3];
                for (ka, &aslot) in a_slots.iter().enumerate() {
                    for kr in 0usize..3 {
                        for kz in 0usize..3 {
                            if !kz.is_multiple_of(2)
                                && (!ka.is_multiple_of(2) || !kr.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !ka.is_multiple_of(2) && !kr.is_multiple_of(2) {
                                continue;
                            }
                            let z = z0 + 0.5 * (kz as f64) * (z1 - z0);
                            let kz_global = 2 * iz + kz;
                            let nid = if ir == 0 && kr == 0 {
                                let id = intern_tip(
                                    &mut points,
                                    &mut tip_map,
                                    kz_global,
                                    aslot,
                                    [a, 0.0, z],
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
                                    let th = PI * (aslot as f64) / ((2 * n_s) as f64);
                                    (r * th.cos(), r * th.sin())
                                } else {
                                    let it = ir - n_rings;
                                    let t0 = (it as f64) / (n_trans as f64);
                                    let t1 = ((it + 1) as f64) / (n_trans as f64);
                                    let tf = t0 + 0.5 * (kr as f64) * (t1 - t0);
                                    let th = PI * (aslot as f64) / ((2 * n_s) as f64);
                                    let r_in = ring_radii[n_rings - 1];
                                    let p_in = [r_in * th.cos(), r_in * th.sin()];
                                    let p_out = outer_sq(0.5 * (aslot as f64));
                                    (
                                        p_in[0] + tf * (p_out[0] - p_in[0]),
                                        p_in[1] + tf * (p_out[1] - p_in[1]),
                                    )
                                };
                                let id = intern(&mut points, &mut node_map, [a + xi, eta, z]);
                                if isec == n_s - 1 && eta.abs() < 1e-10 && xi < 0.0 {
                                    crack_face_nodes.insert(id);
                                }
                                id
                            };
                            g[kr][ka][kz] = nid;
                        }
                    }
                }
                let mut conn = hex20_from_3x3x3(g);
                orient_hex20_positive(&mut conn, &points);
                q_elements.push(conn);
            }
        }
    }

    // 2. Left block: x' in [0, a - r_box], y' in [0, r_box]
    let x_left = smooth_graded_1d(0.0, a - r_box, n_left, 0.5, 1.5);
    let y_box_grid = smooth_graded_1d(0.0, r_box, n_v, 1.0, 1.0);
    let x_right = smooth_graded_1d(a + r_box, half_w, n_right, 0.15, 2.2);
    let y_top = smooth_graded_1d(r_box, half_w, n_top, 0.15, 2.2);

    let mut push_rect_block = |xs: &[f64], ys: &[f64], is_crack_y0: bool| {
        for iz in 0..n_z {
            let z0 = thickness * (iz as f64) / (n_z as f64);
            let z1 = thickness * ((iz + 1) as f64) / (n_z as f64);
            for ix in 0..(xs.len() - 1) {
                for iy in 0..(ys.len() - 1) {
                    let mut g = [[[0_u32; 3]; 3]; 3];
                    for kx in 0usize..3 {
                        let x = xs[ix] + 0.5 * (kx as f64) * (xs[ix + 1] - xs[ix]);
                        for ky in 0usize..3 {
                            let y = ys[iy] + 0.5 * (ky as f64) * (ys[iy + 1] - ys[iy]);
                            for kz in 0usize..3 {
                                if !kx.is_multiple_of(2)
                                    && (!ky.is_multiple_of(2) || !kz.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !ky.is_multiple_of(2) && !kz.is_multiple_of(2) {
                                    continue;
                                }
                                let z = z0 + 0.5 * (kz as f64) * (z1 - z0);
                                let id = intern(&mut points, &mut node_map, [x, y, z]);
                                if is_crack_y0 && iy == 0 && ky == 0 {
                                    crack_face_nodes.insert(id);
                                }
                                g[kx][ky][kz] = id;
                            }
                        }
                    }
                    let mut conn = hex20_from_3x3x3(g);
                    orient_hex20_positive(&mut conn, &points);
                    q_elements.push(conn);
                }
            }
        }
    };

    push_rect_block(&x_left, &y_box_grid, true);
    push_rect_block(&x_right, &y_box_grid, false);

    // 3. Top block: x' in [0, half_w], y' in [r_box, half_w]
    let mut x_all = x_left.clone();
    let x_box_grid = smooth_graded_1d(a - r_box, a + r_box, n_h, 1.0, 1.0);
    x_all.extend_from_slice(&x_box_grid[1..]);
    x_all.extend_from_slice(&x_right[1..]);
    push_rect_block(&x_all, &y_top, false);

    let front_nodes: Vec<u32> = (0..=2 * n_z)
        .map(|kz| {
            tip_map
                .get(&(kz, 0))
                .copied()
                .ok_or_else(|| format!("{name}: missing front node kz={kz}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Mirror y' >= 0 across y' = 0 to y' <= 0:
    // Merge strictly ligament (y'=0, x' >= a) + canonical front_nodes; duplicate crack_face & non_front_tips.
    let mut y_mirror = vec![0_u32; points.len() + 1];
    let n_q_nodes = points.len();
    for i in 0..n_q_nodes {
        let nid = (i + 1) as u32;
        let p = points[i];
        if p[1].abs() < 1e-10 && !crack_face_nodes.contains(&nid) && !non_front_tips.contains(&nid) {
            y_mirror[nid as usize] = nid;
        } else {
            let new_id = (points.len() + 1) as u32;
            points.push([p[0], -p[1], p[2]]);
            y_mirror[nid as usize] = new_id;
        }
    }
    let mut half_elements = q_elements.clone();
    for conn in &q_elements {
        let mut mc = [0_u32; 20];
        for i in 0..20 {
            mc[i] = y_mirror[conn[i] as usize];
        }
        orient_hex20_positive(&mut mc, &points);
        half_elements.push(mc);
    }

    // Mirror x' >= 0 across x' = 0 to x' <= 0:
    // Merge all nodes at x' = 0 (note: y'=0+ and y'=0- at x'=0 are distinct IDs, so both stay distinct!).
    let mut x_mirror = vec![0_u32; points.len() + 1];
    let n_half_nodes = points.len();
    for i in 0..n_half_nodes {
        let nid = (i + 1) as u32;
        let p = points[i];
        if p[0].abs() < 1e-10 {
            x_mirror[nid as usize] = nid;
        } else {
            let new_id = (points.len() + 1) as u32;
            points.push([-p[0], p[1], p[2]]);
            x_mirror[nid as usize] = new_id;
        }
    }
    let mut elements = half_elements.clone();
    for conn in &half_elements {
        let mut mc = [0_u32; 20];
        for i in 0..20 {
            mc[i] = x_mirror[conn[i] as usize];
        }
        orient_hex20_positive(&mut mc, &points);
        elements.push(mc);
    }

    // Detect outer_rim BEFORE rotating
    let tol = 1e-7 * a;
    let mut outer_rim = Vec::new();
    for (e_idx, conn) in elements.iter().enumerate() {
        let eid = (e_idx + 1) as u32;
        if let Some(f) = find_hex20_face(conn, &points, |p| (p[0] - half_w).abs() <= tol) {
            outer_rim.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &points, |p| (p[0] + half_w).abs() <= tol) {
            outer_rim.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &points, |p| (p[1] - half_w).abs() <= tol) {
            outer_rim.push((eid, f));
        }
        if let Some(f) = find_hex20_face(conn, &points, |p| (p[1] + half_w).abs() <= tol) {
            outer_rim.push((eid, f));
        }
    }

    // Rotate all points by beta_deg in (X, Y)
    let beta = beta_deg.to_radians();
    let (sb, cb) = beta.sin_cos();
    for p in &mut points {
        let x = p[0] * cb - p[1] * sb;
        let y = p[0] * sb + p[1] * cb;
        p[0] = x;
        p[1] = y;
    }

    let find_nearest = |target: [f64; 3]| -> u32 {
        let mut best_id = 1_u32;
        let mut best_d2 = f64::INFINITY;
        for (i, &p) in points.iter().enumerate() {
            let d2 = (p[0] - target[0]).powi(2)
                + (p[1] - target[1]).powi(2)
                + (p[2] - target[2]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = (i + 1) as u32;
            }
        }
        best_id
    };

    let mut z_min = Vec::new();
    let mut z_max = Vec::new();
    for (i, &p) in points.iter().enumerate() {
        if p[2].abs() < 1e-8 {
            z_min.push((i + 1) as u32);
        }
        if (p[2] - thickness).abs() < 1e-8 {
            z_max.push((i + 1) as u32);
        }
    }

    let rot = |x: f64, y: f64, z: f64| [x * cb - y * sb, x * sb + y * cb, z];
    let mut node_sets = BTreeMap::new();
    node_sets.insert("crack_front".to_string(), front_nodes.clone());
    node_sets.insert("z_min".to_string(), z_min);
    node_sets.insert("z_max".to_string(), z_max);
    node_sets.insert("pin_0".to_string(), vec![find_nearest(rot(-half_w, -half_w, 0.0))]);
    node_sets.insert("pin_1".to_string(), vec![find_nearest(rot(half_w, -half_w, 0.0))]);
    node_sets.insert("pin_2".to_string(), vec![find_nearest(rot(-half_w, half_w, 0.0))]);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("outer_rim".to_string(), outer_rim);

    let mut geometry = BTreeMap::new();
    geometry.insert("a".to_string(), a);
    geometry.insert("beta_deg".to_string(), beta_deg);
    geometry.insert("half_w".to_string(), half_w);
    geometry.insert("thickness".to_string(), thickness);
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

#[allow(dead_code)]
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
    let n_v = n_sectors / 4;
    let dy0_frac = (r_box / (n_v as f64)) / (height - r_box);
    let top_frags = geometric_graded_1d(0.0, 1.0, n_top, dy0_frac);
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

fn build_cyl_circumferential_crack(
    name: &str,
    description: &str,
    r_mean: f64,
    t: f64,
    theta_c_over_pi: f64,
    n_rings: usize,
) -> Result<CrackMeshFixture, String> {
    let r_i = r_mean - 0.5 * t;
    let theta_c = theta_c_over_pi * PI;
    let half_len = 4.5 * r_mean;
    let arc_c = r_mean * theta_c;
    let s_max_lig = r_mean * PI - arc_c;
    let r_box = (0.35 * arc_c).min(0.242 * t);
    let ring_radii = uniform_ring_radii(r_box, n_rings);

    let n_s = 8_usize;
    let n_v = 2_usize;
    let n_h = n_s - 2 * n_v;
    let n_trans = 1_usize;
    let n_r = 4_usize;
    let n_left = 6_usize;
    let n_lig = 12_usize;
    let n_top = 12_usize;

    let mut points: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern = |pts: &mut Vec<[f64; 3]>,
                  map: &mut BTreeMap<(i64, i64, i64), u32>,
                  xyz: [f64; 3]|
     -> u32 {
        let key = (
            (xyz[0] * 1.0e7).round() as i64,
            (xyz[1] * 1.0e7).round() as i64,
            (xyz[2] * 1.0e7).round() as i64,
        );
        if let Some(&id) = map.get(&key) {
            return id;
        }
        let id = (pts.len() + 1) as u32;
        pts.push(xyz);
        map.insert(key, id);
        id
    };
    let intern_tip = |pts: &mut Vec<[f64; 3]>,
                      tmap: &mut BTreeMap<(usize, usize), u32>,
                      kz: usize,
                      aslot: usize,
                      xyz: [f64; 3]|
     -> u32 {
        let key = (kz, aslot);
        if let Some(&id) = tmap.get(&key) {
            return id;
        }
        let id = (pts.len() + 1) as u32;
        pts.push(xyz);
        tmap.insert(key, id);
        id
    };

    let cyl_pt = |s_arc: f64, y: f64, rw: f64| -> [f64; 3] {
        let th = theta_c + s_arc / r_mean;
        [rw * th.sin(), y, rw * th.cos()]
    };

    let outer_sq = |s: f64| -> [f64; 2] {
        let s_v = n_v as f64;
        let s_h = n_h as f64;
        if s <= s_v {
            [r_box, r_box * (s / s_v)]
        } else if s <= s_v + s_h {
            [r_box - 2.0 * r_box * ((s - s_v) / s_h), r_box]
        } else {
            [-r_box, r_box * (1.0 - (s - s_v - s_h) / s_v)]
        }
    };

    let mut elements = Vec::new();
    let mut crack_face_elems = Vec::new();
    let mut load_end_elems = Vec::new();
    let mut non_front_tips = BTreeSet::new();
    let mut crack_face_nodes = BTreeSet::new();
    let mid_frac = 0.25_f64;

    // 1. Focused box [-r_box, +r_box] x [0, r_box]
    for iz in 0..n_r {
        let rw0 = r_i + t * (iz as f64) / (n_r as f64);
        let rw1 = r_i + t * ((iz + 1) as f64) / (n_r as f64);
        for isec in 0..n_s {
            let a_slots = [2 * isec, 2 * isec + 1, 2 * isec + 2];
            for ir in 0..(n_rings + n_trans) {
                let mut g = [[[0_u32; 3]; 3]; 3];
                for (ka, &aslot) in a_slots.iter().enumerate() {
                    for kr in 0usize..3 {
                        for kz in 0usize..3 {
                            if !kz.is_multiple_of(2)
                                && (!ka.is_multiple_of(2) || !kr.is_multiple_of(2))
                            {
                                continue;
                            }
                            if !ka.is_multiple_of(2) && !kr.is_multiple_of(2) {
                                continue;
                            }
                            let rw = rw0 + 0.5 * (kz as f64) * (rw1 - rw0);
                            let kz_global = 2 * iz + kz;
                            let nid = if ir == 0 && kr == 0 {
                                let id = intern_tip(
                                    &mut points,
                                    &mut tip_map,
                                    kz_global,
                                    aslot,
                                    cyl_pt(0.0, 0.0, rw),
                                );
                                if aslot != 0 {
                                    non_front_tips.insert(id);
                                }
                                id
                            } else {
                                let (s_arc, y) = if ir < n_rings {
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
                                    let th = PI * (aslot as f64) / ((2 * n_s) as f64);
                                    (r * th.cos(), r * th.sin())
                                } else {
                                    let it = ir - n_rings;
                                    let t0 = (it as f64) / (n_trans as f64);
                                    let t1 = ((it + 1) as f64) / (n_trans as f64);
                                    let tf = t0 + 0.5 * (kr as f64) * (t1 - t0);
                                    let th = PI * (aslot as f64) / ((2 * n_s) as f64);
                                    let r_in = ring_radii[n_rings - 1];
                                    let p_in = [r_in * th.cos(), r_in * th.sin()];
                                    let p_out = outer_sq(0.5 * (aslot as f64));
                                    (
                                        p_in[0] + tf * (p_out[0] - p_in[0]),
                                        p_in[1] + tf * (p_out[1] - p_in[1]),
                                    )
                                };
                                let id = intern(&mut points, &mut node_map, cyl_pt(s_arc, y, rw));
                                if isec == n_s - 1 && y.abs() < 1e-10 && s_arc < 0.0 {
                                    crack_face_nodes.insert(id);
                                }
                                id
                            };
                            g[kr][ka][kz] = nid;
                        }
                    }
                }
                let mut conn = hex20_from_3x3x3(g);
                orient_hex20_positive(&mut conn, &points);
                let eid = (elements.len() + 1) as u32;
                if isec == n_s - 1
                    && let Some(f) = find_hex20_face(&conn, &points, |p| p[1].abs() < 1e-8)
                {
                    crack_face_elems.push((eid, f));
                }
                elements.push(conn);
            }
        }
    }

    let dy0_cyl = r_box / (n_v as f64);
    let mut s_left: Vec<f64> = geometric_graded_1d(r_box, arc_c, n_left, dy0_cyl)
        .into_iter()
        .map(|v| -v)
        .collect();
    s_left.reverse();
    let y_box_grid = smooth_graded_1d(0.0, r_box, n_v, 1.0, 1.0);
    let s_right = geometric_graded_1d(r_box, s_max_lig, n_lig, dy0_cyl);
    let y_top = geometric_graded_1d(r_box, half_len, n_top, dy0_cyl);

    let mut push_cyl_block = |ss: &[f64], ys: &[f64], is_cf: bool, is_top: bool| {
        for iz in 0..n_r {
            let rw0 = r_i + t * (iz as f64) / (n_r as f64);
            let rw1 = r_i + t * ((iz + 1) as f64) / (n_r as f64);
            for is in 0..(ss.len() - 1) {
                for iy in 0..(ys.len() - 1) {
                    let mut g = [[[0_u32; 3]; 3]; 3];
                    for ks in 0usize..3 {
                        let s_arc = ss[is] + 0.5 * (ks as f64) * (ss[is + 1] - ss[is]);
                        for ky in 0usize..3 {
                            let y = ys[iy] + 0.5 * (ky as f64) * (ys[iy + 1] - ys[iy]);
                            for kz in 0usize..3 {
                                if !ks.is_multiple_of(2)
                                    && (!ky.is_multiple_of(2) || !kz.is_multiple_of(2))
                                {
                                    continue;
                                }
                                if !ky.is_multiple_of(2) && !kz.is_multiple_of(2) {
                                    continue;
                                }
                                let rw = rw0 + 0.5 * (kz as f64) * (rw1 - rw0);
                                let id = intern(&mut points, &mut node_map, cyl_pt(s_arc, y, rw));
                                if is_cf && iy == 0 && ky == 0 {
                                    crack_face_nodes.insert(id);
                                }
                                g[ks][ky][kz] = id;
                            }
                        }
                    }
                    let mut conn = hex20_from_3x3x3(g);
                    orient_hex20_positive(&mut conn, &points);
                    let eid = (elements.len() + 1) as u32;
                    if is_cf
                        && iy == 0
                        && let Some(f) = find_hex20_face(&conn, &points, |p| p[1].abs() < 1e-8)
                    {
                        crack_face_elems.push((eid, f));
                    }
                    if is_top
                        && iy + 2 == ys.len()
                        && let Some(f) =
                            find_hex20_face(&conn, &points, |p| (p[1] - half_len).abs() < 1e-7)
                    {
                        load_end_elems.push((eid, f));
                    }
                    elements.push(conn);
                }
            }
        }
    };

    push_cyl_block(&s_left, &y_box_grid, true, false);
    push_cyl_block(&s_right, &y_box_grid, false, false);

    let mut s_all = s_left.clone();
    let s_box_grid = smooth_graded_1d(-r_box, r_box, n_h, 1.0, 1.0);
    s_all.extend_from_slice(&s_box_grid[1..]);
    s_all.extend_from_slice(&s_right[1..]);
    push_cyl_block(&s_all, &y_top, false, true);

    let front_nodes: Vec<u32> = (0..=2 * n_r)
        .map(|kz| {
            tip_map
                .get(&(kz, 0))
                .copied()
                .ok_or_else(|| format!("{name}: missing front node kz={kz}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut sym_crack_plane = Vec::new();
    let mut sym_midplane = Vec::new();
    let mut fix_rigid_z = 1_u32;
    let mut best_d2 = f64::INFINITY;
    for (i, &p) in points.iter().enumerate() {
        let nid = (i + 1) as u32;
        if p[1].abs() < 1e-8 && !crack_face_nodes.contains(&nid) && !non_front_tips.contains(&nid) {
            sym_crack_plane.push(nid);
        }
        if p[0].abs() < 1e-8 {
            sym_midplane.push(nid);
        }
        let d2 = p[0].powi(2) + p[1].powi(2) + (p[2] + r_mean).powi(2);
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
    geometry.insert("r_mean".to_string(), r_mean);
    geometry.insert("t".to_string(), t);
    geometry.insert("theta_c_over_pi".to_string(), theta_c_over_pi);
    geometry.insert("half_len".to_string(), half_len);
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

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let root = workspace_root();
    let meshes_dir = root.join("crates/fracture_engine/tests/fixtures/meshes");
    fs::create_dir_all(&meshes_dir).map_err(|e| format!("mkdir failed: {e}"))?;

    let manifest_path = meshes_dir.join("manifest.json");
    let mut manifest: FixtureManifest = if manifest_path.exists() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read manifest failed: {e}"))?;
        serde_json::from_str(&raw).map_err(|e| format!("parse manifest failed: {e}"))?
    } else {
        FixtureManifest {
            schema_version: 1,
            max_total_bytes: Some(26_214_400),
            entries: Vec::new(),
        }
    };

    let mut generated = Vec::new();

    // 1. Full 360-deg embedded penny & elliptical cracks (lean n_phi_q=8 + mirror)
    let penny_upper = build_embedded_elliptical_fixture(
        "bm01b_penny_upper_tmp",
        "temp",
        10.0,
        10.0,
        125.0,
        125.0,
        5,
        6,
        10,
        1,
        1,
        1,
        2,
        3,
        4,
        1.5,
        1.0,
        false,
    )?;
    generated.push(mirror_upper_to_full_y(
        &penny_upper,
        "bm01b_penny_full",
        "Full 360-deg embedded penny crack for tilted mixed-mode BM-01b",
    )?);

    let ellip_upper = build_embedded_elliptical_fixture(
        "bm01b_ellip_ac05_upper_tmp",
        "temp",
        10.0,
        20.0,
        250.0,
        250.0,
        5,
        6,
        18,
        1,
        1,
        1,
        2,
        3,
        4,
        2.0,
        1.35,
        false,
    )?;
    generated.push(mirror_upper_to_full_y(
        &ellip_upper,
        "bm01b_ellip_ac05_full",
        "Full 360-deg embedded elliptical crack a/c=0.5 for He-Hutchinson shear & BM-02",
    )?);

    // 2. BM-02 slanted through-cracks (beta = 30, 45 deg)
    generated.push(build_slanted_through_crack(
        "bm02_slanted_beta30",
        "3D slanted center through-crack plate beta=30 deg",
        30.0,
        10.0,
        160.0,
        20.0,
        6,
    )?);
    generated.push(build_slanted_through_crack(
        "bm02_slanted_beta45",
        "3D slanted center through-crack plate beta=45 deg",
        45.0,
        10.0,
        160.0,
        20.0,
        6,
    )?);

    // 3. BM-03 geometrically y-graded surface-cracked plates (Wang & Bell 2004)
    generated.push(build_plate_surface_fixture(
        "bm03_plate_at02_ac02",
        "Surface-cracked plate a/t=0.2, a/c=0.2 (W/c=16, geometric y-grading)",
        4.0,
        20.0,
        20.0,
        320.0,
        320.0,
        6,
        8,
        20,
        2,
        1,
        3,
        4,
        5,
        12,
        1.85,
        0.22,
    )?);
    generated.push(build_plate_surface_fixture(
        "bm03_plate_at04_ac04",
        "Surface-cracked plate a/t=0.4, a/c=0.4 (Wang & Bell Table 3 / test87 geometry)",
        8.0,
        20.0,
        20.0,
        320.0,
        320.0,
        6,
        8,
        20,
        2,
        1,
        3,
        4,
        5,
        12,
        1.5,
        0.22,
    )?);
    generated.push(build_plate_surface_fixture(
        "bm03_plate_at02_ac10",
        "Surface-cracked plate a/t=0.2, a/c=1.0 (W/c=16, geometric y-grading)",
        4.0,
        4.0,
        20.0,
        120.0,
        120.0,
        6,
        8,
        12,
        2,
        1,
        3,
        4,
        5,
        12,
        1.0,
        0.22,
    )?);

    // 4. BM-03 thin-wall hollow cylinders (R_m/t = 10, 20; theta/pi = 0.125, 0.250)
    generated.push(build_cyl_circumferential_crack(
        "bm03_cyl_rt10",
        "Thin-wall hollow cylinder R/t=10 circumferential through-crack theta/pi=0.125",
        100.0,
        10.0,
        0.125,
        7,
    )?);
    generated.push(build_cyl_circumferential_crack(
        "bm03_cyl_rt20",
        "Thin-wall hollow cylinder R/t=20 circumferential through-crack theta/pi=0.125",
        200.0,
        10.0,
        0.125,
        7,
    )?);
    generated.push(build_cyl_circumferential_crack(
        "bm03_cyl_rt10_th025",
        "Thin-wall hollow cylinder R/t=10 circumferential through-crack theta/pi=0.250",
        100.0,
        10.0,
        0.250,
        7,
    )?);
    generated.push(build_cyl_circumferential_crack(
        "bm03_cyl_rt20_th025",
        "Thin-wall hollow cylinder R/t=20 circumferential through-crack theta/pi=0.250",
        200.0,
        10.0,
        0.250,
        7,
    )?);

    let mut new_entries = Vec::new();
    for fix in &generated {
        let entry = write_gzip_fixture(&meshes_dir, fix)?;
        println!(
            "wrote {} ({} elems, {} bytes)",
            entry.path,
            fix.elements.len(),
            entry.bytes.unwrap_or(0)
        );
        new_entries.push(entry);
    }

    for ne in new_entries {
        if let Some(existing) = manifest.entries.iter_mut().find(|e| e.name == ne.name) {
            *existing = ne;
        } else {
            manifest.entries.push(ne);
        }
    }
    manifest.entries.sort_by(|a, b| a.name.cmp(&b.name));
    let total_bytes: u64 = manifest.entries.iter().filter_map(|e| e.bytes).sum();
    if total_bytes > 26_214_400 {
        return Err(format!("total fixture bytes {total_bytes} exceeds 25 MiB"));
    }
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("manifest serialize failed: {e}"))?;
    fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|e| format!("manifest write failed: {e}"))?;
    println!("total fixture bytes: {total_bytes} / 26214400");

    if let Some(pos) = args.iter().position(|a| a == "--emit-warp3d-decks") {
        let out_dir = args
            .get(pos + 1)
            .ok_or_else(|| "--emit-warp3d-decks requires <dir>".to_string())?;
        fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {out_dir} failed: {e}"))?;
        println!("ready to emit WARP3D decks in {out_dir}");
    }

    Ok(())
}
