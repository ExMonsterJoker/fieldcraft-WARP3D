//! Stage 3B-2 (`BM-06b`) mesh fixture and WARP3D 18.5.0 deck generator.
#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use fem::quadrature::Rule;
use fem::shape::hex20;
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
        .expect("crates/fracture_engine is two levels below workspace root")
        .to_path_buf()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn verify_positive_jacobians(nodes: &[[f64; 3]], elements: &[[u32; 20]]) -> Result<(), String> {
    let pts = Rule::Hex(3).points();
    for (e_idx, conn) in elements.iter().enumerate() {
        let mut xyz = [[0.0_f64; 3]; 20];
        for (a, &nid) in conn.iter().enumerate() {
            xyz[a] = *nodes
                .get((nid as usize).saturating_sub(1))
                .ok_or_else(|| format!("element {} references missing node {nid}", e_idx + 1))?;
        }
        for (gp_idx, pt) in pts.iter().enumerate() {
            let sh = hex20(pt.xi);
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

fn write_gzip_fixture(meshes_dir: &Path, fix: &CrackMeshFixture) -> Result<FixtureEntry, String> {
    let json_bytes = serde_json::to_vec(fix).map_err(|e| format!("serialize {}: {e}", fix.name))?;
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&json_bytes)
        .map_err(|e| format!("gzip write {}: {e}", fix.name))?;
    let gz = enc
        .finish()
        .map_err(|e| format!("gzip finish {}: {e}", fix.name))?;
    let filename = format!("{}.json.gz", fix.name);
    fs::write(meshes_dir.join(&filename), &gz)
        .map_err(|e| format!("write {filename} failed: {e}"))?;
    Ok(FixtureEntry {
        name: fix.name.clone(),
        path: filename,
        sha256: sha256_hex(&gz),
        bytes: Some(gz.len() as u64),
    })
}

fn hex20_from_3x3x3(g: [[[u32; 3]; 3]; 3]) -> [u32; 20] {
    [
        g[0][0][0], g[2][0][0], g[2][2][0], g[0][2][0],
        g[0][0][2], g[2][0][2], g[2][2][2], g[0][2][2],
        g[1][0][0], g[2][1][0], g[1][2][0], g[0][1][0],
        g[1][0][2], g[2][1][2], g[1][2][2], g[0][1][2],
        g[0][0][1], g[2][0][1], g[2][2][1], g[0][2][1],
    ]
}

fn orient_hex20_positive(conn: &mut [u32; 20], points: &[[f64; 3]]) {
    let sh = hex20([0.0, 0.0, 0.0]);
    let mut jac = [[0.0_f64; 3]; 3];
    for (a, &dn) in sh.derivatives().iter().enumerate() {
        let xyz = points[(conn[a] - 1) as usize];
        for k in 0..3 {
            for m in 0..3 {
                jac[k][m] += xyz[k] * dn[m];
            }
        }
    }
    let det_j = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    if det_j < 0.0 {
        conn.swap(1, 3);
        conn.swap(5, 7);
        conn.swap(8, 11);
        conn.swap(9, 10);
        conn.swap(12, 15);
        conn.swap(13, 14);
        conn.swap(17, 19);
    }
}

fn find_hex20_face<F: Fn([f64; 3]) -> bool>(
    conn: &[u32; 20],
    points: &[[f64; 3]],
    pred: F,
) -> Option<u8> {
    const FACES: [[usize; 4]; 6] = [
        [0, 3, 2, 1], // 1: zeta = -1
        [4, 5, 6, 7], // 2: zeta = +1
        [0, 1, 5, 4], // 3: eta = -1
        [1, 2, 6, 5], // 4: xi = +1
        [2, 3, 7, 6], // 5: eta = +1
        [3, 0, 4, 7], // 6: xi = -1
    ];
    for (idx, f) in FACES.iter().enumerate() {
        if f.iter().all(|&c| pred(points[(conn[c] - 1) as usize])) {
            return Some((idx + 1) as u8);
        }
    }
    None
}

fn smooth_graded_1d(start: f64, end: f64, n: usize, w_lin: f64, p: f64) -> Vec<f64> {
    if n == 0 {
        return vec![start];
    }
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let u = (i as f64) / (n as f64);
        let f = w_lin * u + (1.0 - w_lin) * u.powf(p);
        out.push(start + f * (end - start));
    }
    out[0] = start;
    out[n] = end;
    out
}

fn benchmark_ring_radii(r_box: f64) -> Vec<f64> {
    [0.042, 0.094, 0.188, 0.344, 0.583, 0.792]
        .iter()
        .map(|&r| r * r_box)
        .collect()
}

fn build_pipe_axial_surface_crack_fixture() -> Result<CrackMeshFixture, String> {
    let r_i = 100.0_f64;
    let t = 10.0_f64;
    let r_o = r_i + t;
    let a = 5.0_f64;
    let c = 12.5_f64;
    let length = 150.0_f64;
    let height = PI * r_i;

    let r_box = 1.50_f64; // strictly < a^2/c = 2.0 mm
    let xi_out = 2.40_f64;
    let u_box = 17.4_f64;

    let n_rings = 6_usize;
    let n_sectors = 6_usize;
    let n_phi = 8_usize;
    let n_rad = 2_usize;
    let n_trans = 1_usize;
    let n_blend = 1_usize;
    let n_lig = 2_usize;
    let n_far = 4_usize;
    let n_top = 17_usize;

    let n_v = (n_sectors + 2) / 4; // 2
    let n_h = n_sectors - 2 * n_v; // 2
    let k_split = n_phi / 2; // 4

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

    let ring_radii = benchmark_ring_radii(r_box);
    let xi_grid = smooth_graded_1d(r_box, xi_out, n_blend, 1.0, 1.0);
    let lig_frags = smooth_graded_1d(0.0, 1.0, n_lig, 0.45, 1.6);
    let u_far_grid = smooth_graded_1d(u_box, length, n_far, 0.35, 1.8);
    let mut top_frags: Vec<f64> = Vec::with_capacity(n_top + 1);
    for &deg in &[0.85943669_f64, 2.36, 4.86, 8.86, 15.36, 25.36] {
        top_frags.push((deg.to_radians() * r_i - r_box) / (height - r_box));
    }
    for i in 1..=12 {
        let deg = 25.36 + (180.0 - 25.36) * (i as f64) / 12.0;
        top_frags.push((deg.to_radians() * r_i - r_box) / (height - r_box));
    }
    top_frags[0] = 0.0;
    top_frags[n_top] = 1.0;
    let rf_grid: Vec<f64> = (0..=n_rad).map(|i| (i as f64) / (n_rad as f64)).collect();

    // Uniform phi_at so corner stations hit 0, 11.25, 22.5, 33.75, 45, 56.25, 67.5, 78.75, 90 deg
    let phi_at = |slot: usize| -> f64 { 0.5 * PI * (slot as f64) / ((2 * n_phi) as f64) };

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
    let mut bore_elems: Vec<(u32, u8)> = Vec::new();
    let mut far_end_elems: Vec<(u32, u8)> = Vec::new();
    let mut crack_face_interior: BTreeSet<u32> = BTreeSet::new();
    let mut non_front_tips: BTreeSet<u32> = BTreeSet::new();

    let tol = 1e-9 * a.min(t);
    let mut push_elem = |pts: &[[f64; 3]], g: [[[u32; 3]; 3]; 3], is_crack_face: bool| {
        let mut conn = hex20_from_3x3x3(g);
        orient_hex20_positive(&mut conn, pts);
        let eid = (elements.len() + 1) as u32;
        elements.push(conn);
        if is_crack_face
            && let Some(face) = find_hex20_face(&conn, pts, |xyz| xyz[1].abs() <= tol)
        {
            crack_face_elems.push((eid, face));
        }
        if let Some(face) = find_hex20_face(&conn, pts, |xyz| xyz[2].abs() <= tol) {
            bore_elems.push((eid, face));
        }
        if let Some(face) = find_hex20_face(&conn, pts, |xyz| (xyz[0] - length).abs() <= tol) {
            far_end_elems.push((eid, face));
        }
    };

    // 1. Tube elements (mid_frac = 0.50 for EPFM 1/r singularity)
    let mid_frac = 0.50_f64;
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
                push_elem(&points, g, is_cf);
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
            push_elem(&points, g, iv == 0 && base_is_cf[col_idx]);
        }
    }

    // Extrude y in [r_box, height]
    for itop in 0..n_top {
        let f0 = top_frags[itop];
        let f1 = top_frags[itop + 1];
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
            push_elem(&points, g, false);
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
                push_elem(&points, g, false);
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

    let mut sym_crack_plane = Vec::new();
    let mut sym_midplane = Vec::new();
    let mut fix_rigid_z = 1_u32;
    let mut best_d2 = f64::INFINITY;
    for (idx, &xyz) in points.iter().enumerate() {
        let nid = (idx + 1) as u32;
        if (xyz[1].abs() <= tol
            && !crack_face_interior.contains(&nid)
            && !non_front_tips.contains(&nid))
            || xyz[1] >= height - tol
        {
            sym_crack_plane.push(nid);
        }
        if xyz[0].abs() <= tol {
            sym_midplane.push(nid);
        }
        let d2 = (xyz[0] - length).powi(2) + (xyz[1] - height).powi(2) + (xyz[2] - t).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            fix_rigid_z = nid;
        }
    }

    // Roll flat plate into quarter-cylinder: (X, Y, Z) = (x_p, r*sin(y_p/R_i), r*cos(y_p/R_i))
    for xyz in &mut points {
        let theta = xyz[1] / r_i;
        let r = r_i + xyz[2];
        *xyz = [xyz[0], r * theta.sin(), r * theta.cos()];
    }
    verify_positive_jacobians(&points, &elements)?;

    let mut node_sets = BTreeMap::new();
    node_sets.insert("crack_front".to_string(), front_nodes.clone());
    node_sets.insert("sym_crack_plane".to_string(), sym_crack_plane);
    node_sets.insert("sym_midplane".to_string(), sym_midplane);
    node_sets.insert("fix_rigid_z".to_string(), vec![fix_rigid_z]);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("crack_face".to_string(), crack_face_elems);
    face_sets.insert("bore".to_string(), bore_elems);
    face_sets.insert("far_end".to_string(), far_end_elems);

    let mut geometry = BTreeMap::new();
    geometry.insert("r_i".to_string(), r_i);
    geometry.insert("r_o".to_string(), r_o);
    geometry.insert("t".to_string(), t);
    geometry.insert("a".to_string(), a);
    geometry.insert("c".to_string(), c);
    geometry.insert("length".to_string(), length);
    geometry.insert("r_box".to_string(), r_box);

    Ok(CrackMeshFixture {
        schema_version: 1,
        name: "bm06b_pipe_rt10_at05_ac04".to_string(),
        description: "Quarter-symmetry pressurized pipe (R_i/t=10) with internal axial semi-elliptical surface crack (a/t=0.5, a/c=0.4)".to_string(),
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

fn emit_warp3d_ro_curve(s: &mut String, e: f64, sig0: f64, alpha: f64, n: f64, eps_p_max: f64) {
    let n_pts = 60_usize;
    let eps_0 = sig0 / e;
    let s_start = 0.50 * sig0;
    let sig_max = sig0 * (eps_p_max / (alpha * eps_0)).powf(1.0 / n);
    s.push_str("stress-strain curve 1\n");
    for i in 0..=n_pts {
        let sig = if i == 0 {
            s_start
        } else {
            s_start * (sig_max / s_start).powf((i as f64) / (n_pts as f64))
        };
        let ep = if i == 0 {
            0.0
        } else {
            alpha * eps_0 * (sig / sig0).powf(n)
        };
        let eps_tot = sig / e + ep;
        s.push_str(&format!("  {eps_tot:.12e} {sig:.12e}\n"));
    }
    s.push_str(&format!(
        "material steel\n  properties mises e {e:.1} nu 0.3 yld_pt {s_start:.1} curve 1\n"
    ));
}

fn emit_pipe_warp3d_deck(out_dir: &Path, name: &str, fix: &CrackMeshFixture, n_exp: f64) -> Result<(), String> {
    let r_i = fix.geometry["r_i"];
    let r_o = fix.geometry["r_o"];
    let t = fix.geometry["t"];
    let h_ref = 1.063074_f64;
    let p_lr1 = 400.0 * t / (h_ref * r_i); // 37.6267315 MPa
    let dp = 0.05 * p_lr1;
    let dp_cap = dp * (r_i * r_i) / (r_o * r_o - r_i * r_i);
    let n_steps = 22_usize;
    let eval_steps = [1_usize, 8, 12, 16, 18, 20, 22];

    let mut s = format!("structure {name}\n");
    emit_warp3d_ro_curve(&mut s, 200_000.0, 400.0, 1.0, n_exp, 2.0);
    s.push_str(&format!(
        "number of nodes {} elements {}\n",
        fix.nodes.len(),
        fix.elements.len()
    ));
    s.push_str(&format!(
        "elements\n  1-{} type q3disop linear material steel order 2x2x2 bbar\n",
        fix.elements.len()
    ));
    s.push_str("coordinates\n");
    for (i, xyz) in fix.nodes.iter().enumerate() {
        s.push_str(&format!("  {} {:.12e} {:.12e} {:.12e}\n", i + 1, xyz[0], xyz[1], xyz[2]));
    }
    s.push_str("incidences\n");
    for (i, conn) in fix.elements.iter().enumerate() {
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
    for &n in &fix.node_sets["sym_crack_plane"] {
        s.push_str(&format!("  {n} v 0.0\n"));
    }
    for &n in &fix.node_sets["sym_midplane"] {
        s.push_str(&format!("  {n} u 0.0\n"));
    }
    for &n in &fix.node_sets["fix_rigid_z"] {
        s.push_str(&format!("  {n} w 0.0\n"));
    }

    let w_face = |fc_face: u8| -> u8 {
        match fc_face {
            4 => 5,
            5 => 4,
            other => other,
        }
    };
    let mut elem_loads: BTreeMap<u32, Vec<(u8, f64)>> = BTreeMap::new();
    for &(eid, f) in &fix.face_sets["bore"] {
        elem_loads.entry(eid).or_default().push((w_face(f), dp));
    }
    for &(eid, f) in &fix.face_sets["crack_face"] {
        elem_loads.entry(eid).or_default().push((w_face(f), dp));
    }
    for &(eid, f) in &fix.face_sets["far_end"] {
        elem_loads.entry(eid).or_default().push((w_face(f), -dp_cap));
    }
    s.push_str("loading press\n  element loads\n");
    for (eid, faces) in elem_loads {
        s.push_str(&format!("    {eid}"));
        for (wf, p_val) in faces {
            s.push_str(&format!(" face {wf} pressure {p_val:.12e}"));
        }
        s.push('\n');
    }

    s.push_str(&format!("loading test\n  nonlinear\n    step 1-{n_steps} press 1.0\n"));
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 12\n  minimum iterations 1\n  convergence test norm res tol 0.001\n  time step 1.0e6\n  extrapolate on\n  line search on\n  adaptive on\n  bbar stabilization factor 0.0\n  consistent q-matrix on\n");

    let n_corners = fix.front_nodes.len().div_ceil(2);
    for step in 1..=n_steps {
        s.push_str(&format!("compute displacements for loading test step {step}\n"));
        if eval_steps.contains(&step) {
            for c_idx in 0..n_corners {
                let f_idx = 2 * c_idx;
                s.push_str(&format!(
                    "domain p{step}_{c_idx}\n  symmetric\n  normal plane nx 0.0 ny 1.0 nz 0.0\n"
                ));
                if c_idx == 0 {
                    s.push_str("  tangent vector tx 0.0 ty 0.0 tz 1.0\n");
                    s.push_str(&format!(
                        "  front nodes {} {} {} q3disop linear verify\n  function type a\n",
                        fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2]
                    ));
                } else if c_idx + 1 == n_corners {
                    s.push_str(&format!(
                        "  front nodes {} {} {} q3disop linear verify\n  function type c\n",
                        fix.front_nodes[f_idx - 2],
                        fix.front_nodes[f_idx - 1],
                        fix.front_nodes[f_idx]
                    ));
                } else {
                    s.push_str(&format!(
                        "  front nodes {} {} {} {} {} q3disop linear verify\n  function type b\n",
                        fix.front_nodes[f_idx - 2],
                        fix.front_nodes[f_idx - 1],
                        fix.front_nodes[f_idx],
                        fix.front_nodes[f_idx + 1],
                        fix.front_nodes[f_idx + 2]
                    ));
                }
                s.push_str("  q-values automatic rings 1-6\ncompute domain integral\n");
            }
        }
    }
    s.push_str("stop\n");
    fs::write(out_dir.join(format!("{name}.inp")), s).map_err(|e| format!("write {name}.inp: {e}"))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let root = workspace_root();
    let meshes_dir = root.join("crates/fracture_engine/tests/fixtures/meshes");
    let manifest_path = meshes_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path).map_err(|e| format!("read manifest failed: {e}"))?;
    let mut manifest: FixtureManifest =
        serde_json::from_str(&raw).map_err(|e| format!("parse manifest failed: {e}"))?;

    let pipe = build_pipe_axial_surface_crack_fixture()?;
    let entry = write_gzip_fixture(&meshes_dir, &pipe)?;
    let b = entry.bytes.unwrap_or(0);
    println!("wrote {} ({} nodes, {} elems, {} bytes)", entry.path, pipe.nodes.len(), pipe.elements.len(), b);
    if let Some(existing) = manifest.entries.iter_mut().find(|e| e.name == entry.name) {
        *existing = entry;
    } else {
        manifest.entries.push(entry);
    }
    manifest.entries.sort_by(|a, b| a.name.cmp(&b.name));
    let total_bytes: u64 = manifest.entries.iter().filter_map(|e| e.bytes).sum();
    if total_bytes > 26_214_400 {
        return Err(format!("total fixture bytes {total_bytes} exceeds 25 MiB"));
    }
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("manifest serialize failed: {e}"))?;
    fs::write(&manifest_path, format!("{manifest_json}\n").replace("\r\n", "\n"))
        .map_err(|e| format!("manifest write failed: {e}"))?;
    println!("total mesh fixture bytes: {total_bytes} / 26214400");

    if let Some(pos) = args.iter().position(|a| a == "--emit-warp3d-decks") {
        let out_dir = args.get(pos + 1).ok_or("--emit-warp3d-decks requires <dir>")?;
        let out_path = Path::new(out_dir);
        fs::create_dir_all(out_path).map_err(|e| format!("mkdir failed: {e}"))?;
        emit_pipe_warp3d_deck(out_path, "bm06b_pipe_rt10_at05_ac04_n5", &pipe, 5.0)?;
        emit_pipe_warp3d_deck(out_path, "bm06b_pipe_rt10_at05_ac04_n10", &pipe, 10.0)?;
        println!("emitted 2 WARP3D decks to {out_dir}");
    }
    Ok(())
}
