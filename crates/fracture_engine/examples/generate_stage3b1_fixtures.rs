//! Deterministic generator for Stage 3B-1 `.json.gz` Hex20 crack-mesh fixtures
//! (`bm06_ct_aw050_gci_k{2,3,4}`, `bm06_seb3d_aw050_wb2`, `bm06_seb3d_aw010_wb1`,
//! `bm06a_blunt_notch_ssy`) and WARP3D 18.5.0 decks for `BM-06` and `BM-06a`.
//!
//! Run:
//!   cargo run -p fracture_engine --release --locked --example generate_stage3b1_fixtures
//!   cargo run -p fracture_engine --release --locked --example generate_stage3b1_fixtures -- --emit-warp3d-decks <dir>

#![allow(clippy::needless_range_loop, clippy::too_many_arguments, dead_code)]

use std::collections::BTreeMap;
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

fn verify_positive_jacobians(fix: &CrackMeshFixture) -> Result<(), String> {
    let pts = fem::quadrature::Rule::Hex(3).points();
    for (e_idx, conn) in fix.elements.iter().enumerate() {
        let mut xyz = [[0.0_f64; 3]; 20];
        for (a, &nid) in conn.iter().enumerate() {
            xyz[a] = *fix
                .nodes
                .get((nid as usize).saturating_sub(1))
                .ok_or_else(|| format!("missing node {nid}"))?;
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
                return Err(format!("element {} GP {gp_idx} det(J)={det_j}", e_idx + 1));
            }
        }
    }
    Ok(())
}

fn write_gzip_fixture(meshes_dir: &Path, fix: &CrackMeshFixture) -> Result<FixtureEntry, String> {
    verify_positive_jacobians(fix)?;
    let json = serde_json::to_vec(fix).map_err(|e| format!("serialize {}: {e}", fix.name))?;
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&json).map_err(|e| format!("gzip write: {e}"))?;
    let gz = enc.finish().map_err(|e| format!("gzip finish: {e}"))?;
    let digest = Sha256::digest(&gz);
    let sha256: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let file_name = format!("{}.json.gz", fix.name);
    fs::write(meshes_dir.join(&file_name), &gz).map_err(|e| format!("write {file_name}: {e}"))?;
    Ok(FixtureEntry {
        name: fix.name.clone(),
        path: file_name,
        sha256,
        bytes: Some(gz.len() as u64),
    })
}

fn build_ct_plane_strain_hex20(
    w: f64,
    a_over_w: f64,
    t_ps: f64,
    k_refine: usize,
    name_override: Option<&str>,
) -> CrackMeshFixture {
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
        let f = (it2 as f64) / ((2 * n_theta) as f64);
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
        let th = PI * (it2 as f64) / ((2 * n_theta) as f64);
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

    let n_side = n_theta / 4;
    let n_top = n_theta / 2;
    let mut x_cols: Vec<f64> = Vec::new();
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

    CrackMeshFixture {
        schema_version: 1,
        name: name_override
            .map(str::to_string)
            .unwrap_or_else(|| format!("bm06_ct_aw050_gci_k{k_refine}")),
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
    }
}

fn build_seb_3d_hex20(
    name: &str,
    w: f64,
    half_b: f64,
    half_span: f64,
    a_over_w: f64,
    z_fracs: &[f64],
    n_rings: usize,
) -> CrackMeshFixture {
    let a = a_over_w * w;
    let r_box = 0.40 * a.min(w - a);
    let n_theta = 12_usize;
    let y_max = 1.1 * half_span;
    let nz = z_fracs.len() - 1;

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
    let mut load_pad: Vec<(u32, u8)> = Vec::new();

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
        let th = PI * (it2 as f64) / ((2 * n_theta) as f64);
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

    let mut x_cols: Vec<f64> = (0..=2).map(|i| (a - r_box) * (i as f64) / 2.0).collect();
    let n_x_box_start = x_cols.len() - 1;
    for k in 1..=6 {
        x_cols.push(a - r_box + 2.0 * r_box * (k as f64) / 6.0);
    }
    let n_x_box_end = x_cols.len() - 1;
    let rem_x = w - (a + r_box);
    for i in 1..=6 {
        x_cols.push(a + r_box + rem_x * (i as f64) / 6.0);
    }
    let mut y_rows: Vec<f64> = vec![0.0, r_box / 3.0, 2.0 * r_box / 3.0, r_box];
    let n_y_box_end = 3_usize;
    let dy_span = half_span - r_box;
    for frac in [0.08, 0.22, 0.45, 0.72, 1.0] {
        y_rows.push(r_box + frac * dy_span);
    }
    y_rows.push(y_max);

    let mut front_nodes = Vec::with_capacity(2 * nz + 1);
    for iz in 0..nz {
        let z0 = half_b * z_fracs[iz];
        let z1 = half_b * z_fracs[iz + 1];
        let zm = 0.5 * (z0 + z1);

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
                if ir == 0 {
                    let mut conn = [0_u32; 20];
                    conn[0] = intern_tip(&mut nodes, &mut tip_map, 2 * iz, it2, [p0[0], p0[1], z0]);
                    conn[1] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], z0]);
                    conn[2] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], z0]);
                    conn[3] = intern_tip(&mut nodes, &mut tip_map, 2 * iz, it2 + 2, [p3[0], p3[1], z0]);
                    conn[4] = intern_tip(&mut nodes, &mut tip_map, 2 * iz + 2, it2, [p0[0], p0[1], z1]);
                    conn[5] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], z1]);
                    conn[6] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], z1]);
                    conn[7] = intern_tip(&mut nodes, &mut tip_map, 2 * iz + 2, it2 + 2, [p3[0], p3[1], z1]);
                    conn[8] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], z0]);
                    conn[9] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], z0]);
                    conn[10] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], z0]);
                    conn[11] = intern_tip(&mut nodes, &mut tip_map, 2 * iz, it2 + 1, [m3[0], m3[1], z0]);
                    conn[12] = intern_opt(&mut nodes, &mut node_map, [m0[0], m0[1], z1]);
                    conn[13] = intern_opt(&mut nodes, &mut node_map, [m1[0], m1[1], z1]);
                    conn[14] = intern_opt(&mut nodes, &mut node_map, [m2[0], m2[1], z1]);
                    conn[15] = intern_tip(&mut nodes, &mut tip_map, 2 * iz + 2, it2 + 1, [m3[0], m3[1], z1]);
                    conn[16] = intern_tip(&mut nodes, &mut tip_map, 2 * iz + 1, it2, [p0[0], p0[1], zm]);
                    conn[17] = intern_opt(&mut nodes, &mut node_map, [p1[0], p1[1], zm]);
                    conn[18] = intern_opt(&mut nodes, &mut node_map, [p2[0], p2[1], zm]);
                    conn[19] = intern_tip(&mut nodes, &mut tip_map, 2 * iz + 1, it2 + 2, [p3[0], p3[1], zm]);
                    if it == 0 {
                        if iz == 0 {
                            front_nodes.push(conn[0]);
                        }
                        front_nodes.push(conn[16]);
                        front_nodes.push(conn[4]);
                    }
                    elements.push(conn);
                } else {
                    let c = [p0, p1, p2, p3];
                    let m = [m0, m1, m2, m3];
                    let mut conn = [0_u32; 20];
                    for i in 0..4 {
                        conn[i] = intern_opt(&mut nodes, &mut node_map, [c[i][0], c[i][1], z0]);
                        conn[4 + i] = intern_opt(&mut nodes, &mut node_map, [c[i][0], c[i][1], z1]);
                        conn[8 + i] = intern_opt(&mut nodes, &mut node_map, [m[i][0], m[i][1], z0]);
                        conn[12 + i] = intern_opt(&mut nodes, &mut node_map, [m[i][0], m[i][1], z1]);
                        conn[16 + i] = intern_opt(&mut nodes, &mut node_map, [c[i][0], c[i][1], zm]);
                    }
                    elements.push(conn);
                }
            }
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
                let c = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
                let m = [[xm, y0], [x1, ym], [xm, y1], [x0, ym]];
                let mut conn = [0_u32; 20];
                for i in 0..4 {
                    conn[i] = intern_opt(&mut nodes, &mut node_map, [c[i][0], c[i][1], z0]);
                    conn[4 + i] = intern_opt(&mut nodes, &mut node_map, [c[i][0], c[i][1], z1]);
                    conn[8 + i] = intern_opt(&mut nodes, &mut node_map, [m[i][0], m[i][1], z0]);
                    conn[12 + i] = intern_opt(&mut nodes, &mut node_map, [m[i][0], m[i][1], z1]);
                    conn[16 + i] = intern_opt(&mut nodes, &mut node_map, [c[i][0], c[i][1], zm]);
                }
                elements.push(conn);
                let eid = elements.len() as u32;
                if ix + 2 == x_cols.len() && iy == 0 {
                    load_pad.push((eid, 4));
                }
            }
        }
    }

    let front_set: std::collections::BTreeSet<u32> = front_nodes.iter().copied().collect();
    let mut sym_z0 = Vec::new();
    let mut ligament = Vec::new();
    let mut support_x = Vec::new();
    let mut load_line_x_w: Vec<(f64, u32)> = Vec::new();
    let mut lld_node = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        if xyz[2].abs() < 1e-9 {
            sym_z0.push(nid);
        }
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
    let n_elem_per_z = n_rings * n_theta + (y_rows.len() - 1) * (x_cols.len() - 1) - n_y_box_end * (n_x_box_end - n_x_box_start);
    let mut tip_open_z = Vec::with_capacity(nz + 1);
    for iz in 0..nz {
        let el_idx = iz * n_elem_per_z + (n_theta - 1);
        if iz == 0 {
            tip_open_z.push(elements[el_idx][3]);
        }
        tip_open_z.push(elements[el_idx][7]);
    }

    let mut geometry = BTreeMap::new();
    geometry.insert("w".into(), w);
    geometry.insert("half_b".into(), half_b);
    geometry.insert("half_span".into(), half_span);
    geometry.insert("a".into(), a);
    geometry.insert("r_box".into(), r_box);

    let mut node_sets = BTreeMap::new();
    node_sets.insert("sym_z0".into(), sym_z0);
    node_sets.insert("ligament".into(), ligament);
    node_sets.insert("support_x".into(), support_x);
    node_sets.insert("load_line_x_w".into(), load_line_x_w);
    node_sets.insert("tip_open_z".into(), tip_open_z);
    node_sets.insert("lld_node".into(), lld_node);

    let mut face_sets = BTreeMap::new();
    face_sets.insert("load_pad".into(), load_pad);

    CrackMeshFixture {
        schema_version: 1,
        name: name.into(),
        description: "3D quarter-symmetry plane-sided SE(B) Hex20 mesh".into(),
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
    }
}

fn build_bm06a_blunt_notch_ssy() -> CrackMeshFixture {
    let b0 = 1.0_f64;
    let rho0 = 0.5 * b0;
    let r_outer = 300_000.0 * b0;
    let t_z = 2.0_f64;
    let n_theta = 10_usize;
    let n_rings = 80_usize;
    let dr0 = b0 / 12.0;

    // Solve dr0 * (gamma^n_rings - 1) / (gamma - 1) = r_outer - rho0
    let target = r_outer - rho0;
    let mut lo = 1.05_f64;
    let mut hi = 1.35_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sum = dr0 * (mid.powi(n_rings as i32) - 1.0) / (mid - 1.0);
        if sum < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let gamma = 0.5 * (lo + hi);
    let mut r_edges = Vec::with_capacity(n_rings + 1);
    r_edges.push(rho0);
    let mut cur = rho0;
    let mut dr = dr0;
    for _ in 0..n_rings {
        cur += dr;
        r_edges.push(cur);
        dr *= gamma;
    }
    *r_edges.last_mut().unwrap() = r_outer;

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

    let mut elements: Vec<[u32; 20]> = Vec::with_capacity(n_rings * n_theta);
    for ir in 0..n_rings {
        let (r0, r1) = (r_edges[ir], r_edges[ir + 1]);
        let rm = 0.5 * (r0 + r1);
        for it in 0..n_theta {
            let th0 = PI * (it as f64) / (n_theta as f64);
            let th1 = PI * ((it + 1) as f64) / (n_theta as f64);
            let thm = 0.5 * (th0 + th1);
            let pt = |r: f64, th: f64| [r * th.cos(), r * th.sin()];
            let c = [pt(r0, th0), pt(r1, th0), pt(r1, th1), pt(r0, th1)];
            let m = [pt(rm, th0), pt(r1, thm), pt(rm, th1), pt(r0, thm)];
            let mut conn = [0_u32; 20];
            for i in 0..4 {
                conn[i] = intern([c[i][0], c[i][1], 0.0]);
                conn[4 + i] = intern([c[i][0], c[i][1], t_z]);
                conn[8 + i] = intern([m[i][0], m[i][1], 0.0]);
                conn[12 + i] = intern([m[i][0], m[i][1], t_z]);
                conn[16 + i] = intern([c[i][0], c[i][1], 0.5 * t_z]);
            }
            elements.push(conn);
        }
    }

    let front_nodes = vec![elements[0][0], elements[0][16], elements[0][4]];
    let mut all_z = Vec::with_capacity(nodes.len());
    let mut ligament = Vec::new();
    let mut outer_arc = Vec::new();
    let mut notch_surface = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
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
        }
    }

    let mut geometry = BTreeMap::new();
    geometry.insert("b0".into(), b0);
    geometry.insert("rho0".into(), rho0);
    geometry.insert("r_outer".into(), r_outer);
    geometry.insert("t".into(), t_z);

    let mut node_sets = BTreeMap::new();
    node_sets.insert("all_z".into(), all_z);
    node_sets.insert("ligament".into(), ligament);
    node_sets.insert("outer_arc".into(), outer_arc);
    node_sets.insert("notch_surface".into(), notch_surface);

    CrackMeshFixture {
        schema_version: 1,
        name: "bm06a_blunt_notch_ssy".into(),
        description: "Plane-strain semi-circular blunt-notch SSY Hex20 mesh (rho0=0.5, R=300000)".into(),
        geometry,
        closed_loop: false,
        n_rings,
        ring_outer_radii: r_edges[1..].to_vec(),
        nodes,
        elements,
        front_nodes,
        node_sets,
        face_sets: BTreeMap::new(),
    }
}

fn emit_warp3d_ro_curve_n(
    s: &mut String,
    e: f64,
    sig0: f64,
    alpha: f64,
    n: f64,
    eps_p_max: f64,
    n_pts: usize,
) {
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

fn emit_warp3d_ro_curve(s: &mut String, e: f64, sig0: f64, alpha: f64, n: f64, eps_p_max: f64) {
    emit_warp3d_ro_curve_n(s, e, sig0, alpha, n, eps_p_max, 60);
}

fn emit_warp3d_mesh(s: &mut String, fix: &CrackMeshFixture, elem_line: &str) {
    s.push_str(&format!(
        "number of nodes {} elements {}\n",
        fix.nodes.len(),
        fix.elements.len()
    ));
    s.push_str(&format!("elements\n  1-{} {elem_line}\n", fix.elements.len()));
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
    s.push_str("blocking automatic\n");
}

fn is_seb_roller_pad_elem(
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

fn emit_warp3d_mesh_with_pad(
    s: &mut String,
    fix: &CrackMeshFixture,
    body_line: &str,
    pad_line: &str,
    is_pad: impl Fn(&[u32; 20]) -> bool,
) {
    s.push_str(&format!(
        "number of nodes {} elements {}\n",
        fix.nodes.len(),
        fix.elements.len()
    ));
    s.push_str("elements\n");
    let mut i = 0_usize;
    while i < fix.elements.len() {
        let pad = is_pad(&fix.elements[i]);
        let start = i;
        while i < fix.elements.len() && is_pad(&fix.elements[i]) == pad {
            i += 1;
        }
        let line = if pad { pad_line } else { body_line };
        s.push_str(&format!("  {}-{} {line}\n", start + 1, i));
    }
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
    s.push_str("blocking automatic\n");
}

fn emit_ct_warp3d_deck(out_dir: &Path, name: &str, fix: &CrackMeshFixture, n_exp: f64, p0_full: f64) -> Result<(), String> {
    let t_ps = fix.geometry["t"];
    let p_step = p0_full * (t_ps / 25.0) * 0.1; // 0.1 * P0 per step
    let (n_steps, eval_steps): (usize, &[usize]) = if (n_exp - 10.0).abs() < 0.1 {
        (15, &[2, 4, 6, 8, 10, 12, 14, 15])
    } else {
        (18, &[2, 4, 6, 8, 10, 12, 15, 18])
    };
    let mut s = format!("structure {name}\n");
    emit_warp3d_ro_curve(&mut s, 200_000.0, 400.0, 1.0, n_exp, 2.0);
    emit_warp3d_mesh(&mut s, fix, "type q3disop linear material steel order 2x2x2 bbar center_output short");
    s.push_str("constraints\n");
    for &n in &fix.node_sets["all_z"] {
        s.push_str(&format!("  {n} w 0.0\n"));
    }
    for &n in &fix.node_sets["ligament"] {
        s.push_str(&format!("  {n} v 0.0\n"));
    }
    for &n in &fix.node_sets["pin_x"] {
        s.push_str(&format!("  {n} u 0.0\n"));
    }
    // Load pad nodal forces: uniform traction along +y on load_pad (face 5: nodes 3,2,6,7,10,18,14,19)
    // Using exact 8-node quad consistent nodal weights: corners = -1/12, midsides = +1/3 of face area * mag_y
    let pad_w = 0.20 * fix.geometry["w"];
    let mag_y = p_step / (pad_w * t_ps);
    let mut nodal_fy: BTreeMap<u32, f64> = BTreeMap::new();
    for &(el, _) in &fix.face_sets["load_pad"] {
        let conn = fix.elements[(el as usize) - 1];
        let x0 = fix.nodes[(conn[3] as usize) - 1][0];
        let x1 = fix.nodes[(conn[2] as usize) - 1][0];
        let area = (x1 - x0).abs() * t_ps;
        let f_tot = mag_y * area;
        for &idx in &[3_usize, 2, 6, 7] {
            *nodal_fy.entry(conn[idx]).or_insert(0.0) += -f_tot / 12.0;
        }
        for &idx in &[10_usize, 18, 14, 19] {
            *nodal_fy.entry(conn[idx]).or_insert(0.0) += f_tot / 3.0;
        }
    }
    s.push_str("loading pull\n  nodal loads\n");
    for (nid, fy) in nodal_fy {
        s.push_str(&format!("    {nid} force_y {fy:.12e}\n"));
    }
    s.push_str(&format!("loading test\n  nonlinear\n    step 1-{n_steps} pull 1.0\n"));
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 12\n  minimum iterations 1\n  convergence test norm res tol 0.001\n  time step 1.0e6\n  extrapolate on\n  line search on\n  adaptive on\n  bbar stabilization factor 0.0\n  consistent q-matrix on\n");
    for &step in eval_steps {
        s.push_str(&format!("compute displacements for loading test step {step}\n"));
        s.push_str(&format!(
            "domain d{step}\n  symmetric\n  front nodes {} {} {} q3disop linear verify\n  normal plane nx 0.0 ny 1.0 nz 0.0\n  function type d\n  q-values automatic rings 1-{}\ncompute domain integral\n",
            fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2], fix.n_rings
        ));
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

    let ct_k2 = build_ct_plane_strain_hex20(50.0, 0.50, 2.0, 2, Some("bm06_ct_aw050_gci_k2"));
    let ct_k3 = build_ct_plane_strain_hex20(50.0, 0.50, 2.0, 3, Some("bm06_ct_aw050_gci_k3"));
    let ct_k4 = build_ct_plane_strain_hex20(50.0, 0.50, 2.0, 4, Some("bm06_ct_aw050_gci_k4"));
    let seb3d_deep = build_seb_3d_hex20(
        "bm06_seb3d_aw050_wb2",
        50.0,
        12.5,
        100.0,
        0.50,
        &[0.0, 0.24, 0.46, 0.66, 0.82, 0.93, 1.0],
        6,
    );
    let seb3d_shallow = build_seb_3d_hex20(
        "bm06_seb3d_aw010_wb1",
        50.0,
        25.0,
        100.0,
        0.10,
        &[0.0, 0.18, 0.36, 0.50, 0.62, 0.74, 0.85, 0.94, 1.0],
        6,
    );
    let blunt = build_bm06a_blunt_notch_ssy();

    let fixtures = [&ct_k2, &ct_k3, &ct_k4, &seb3d_deep, &seb3d_shallow, &blunt];
    let mut added_bytes = 0_u64;
    for fix in fixtures {
        let entry = write_gzip_fixture(&meshes_dir, fix)?;
        let b = entry.bytes.unwrap_or(0);
        added_bytes += b;
        println!("wrote {} ({} elems, {} bytes)", entry.path, fix.elements.len(), b);
        if let Some(existing) = manifest.entries.iter_mut().find(|e| e.name == entry.name) {
            *existing = entry;
        } else {
            manifest.entries.push(entry);
        }
    }
    manifest.entries.sort_by(|a, b| a.name.cmp(&b.name));
    let total_bytes: u64 = manifest.entries.iter().filter_map(|e| e.bytes).sum();
    if total_bytes > 26_214_400 {
        return Err(format!("total fixture bytes {total_bytes} exceeds 25 MiB"));
    }
    if added_bytes > 6 * 1024 * 1024 {
        return Err(format!("Slice B-1 added bytes {added_bytes} exceeds 6 MiB"));
    }
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("manifest serialize failed: {e}"))?;
    fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|e| format!("manifest write failed: {e}"))?;
    println!("Slice B-1 added bytes: {added_bytes}; total fixture bytes: {total_bytes} / 26214400");

    if let Some(pos) = args.iter().position(|a| a == "--emit-warp3d-decks") {
        let out_dir = args.get(pos + 1).ok_or("--emit-warp3d-decks requires <dir>")?;
        let out_path = Path::new(out_dir);
        fs::create_dir_all(out_path).map_err(|e| format!("mkdir failed: {e}"))?;
        // P0 for 1T C(T) plane strain (B=25, W=50, sig0=400): eta*b*B*sig0*1.455
        // a/W=0.50: P0 = 59.0285 kN = 59028.5 N; a/W=0.625: P0 = 31.07008 kN = 31070.08 N
        emit_ct_warp3d_deck(out_path, "bm06_ct_aw050_n5", &ct_k3, 5.0, 59_028.5)?;
        emit_ct_warp3d_deck(out_path, "bm06_ct_aw050_n10", &ct_k3, 10.0, 59_028.5)?;
        let ct_0625 = build_ct_plane_strain_hex20(50.0, 0.625, 2.0, 3, None);
        emit_ct_warp3d_deck(out_path, "bm06_ct_aw0625_n5", &ct_0625, 5.0, 31_070.08)?;
        emit_ct_warp3d_deck(out_path, "bm06_ct_aw0625_n10", &ct_0625, 10.0, 31_070.08)?;

        let seb_0125 = build_seb_plane_strain_hex20(50.0, 100.0, 0.125, 2.0, 8);
        emit_seb_warp3d_deck(out_path, "bm06_seb_aw0125_n5", &seb_0125, 5.0, 139_343.75)?;
        emit_seb_warp3d_deck(out_path, "bm06_seb_aw0125_n10", &seb_0125, 10.0, 139_343.75)?;
        let seb_050 = build_seb_plane_strain_hex20(50.0, 100.0, 0.50, 2.0, 8);
        emit_seb_warp3d_deck(out_path, "bm06_seb_aw050_n5", &seb_050, 5.0, 45_500.0)?;
        emit_seb_warp3d_deck(out_path, "bm06_seb_aw050_n10", &seb_050, 10.0, 45_500.0)?;

        emit_seb3d_warp3d_deck(out_path, "bm06_seb3d_aw050_wb2_n10", &seb3d_deep, 45_500.0, 25.0)?;
        emit_seb3d_warp3d_deck(out_path, "bm06_seb3d_aw010_wb1_n10", &seb3d_shallow, 294_840.0, 50.0)?;

        emit_bm06a_warp3d_deck(out_path, &blunt)?;
        emit_bm06a_hex8_warp3d_deck(out_path, &blunt)?;

        let mut proc_hashes = BTreeMap::new();
        for (pname, pfix) in [
            ("procedural_ct_aw0625", &ct_0625),
            ("procedural_seb_aw0125", &seb_0125),
            ("procedural_seb_aw050", &seb_050),
        ] {
            let bytes = serde_json::to_vec(pfix).map_err(|e| format!("serialize {pname}: {e}"))?;
            let hex: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
            proc_hashes.insert(pname.to_string(), hex);
        }
        fs::write(
            out_path.join("procedural_hashes.json"),
            serde_json::to_string_pretty(&proc_hashes).unwrap(),
        )
        .map_err(|e| format!("write procedural_hashes.json: {e}"))?;
        println!("emitted all 12 WARP3D decks to {out_dir}");
    }
    Ok(())
}

fn build_seb_plane_strain_hex20(w: f64, half_span: f64, a_over_w: f64, t_ps: f64, n_rings: usize) -> CrackMeshFixture {
    let a = a_over_w * w;
    let r_box = 0.40 * a.min(w - a);
    let n_theta = 12_usize;
    let y_max = 1.1 * half_span;

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern_opt = |nodes: &mut Vec<[f64; 3]>, node_map: &mut BTreeMap<(i64, i64, i64), u32>, xyz: [f64; 3]| -> u32 {
        let key = ((xyz[0] * 1.0e9).round() as i64, (xyz[1] * 1.0e9).round() as i64, (xyz[2] * 1.0e9).round() as i64);
        if let Some(&id) = node_map.get(&key) { return id; }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };
    let intern_tip = |nodes: &mut Vec<[f64; 3]>, tip_map: &mut BTreeMap<(usize, usize), u32>, z_slot: usize, ang_slot: usize, xyz: [f64; 3]| -> u32 {
        if let Some(&id) = tip_map.get(&(z_slot, ang_slot)) { return id; }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        tip_map.insert((z_slot, ang_slot), id);
        id
    };
    let mut elements: Vec<[u32; 20]> = Vec::new();
    let mut load_pad: Vec<(u32, u8)> = Vec::new();
    let push_hex20 = |elements: &mut Vec<[u32; 20]>, intern: &mut dyn FnMut([f64; 3]) -> u32, c: [[f64; 2]; 4], m: [[f64; 2]; 4]| -> u32 {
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
        if s <= 3.0 { [a + r_box, r_box * (s / 3.0)] }
        else if s <= 9.0 { [a + r_box * (1.0 - (s - 3.0) / 3.0), r_box] }
        else { [a - r_box, r_box * (1.0 - (s - 9.0) / 3.0)] }
    };
    let r_ring = |ir: usize| -> f64 { r_box * ((ir as f64) / (n_rings as f64)).powi(2) };
    let polar_pt = |ir2: usize, it2: usize| -> [f64; 2] {
        if ir2 == 0 { return [a, 0.0]; }
        let ir = ir2 / 2;
        let r = if ir2.is_multiple_of(2) { r_ring(ir) } else { 0.5 * (r_ring(ir) + r_ring(ir + 1)) };
        let th = PI * (it2 as f64) / ((2 * n_theta) as f64);
        let p_circ = [a + r * th.cos(), r * th.sin()];
        if ir2 == 2 * n_rings { box_pt(it2) }
        else if ir2 == 2 * n_rings - 1 {
            let r_in = r_ring(n_rings - 1);
            let p_in = [a + r_in * th.cos(), r_in * th.sin()];
            let p_out = box_pt(it2);
            [0.5 * (p_in[0] + p_out[0]), 0.5 * (p_in[1] + p_out[1])]
        } else { p_circ }
    };
    for ir in 0..n_rings {
        let ir2 = 2 * ir;
        for it in 0..n_theta {
            let it2 = 2 * it;
            let (p0, p1, p2, p3) = (polar_pt(ir2, it2), polar_pt(ir2 + 2, it2), polar_pt(ir2 + 2, it2 + 2), polar_pt(ir2, it2 + 2));
            let (m0, m1, m2, m3) = (polar_pt(ir2 + 1, it2), polar_pt(ir2 + 2, it2 + 1), polar_pt(ir2 + 1, it2 + 2), polar_pt(ir2, it2 + 1));
            if ir == 0 {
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
            } else {
                push_hex20(&mut elements, &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz), [p0, p1, p2, p3], [m0, m1, m2, m3]);
            }
        }
    }
    let mut x_cols: Vec<f64> = (0..=2).map(|i| (a - r_box) * (i as f64) / 2.0).collect();
    let n_x_box_start = x_cols.len() - 1;
    for k in 1..=6 { x_cols.push(a - r_box + 2.0 * r_box * (k as f64) / 6.0); }
    let n_x_box_end = x_cols.len() - 1;
    let rem_x = w - (a + r_box);
    for i in 1..=8 { x_cols.push(a + r_box + rem_x * (i as f64) / 8.0); }
    let mut y_rows: Vec<f64> = vec![0.0, r_box / 3.0, 2.0 * r_box / 3.0, r_box];
    let n_y_box_end = 3_usize;
    let dy_span = half_span - r_box;
    for frac in [0.06, 0.16, 0.32, 0.52, 0.76, 1.0] { y_rows.push(r_box + frac * dy_span); }
    y_rows.push(y_max);
    for iy in 0..(y_rows.len() - 1) {
        let (y0, y1) = (y_rows[iy], y_rows[iy + 1]);
        let ym = 0.5 * (y0 + y1);
        for ix in 0..(x_cols.len() - 1) {
            if iy < n_y_box_end && ix >= n_x_box_start && ix < n_x_box_end { continue; }
            let (x0, x1) = (x_cols[ix], x_cols[ix + 1]);
            let xm = 0.5 * (x0 + x1);
            let eid = push_hex20(&mut elements, &mut |xyz| intern_opt(&mut nodes, &mut node_map, xyz), [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], [[xm, y0], [x1, ym], [xm, y1], [x0, ym]]);
            if ix + 2 == x_cols.len() && y1 <= 0.05 * w + 1e-9 { load_pad.push((eid, 4)); }
        }
    }
    let front_nodes = vec![elements[0][0], elements[0][16], elements[0][4]];
    let front_set: std::collections::BTreeSet<u32> = front_nodes.iter().copied().collect();
    let (mut ligament, mut all_z, mut support_x) = (Vec::new(), Vec::new(), Vec::new());
    let mut load_line_x_w: Vec<(f64, u32)> = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        all_z.push(nid);
        if (xyz[1].abs() < 1e-9 && xyz[0] > a + 1e-9) || front_set.contains(&nid) { ligament.push(nid); }
        if xyz[0].abs() < 1e-9 && (xyz[1] - half_span).abs() < 1e-9 { support_x.push(nid); }
        if (xyz[0] - w).abs() < 1e-9 && xyz[1].abs() < 1e-9 { load_line_x_w.push((xyz[2], nid)); }
    }
    load_line_x_w.sort_by(|a, b| a.0.total_cmp(&b.0));
    let load_line_x_w: Vec<u32> = load_line_x_w.into_iter().map(|(_, id)| id).collect();
    let mut geometry = BTreeMap::new();
    geometry.insert("w".into(), w);
    geometry.insert("t".into(), t_ps);
    geometry.insert("a".into(), a);
    let mut node_sets = BTreeMap::new();
    node_sets.insert("ligament".into(), ligament);
    node_sets.insert("all_z".into(), all_z);
    node_sets.insert("support_x".into(), support_x);
    node_sets.insert("load_line_x_w".into(), load_line_x_w);
    let mut face_sets = BTreeMap::new();
    face_sets.insert("load_pad".into(), load_pad);
    CrackMeshFixture {
        schema_version: 1,
        name: format!("bm06_seb_aw{:.3}", a_over_w),
        description: "Plane-strain 1T SE(B) Hex20 mesh".into(),
        geometry,
        closed_loop: false,
        n_rings,
        ring_outer_radii: vec![],
        nodes,
        elements,
        front_nodes,
        node_sets,
        face_sets,
    }
}

fn emit_seb_warp3d_deck(out_dir: &Path, name: &str, fix: &CrackMeshFixture, n_exp: f64, p0_full: f64) -> Result<(), String> {
    let t_ps = fix.geometry["t"];
    let p_half_step = 0.5 * p0_full * (t_ps / 25.0) * 0.1; // half-symmetry carries P/2
    let line = &fix.node_sets["load_line_x_w"];
    let mut nodal_fx: BTreeMap<u32, f64> = BTreeMap::new();
    // 1 quadratic segment in z: [1/6, 4/6, 1/6]
    *nodal_fx.entry(line[0]).or_insert(0.0) -= p_half_step / 6.0;
    *nodal_fx.entry(line[1]).or_insert(0.0) -= 4.0 * p_half_step / 6.0;
    *nodal_fx.entry(line[2]).or_insert(0.0) -= p_half_step / 6.0;
    let mut s = format!("structure {name}\n");
    emit_warp3d_ro_curve(&mut s, 200_000.0, 400.0, 1.0, n_exp, 2.0);
    s.push_str("stress-strain curve 2\n  5.0e2 1.0e8\n  1.0e3 2.0e8\nmaterial pad\n  properties mises e 200000.0 nu 0.3 yld_pt 1.0e8 curve 2\n");
    let load_set: std::collections::BTreeSet<u32> = line.iter().copied().collect();
    let sup_set: std::collections::BTreeSet<u32> = fix.node_sets["support_x"].iter().copied().collect();
    emit_warp3d_mesh_with_pad(
        &mut s,
        fix,
        "type q3disop linear material steel order 2x2x2 bbar",
        "type q3disop linear material pad order 2x2x2 bbar",
        |conn| is_seb_roller_pad_elem(fix, conn, &load_set, &sup_set),
    );
    s.push_str("constraints\n");
    for &n in &fix.node_sets["all_z"] { s.push_str(&format!("  {n} w 0.0\n")); }
    for &n in &fix.node_sets["ligament"] { s.push_str(&format!("  {n} v 0.0\n")); }
    for &n in &fix.node_sets["support_x"] { s.push_str(&format!("  {n} u 0.0\n")); }
    s.push_str("loading bend\n  nodal loads\n");
    for (nid, fx) in nodal_fx { s.push_str(&format!("    {nid} force_x {fx:.12e}\n")); }
    s.push_str("loading test\n  nonlinear\n    step 1-12 bend 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 12\n  minimum iterations 1\n  convergence test norm res tol 0.001\n  time step 1.0e6\n  extrapolate on\n  line search on\n  adaptive on\n  bbar stabilization factor 0.0\n  consistent q-matrix on\n");
    for step in [2_usize, 4, 6, 8, 10, 12] {
        s.push_str(&format!("compute displacements for loading test step {step}\n"));
        s.push_str(&format!(
            "domain d{step}\n  symmetric\n  front nodes {} {} {} q3disop linear verify\n  normal plane nx 0.0 ny 1.0 nz 0.0\n  function type d\n  q-values automatic rings 1-{}\ncompute domain integral\n",
            fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2], fix.n_rings
        ));
    }
    s.push_str("stop\n");
    fs::write(out_dir.join(format!("{name}.inp")), s).map_err(|e| format!("write {name}.inp: {e}"))
}

fn emit_seb3d_warp3d_deck(out_dir: &Path, name: &str, fix: &CrackMeshFixture, p0_full: f64, _b_full: f64) -> Result<(), String> {
    let is_shallow = name.contains("aw010");
    let (n_steps, step_frac, eval_steps): (usize, f64, &[usize]) = if is_shallow {
        (20, 0.05, &[4, 12, 18, 20])
    } else {
        (24, 0.05, &[4, 12, 20, 24])
    };
    let p_qtr_step = 0.25 * p0_full * step_frac; // quarter-symmetry carries P/4
    let half_b = fix.geometry["half_b"];
    let line = &fix.node_sets["load_line_x_w"];
    let mut nodal_fx: BTreeMap<u32, f64> = BTreeMap::new();
    for seg in 0..(line.len() - 1) / 2 {
        let (n0, nm, n1) = (line[2 * seg], line[2 * seg + 1], line[2 * seg + 2]);
        let dz = (fix.nodes[(n1 as usize) - 1][2] - fix.nodes[(n0 as usize) - 1][2]).abs();
        let f_seg = p_qtr_step * (dz / half_b);
        *nodal_fx.entry(n0).or_insert(0.0) -= f_seg / 6.0;
        *nodal_fx.entry(nm).or_insert(0.0) -= 4.0 * f_seg / 6.0;
        *nodal_fx.entry(n1).or_insert(0.0) -= f_seg / 6.0;
    }
    let mut s = format!("structure {name}\n");
    emit_warp3d_ro_curve(&mut s, 200_000.0, 400.0, 1.0, 10.0, 2.0);
    s.push_str("stress-strain curve 2\n  5.0e2 1.0e8\n  1.0e3 2.0e8\nmaterial pad\n  properties mises e 200000.0 nu 0.3 yld_pt 1.0e8 curve 2\n");
    let load_set: std::collections::BTreeSet<u32> = line.iter().copied().collect();
    let sup_set: std::collections::BTreeSet<u32> = fix.node_sets["support_x"].iter().copied().collect();
    emit_warp3d_mesh_with_pad(
        &mut s,
        fix,
        "type q3disop linear material steel order 2x2x2 bbar",
        "type q3disop linear material pad order 2x2x2 bbar",
        |conn| is_seb_roller_pad_elem(fix, conn, &load_set, &sup_set),
    );
    s.push_str("constraints\n");
    for &n in &fix.node_sets["sym_z0"] { s.push_str(&format!("  {n} w 0.0\n")); }
    for &n in &fix.node_sets["ligament"] { s.push_str(&format!("  {n} v 0.0\n")); }
    for &n in &fix.node_sets["support_x"] { s.push_str(&format!("  {n} u 0.0\n")); }
    s.push_str("loading bend\n  nodal loads\n");
    for (nid, fx) in nodal_fx { s.push_str(&format!("    {nid} force_x {fx:.12e}\n")); }
    s.push_str(&format!("loading test\n  nonlinear\n    step 1-{n_steps} bend 1.0\n"));
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 12\n  minimum iterations 1\n  convergence test norm res tol 0.001\n  time step 1.0e6\n  extrapolate on\n  line search on\n  adaptive on\n  bbar stabilization factor 0.0\n  consistent q-matrix on\n");
    let n_corners = fix.front_nodes.len().div_ceil(2);
    let lld_n = fix.node_sets["lld_node"][0];
    let tip0 = fix.node_sets["tip_open_z"][0];
    let tip_s = *fix.node_sets["tip_open_z"].last().unwrap();
    for step in 1..=n_steps {
        s.push_str(&format!("compute displacements for loading test step {step}\n"));
        if !is_shallow {
            s.push_str(&format!("output displacements {lld_n} {tip0} {tip_s}\n"));
        }
        if eval_steps.contains(&step) {
            for c_idx in 0..n_corners {
                let f_idx = 2 * c_idx;
                s.push_str(&format!("domain s{step}_{c_idx}\n  symmetric\n  normal plane nx 0.0 ny 1.0 nz 0.0\n"));
                if c_idx == 0 {
                    s.push_str(&format!(
                        "  front nodes {} {} {} q3disop linear verify\n  function type a\n",
                        fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2]
                    ));
                } else if c_idx + 1 == n_corners {
                    s.push_str(&format!(
                        "  front nodes {} {} {} q3disop linear verify\n  function type c\n",
                        fix.front_nodes[f_idx - 2], fix.front_nodes[f_idx - 1], fix.front_nodes[f_idx]
                    ));
                } else {
                    s.push_str(&format!(
                        "  front nodes {} {} {} {} {} q3disop linear verify\n  function type b\n",
                        fix.front_nodes[f_idx - 2], fix.front_nodes[f_idx - 1], fix.front_nodes[f_idx], fix.front_nodes[f_idx + 1], fix.front_nodes[f_idx + 2]
                    ));
                }
                s.push_str("  q-values automatic rings 1-6\ncompute domain integral\n");
            }
        }
    }
    s.push_str("stop\n");
    fs::write(out_dir.join(format!("{name}.inp")), s).map_err(|e| format!("write {name}.inp: {e}"))
}

fn emit_bm06a_warp3d_deck(out_dir: &Path, fix: &CrackMeshFixture) -> Result<(), String> {
    let mut s = String::from("structure bm06a_blunt_notch_ssy_hex20\n");
    emit_warp3d_ro_curve_n(&mut s, 200_000.0, 400.0, 1.0, 10.0, 5.0, 80);
    emit_warp3d_mesh(&mut s, fix, "type q3disop NLGEOM material steel order 2x2x2 bbar center_output short");
    s.push_str("constraints\n");
    for &n in &fix.node_sets["all_z"] {
        s.push_str(&format!("  {n} w 0.0\n"));
    }
    for &n in &fix.node_sets["ligament"] {
        s.push_str(&format!("  {n} v 0.0\n"));
    }
    // Asymptotic Mode I displacement at K_I / (sig0 * sqrt(b0)) = 80 -> K_I = 32000 MPa*sqrt(mm)
    // Divided into 40 equal increments -> K_I_step = 800 MPa*sqrt(mm)
    let k_step = 800.0_f64;
    let mu = 200_000.0 / (2.0 * 1.3);
    let kappa = 3.0 - 4.0 * 0.3;
    for &n in &fix.node_sets["outer_arc"] {
        let [x, y, _] = fix.nodes[(n as usize) - 1];
        let r = (x * x + y * y).sqrt();
        let th = y.atan2(x);
        let c = (0.5 * th).cos();
        let s_th = (0.5 * th).sin();
        let fac = (k_step / (2.0 * mu)) * (r / (2.0 * PI)).sqrt();
        let ux = fac * c * (kappa - 1.0 + 2.0 * s_th * s_th);
        let uy = fac * s_th * (kappa + 1.0 - 2.0 * c * c);
        s.push_str(&format!("  {n} u {ux:.12e} v {uy:.12e}\n"));
    }
    s.push_str("loading test\n  nonlinear\n    step 1-40 constraints 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 12\n  minimum iterations 1\n  convergence test norm res tol 0.005\n  time step 1.0e6\n  extrapolate on\n  line search on\n  adaptive on\n  bbar stabilization factor 0.0\n  consistent q-matrix on\n");
    s.push_str("compute displacements for loading test step 40\n");
    s.push_str(&format!(
        "domain d40\n  symmetric\n  front nodes {} {} {} q3disop linear verify\n  normal plane nx 0.0 ny 1.0 nz 0.0\n  function type d\n  q-values automatic rings 60-72\ncompute domain integral\nstop\n",
        fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2]
    ));
    fs::write(out_dir.join("bm06a_blunt_notch_ssy_hex20.inp"), s)
        .map_err(|e| format!("write bm06a_blunt_notch_ssy_hex20.inp: {e}"))
}

fn emit_bm06a_hex8_warp3d_deck(out_dir: &Path, fix: &CrackMeshFixture) -> Result<(), String> {
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut intern = |xyz: [f64; 3]| -> u32 {
        let key = ((xyz[0] * 1.0e9).round() as i64, (xyz[1] * 1.0e9).round() as i64, (xyz[2] * 1.0e9).round() as i64);
        if let Some(&id) = node_map.get(&key) { return id; }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };
    let mut elems: Vec<[u32; 8]> = Vec::with_capacity(fix.elements.len() * 4);
    for conn in &fix.elements {
        let mut xyz20 = [[0.0_f64; 3]; 20];
        for (a, &nid) in conn.iter().enumerate() { xyz20[a] = fix.nodes[(nid as usize) - 1]; }
        let eval_at = |xi: [f64; 3]| -> [f64; 3] {
            let sh = fem::shape::hex20(xi);
            let mut p = [0.0_f64; 3];
            for (a, &na) in sh.values().iter().enumerate() {
                for k in 0..3 { p[k] += na * xyz20[a][k]; }
            }
            p
        };
        let mut grid = [[0_u32; 9]; 2];
        for (iz, &zeta) in [-1.0_f64, 1.0_f64].iter().enumerate() {
            let c9 = [
                xyz20[iz * 4], xyz20[8 + iz * 4], xyz20[1 + iz * 4],
                xyz20[11 + iz * 4], eval_at([0.0, 0.0, zeta]), xyz20[9 + iz * 4],
                xyz20[3 + iz * 4], xyz20[10 + iz * 4], xyz20[2 + iz * 4],
            ];
            for j in 0..9 { grid[iz][j] = intern(c9[j]); }
        }
        for iy in 0..2 {
            for ix in 0..2 {
                let (i00, i10, i11, i01) = (iy * 3 + ix, iy * 3 + ix + 1, (iy + 1) * 3 + ix + 1, (iy + 1) * 3 + ix);
                elems.push([grid[0][i00], grid[0][i10], grid[0][i11], grid[0][i01], grid[1][i00], grid[1][i10], grid[1][i11], grid[1][i01]]);
            }
        }
    }
    let rho0 = fix.geometry["rho0"];
    let r_outer = fix.geometry["r_outer"];
    let mut s = String::from("structure bm06a_blunt_notch_ssy_hex8\n");
    emit_warp3d_ro_curve_n(&mut s, 200_000.0, 400.0, 1.0, 10.0, 5.0, 80);
    s.push_str(&format!("number of nodes {} elements {}\n", nodes.len(), elems.len()));
    s.push_str(&format!("elements\n  1-{} type l3disop NLGEOM material steel order 2x2x2 bbar center_output short\n", elems.len()));
    s.push_str("coordinates\n");
    for (i, xyz) in nodes.iter().enumerate() { s.push_str(&format!("  {} {:.12e} {:.12e} {:.12e}\n", i + 1, xyz[0], xyz[1], xyz[2])); }
    s.push_str("incidences\n");
    for (i, c) in elems.iter().enumerate() { s.push_str(&format!("  {} {} {} {} {} {} {} {} {}\n", i + 1, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7])); }
    s.push_str("blocking automatic\nconstraints\n");
    let (mut f0, mut f1) = (0_u32, 0_u32);
    let (k_step, mu, kappa) = (800.0_f64, 200_000.0 / (2.0 * 1.3), 3.0 - 4.0 * 0.3);
    for (i, &[x, y, z]) in nodes.iter().enumerate() {
        let nid = (i + 1) as u32;
        s.push_str(&format!("  {nid} w 0.0\n"));
        if y.abs() < 1e-9 && x >= rho0 - 1e-9 {
            s.push_str(&format!("  {nid} v 0.0\n"));
            if (x - rho0).abs() < 1e-6 { if z < 1.0 { f0 = nid; } else { f1 = nid; } }
        }
        let r = (x * x + y * y).sqrt();
        if (r - r_outer).abs() < 1e-3 * r_outer {
            let th = y.atan2(x);
            let (c, s_th) = ((0.5 * th).cos(), (0.5 * th).sin());
            let fac = (k_step / (2.0 * mu)) * (r / (2.0 * PI)).sqrt();
            s.push_str(&format!("  {nid} u {:.12e} v {:.12e}\n", fac * c * (kappa - 1.0 + 2.0 * s_th * s_th), fac * s_th * (kappa + 1.0 - 2.0 * c * c)));
        }
    }
    s.push_str("loading test\n  nonlinear\n    step 1-40 constraints 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 12\n  minimum iterations 1\n  convergence test norm res tol 0.005\n  time step 1.0e6\n  extrapolate on\n  line search on\n  adaptive on\n  bbar stabilization factor 0.0\n  consistent q-matrix on\n");
    s.push_str("compute displacements for loading test step 40\n");
    s.push_str(&format!("domain d40\n  symmetric\n  front nodes {f0} {f1} linear verify\n  normal plane nx 0.0 ny 1.0 nz 0.0\n  function type d\n  q-values automatic rings 120-144\ncompute domain integral\nstop\n"));
    fs::write(out_dir.join("bm06a_blunt_notch_ssy_hex8.inp"), s)
        .map_err(|e| format!("write bm06a_blunt_notch_ssy_hex8.inp: {e}"))
}
