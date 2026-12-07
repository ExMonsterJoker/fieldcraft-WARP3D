//! Deterministic generator for Stage 3A `.json.gz` Hex20 crack-mesh fixture
//! (`bm04_cyl_circ_at025`) and WARP3D 18.5.0 decks for `BM-04` and `BM-05`.
//!
//! Run:
//!   cargo run -p fracture_engine --release --locked --example generate_stage3a_fixtures
//!   cargo run -p fracture_engine --release --locked --example generate_stage3a_fixtures -- --emit-warp3d-decks <dir>

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::read::GzDecoder;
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

/// Build a 2D focused polar spider-web + outer grid in `(u, v)` (`u in [u_min, u_max]`, `v in [0, v_max]`)
/// with crack tip at `(u_tip, 0)`, returning `(pts_2d, quads_8node)` where each quad is `[c0..c3, m0..m3]`.
fn build_focused_2d_section(
    u_min: f64,
    u_max: f64,
    v_max: f64,
    u_tip: f64,
    n_rings: usize,
    refined_outer: bool,
) -> (Vec<[f64; 2]>, Vec<[usize; 8]>, f64) {
    let r_box = 0.6 * (u_tip - u_min).min(u_max - u_tip);
    let n_theta = 12_usize;

    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut pt_map: BTreeMap<(i64, i64), usize> = BTreeMap::new();
    let mut tip_map: BTreeMap<usize, usize> = BTreeMap::new();
    let intern_tip_2d = |pts: &mut Vec<[f64; 2]>, tip_map: &mut BTreeMap<usize, usize>, ang_slot: usize, uv: [f64; 2]| -> usize {
        if let Some(&id) = tip_map.get(&ang_slot) {
            return id;
        }
        let id = pts.len();
        pts.push(uv);
        tip_map.insert(ang_slot, id);
        id
    };
    let intern = |pts: &mut Vec<[f64; 2]>, pt_map: &mut BTreeMap<(i64, i64), usize>, uv: [f64; 2]| -> usize {
        let key = ((uv[0] * 1.0e9).round() as i64, (uv[1] * 1.0e9).round() as i64);
        if let Some(&id) = pt_map.get(&key) {
            return id;
        }
        let id = pts.len();
        pts.push(uv);
        pt_map.insert(key, id);
        id
    };

    let mut quads: Vec<[usize; 8]> = Vec::new();
    let box_pt = |it2: usize| -> [f64; 2] {
        let s = (it2 as f64) / 2.0;
        if s <= 3.0 {
            [u_tip + r_box, r_box * (s / 3.0)]
        } else if s <= 9.0 {
            [u_tip + r_box * (1.0 - (s - 3.0) / 3.0), r_box]
        } else {
            [u_tip - r_box, r_box * (1.0 - (s - 9.0) / 3.0)]
        }
    };
    let polar_pt = |ir2: usize, it2: usize| -> [f64; 2] {
        if ir2 == 0 {
            return [u_tip, 0.0];
        }
        let frac = (ir2 as f64) / ((2 * n_rings) as f64);
        let r = r_box * frac.powf(1.25);
        let th = PI * (it2 as f64) / ((2 * n_theta) as f64);
        if ir2 == 2 * n_rings {
            box_pt(it2)
        } else if ir2 == 2 * n_rings - 1 {
            let f_in = ((ir2 - 1) as f64) / ((2 * n_rings) as f64);
            let r_in = r_box * f_in.powf(1.25);
            let p_in = [u_tip + r_in * th.cos(), r_in * th.sin()];
            let p_out = box_pt(it2);
            [0.5 * (p_in[0] + p_out[0]), 0.5 * (p_in[1] + p_out[1])]
        } else {
            [u_tip + r * th.cos(), r * th.sin()]
        }
    };

    for ir in 0..n_rings {
        let ir2 = 2 * ir;
        for it in 0..n_theta {
            let it2 = 2 * it;
            let c0 = if ir == 0 {
                intern_tip_2d(&mut pts, &mut tip_map, it2, polar_pt(ir2, it2))
            } else {
                intern(&mut pts, &mut pt_map, polar_pt(ir2, it2))
            };
            let c1 = intern(&mut pts, &mut pt_map, polar_pt(ir2 + 2, it2));
            let c2 = intern(&mut pts, &mut pt_map, polar_pt(ir2 + 2, it2 + 2));
            let c3 = if ir == 0 {
                intern_tip_2d(&mut pts, &mut tip_map, it2 + 2, polar_pt(ir2, it2 + 2))
            } else {
                intern(&mut pts, &mut pt_map, polar_pt(ir2, it2 + 2))
            };
            let m0 = intern(&mut pts, &mut pt_map, polar_pt(ir2 + 1, it2));
            let m1 = intern(&mut pts, &mut pt_map, polar_pt(ir2 + 2, it2 + 1));
            let m2 = intern(&mut pts, &mut pt_map, polar_pt(ir2 + 1, it2 + 2));
            let m3 = if ir == 0 {
                intern_tip_2d(&mut pts, &mut tip_map, it2 + 1, polar_pt(ir2, it2 + 1))
            } else {
                intern(&mut pts, &mut pt_map, polar_pt(ir2, it2 + 1))
            };
            quads.push([c0, c1, c2, c3, m0, m1, m2, m3]);
        }
    }

    let mut u_cols: Vec<f64> = (0..=3)
        .map(|i| u_min + (u_tip - r_box - u_min) * (i as f64) / 3.0)
        .collect();
    let iu_box_start = u_cols.len() - 1;
    for k in 1..=6 {
        u_cols.push(u_tip - r_box + 2.0 * r_box * (k as f64) / 6.0);
    }
    let iu_box_end = u_cols.len() - 1;
    let n_outer_u = if refined_outer { 12 } else { 8 };
    for i in 1..=n_outer_u {
        u_cols.push(u_tip + r_box + (u_max - u_tip - r_box) * (i as f64) / (n_outer_u as f64));
    }
    let dv = v_max - r_box;
    let v_rows: Vec<f64> = if refined_outer {
        vec![
            0.0,
            r_box / 3.0,
            2.0 * r_box / 3.0,
            r_box,
            r_box + 0.04 * dv,
            r_box + 0.12 * dv,
            r_box + 0.28 * dv,
            r_box + 0.55 * dv,
            v_max,
        ]
    } else {
        vec![
            0.0,
            r_box / 3.0,
            2.0 * r_box / 3.0,
            r_box,
            r_box + 0.15 * dv,
            r_box + 0.45 * dv,
            v_max,
        ]
    };
    for iv in 0..(v_rows.len() - 1) {
        let (v0, v1) = (v_rows[iv], v_rows[iv + 1]);
        let vm = 0.5 * (v0 + v1);
        for iu in 0..(u_cols.len() - 1) {
            if iv < 3 && (iu_box_start..iu_box_end).contains(&iu) {
                continue;
            }
            let (u0, u1) = (u_cols[iu], u_cols[iu + 1]);
            let um = 0.5 * (u0 + u1);
            quads.push([
                intern(&mut pts, &mut pt_map, [u0, v0]),
                intern(&mut pts, &mut pt_map, [u1, v0]),
                intern(&mut pts, &mut pt_map, [u1, v1]),
                intern(&mut pts, &mut pt_map, [u0, v1]),
                intern(&mut pts, &mut pt_map, [um, v0]),
                intern(&mut pts, &mut pt_map, [u1, vm]),
                intern(&mut pts, &mut pt_map, [um, v1]),
                intern(&mut pts, &mut pt_map, [u0, vm]),
            ]);
        }
    }
    (pts, quads, r_box)
}

fn build_secp_hex20(w: f64, half_h: f64, t: f64, a: f64, n_rings: usize) -> CrackMeshFixture {
    let (pts, quads, r_box) = build_focused_2d_section(0.0, w, half_h, a, n_rings, true);
    let mut nodes = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let mut tip_map: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern = |nodes: &mut Vec<[f64; 3]>,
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

    let mut elements = Vec::with_capacity(quads.len());
    for (q_idx, q) in quads.iter().enumerate() {
        let is_ring1 = q_idx < 12;
        let mut conn = [0_u32; 20];
        for i in 0..4 {
            let [x, y] = pts[q[i]];
            let [mx, my] = pts[q[4 + i]];
            if is_ring1 && (i == 0 || i == 3) {
                let ang = 2 * q_idx + if i == 0 { 0 } else { 2 };
                conn[i] = intern_tip(&mut nodes, &mut tip_map, 0, ang, [x, y, 0.0]);
                conn[4 + i] = intern_tip(&mut nodes, &mut tip_map, 2, ang, [x, y, t]);
                conn[16 + i] = intern_tip(&mut nodes, &mut tip_map, 1, ang, [x, y, 0.5 * t]);
            } else {
                conn[i] = intern(&mut nodes, &mut node_map, [x, y, 0.0]);
                conn[4 + i] = intern(&mut nodes, &mut node_map, [x, y, t]);
                conn[16 + i] = intern(&mut nodes, &mut node_map, [x, y, 0.5 * t]);
            }
            if is_ring1 && i == 3 {
                let ang = 2 * q_idx + 1;
                conn[8 + i] = intern_tip(&mut nodes, &mut tip_map, 0, ang, [mx, my, 0.0]);
                conn[12 + i] = intern_tip(&mut nodes, &mut tip_map, 2, ang, [mx, my, t]);
            } else {
                conn[8 + i] = intern(&mut nodes, &mut node_map, [mx, my, 0.0]);
                conn[12 + i] = intern(&mut nodes, &mut node_map, [mx, my, t]);
            }
        }
        elements.push(conn);
    }

    let front_nodes = vec![elements[0][0], elements[0][16], elements[0][4]];
    let mut ligament = Vec::new();
    let mut all_z = Vec::new();
    let mut pin_x = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        all_z.push(nid);
        if xyz[1].abs() < 1.0e-9 && xyz[0] >= a - 1.0e-9 {
            ligament.push(nid);
        }
        if (xyz[0] - w).abs() < 1.0e-9 && xyz[1].abs() < 1.0e-9 {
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

    CrackMeshFixture {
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
        face_sets: BTreeMap::new(),
    }
}

/// Quarter-symmetry thick-walled hollow cylinder (`R_i=100, R_o=200, L_half=400, a/t=0.25`).
fn build_bm04_thick_cylinder() -> Result<CrackMeshFixture, String> {
    let (r_i, r_o, l_half, a, n_rings, n_theta) = (100.0, 200.0, 400.0, 25.0, 6_usize, 8_usize);
    let r_tip = r_i + a;
    let (pts, quads, r_box) = build_focused_2d_section(r_i, r_o, l_half, r_tip, n_rings, false);

    let mut nodes = Vec::new();
    let mut node_map: BTreeMap<(i64, i64, i64), u32> = BTreeMap::new();
    let intern_opt = |nodes: &mut Vec<[f64; 3]>, node_map: &mut BTreeMap<(i64, i64, i64), u32>, xyz: [f64; 3]| -> u32 {
        let key = (
            (xyz[0] * 1.0e8).round() as i64,
            (xyz[1] * 1.0e8).round() as i64,
            (xyz[2] * 1.0e8).round() as i64,
        );
        if let Some(&id) = node_map.get(&key) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        node_map.insert(key, id);
        id
    };

    let mut tip_map_3d: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let intern_tip_3d = |nodes: &mut Vec<[f64; 3]>, tip_map_3d: &mut BTreeMap<(usize, usize), u32>, th_slot: usize, ang_slot: usize, xyz: [f64; 3]| -> u32 {
        if let Some(&id) = tip_map_3d.get(&(th_slot, ang_slot)) {
            return id;
        }
        let id = (nodes.len() + 1) as u32;
        nodes.push(xyz);
        tip_map_3d.insert((th_slot, ang_slot), id);
        id
    };

    let cyl_xyz = |r: f64, z: f64, th: f64| [r * th.cos(), r * th.sin(), z];

    let mut elements = Vec::with_capacity(quads.len() * n_theta);
    for it in 0..n_theta {
        let th0 = FRAC_PI_2 * (it as f64) / (n_theta as f64);
        let th1 = FRAC_PI_2 * ((it + 1) as f64) / (n_theta as f64);
        let thm = 0.5 * (th0 + th1);
        for (q_idx, q) in quads.iter().enumerate() {
            let is_ring1 = q_idx < 12;
            let mut conn = [0_u32; 20];
            for i in 0..4 {
                let [r, z] = pts[q[i]];
                let [mr, mz] = pts[q[4 + i]];
                if is_ring1 && (i == 0 || i == 3) {
                    let ang = 2 * q_idx + if i == 0 { 0 } else { 2 };
                    conn[i] = intern_tip_3d(&mut nodes, &mut tip_map_3d, 2 * (it + 1), ang, cyl_xyz(r, z, th1));
                    conn[4 + i] = intern_tip_3d(&mut nodes, &mut tip_map_3d, 2 * it, ang, cyl_xyz(r, z, th0));
                    conn[16 + i] = intern_tip_3d(&mut nodes, &mut tip_map_3d, 2 * it + 1, ang, cyl_xyz(r, z, thm));
                } else {
                    conn[i] = intern_opt(&mut nodes, &mut node_map, cyl_xyz(r, z, th1));
                    conn[4 + i] = intern_opt(&mut nodes, &mut node_map, cyl_xyz(r, z, th0));
                    conn[16 + i] = intern_opt(&mut nodes, &mut node_map, cyl_xyz(r, z, thm));
                }
                if is_ring1 && i == 3 {
                    let ang = 2 * q_idx + 1;
                    conn[8 + i] = intern_tip_3d(&mut nodes, &mut tip_map_3d, 2 * (it + 1), ang, cyl_xyz(mr, mz, th1));
                    conn[12 + i] = intern_tip_3d(&mut nodes, &mut tip_map_3d, 2 * it, ang, cyl_xyz(mr, mz, th0));
                } else {
                    conn[8 + i] = intern_opt(&mut nodes, &mut node_map, cyl_xyz(mr, mz, th1));
                    conn[12 + i] = intern_opt(&mut nodes, &mut node_map, cyl_xyz(mr, mz, th0));
                }
            }
            elements.push(conn);
        }
    }

    let mut front_nodes = Vec::with_capacity(2 * n_theta + 1);
    for it2 in 0..=(2 * n_theta) {
        let th = FRAC_PI_2 * (it2 as f64) / ((2 * n_theta) as f64);
        front_nodes.push(intern_tip_3d(&mut nodes, &mut tip_map_3d, it2, 0, cyl_xyz(r_tip, 0.0, th)));
    }

    let mut sym_x = Vec::new();
    let mut sym_y = Vec::new();
    let mut ligament = Vec::new();
    for (idx, xyz) in nodes.iter().enumerate() {
        let nid = (idx + 1) as u32;
        let r = (xyz[0] * xyz[0] + xyz[1] * xyz[1]).sqrt();
        if xyz[0].abs() < 1.0e-7 {
            sym_x.push(nid);
        }
        if xyz[1].abs() < 1.0e-7 {
            sym_y.push(nid);
        }
        if xyz[2].abs() < 1.0e-7 && r >= r_tip - 1.0e-7 {
            ligament.push(nid);
        }
    }

    let mut geometry = BTreeMap::new();
    geometry.insert("r_i".into(), r_i);
    geometry.insert("r_o".into(), r_o);
    geometry.insert("t".into(), r_o - r_i);
    geometry.insert("l_half".into(), l_half);
    geometry.insert("a".into(), a);
    geometry.insert("r_box".into(), r_box);

    let mut node_sets = BTreeMap::new();
    node_sets.insert("sym_x".into(), sym_x);
    node_sets.insert("sym_y".into(), sym_y);
    node_sets.insert("ligament".into(), ligament);

    let fix = CrackMeshFixture {
        schema_version: 1,
        name: "bm04_cyl_circ_at025".into(),
        description: "Quarter-symmetry thick-walled hollow cylinder (R_i=100, R_o=200, a/t=0.25)".into(),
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
        face_sets: BTreeMap::new(),
    };
    verify_positive_jacobians(&fix)?;
    Ok(fix)
}

fn write_gzip_fixture(meshes_dir: &Path, fix: &CrackMeshFixture) -> Result<FixtureEntry, String> {
    let json = serde_json::to_vec(fix).map_err(|e| format!("serialize failed: {e}"))?;
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&json).map_err(|e| format!("gzip write failed: {e}"))?;
    let gz = enc.finish().map_err(|e| format!("gzip finish failed: {e}"))?;
    let file_name = format!("{}.json.gz", fix.name);
    fs::write(meshes_dir.join(&file_name), &gz).map_err(|e| format!("write failed: {e}"))?;
    let digest: String = Sha256::digest(&gz).iter().map(|b| format!("{b:02x}")).collect();
    Ok(FixtureEntry {
        name: fix.name.clone(),
        path: file_name,
        sha256: digest,
        bytes: Some(gz.len() as u64),
    })
}

fn load_gzip_fixture(path: &Path) -> Result<CrackMeshFixture, String> {
    let gz = fs::read(path).map_err(|e| format!("read {} failed: {e}", path.display()))?;
    let mut dec = GzDecoder::new(gz.as_slice());
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw).map_err(|e| format!("gzip decode failed: {e}"))?;
    serde_json::from_slice(&raw).map_err(|e| format!("json parse failed: {e}"))
}

fn emit_warp3d_header(s: &mut String, name: &str, fix: &CrackMeshFixture, mat_line: &str, elem_line: &str) {
    s.push_str(&format!("structure {name}\n"));
    s.push_str(&format!("number of nodes {} elements {}\n", fix.nodes.len(), fix.elements.len()));
    s.push_str(mat_line);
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

fn emit_secp_thermal_deck(out_dir: &Path, name: &str, aw: f64) -> Result<(), String> {
    let (w, half_h, t) = (100.0, 200.0, 20.0);
    let fix = build_secp_hex20(w, half_h, t, aw * w, 6);
    let mut s = String::new();
    emit_warp3d_header(
        &mut s,
        name,
        &fix,
        "material steel\n  properties linear e 200000.0 nu 0.3 alpha 1.2e-5\n",
        "type q3disop linear material steel order 14pt center_output short",
    );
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
    s.push_str("loading temp_grad\n  nodal loads\n");
    for (i, xyz) in fix.nodes.iter().enumerate() {
        let dt = -200.0 * (xyz[0] / w - 0.5).powi(2);
        s.push_str(&format!("    {} temperature {:.12e}\n", i + 1, dt));
    }
    s.push_str("loading test\n  nonlinear\n    step 1 temp_grad 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 2\n  minimum iterations 1\n  convergence test norm res tol 0.01\n  time step 1.0e6\n  extrapolate off\n");
    s.push_str("compute displacements for loading test step 1\n");
    s.push_str("domain one\n  symmetric\n");
    s.push_str(&format!(
        "  front nodes {} {} {} q3disop linear verify\n",
        fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2]
    ));
    s.push_str("  normal plane nx 0.0 ny 1.0 nz 0.0\n  function type d\n  q-values automatic rings 1-6\ncompute domain integral\nstop\n");
    fs::write(out_dir.join(format!("{name}.inp")), s).map_err(|e| format!("write deck failed: {e}"))
}

fn emit_cyl_thermal_deck(out_dir: &Path, fix: &CrackMeshFixture) -> Result<(), String> {
    let mut s = String::new();
    emit_warp3d_header(
        &mut s,
        "bm04_cyl_circ_at025_thermal",
        fix,
        "material steel\n  properties linear e 200000.0 nu 0.3 alpha 1.2e-5\n",
        "type q3disop linear material steel order 14pt center_output short",
    );
    s.push_str("constraints\n");
    for &n in &fix.node_sets["sym_x"] {
        s.push_str(&format!("  {n} u 0.0\n"));
    }
    for &n in &fix.node_sets["sym_y"] {
        s.push_str(&format!("  {n} v 0.0\n"));
    }
    for &n in &fix.node_sets["ligament"] {
        s.push_str(&format!("  {n} w 0.0\n"));
    }
    s.push_str("loading temp_grad\n  nodal loads\n");
    for (i, xyz) in fix.nodes.iter().enumerate() {
        let r = (xyz[0] * xyz[0] + xyz[1] * xyz[1]).sqrt();
        let dt = -200.0 * (200.0 / r).ln() / 2.0_f64.ln();
        s.push_str(&format!("    {} temperature {:.12e}\n", i + 1, dt));
    }
    s.push_str("loading test\n  nonlinear\n    step 1 temp_grad 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 2\n  minimum iterations 1\n  convergence test norm res tol 0.01\n  time step 1.0e6\n  extrapolate off\n");
    s.push_str("compute displacements for loading test step 1\n");
    s.push_str("domain one\n  symmetric\n");
    s.push_str(&format!(
        "  front nodes {} {} {} {} {} q3disop linear verify\n",
        fix.front_nodes[10],
        fix.front_nodes[9],
        fix.front_nodes[8],
        fix.front_nodes[7],
        fix.front_nodes[6],
    ));
    s.push_str("  normal plane nx 0.0 ny 0.0 nz 1.0\n  function type b\n  q-values automatic rings 1-6\ncompute domain integral\nstop\n");
    fs::write(out_dir.join("bm04_cyl_circ_at025_thermal.inp"), s)
        .map_err(|e| format!("write deck failed: {e}"))
}

fn emit_secp_residual_deck(out_dir: &Path, name: &str, aw: f64, is_cos: bool) -> Result<(), String> {
    let (w, half_h, t) = (100.0, 200.0, 20.0);
    let (e_mod, nu, sig0) = (206_000.0, 0.3, 100.0);
    let fix = build_secp_hex20(w, half_h, t, aw * w, 6);
    let mut s = String::new();
    s.push_str(&format!("structure {name}\n"));
    s.push_str(&format!("number of nodes {} elements {}\n", fix.nodes.len(), fix.elements.len()));
    s.push_str("material steel\n  properties linear e 206000.0 nu 0.3\n");
    s.push_str(&format!("elements\n  1-{} type q3disop linear material steel order 14pt center_output short\n", fix.elements.len()));
    let ax = nu * (1.0 + nu) / e_mod;
    let ay = -(1.0 - nu * nu) / e_mod;
    s.push_str("thermal expansion coefficients\n");
    s.push_str(&format!(
        "  1-{} x {ax:.12e} y {ay:.12e} z 0.0 ,\n    xy 0.0 xz 0.0 yz 0.0\n",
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
    s.push_str("blocking automatic\n");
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
    s.push_str("loading temp_grad\n  nodal loads\n");
    for (i, xyz) in fix.nodes.iter().enumerate() {
        let syy = if is_cos {
            sig0 * (2.0 * PI * xyz[0] / w).cos()
        } else {
            let xw = xyz[0] / w;
            sig0 * (1.0 - 6.0 * xw + 6.0 * xw * xw)
        };
        s.push_str(&format!("    {} temperature {syy:.12e}\n", i + 1));
    }
    s.push_str("loading test\n  nonlinear\n    step 1 temp_grad 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 2\n  minimum iterations 1\n  convergence test norm res tol 0.01\n  time step 1.0e6\n  extrapolate off\n");
    s.push_str("compute displacements for loading test step 1\n");
    s.push_str("domain one\n  symmetric\n");
    s.push_str(&format!(
        "  front nodes {} {} {} q3disop linear verify\n",
        fix.front_nodes[0], fix.front_nodes[1], fix.front_nodes[2]
    ));
    s.push_str("  normal plane nx 0.0 ny 1.0 nz 0.0\n  function type d\n  q-values automatic rings 1-6\ncompute domain integral\nstop\n");
    fs::write(out_dir.join(format!("{name}.inp")), s).map_err(|e| format!("write deck failed: {e}"))
}

fn emit_butt_weld_deck(out_dir: &Path, meshes_dir: &Path) -> Result<(), String> {
    let fix = load_gzip_fixture(&meshes_dir.join("bm03_plate_at02_ac02.json.gz"))?;
    let t = fix.geometry["t"];
    let (e_mod, nu, sig0) = (206_000.0, 0.3, 100.0);
    let mut s = String::new();
    s.push_str("structure bm05_butt_weld_at02_ac02_p2\n");
    s.push_str(&format!("number of nodes {} elements {}\n", fix.nodes.len(), fix.elements.len()));
    s.push_str("material steel\n  properties linear e 206000.0 nu 0.3\n");
    s.push_str(&format!("elements\n  1-{} type q3disop linear material steel order 14pt center_output short\n", fix.elements.len()));
    let ax = nu / e_mod;
    let ay = -1.0 / e_mod;
    let az = nu / e_mod;
    s.push_str("thermal expansion coefficients\n");
    s.push_str(&format!(
        "  1-{} x {ax:.12e} y {ay:.12e} z {az:.12e} ,\n    xy 0.0 xz 0.0 yz 0.0\n",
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
    s.push_str("blocking automatic\n");
    s.push_str("constraints\n");
    for &n in &fix.node_sets["sym_crack_plane"] {
        s.push_str(&format!("  {n} v 0.0\n"));
    }
    for &n in &fix.node_sets["sym_midplane"] {
        s.push_str(&format!("  {n} u 0.0\n"));
    }
    for &n in &fix.node_sets["fix_rigid_z"] {
        s.push_str(&format!("  {n} w 0.0\n"));
    }
    s.push_str("loading temp_grad\n  nodal loads\n");
    for (i, xyz) in fix.nodes.iter().enumerate() {
        let zt = xyz[2] / t;
        let syy = sig0 * (1.0 - 6.0 * zt + 6.0 * zt * zt);
        s.push_str(&format!("    {} temperature {syy:.12e}\n", i + 1));
    }
    s.push_str("loading test\n  nonlinear\n    step 1 temp_grad 1.0\n");
    s.push_str("nonlinear analysis parameters\n  solution technique direct sparse\n  maximum iterations 2\n  minimum iterations 1\n  convergence test norm res tol 0.01\n  time step 1.0e6\n  extrapolate off\n");
    s.push_str("compute displacements for loading test step 1\n");
    let n_corners = fix.front_nodes.len().div_ceil(2);
    for c_idx in [11_usize, n_corners - 1] {
        let f_idx = 2 * c_idx;
        s.push_str(&format!("domain J{}\n  normal plane nx 0.0 ny 1.0 nz 0.0\n  symmetric\n", c_idx + 1));
        if c_idx + 1 == n_corners {
            s.push_str(&format!(
                "  front nodes {} {} {} q3disop linear verify\n  q-values automatic rings 1-6\n  function type c\n",
                fix.front_nodes[f_idx - 2], fix.front_nodes[f_idx - 1], fix.front_nodes[f_idx]
            ));
        } else {
            s.push_str(&format!(
                "  front nodes {} {} {} {} {} q3disop linear verify\n  q-values automatic rings 1-6\n  function type b\n",
                fix.front_nodes[f_idx - 2], fix.front_nodes[f_idx - 1], fix.front_nodes[f_idx], fix.front_nodes[f_idx + 1], fix.front_nodes[f_idx + 2]
            ));
        }
        s.push_str("  compute domain integral\n");
    }
    s.push_str("stop\n");
    fs::write(out_dir.join("bm05_butt_weld_at02_ac02_p2.inp"), s)
        .map_err(|e| format!("write deck failed: {e}"))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let root = workspace_root();
    let meshes_dir = root.join("crates/fracture_engine/tests/fixtures/meshes");
    let manifest_path = meshes_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path).map_err(|e| format!("read manifest failed: {e}"))?;
    let mut manifest: FixtureManifest =
        serde_json::from_str(&raw).map_err(|e| format!("parse manifest failed: {e}"))?;

    let cyl = build_bm04_thick_cylinder()?;
    let entry = write_gzip_fixture(&meshes_dir, &cyl)?;
    println!("wrote {} ({} elems, {} bytes)", entry.path, cyl.elements.len(), entry.bytes.unwrap_or(0));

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
    fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|e| format!("manifest write failed: {e}"))?;
    println!("total fixture bytes: {total_bytes} / 26214400");

    if let Some(pos) = args.iter().position(|a| a == "--emit-warp3d-decks") {
        let out_dir = args.get(pos + 1).ok_or("--emit-warp3d-decks requires <dir>")?;
        let out_path = Path::new(out_dir);
        fs::create_dir_all(out_path).map_err(|e| format!("mkdir failed: {e}"))?;
        emit_secp_thermal_deck(out_path, "bm04_secp_aw01_thermal", 0.1)?;
        emit_secp_thermal_deck(out_path, "bm04_secp_aw02_thermal", 0.2)?;
        emit_cyl_thermal_deck(out_path, &cyl)?;
        emit_secp_residual_deck(out_path, "bm05_secp_aw01_p2", 0.1, false)?;
        emit_secp_residual_deck(out_path, "bm05_secp_aw02_p2", 0.2, false)?;
        emit_secp_residual_deck(out_path, "bm05_secp_aw01_cos", 0.1, true)?;
        emit_secp_residual_deck(out_path, "bm05_secp_aw02_cos", 0.2, true)?;
        emit_secp_residual_deck(out_path, "bm05_secp_aw03_cos", 0.3, true)?;
        emit_butt_weld_deck(out_path, &meshes_dir)?;
        println!("emitted 9 WARP3D decks to {out_dir}");
    }
    Ok(())
}
