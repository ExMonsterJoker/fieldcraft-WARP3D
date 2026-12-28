//! Multiaxial patch tests across sharp 90° solid mortar-tie creases (Issue #42).
//!
//! Verifies that the crosspoint-modified dual mortar basis (Wohlmuth 2001; Popp et al. 2012,
//! §2.3 & §3.3) eliminates symmetric traction bleeding across sharp 90° solid creases under:
//! - Flat non-matching `Hex8` and `Hex20` L-cavity creases (`σ_yy`, `σ_xx`, `σ_zz`, `τ_xy`)
//! - Full 360° curved 90° cylindrical cavity rim (`Hex20` solid O-grid insert tied along flat
//!   cap `y = 0.5` and curved wall `r = 1.0`, under both axial `σ_yy` and lateral `σ_xx`)
//! - Thermal conduction across a non-matching `Hex20` 90° crease (plus `diagnose_heat` /
//!   `diagnose_structural` parity)

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use fieldcraft_model::{
    BoundaryCondition, Directional, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section, SectionKind, Set,
    Step, Target, Thermal, Tie,
};
use fieldcraft_solver::{Limits, diagnose_heat, diagnose_structural, solve_heat, solve_static};

const YOUNG: f64 = 195_000.0; // MPa
const POISSON: f64 = 0.30;
const STRESS: f64 = 100.0; // MPa

struct BlockBuilder {
    model: Model,
    next_node: u32,
    next_elem: u32,
}

impl BlockBuilder {
    fn new() -> Self {
        let mut model = Model::default();
        model
            .add_material(
                "steel",
                Material {
                    elastic: Some(Elastic::Isotropic { young: YOUNG, poisson: POISSON }),
                    thermal: Some(Thermal { conductivity: Some(Directional::Isotropic(45.0)), ..Thermal::default() }),
                    ..Material::default()
                },
            )
            .unwrap();
        Self { model, next_node: 1, next_elem: 1 }
    }

    fn get_or_insert_node_q(&mut self, qmap: &mut BTreeMap<(i64, i64, i64), u32>, xyz: [f64; 3]) -> u32 {
        let key = ((xyz[0] * 1.0e9).round() as i64, (xyz[1] * 1.0e9).round() as i64, (xyz[2] * 1.0e9).round() as i64);
        if let Some(&id) = qmap.get(&key) {
            return id;
        }
        let id = self.next_node;
        self.next_node += 1;
        self.model.set_node(id, xyz).unwrap();
        qmap.insert(key, id);
        id
    }

    fn add_hex_block_q(
        &mut self,
        qmap: &mut BTreeMap<(i64, i64, i64), u32>,
        nx: usize,
        ny: usize,
        nz: usize,
        quadratic: bool,
        pos: impl Fn(usize, usize, usize) -> [f64; 3],
    ) -> Vec<u32> {
        let scale = if quadratic { 2 } else { 1 };
        let mut elems = Vec::with_capacity(nx * ny * nz);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let (x0, x1) = (scale * ix, scale * (ix + 1));
                    let (y0, y1) = (scale * iy, scale * (iy + 1));
                    let (z0, z1) = (scale * iz, scale * (iz + 1));
                    let mut conn = vec![
                        self.get_or_insert_node_q(qmap, pos(x0, y0, z0)),
                        self.get_or_insert_node_q(qmap, pos(x1, y0, z0)),
                        self.get_or_insert_node_q(qmap, pos(x1, y1, z0)),
                        self.get_or_insert_node_q(qmap, pos(x0, y1, z0)),
                        self.get_or_insert_node_q(qmap, pos(x0, y0, z1)),
                        self.get_or_insert_node_q(qmap, pos(x1, y0, z1)),
                        self.get_or_insert_node_q(qmap, pos(x1, y1, z1)),
                        self.get_or_insert_node_q(qmap, pos(x0, y1, z1)),
                    ];
                    let kind = if quadratic {
                        let (xm, ym, zm) = (x0 + 1, y0 + 1, z0 + 1);
                        conn.extend([
                            self.get_or_insert_node_q(qmap, pos(xm, y0, z0)),
                            self.get_or_insert_node_q(qmap, pos(x1, ym, z0)),
                            self.get_or_insert_node_q(qmap, pos(xm, y1, z0)),
                            self.get_or_insert_node_q(qmap, pos(x0, ym, z0)),
                            self.get_or_insert_node_q(qmap, pos(xm, y0, z1)),
                            self.get_or_insert_node_q(qmap, pos(x1, ym, z1)),
                            self.get_or_insert_node_q(qmap, pos(xm, y1, z1)),
                            self.get_or_insert_node_q(qmap, pos(x0, ym, z1)),
                            self.get_or_insert_node_q(qmap, pos(x0, y0, zm)),
                            self.get_or_insert_node_q(qmap, pos(x1, y0, zm)),
                            self.get_or_insert_node_q(qmap, pos(x1, y1, zm)),
                            self.get_or_insert_node_q(qmap, pos(x0, y1, zm)),
                        ]);
                        ElementKind::Hex20
                    } else {
                        ElementKind::Hex8
                    };
                    let eid = self.next_elem;
                    self.next_elem += 1;
                    self.model.set_element(eid, kind, conn).unwrap();
                    elems.push(eid);
                }
            }
        }
        elems
    }

    fn collect_faces(&self, elems: &[u32], pred: impl Fn(&[[f64; 3]]) -> bool) -> Vec<ElementFace> {
        let mut out = Vec::new();
        for &eid in elems {
            let elem = self.model.element(eid).unwrap();
            for (fi, local) in elem.kind.faces().iter().enumerate() {
                let coords: Vec<[f64; 3]> = local.iter().map(|&li| self.model.node(elem.nodes[li]).unwrap().xyz).collect();
                if pred(&coords) {
                    out.push(ElementFace { element: eid, face: (fi + 1) as u8 });
                }
            }
        }
        out
    }
}

/// Build a `[0, 2] x [0, 2] x [0, 1]` cube partitioned into:
/// - Recessed secondary insert `[0, 1] x [0, 1] x [0, 1]` with `(3, 3, 3)` divisions
/// - Conformal L-shaped host `[0, 2]^2 x [0, 1] \ [0, 1]^2 x [0, 1]` with `(2, 2, 2)` per block
///
/// tied across BOTH the horizontal cap (`y = 1`) and vertical wall (`x = 1`) by a single `Tie`.
fn build_flat_l_crease_model(quadratic: bool) -> (Model, Vec<u32>, Vec<u32>) {
    let mut b = BlockBuilder::new();
    let s = if quadratic { 2 } else { 1 };
    let tol = 1.0e-9;

    let mut sec_map = BTreeMap::new();
    let sec_elems = b.add_hex_block_q(&mut sec_map, 3, 3, 3, quadratic, |ix, iy, iz| {
        [(ix as f64) / ((3 * s) as f64), (iy as f64) / ((3 * s) as f64), (iz as f64) / ((3 * s) as f64)]
    });
    let sec_nodes: Vec<u32> = sec_map.into_values().collect();

    let mut host_map = BTreeMap::new();
    let h_right = b.add_hex_block_q(&mut host_map, 2, 2, 2, quadratic, |ix, iy, iz| {
        [1.0 + (ix as f64) / ((2 * s) as f64), (iy as f64) / ((2 * s) as f64), (iz as f64) / ((2 * s) as f64)]
    });
    let h_top_l = b.add_hex_block_q(&mut host_map, 2, 2, 2, quadratic, |ix, iy, iz| {
        [(ix as f64) / ((2 * s) as f64), 1.0 + (iy as f64) / ((2 * s) as f64), (iz as f64) / ((2 * s) as f64)]
    });
    let h_top_r = b.add_hex_block_q(&mut host_map, 2, 2, 2, quadratic, |ix, iy, iz| {
        [1.0 + (ix as f64) / ((2 * s) as f64), 1.0 + (iy as f64) / ((2 * s) as f64), (iz as f64) / ((2 * s) as f64)]
    });
    let host_elems: Vec<u32> = [h_right, h_top_l, h_top_r].concat();
    let host_nodes: Vec<u32> = host_map.into_values().collect();

    let on_interface = |pts: &[[f64; 3]]| {
        let on_cap = pts.iter().all(|p| (p[1] - 1.0).abs() < tol && p[0] <= 1.0 + tol);
        let on_wall = pts.iter().all(|p| (p[0] - 1.0).abs() < tol && p[1] <= 1.0 + tol);
        on_cap || on_wall
    };
    let sec_faces = b.collect_faces(&sec_elems, on_interface);
    let main_faces = b.collect_faces(&host_elems, on_interface);
    assert!(!sec_faces.is_empty() && !main_faces.is_empty());

    let mut all_elems = sec_elems;
    all_elems.extend(host_elems);
    b.model.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();
    b.model.add_set("sec_crease", Set { faces: sec_faces, ..Set::default() }).unwrap();
    b.model.add_set("main_crease", Set { faces: main_faces, ..Set::default() }).unwrap();
    b.model
        .add_section(
            "solid",
            Section {
                set: "all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
    b.model.add_tie("l_crease", Tie { main: "main_crease".into(), secondary: "sec_crease".into(), position_tolerance: Some(1.0e-3) }).unwrap();

    (b.model, sec_nodes, host_nodes)
}

fn faces_on_plane(m: &Model, elems: &[u32], axis: usize, target_val: f64, tol: f64) -> Vec<ElementFace> {
    let mut out = Vec::new();
    for &eid in elems {
        let elem = m.element(eid).unwrap();
        for (fi, local) in elem.kind.faces().iter().enumerate() {
            if local.iter().all(|&li| (m.node(elem.nodes[li]).unwrap().xyz[axis] - target_val).abs() < tol) {
                out.push(ElementFace { element: eid, face: (fi + 1) as u8 });
            }
        }
    }
    out
}

fn find_node_at(m: &Model, nodes: &[u32], target: [f64; 3], tol: f64) -> u32 {
    nodes
        .iter()
        .copied()
        .find(|&nid| {
            let p = m.node(nid).unwrap().xyz;
            (p[0] - target[0]).abs() < tol && (p[1] - target[1]).abs() < tol && (p[2] - target[2]).abs() < tol
        })
        .unwrap_or_else(|| panic!("node not found at {target:?}"))
}

fn solve_flat_stress_case(quadratic: bool, case: &str) {
    let (mut m, sec_nodes, host_nodes) = build_flat_l_crease_model(quadratic);
    let all_nodes: Vec<u32> = sec_nodes.iter().chain(&host_nodes).copied().collect();
    let all_elems = m.set("all").unwrap().elements.clone();
    let tol = 1.0e-9;

    let mut diag_m = m.clone();
    diag_m.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();
    let diag = diagnose_structural(&diag_m, &Limits::default()).expect("diagnose_structural");
    let st = &diag.ties[0];
    assert_eq!(st.untied_nodes, 0, "{case} quad={quadratic}: untied={}", st.untied_nodes);
    assert_eq!(st.negative_total_nodes, 0, "{case} quad={quadratic}: neg={}", st.negative_total_nodes);
    assert!(
        st.min_coverage_ratio >= 0.999 && st.max_coverage_ratio <= 1.001,
        "{case} quad={quadratic}: cov=[{}, {}]",
        st.min_coverage_ratio,
        st.max_coverage_ratio
    );

    let mut step = Step::new("Load", Procedure::Static {});
    let exact: Box<dyn Fn([f64; 3]) -> [f64; 3]> = match case {
        "sigma_yy" | "sigma_xx" | "sigma_zz" => {
            let mut x0 = Vec::new();
            let mut y0 = Vec::new();
            let mut z0 = Vec::new();
            for &nid in &all_nodes {
                let p = m.node(nid).unwrap().xyz;
                if p[0].abs() < tol {
                    x0.push(nid);
                }
                if p[1].abs() < tol {
                    y0.push(nid);
                }
                if p[2].abs() < tol {
                    z0.push(nid);
                }
            }
            m.add_set("x0", Set { nodes: x0, ..Set::default() }).unwrap();
            m.add_set("y0", Set { nodes: y0, ..Set::default() }).unwrap();
            m.add_set("z0", Set { nodes: z0, ..Set::default() }).unwrap();
            m.add_boundary_condition(
                "sym_x",
                BoundaryCondition::Displacement { target: Target::Set("x0".into()), values: [Some(0.0), None, None, None, None, None] },
            )
            .unwrap();
            m.add_boundary_condition(
                "sym_y",
                BoundaryCondition::Displacement { target: Target::Set("y0".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
            m.add_boundary_condition(
                "sym_z",
                BoundaryCondition::Displacement { target: Target::Set("z0".into()), values: [None, None, Some(0.0), None, None, None] },
            )
            .unwrap();
            step.boundary_conditions.extend(["sym_x".into(), "sym_y".into(), "sym_z".into()]);

            let (axis, target_val) = match case {
                "sigma_xx" => (0usize, 2.0),
                "sigma_yy" => (1usize, 2.0),
                _ => (2usize, 1.0),
            };
            let load_faces = faces_on_plane(&m, &all_elems, axis, target_val, tol);
            m.add_set("loaded", Set { faces: load_faces, ..Set::default() }).unwrap();
            m.add_load("tension", Load::Pressure { set: "loaded".into(), magnitude: -STRESS }).unwrap();
            step.loads.insert("tension".into());

            let e_s = STRESS / YOUNG;
            let nu_s = -POISSON * STRESS / YOUNG;
            match case {
                "sigma_xx" => Box::new(move |p| [e_s * p[0], nu_s * p[1], nu_s * p[2]]),
                "sigma_yy" => Box::new(move |p| [nu_s * p[0], e_s * p[1], nu_s * p[2]]),
                _ => Box::new(move |p| [nu_s * p[0], nu_s * p[1], e_s * p[2]]),
            }
        }
        "tau_xy" => {
            let g_mod = YOUNG / (2.0 * (1.0 + POISSON));
            let gamma_half = STRESS / (2.0 * g_mod);
            let ex_fn = move |p: [f64; 3]| [gamma_half * p[1], gamma_half * p[0], 0.0];

            // Pure-shear Neumann tractions on the 4 outer faces (zero Dirichlet on secondary nodes).
            for (name, axis, coord, vector) in [
                ("ty_pos", 1usize, 2.0, [STRESS, 0.0, 0.0]),
                ("ty_neg", 1usize, 0.0, [-STRESS, 0.0, 0.0]),
                ("tx_pos", 0usize, 2.0, [0.0, STRESS, 0.0]),
                ("tx_neg", 0usize, 0.0, [0.0, -STRESS, 0.0]),
            ] {
                let faces = faces_on_plane(&m, &all_elems, axis, coord, tol);
                m.add_set(name, Set { faces, ..Set::default() }).unwrap();
                m.add_load(name, Load::Traction { set: name.into(), vector }).unwrap();
                step.loads.insert(name.into());
            }

            // Pin exactly 6 rigid-body DOFs on 3 host-only outer corner nodes.
            for (name, xyz, mask) in [
                ("pin_a", [2.0, 2.0, 0.0], [true, true, true]),
                ("pin_b", [2.0, 2.0, 1.0], [true, true, false]),
                ("pin_c", [2.0, 0.0, 0.0], [true, false, false]),
            ] {
                let nid = find_node_at(&m, &host_nodes, xyz, tol);
                let u = ex_fn(xyz);
                m.add_set(name, Set { nodes: vec![nid], ..Set::default() }).unwrap();
                m.add_boundary_condition(
                    name,
                    BoundaryCondition::Displacement {
                        target: Target::Set(name.into()),
                        values: [mask[0].then_some(u[0]), mask[1].then_some(u[1]), mask[2].then_some(u[2]), None, None, None],
                    },
                )
                .unwrap();
                step.boundary_conditions.insert(name.into());
            }

            Box::new(ex_fn)
        }
        _ => unreachable!(),
    };

    m.add_step(step, None).unwrap();
    let sol = solve_static(&m, Some("Load"), &Limits::default()).expect("solve_static");

    let mut max_err = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (&nid, &u) in sol.nodes.iter().zip(&sol.displacement) {
        let p = m.node(nid).unwrap().xyz;
        let u_ex = exact(p);
        for k in 0..3 {
            max_err = max_err.max((u[k] - u_ex[k]).abs());
            max_ref = max_ref.max(u_ex[k].abs());
        }
    }
    let rel_err = max_err / max_ref.max(1.0e-30);
    eprintln!("[flat_crease quad={quadratic} {case}] max_abs_err={max_err:.3e} rel_err={rel_err:.3e}");
    assert!(rel_err < 1.0e-11, "flat crease {case} (quad={quadratic}): rel_err={rel_err:.3e}");
}

#[test]
fn flat_90deg_crease_hex8_multiaxial_patch_tests() {
    for case in ["sigma_yy", "sigma_xx", "sigma_zz", "tau_xy"] {
        solve_flat_stress_case(false, case);
    }
}

#[test]
fn flat_90deg_crease_hex20_multiaxial_patch_tests() {
    for case in ["sigma_yy", "sigma_xx", "sigma_zz", "tau_xy"] {
        solve_flat_stress_case(true, case);
    }
}

/// Add a radial cylindrical sector in the `(x, z)` plane (axis `+Y`), keeping positive Jacobian
/// `(e_r × e_y) · dp/dθ = +r > 0`.
fn add_radial_sector(
    b: &mut BlockBuilder,
    qmap: &mut BTreeMap<(i64, i64, i64), u32>,
    sector: usize,
    y0: f64,
    y1: f64,
    n_side: usize,
    n_rad: usize,
    ny: usize,
    inner_pt: impl Fn(f64) -> [f64; 2],
    r_outer: f64,
) -> Vec<u32> {
    let th0 = -FRAC_PI_4 + (sector as f64) * FRAC_PI_2;
    let nr2 = (2 * n_rad) as f64;
    let ny2 = (2 * ny) as f64;
    let ns2 = (2 * n_side) as f64;
    b.add_hex_block_q(qmap, n_rad, ny, n_side, true, |ir, iy, it| {
        let fr = (ir as f64) / nr2;
        let ft = (it as f64) / ns2;
        let y = y0 + (y1 - y0) * (iy as f64) / ny2;
        let pin = inner_pt(ft);
        let th = th0 + FRAC_PI_2 * ft;
        let pout = [r_outer * th.cos(), r_outer * th.sin()];
        [pin[0] + fr * (pout[0] - pin[0]), y, pin[1] + fr * (pout[1] - pin[1])]
    })
}

/// Add a solid 5-block O-grid `Hex20` cylinder (`r in [0, r_outer], y in [y0, y1]`).
fn add_solid_cyl_ogrid(
    b: &mut BlockBuilder,
    qmap: &mut BTreeMap<(i64, i64, i64), u32>,
    r_outer: f64,
    y0: f64,
    y1: f64,
    n_side: usize,
    n_rad: usize,
    ny: usize,
) -> Vec<u32> {
    let a = 0.45 * r_outer;
    let ns2 = (2 * n_side) as f64;
    let ny2 = (2 * ny) as f64;
    let mut elems = b.add_hex_block_q(qmap, n_side, ny, n_side, true, |ix, iy, iz| {
        [-a + 2.0 * a * (ix as f64) / ns2, y0 + (y1 - y0) * (iy as f64) / ny2, -a + 2.0 * a * (iz as f64) / ns2]
    });
    // Sector inner edges matching the 4 faces of `[-a, a]^2` in CCW `(x, z)` order from `-pi/4`.
    elems.extend(add_radial_sector(b, qmap, 0, y0, y1, n_side, n_rad, ny, |t| [a, -a + 2.0 * a * t], r_outer));
    elems.extend(add_radial_sector(b, qmap, 1, y0, y1, n_side, n_rad, ny, |t| [a - 2.0 * a * t, a], r_outer));
    elems.extend(add_radial_sector(b, qmap, 2, y0, y1, n_side, n_rad, ny, |t| [-a, a - 2.0 * a * t], r_outer));
    elems.extend(add_radial_sector(b, qmap, 3, y0, y1, n_side, n_rad, ny, |t| [-a + 2.0 * a * t, -a], r_outer));
    elems
}

/// Add a conformal 4-sector hollow `Hex20` sleeve (`r in [r_in, r_out], y in [y0, y1]`) matching
/// the outer boundary of [`add_solid_cyl_ogrid`] with the same `n_side`.
fn add_hollow_cyl_sleeve(
    b: &mut BlockBuilder,
    qmap: &mut BTreeMap<(i64, i64, i64), u32>,
    r_in: f64,
    r_out: f64,
    y0: f64,
    y1: f64,
    n_side: usize,
    n_rad: usize,
    ny: usize,
) -> Vec<u32> {
    let mut elems = Vec::new();
    for sector in 0..4 {
        let th0 = -FRAC_PI_4 + (sector as f64) * FRAC_PI_2;
        elems.extend(add_radial_sector(
            b,
            qmap,
            sector,
            y0,
            y1,
            n_side,
            n_rad,
            ny,
            |t| {
                let th = th0 + FRAC_PI_2 * t;
                [r_in * th.cos(), r_in * th.sin()]
            },
            r_out,
        ));
    }
    elems
}

/// Build a full 360° solid O-grid `Hex20` cylinder (`r in [0, 1.6], y in [0, 1.0]`) with a
/// recessed solid cylindrical insert (`r in [0, 1.0], y in [0, 0.5]`), non-matching 5:4
/// circumferential ratio (`n_side = 5` -> `n_theta = 20`, `18°` vs `n_side = 4` -> `n_theta = 16`,
/// `22.5°`), tied along BOTH the flat cap `y = 0.5` and curved cylinder wall `r = 1.0`.
fn build_curved_cyl_rim_model() -> (Model, Vec<u32>, Vec<u32>) {
    let mut b = BlockBuilder::new();
    let r_tie = 1.0_f64;
    let r_out = 1.6_f64;
    let h_mid = 0.5_f64;
    let h_top = 1.0_f64;
    let tol = 1.0e-7;

    let mut sec_map = BTreeMap::new();
    let sec_elems = add_solid_cyl_ogrid(&mut b, &mut sec_map, r_tie, 0.0, h_mid, 5, 2, 2);
    let sec_nodes: Vec<u32> = sec_map.into_values().collect();

    let mut host_map = BTreeMap::new();
    let mut host_elems = add_hollow_cyl_sleeve(&mut b, &mut host_map, r_tie, r_out, 0.0, h_mid, 4, 2, 2);
    host_elems.extend(add_solid_cyl_ogrid(&mut b, &mut host_map, r_tie, h_mid, h_top, 4, 2, 2));
    host_elems.extend(add_hollow_cyl_sleeve(&mut b, &mut host_map, r_tie, r_out, h_mid, h_top, 4, 2, 2));
    let host_nodes: Vec<u32> = host_map.into_values().collect();

    let on_rim_interface = |pts: &[[f64; 3]]| {
        let on_cap = pts.iter().all(|p| (p[1] - h_mid).abs() < tol && p[0].hypot(p[2]) <= r_tie + tol);
        let on_wall = pts.iter().all(|p| (p[0].hypot(p[2]) - r_tie).abs() < tol && p[1] <= h_mid + tol);
        on_cap || on_wall
    };
    let sec_faces = b.collect_faces(&sec_elems, on_rim_interface);
    let main_faces = b.collect_faces(&host_elems, on_rim_interface);
    assert!(!sec_faces.is_empty() && !main_faces.is_empty());

    let mut all_elems = sec_elems;
    all_elems.extend(host_elems);
    b.model.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();
    b.model.add_set("sec_rim", Set { faces: sec_faces, ..Set::default() }).unwrap();
    b.model.add_set("main_rim", Set { faces: main_faces, ..Set::default() }).unwrap();
    b.model
        .add_section(
            "solid",
            Section {
                set: "all".into(),
                material: "steel".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
    b.model.add_tie("cyl_rim_tie", Tie { main: "main_rim".into(), secondary: "sec_rim".into(), position_tolerance: Some(0.02) }).unwrap();

    (b.model, sec_nodes, host_nodes)
}

#[test]
fn curved_90deg_cyl_rim_hex20_sigma_yy_and_sigma_xx() {
    let tol = 1.0e-7;
    let e_s = STRESS / YOUNG;
    let nu_s = -POISSON * STRESS / YOUNG;

    for case in ["sigma_yy", "sigma_xx"] {
        let (mut m, sec_nodes, host_nodes) = build_curved_cyl_rim_model();

        let mut diag_m = m.clone();
        diag_m.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();
        let diag = diagnose_structural(&diag_m, &Limits::default()).expect("diagnose_structural");
        let st = &diag.ties[0];
        eprintln!(
            "[curved_rim {case}] untied={} neg={} cov=[{:.5}, {:.5}] max_gap={:.3e} max_chord={:.3e}",
            st.untied_nodes, st.negative_total_nodes, st.min_coverage_ratio, st.max_coverage_ratio, st.max_normal_gap, st.max_chord_separation
        );
        assert_eq!(st.untied_nodes, 0, "curved_rim {case}: untied={}", st.untied_nodes);
        assert_eq!(st.negative_total_nodes, 0, "curved_rim {case}: neg={}", st.negative_total_nodes);
        assert!(
            st.min_coverage_ratio >= 0.99 && st.max_coverage_ratio <= 1.05,
            "curved_rim {case}: cov=[{}, {}]",
            st.min_coverage_ratio,
            st.max_coverage_ratio
        );

        let exact = |p: [f64; 3]| match case {
            "sigma_yy" => [nu_s * p[0], e_s * p[1], nu_s * p[2]],
            _ => [e_s * p[0], nu_s * p[1], nu_s * p[2]],
        };

        let mut step = Step::new("Load", Procedure::Static {});
        // Exact flat symmetry plane y = 0 on both insert and host.
        let y0_nodes: Vec<u32> = sec_nodes.iter().chain(&host_nodes).copied().filter(|&nid| m.node(nid).unwrap().xyz[1].abs() < tol).collect();
        m.add_set("y0_sym", Set { nodes: y0_nodes, ..Set::default() }).unwrap();
        m.add_boundary_condition(
            "bc_y0",
            BoundaryCondition::Displacement { target: Target::Set("y0_sym".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
        step.boundary_conditions.insert("bc_y0".into());

        // Prescribe exact displacement ONLY on host outer boundary (y = 1.0 and r = 1.6).
        for (idx, &nid) in host_nodes.iter().enumerate() {
            let p = m.node(nid).unwrap().xyz;
            let r = p[0].hypot(p[2]);
            let on_y1 = (p[1] - 1.0).abs() < tol;
            let on_rout = (r - 1.6).abs() < tol;
            if on_y1 || on_rout {
                let u = exact(p);
                let sn = format!("d_{idx}");
                let bn = format!("bd_{idx}");
                m.add_set(&sn, Set { nodes: vec![nid], ..Set::default() }).unwrap();
                m.add_boundary_condition(
                    &bn,
                    BoundaryCondition::Displacement { target: Target::Set(sn), values: [Some(u[0]), Some(u[1]), Some(u[2]), None, None, None] },
                )
                .unwrap();
                step.boundary_conditions.insert(bn);
            }
        }
        m.add_step(step, None).unwrap();
        let sol = solve_static(&m, Some("Load"), &Limits::default()).expect("solve_static curved rim");

        let mut max_err = 0.0_f64;
        let mut max_ref = 0.0_f64;
        let mut worst = (0u32, [0.0; 3], [0.0; 3], [0.0; 3]);
        for (&nid, &u) in sol.nodes.iter().zip(&sol.displacement) {
            let p = m.node(nid).unwrap().xyz;
            let u_ex = exact(p);
            for k in 0..3 {
                let e = (u[k] - u_ex[k]).abs();
                if e > max_err {
                    max_err = e;
                    worst = (nid, p, u, u_ex);
                }
                max_ref = max_ref.max(u_ex[k].abs());
            }
        }
        let rel_err = max_err / max_ref.max(1.0e-30);
        eprintln!(
            "[curved_rim {case}] max_abs_err={max_err:.3e} rel_err={rel_err:.3e} worst=node {} r={:.4} y={:.4} du=[{:.3e},{:.3e},{:.3e}]",
            worst.0,
            worst.1[0].hypot(worst.1[2]),
            worst.1[1],
            worst.2[0] - worst.3[0],
            worst.2[1] - worst.3[1],
            worst.2[2] - worst.3[2]
        );
        assert!(rel_err < 5.0e-3, "curved_rim {case}: rel_err={rel_err:.3e}");
    }
}

#[test]
fn thermal_90deg_crease_hex20_patch_test_and_parity() {
    let (mut m, _sec_nodes, host_nodes) = build_flat_l_crease_model(true);
    let all_elems = m.set("all").unwrap().elements.clone();
    let tol = 1.0e-9;

    let mut diag_m = m.clone();
    diag_m.add_step(Step::new("Diag", Procedure::HeatTransfer { transient: None }), None).unwrap();
    let dh = diagnose_heat(&diag_m, &Limits::default()).expect("diagnose_heat");
    let mut ds_m = m.clone();
    ds_m.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();
    let ds = diagnose_structural(&ds_m, &Limits::default()).expect("diagnose_structural");
    assert_eq!(ds.ties[0].tied_secondary_nodes, dh.ties[0].tied_secondary_nodes);
    assert_eq!(ds.ties[0].untied_secondary_nodes, dh.ties[0].untied_secondary_nodes);
    assert_eq!(dh.ties[0].untied_nodes, 0);

    let t_exact = |p: [f64; 3]| 300.0 + 10.0 * p[0] + 25.0 * p[1] - 5.0 * p[2];
    let mut step = Step::new("Heat", Procedure::HeatTransfer { transient: None });
    // Exact Neumann fluxes `q_in = k * (grad T · n_out)` for k = 45.0, grad T = (10, 25, -5).
    for (name, axis, coord, flux) in [
        ("fx_pos", 0usize, 2.0, 450.0),
        ("fx_neg", 0usize, 0.0, -450.0),
        ("fy_pos", 1usize, 2.0, 1125.0),
        ("fy_neg", 1usize, 0.0, -1125.0),
        ("fz_pos", 2usize, 1.0, -225.0),
        ("fz_neg", 2usize, 0.0, 225.0),
    ] {
        let faces = faces_on_plane(&m, &all_elems, axis, coord, tol);
        m.add_set(name, Set { faces, ..Set::default() }).unwrap();
        m.add_load(name, Load::SurfaceFlux { set: name.into(), flux }).unwrap();
        step.loads.insert(name.into());
    }
    // Pin a single host-only corner node to fix the additive temperature constant.
    let pin_xyz = [2.0, 2.0, 1.0];
    let pin_nid = find_node_at(&m, &host_nodes, pin_xyz, tol);
    m.add_set("ht_pin", Set { nodes: vec![pin_nid], ..Set::default() }).unwrap();
    m.add_boundary_condition("ht_pin", BoundaryCondition::Temperature { target: Target::Set("ht_pin".into()), value: t_exact(pin_xyz) }).unwrap();
    step.boundary_conditions.insert("ht_pin".into());

    m.add_step(step, None).unwrap();
    let sol = solve_heat(&m, Some("Heat"), &Limits::default()).expect("solve_heat");
    let mut max_err = 0.0_f64;
    for (&nid, &t) in sol.nodes.iter().zip(sol.temperature()) {
        let p = m.node(nid).unwrap().xyz;
        max_err = max_err.max((t - t_exact(p)).abs());
    }
    let rel_err = max_err / 350.0;
    eprintln!("[thermal_crease hex20] max_abs_err={max_err:.3e} rel_err={rel_err:.3e}");
    assert!(rel_err < 1.0e-11, "thermal crease rel_err={rel_err:.3e}");
}
