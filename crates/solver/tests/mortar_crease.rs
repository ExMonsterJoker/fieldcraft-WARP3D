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

use fieldcraft_fem::mortar::shape;
use fieldcraft_fem::quadrature::gauss_legendre;
use fieldcraft_model::{
    BoundaryCondition, Directional, Distribution, Elastic, ElementFace, ElementKind, Formulation, Load, Material, Model, Procedure, Section,
    SectionKind, Set, Step, Symmetry, Target, Thermal, Tie,
};
use fieldcraft_solver::analysis::reduction_for_step;
use fieldcraft_solver::system::Mesh;
use fieldcraft_solver::tie::rows as tie_rows;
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
/// - Recessed secondary insert `[0, 1] x [0, 1] x [0, 1]` with `sec_divs` divisions
/// - Conformal L-shaped host `[0, 2]^2 x [0, 1] \ [0, 1]^2 x [0, 1]` with `host_divs` per block
///
/// tied across BOTH the horizontal cap (`y = 1`) and vertical wall (`x = 1`) by a single `Tie`.
fn build_flat_l_crease_model_with_divs(quadratic: bool, sec_divs: [usize; 3], host_divs: [usize; 3]) -> (Model, Vec<u32>, Vec<u32>) {
    let mut b = BlockBuilder::new();
    let s = if quadratic { 2 } else { 1 };
    let tol = 1.0e-9;

    let [sx, sy, sz] = sec_divs;
    let [hx, hy, hz] = host_divs;

    let mut sec_map = BTreeMap::new();
    let sec_elems = b.add_hex_block_q(&mut sec_map, sx, sy, sz, quadratic, |ix, iy, iz| {
        [(ix as f64) / ((sx * s) as f64), (iy as f64) / ((sy * s) as f64), (iz as f64) / ((sz * s) as f64)]
    });
    let sec_nodes: Vec<u32> = sec_map.into_values().collect();

    let mut host_map = BTreeMap::new();
    let h_right = b.add_hex_block_q(&mut host_map, hx, hy, hz, quadratic, |ix, iy, iz| {
        [1.0 + (ix as f64) / ((hx * s) as f64), (iy as f64) / ((hy * s) as f64), (iz as f64) / ((hz * s) as f64)]
    });
    let h_top_l = b.add_hex_block_q(&mut host_map, hx, hy, hz, quadratic, |ix, iy, iz| {
        [(ix as f64) / ((hx * s) as f64), 1.0 + (iy as f64) / ((hy * s) as f64), (iz as f64) / ((hz * s) as f64)]
    });
    let h_top_r = b.add_hex_block_q(&mut host_map, hx, hy, hz, quadratic, |ix, iy, iz| {
        [1.0 + (ix as f64) / ((hx * s) as f64), 1.0 + (iy as f64) / ((hy * s) as f64), (iz as f64) / ((hz * s) as f64)]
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

fn build_flat_l_crease_model(quadratic: bool) -> (Model, Vec<u32>, Vec<u32>) {
    build_flat_l_crease_model_with_divs(quadratic, [3, 3, 3], [2, 2, 2])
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
            st.min_coverage_ratio >= 0.998 && st.max_coverage_ratio <= 1.002,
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
        let max_rel = if case == "sigma_yy" { 2.0e-4 } else { 5.0e-3 };
        assert!(rel_err < max_rel, "curved_rim {case}: rel_err={rel_err:.3e} >= {max_rel:.3e}");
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

fn solve_pure_bending_level(label: &str, sec_divs: [usize; 3], host_divs: [usize; 3]) -> (f64, f64) {
    let (mut m, _sec_nodes, host_nodes) = build_flat_l_crease_model_with_divs(true, sec_divs, host_divs);
    let all_elems = m.set("all").unwrap().elements.clone();
    let tol = 1.0e-9;

    let mut diag_m = m.clone();
    diag_m.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();
    let diag = diagnose_structural(&diag_m, &Limits::default()).expect("diagnose_structural");
    let st = &diag.ties[0];
    assert_eq!(st.untied_nodes, 0, "{label}: untied={}", st.untied_nodes);
    assert_eq!(st.negative_total_nodes, 0, "{label}: neg={}", st.negative_total_nodes);

    let kappa = STRESS / YOUNG;
    let exact_u = |p: [f64; 3]| -> [f64; 3] {
        let ym = p[1] - 1.0;
        [
            kappa * p[0] * ym,
            -0.5 * kappa * p[0] * p[0] - 0.5 * POISSON * kappa * ym * ym + 0.5 * POISSON * kappa * p[2] * p[2],
            -POISSON * kappa * p[2] * ym,
        ]
    };
    let exact_sig = |p: [f64; 3]| -> [f64; 6] { [STRESS * (p[1] - 1.0), 0.0, 0.0, 0.0, 0.0, 0.0] };

    // Consistent 3x3 Gauss-Legendre nodal forces on flat x = 0 (t_x = -sigma_xx) and
    // x = 2 (t_x = +sigma_xx) quad8 faces.
    let gp = gauss_legendre(3);
    let mut nodal_f: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    for (x_val, sign) in [(0.0_f64, -1.0_f64), (2.0_f64, 1.0_f64)] {
        for ef in faces_on_plane(&m, &all_elems, 0, x_val, tol) {
            let elem = m.element(ef.element).unwrap();
            let local = elem.kind.faces()[(ef.face - 1) as usize];
            assert_eq!(local.len(), 8);
            let nids: Vec<u32> = local.iter().map(|&li| elem.nodes[li]).collect();
            let xs: Vec<[f64; 3]> = nids.iter().map(|&nid| m.node(nid).unwrap().xyz).collect();
            let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut zmin, mut zmax) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in &xs {
                ymin = ymin.min(p[1]);
                ymax = ymax.max(p[1]);
                zmin = zmin.min(p[2]);
                zmax = zmax.max(p[2]);
            }
            let jac = 0.25 * (ymax - ymin) * (zmax - zmin);
            for &(xi, wx) in gp {
                for &(eta, wy) in gp {
                    let n = shape(8, [xi, eta]);
                    let mut y_gp = 0.0;
                    for a in 0..8 {
                        y_gp += n[a] * xs[a][1];
                    }
                    let tx = sign * STRESS * (y_gp - 1.0);
                    let wj = wx * wy * jac;
                    for a in 0..8 {
                        nodal_f.entry(nids[a]).or_insert([0.0; 3])[0] += wj * n[a] * tx;
                    }
                }
            }
        }
    }

    let mut step = Step::new("Bend", Procedure::Static {});
    for (nid, fvec) in nodal_f {
        let sname = format!("fn_{nid}");
        let lname = format!("ln_{nid}");
        m.add_set(&sname, Set { nodes: vec![nid], ..Set::default() }).unwrap();
        m.add_load(&lname, Load::Force { target: Target::Set(sname), vector: fvec, distribution: Distribution::Total }).unwrap();
        step.loads.insert(lname);
    }

    // Pin exactly 6 rigid-body DOFs on 3 host-only outer corner nodes.
    for (name, xyz, mask) in [
        ("pin_a", [2.0, 2.0, 0.0], [true, true, true]),
        ("pin_b", [2.0, 2.0, 1.0], [true, true, false]),
        ("pin_c", [2.0, 0.0, 0.0], [true, false, false]),
    ] {
        let nid = find_node_at(&m, &host_nodes, xyz, tol);
        let u = exact_u(xyz);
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

    m.add_step(step, None).unwrap();
    let sol = solve_static(&m, Some("Bend"), &Limits::default()).expect("solve_static bending");

    let mut max_u_err = 0.0_f64;
    let mut max_u_ref = 0.0_f64;
    let mut max_sig_err = 0.0_f64;
    for (i, &nid) in sol.nodes.iter().enumerate() {
        let p = m.node(nid).unwrap().xyz;
        let ue = exact_u(p);
        let se = exact_sig(p);
        for (k, &u_val) in ue.iter().enumerate() {
            max_u_err = max_u_err.max((sol.displacement[i][k] - u_val).abs());
            max_u_ref = max_u_ref.max(u_val.abs());
        }
        for (k, &s_val) in se.iter().enumerate() {
            max_sig_err = max_sig_err.max((sol.stress[i][k] - s_val).abs());
        }
    }
    let rel_u = max_u_err / max_u_ref.max(1.0e-30);
    let rel_sig = max_sig_err / STRESS;
    eprintln!(
        "[bending {label}] elems={} untied={} neg={} cov=[{:.5}, {:.5}] max_u_err={max_u_err:.3e} rel_u={rel_u:.3e} max_sig_err={max_sig_err:.3e} rel_sig={rel_sig:.3e}",
        all_elems.len(),
        st.untied_nodes,
        st.negative_total_nodes,
        st.min_coverage_ratio,
        st.max_coverage_ratio
    );
    (rel_u, rel_sig)
}

#[test]
fn linear_bending_hex20_90deg_crease_refinement_test() {
    let (rel_u_c, rel_sig_c) = solve_pure_bending_level("coarse_3x3x2_vs_2x2x1", [3, 3, 2], [2, 2, 1]);
    let (rel_u_f, rel_sig_f) = solve_pure_bending_level("fine_6x6x4_vs_4x4x2", [6, 6, 4], [4, 4, 2]);
    let u_ratio = rel_u_c / rel_u_f.max(1.0e-30);
    let sig_ratio = rel_sig_c / rel_sig_f.max(1.0e-30);
    eprintln!("[bending refinement] u_ratio={u_ratio:.3} (order={:.2}) sig_ratio={sig_ratio:.3} (order={:.2})", u_ratio.log2(), sig_ratio.log2());
    assert!(rel_u_c.is_finite() && rel_u_f.is_finite() && rel_sig_c.is_finite() && rel_sig_f.is_finite());
    assert!(rel_u_c < 5.0e-3 && rel_u_f < 1.5e-3, "bending displacement error too large: coarse={rel_u_c:.3e}, fine={rel_u_f:.3e}");
    assert!(u_ratio > 3.5, "bending displacement must converge ~O(h^2): ratio={u_ratio:.3}");
    assert!(rel_sig_c < 1.0e-1 && rel_sig_f < 5.0e-2, "bending stress error too large: coarse={rel_sig_c:.3e}, fine={rel_sig_f:.3e}");
    assert!(sig_ratio > 1.8, "bending stress must converge ~O(h^1): ratio={sig_ratio:.3}");
}

fn solve_inclined_symmetry_subcase(subcase: &str, fix_wall_x1: bool) {
    let (mut m, sec_nodes, host_nodes) = build_flat_l_crease_model_with_divs(true, [3, 3, 2], [2, 2, 1]);
    let tol = 1.0e-9;

    // Shift origin to crease endpoint [1, 1, 0] and rotate by 30 deg about X.
    let theta = 30.0_f64.to_radians();
    let (st_ang, ct_ang) = theta.sin_cos();
    let ex = [1.0_f64, 0.0, 0.0];
    let ey = [0.0_f64, ct_ang, st_ang];
    let ez = [0.0_f64, -st_ang, ct_ang];
    let to_world = |pl: [f64; 3]| -> [f64; 3] {
        [pl[0] * ex[0] + pl[1] * ey[0] + pl[2] * ez[0], pl[0] * ex[1] + pl[1] * ey[1] + pl[2] * ez[1], pl[0] * ex[2] + pl[1] * ey[2] + pl[2] * ez[2]]
    };
    let mut local_coords: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let all_nids: Vec<u32> = m.nodes().keys().copied().collect();
    for nid in all_nids {
        let p = m.node(nid).unwrap().xyz;
        let pl = [p[0] - 1.0, p[1] - 1.0, p[2]];
        local_coords.insert(nid, pl);
        m.set_node(nid, to_world(pl)).unwrap();
    }

    let all_elems = m.set("all").unwrap().elements.clone();
    let z0_nodes: Vec<u32> = sec_nodes.iter().chain(&host_nodes).copied().filter(|nid| local_coords[nid][2].abs() < tol).collect();
    let crease_origin = sec_nodes
        .iter()
        .copied()
        .find(|nid| {
            let pl = local_coords[nid];
            pl[0].abs() < tol && pl[1].abs() < tol && pl[2].abs() < tol
        })
        .expect("crease origin node");
    let host_pin = host_nodes
        .iter()
        .copied()
        .find(|nid| {
            let pl = local_coords[nid];
            (pl[0] - 1.0).abs() < tol && pl[1].abs() < tol && pl[2].abs() < tol
        })
        .expect("host pin node");

    let mut step = Step::new("InclSym", Procedure::Static {});
    m.add_set("z0_all", Set { nodes: z0_nodes, ..Set::default() }).unwrap();
    m.add_boundary_condition("sym_z0", BoundaryCondition::Symmetry { target: Target::Set("z0_all".into()), plane: Symmetry::Normal(ez) }).unwrap();
    step.boundary_conditions.insert("sym_z0".into());

    m.add_set("crease_origin", Set { nodes: vec![crease_origin], ..Set::default() }).unwrap();
    m.add_boundary_condition("fix_origin", BoundaryCondition::Fixed { target: Target::Set("crease_origin".into()) }).unwrap();
    step.boundary_conditions.insert("fix_origin".into());

    m.add_set("host_pin", Set { nodes: vec![host_pin], ..Set::default() }).unwrap();
    m.add_boundary_condition("sym_host_pin", BoundaryCondition::Symmetry { target: Target::Set("host_pin".into()), plane: Symmetry::Normal(ey) })
        .unwrap();
    step.boundary_conditions.insert("sym_host_pin".into());

    if fix_wall_x1 {
        let wall_x1: Vec<u32> = sec_nodes.iter().chain(&host_nodes).copied().filter(|nid| local_coords[nid][0].abs() < tol).collect();
        m.add_set("wall_x1", Set { nodes: wall_x1, ..Set::default() }).unwrap();
        m.add_boundary_condition(
            "fix_wall_ux",
            BoundaryCondition::Displacement { target: Target::Set("wall_x1".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();
        step.boundary_conditions.insert("fix_wall_ux".into());
    }

    // Uniform tension sigma = STRESS * (ez ⊗ ez) on rotated z_local = 1 face.
    let mut z1_faces = Vec::new();
    for &eid in &all_elems {
        let elem = m.element(eid).unwrap();
        for (fi, local) in elem.kind.faces().iter().enumerate() {
            if local.iter().all(|&li| (local_coords[&elem.nodes[li]][2] - 1.0).abs() < tol) {
                z1_faces.push(ElementFace { element: eid, face: (fi + 1) as u8 });
            }
        }
    }
    assert!(!z1_faces.is_empty());
    m.add_set("z1_top", Set { faces: z1_faces, ..Set::default() }).unwrap();
    m.add_load("tension_ez", Load::Pressure { set: "z1_top".into(), magnitude: -STRESS }).unwrap();
    step.loads.insert("tension_ez".into());
    m.add_step(step, None).unwrap();

    // Inspect Reduction directly for growth, free DOF count, and warnings.
    let limits = Limits::default();
    let resolved = m.resolve().expect("resolve");
    let mesh = Mesh::new(&m, &resolved, limits.max_dofs).expect("Mesh::new");
    let step_ref = m.step("InclSym").unwrap();
    let mut red_warns = Vec::new();
    let red = reduction_for_step(&m, &resolved, &mesh, step_ref, &limits, &mut red_warns).expect("reduction_for_step");
    let mut is_free_eq = vec![false; mesh.dofs()];
    for &d in &red.eq_dof {
        is_free_eq[d] = true;
    }
    let mut max_abs_t = 0.0_f64;
    let mut dep_dofs = 0usize;
    for (d, &is_free) in is_free_eq.iter().enumerate() {
        let mut any = false;
        for (_, w) in red.free_row(d) {
            any = true;
            max_abs_t = max_abs_t.max(w.abs());
        }
        if any && !is_free {
            dep_dofs += 1;
        }
    }
    assert!(dep_dofs > 0, "{subcase}: expected active tie/constraint eliminations");
    assert!(max_abs_t.is_finite() && max_abs_t < 100.0, "{subcase}: max_abs_t={max_abs_t:.3e}");

    let sol = solve_static(&m, Some("InclSym"), &limits).expect("solve_static inclined symmetry");
    let exact_u = |pl: [f64; 3]| -> [f64; 3] {
        let e_s = STRESS / YOUNG;
        let nu_s = -POISSON * STRESS / YOUNG;
        [
            nu_s * pl[0] * ex[0] + nu_s * pl[1] * ey[0] + e_s * pl[2] * ez[0],
            nu_s * pl[0] * ex[1] + nu_s * pl[1] * ey[1] + e_s * pl[2] * ez[1],
            nu_s * pl[0] * ex[2] + nu_s * pl[1] * ey[2] + e_s * pl[2] * ez[2],
        ]
    };
    let exact_sig = [0.0, STRESS * ez[1] * ez[1], STRESS * ez[2] * ez[2], 0.0, 0.0, STRESS * ez[1] * ez[2]];

    let mut max_u_err = 0.0_f64;
    let mut max_u_ref = 0.0_f64;
    let mut max_sig_err = 0.0_f64;
    for (i, &nid) in sol.nodes.iter().enumerate() {
        let ue = exact_u(local_coords[&nid]);
        for (k, &u_val) in ue.iter().enumerate() {
            max_u_err = max_u_err.max((sol.displacement[i][k] - u_val).abs());
            max_u_ref = max_u_ref.max(u_val.abs());
        }
        for (k, &s_val) in exact_sig.iter().enumerate() {
            max_sig_err = max_sig_err.max((sol.stress[i][k] - s_val).abs());
        }
    }
    let rel_u = max_u_err / max_u_ref.max(1.0e-30);
    let rel_sig = max_sig_err / STRESS;
    eprintln!(
        "[incl_sym {subcase}] ndof={} neq={} dep_dofs={dep_dofs} max_abs_t={max_abs_t:.6} warns={} rel_u={rel_u:.3e} rel_sig={rel_sig:.3e}",
        mesh.dofs(),
        red.neq(),
        red_warns.len()
    );
    for w in &red_warns {
        eprintln!("  [incl_sym {subcase} warn] {w}");
    }
    assert!(rel_u < 1.0e-11, "{subcase}: rel_u={rel_u:.3e}");
    assert!(rel_sig < 1.0e-11, "{subcase}: rel_sig={rel_sig:.3e}");
}

#[test]
fn crease_node_inclined_symmetry_and_fixed_bc_test() {
    solve_inclined_symmetry_subcase("subcase_a_k1_and_fixed_origin", false);
    solve_inclined_symmetry_subcase("subcase_b_k1_k2_and_wall_ux0", true);
}

#[test]
fn skewed_high_aspect_ratio_quad8_crease_conditioning_test() {
    let mut b = BlockBuilder::new();
    let lz = 16.0 / 3.0;
    let tol = 1.0e-9;

    // Secondary [0, 1] x [0, 1] x [0, Lz] with (3, 3, 2) -> nominal dx=dy=1/3, dz=8/3 (8:1 AR),
    // with straight-edged non-affine skew + trapezoidal taper that keeps all 6 outer bounding
    // planes exact flat planes and mid-side nodes at exact edge midpoints (`is_curved_quadratic == false`).
    let corner_pos = |ic: usize, jc: usize, kc: usize| -> [f64; 3] {
        let uc = (ic as f64) / 3.0;
        let vc = (jc as f64) / 3.0;
        let wc = (kc as f64) / 2.0;
        let xc = uc + 0.18 * uc * (1.0 - uc) * (2.0 * wc - 1.0);
        let yc = vc + 0.18 * vc * (1.0 - vc) * (1.0 - 2.0 * wc);
        let zc = if kc == 1 { lz * (0.5 + 0.18 * (uc + vc - 1.0)) } else { lz * wc };
        [xc, yc, zc]
    };
    let mut sec_map = BTreeMap::new();
    let sec_elems = b.add_hex_block_q(&mut sec_map, 3, 3, 2, true, |ix, iy, iz| {
        let p0 = corner_pos(ix / 2, iy / 2, iz / 2);
        let p1 = corner_pos(ix.div_ceil(2), iy.div_ceil(2), iz.div_ceil(2));
        [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])]
    });
    let sec_nodes: Vec<u32> = sec_map.into_values().collect();

    // Non-matching host blocks (2, 2, 1) per block.
    let mut host_map = BTreeMap::new();
    let h_right = b.add_hex_block_q(&mut host_map, 2, 2, 1, true, |ix, iy, iz| [1.0 + (ix as f64) / 4.0, (iy as f64) / 4.0, lz * (iz as f64) / 2.0]);
    let h_top_l = b.add_hex_block_q(&mut host_map, 2, 2, 1, true, |ix, iy, iz| [(ix as f64) / 4.0, 1.0 + (iy as f64) / 4.0, lz * (iz as f64) / 2.0]);
    let h_top_r =
        b.add_hex_block_q(&mut host_map, 2, 2, 1, true, |ix, iy, iz| [1.0 + (ix as f64) / 4.0, 1.0 + (iy as f64) / 4.0, lz * (iz as f64) / 2.0]);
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
    b.model.add_set("all", Set { elements: all_elems.clone(), ..Set::default() }).unwrap();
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

    let limits = Limits::default();
    let mut diag_m = b.model.clone();
    diag_m.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();
    let diag = diagnose_structural(&diag_m, &limits).expect("diagnose_structural");
    let st = &diag.ties[0];
    assert_eq!(st.untied_nodes, 0, "skewed 8:1: untied={}", st.untied_nodes);
    assert_eq!(st.negative_total_nodes, 0, "skewed 8:1: neg={}", st.negative_total_nodes);
    assert!(
        st.min_coverage_ratio >= 0.999 && st.max_coverage_ratio <= 1.001,
        "skewed 8:1: cov=[{}, {}]",
        st.min_coverage_ratio,
        st.max_coverage_ratio
    );

    let resolved = diag_m.resolve().expect("resolve");
    let mesh = Mesh::new(&diag_m, &resolved, limits.max_dofs).expect("Mesh::new");
    let mut tie_warns = Vec::new();
    let rows = tie_rows(&diag_m, &resolved, &mesh, &mut tie_warns).expect("tie_rows");
    let mut max_abs_w = 0.0_f64;
    for row in &rows {
        for &(dof, c) in &row.terms {
            assert!(c.is_finite(), "non-finite tie weight on dof {dof}");
            if dof != row.pivot {
                max_abs_w = max_abs_w.max(c.abs());
            }
        }
    }
    eprintln!(
        "[skewed_8to1] nominal_ar=8.0 untied={} neg={} cov=[{:.6}, {:.6}] max_stencil={} max_|w|={max_abs_w:.6} tie_warns={}",
        st.untied_nodes,
        st.negative_total_nodes,
        st.min_coverage_ratio,
        st.max_coverage_ratio,
        st.max_stencil_width,
        tie_warns.len()
    );
    assert!(max_abs_w.is_finite() && max_abs_w < 10.0, "skewed 8:1: max_|w|={max_abs_w:.3e}");

    let all_nodes: Vec<u32> = sec_nodes.iter().chain(&host_nodes).copied().collect();
    let e_s = STRESS / YOUNG;
    let nu_s = -POISSON * STRESS / YOUNG;
    for case in ["sigma_yy", "sigma_xx", "sigma_zz"] {
        let mut m = b.model.clone();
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
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.extend(["sym_x".into(), "sym_y".into(), "sym_z".into()]);

        let (axis, target_val, exact_sig) = match case {
            "sigma_xx" => (0usize, 2.0, [STRESS, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "sigma_yy" => (1usize, 2.0, [0.0, STRESS, 0.0, 0.0, 0.0, 0.0]),
            _ => (2usize, lz, [0.0, 0.0, STRESS, 0.0, 0.0, 0.0]),
        };
        let load_faces = faces_on_plane(&m, &all_elems, axis, target_val, tol);
        m.add_set("loaded", Set { faces: load_faces, ..Set::default() }).unwrap();
        m.add_load("tension", Load::Pressure { set: "loaded".into(), magnitude: -STRESS }).unwrap();
        step.loads.insert("tension".into());
        m.add_step(step, None).unwrap();

        let sol = solve_static(&m, Some("Load"), &limits).expect("solve_static skewed 8:1");
        let mut max_u_err = 0.0_f64;
        let mut max_u_ref = 0.0_f64;
        let mut max_sig_err = 0.0_f64;
        for (i, &nid) in sol.nodes.iter().enumerate() {
            let p = m.node(nid).unwrap().xyz;
            let ue = match case {
                "sigma_xx" => [e_s * p[0], nu_s * p[1], nu_s * p[2]],
                "sigma_yy" => [nu_s * p[0], e_s * p[1], nu_s * p[2]],
                _ => [nu_s * p[0], nu_s * p[1], e_s * p[2]],
            };
            for (k, &u_val) in ue.iter().enumerate() {
                max_u_err = max_u_err.max((sol.displacement[i][k] - u_val).abs());
                max_u_ref = max_u_ref.max(u_val.abs());
            }
            for (k, &s_val) in exact_sig.iter().enumerate() {
                max_sig_err = max_sig_err.max((sol.stress[i][k] - s_val).abs());
            }
        }
        let rel_u = max_u_err / max_u_ref.max(1.0e-30);
        let rel_sig = max_sig_err / STRESS;
        eprintln!("[skewed_8to1_nonaffine {case}] rel_u={rel_u:.3e} rel_sig={rel_sig:.3e}");
        // Exact self-integration (`integrate_self`) and high-order non-affine sub-facet quadrature
        // (`tri_rule_deg14` + exact surface-to-projected Jacobian ratio) recover straight-edged
        // tapered quad8 constant-stress patch tests to `< 1e-11` (Issue #49).
        assert!(rel_u < 1.0e-11, "skewed_8to1_nonaffine {case}: rel_u={rel_u:.3e}");
        assert!(rel_sig < 1.0e-11, "skewed_8to1_nonaffine {case}: rel_sig={rel_sig:.3e}");
    }

    // Subcase A: Affine ~8:1 skewed parallelogram Hex20 90-degree crease (`z' = z + 0.6*(x + y)`).
    // Keeps `x = 1` and `y = 1` exact flat planes while every crease-adjacent quad8 face is a
    // genuinely skewed ~31 deg parallelogram with ~8:1 aspect ratio, verifying exact machine-
    // precision patch recovery independent of non-affine sub-facet Jacobian approximation.
    let mut ab = BlockBuilder::new();
    let shear_p = |x: f64, y: f64, z: f64| [x, y, z + 0.6 * (x + y)];
    let mut a_sec_map = BTreeMap::new();
    let a_sec_elems =
        ab.add_hex_block_q(&mut a_sec_map, 3, 3, 2, true, |ix, iy, iz| shear_p((ix as f64) / 6.0, (iy as f64) / 6.0, lz * (iz as f64) / 4.0));
    let mut a_host_map = BTreeMap::new();
    let ah_r =
        ab.add_hex_block_q(&mut a_host_map, 2, 2, 1, true, |ix, iy, iz| shear_p(1.0 + (ix as f64) / 4.0, (iy as f64) / 4.0, lz * (iz as f64) / 2.0));
    let ah_tl =
        ab.add_hex_block_q(&mut a_host_map, 2, 2, 1, true, |ix, iy, iz| shear_p((ix as f64) / 4.0, 1.0 + (iy as f64) / 4.0, lz * (iz as f64) / 2.0));
    let ah_tr = ab.add_hex_block_q(&mut a_host_map, 2, 2, 1, true, |ix, iy, iz| {
        shear_p(1.0 + (ix as f64) / 4.0, 1.0 + (iy as f64) / 4.0, lz * (iz as f64) / 2.0)
    });
    let a_host_elems: Vec<u32> = [ah_r, ah_tl, ah_tr].concat();
    let a_host_nodes: Vec<u32> = a_host_map.into_values().collect();
    let a_sec_faces = ab.collect_faces(&a_sec_elems, on_interface);
    let a_main_faces = ab.collect_faces(&a_host_elems, on_interface);
    assert!(!a_sec_faces.is_empty() && !a_main_faces.is_empty());

    let mut a_all_elems = a_sec_elems;
    a_all_elems.extend(a_host_elems);
    ab.model.add_set("all", Set { elements: a_all_elems.clone(), ..Set::default() }).unwrap();
    ab.model.add_set("sec_crease", Set { faces: a_sec_faces, ..Set::default() }).unwrap();
    ab.model.add_set("main_crease", Set { faces: a_main_faces, ..Set::default() }).unwrap();
    ab.model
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
    ab.model.add_tie("l_crease", Tie { main: "main_crease".into(), secondary: "sec_crease".into(), position_tolerance: Some(1.0e-3) }).unwrap();

    let mut a_diag_m = ab.model.clone();
    a_diag_m.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();
    let a_diag = diagnose_structural(&a_diag_m, &limits).expect("diagnose_structural affine 8:1");
    let a_st = &a_diag.ties[0];
    assert_eq!(a_st.untied_nodes, 0, "skewed_8to1_affine: untied={}", a_st.untied_nodes);
    assert_eq!(a_st.negative_total_nodes, 0, "skewed_8to1_affine: neg={}", a_st.negative_total_nodes);
    assert!(
        a_st.min_coverage_ratio >= 0.999999 && a_st.max_coverage_ratio <= 1.000001,
        "skewed_8to1_affine: cov=[{}, {}]",
        a_st.min_coverage_ratio,
        a_st.max_coverage_ratio
    );

    let a_resolved = a_diag_m.resolve().expect("resolve affine 8:1");
    let a_mesh = Mesh::new(&a_diag_m, &a_resolved, limits.max_dofs).expect("Mesh::new affine 8:1");
    let mut a_tie_warns = Vec::new();
    let a_rows = tie_rows(&a_diag_m, &a_resolved, &a_mesh, &mut a_tie_warns).expect("tie_rows affine 8:1");
    let mut a_max_w = 0.0_f64;
    for row in &a_rows {
        for &(dof, c) in &row.terms {
            assert!(c.is_finite(), "non-finite affine tie weight on dof {dof}");
            if dof != row.pivot {
                a_max_w = a_max_w.max(c.abs());
            }
        }
    }
    eprintln!(
        "[skewed_8to1_affine] nominal_ar=8.0 shear=0.6 untied={} neg={} cov=[{:.6}, {:.6}] max_stencil={} max_|w|={a_max_w:.6} tie_warns={}",
        a_st.untied_nodes,
        a_st.negative_total_nodes,
        a_st.min_coverage_ratio,
        a_st.max_coverage_ratio,
        a_st.max_stencil_width,
        a_tie_warns.len()
    );
    assert!(a_max_w.is_finite() && a_max_w < 10.0, "skewed_8to1_affine: max_|w|={a_max_w:.3e}");

    let n_tilt_len = (0.6_f64 * 0.6 + 0.6 * 0.6 + 1.0).sqrt();
    let n_tilt_pos = [-0.6 / n_tilt_len, -0.6 / n_tilt_len, 1.0 / n_tilt_len];
    let n_tilt_neg = [-n_tilt_pos[0], -n_tilt_pos[1], -n_tilt_pos[2]];
    let faces_on_tilted_z = |m: &Model, target_z: f64| -> Vec<ElementFace> {
        let mut out = Vec::new();
        for &eid in &a_all_elems {
            let elem = m.element(eid).unwrap();
            for (fi, local) in elem.kind.faces().iter().enumerate() {
                if local.iter().all(|&li| {
                    let p = m.node(elem.nodes[li]).unwrap().xyz;
                    ((p[2] - 0.6 * (p[0] + p[1])) - target_z).abs() < tol
                }) {
                    out.push(ElementFace { element: eid, face: (fi + 1) as u8 });
                }
            }
        }
        out
    };

    for case in ["sigma_yy", "sigma_xx"] {
        let mut m = ab.model.clone();
        let mut step = Step::new("Load", Procedure::Static {});
        let (axis, exact_sig, t_tilt_pos, t_tilt_neg) = match case {
            "sigma_xx" => (0usize, [STRESS, 0.0, 0.0, 0.0, 0.0, 0.0], [STRESS * n_tilt_pos[0], 0.0, 0.0], [STRESS * n_tilt_neg[0], 0.0, 0.0]),
            _ => (1usize, [0.0, STRESS, 0.0, 0.0, 0.0, 0.0], [0.0, STRESS * n_tilt_pos[1], 0.0], [0.0, STRESS * n_tilt_neg[1], 0.0]),
        };
        let pos_faces = faces_on_plane(&m, &a_all_elems, axis, 2.0, tol);
        let neg_faces = faces_on_plane(&m, &a_all_elems, axis, 0.0, tol);
        let top_tilt = faces_on_tilted_z(&m, lz);
        let bot_tilt = faces_on_tilted_z(&m, 0.0);
        assert!(!top_tilt.is_empty() && !bot_tilt.is_empty());
        m.add_set("load_pos", Set { faces: pos_faces, ..Set::default() }).unwrap();
        m.add_set("load_neg", Set { faces: neg_faces, ..Set::default() }).unwrap();
        m.add_set("load_top_tilt", Set { faces: top_tilt, ..Set::default() }).unwrap();
        m.add_set("load_bot_tilt", Set { faces: bot_tilt, ..Set::default() }).unwrap();
        m.add_load("t_pos", Load::Pressure { set: "load_pos".into(), magnitude: -STRESS }).unwrap();
        m.add_load("t_neg", Load::Pressure { set: "load_neg".into(), magnitude: -STRESS }).unwrap();
        m.add_load("t_top_tilt", Load::Traction { set: "load_top_tilt".into(), vector: t_tilt_pos }).unwrap();
        m.add_load("t_bot_tilt", Load::Traction { set: "load_bot_tilt".into(), vector: t_tilt_neg }).unwrap();
        step.loads.extend(["t_pos".into(), "t_neg".into(), "t_top_tilt".into(), "t_bot_tilt".into()]);

        let exact_u = |p: [f64; 3]| match case {
            "sigma_xx" => [e_s * p[0], nu_s * p[1], nu_s * p[2]],
            _ => [nu_s * p[0], e_s * p[1], nu_s * p[2]],
        };
        for (name, xyz, mask) in [
            ("pin_a", shear_p(2.0, 2.0, 0.0), [true, true, true]),
            ("pin_b", shear_p(2.0, 2.0, lz), [true, true, false]),
            ("pin_c", shear_p(2.0, 0.0, 0.0), [true, false, false]),
        ] {
            let nid = find_node_at(&m, &a_host_nodes, xyz, tol);
            let u = exact_u(xyz);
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
        m.add_step(step, None).unwrap();

        let sol = solve_static(&m, Some("Load"), &limits).expect("solve_static skewed 8:1 affine");
        let mut max_u_err = 0.0_f64;
        let mut max_u_ref = 0.0_f64;
        let mut max_sig_err = 0.0_f64;
        for (i, &nid) in sol.nodes.iter().enumerate() {
            let ue = exact_u(m.node(nid).unwrap().xyz);
            for (k, &u_val) in ue.iter().enumerate() {
                max_u_err = max_u_err.max((sol.displacement[i][k] - u_val).abs());
                max_u_ref = max_u_ref.max(u_val.abs());
            }
            for (k, &s_val) in exact_sig.iter().enumerate() {
                max_sig_err = max_sig_err.max((sol.stress[i][k] - s_val).abs());
            }
        }
        let rel_u = max_u_err / max_u_ref.max(1.0e-30);
        let rel_sig = max_sig_err / STRESS;
        eprintln!("[skewed_8to1_affine {case}] rel_u={rel_u:.3e} rel_sig={rel_sig:.3e}");
        assert!(rel_u < 1.0e-11, "skewed_8to1_affine {case}: rel_u={rel_u:.3e}");
        assert!(rel_sig < 1.0e-11, "skewed_8to1_affine {case}: rel_sig={rel_sig:.3e}");
    }
}

/// Issue #49: non-affine tapered 8:1 `quad8` crease with mid-side nodes ALSO shifted in-plane
/// off edge midpoints (`is_curved_quadratic == true`). Reference-space clipping and exact
/// quadratic Jacobian drop errors dramatically below the old `3.894e-4` / `2.328e-3` baseline.
#[test]
fn skewed_nonaffine_shifted_midside_quad8_patch_test() {
    let mut b = BlockBuilder::new();
    let lz = 16.0 / 3.0;
    let tol = 1.0e-9;

    let corner_pos = |ic: usize, jc: usize, kc: usize| -> [f64; 3] {
        let uc = (ic as f64) / 3.0;
        let vc = (jc as f64) / 3.0;
        let wc = (kc as f64) / 2.0;
        let xc = uc + 0.18 * uc * (1.0 - uc) * (2.0 * wc - 1.0);
        let yc = vc + 0.18 * vc * (1.0 - vc) * (1.0 - 2.0 * wc);
        let zc = if kc == 1 { lz * (0.5 + 0.18 * (uc + vc - 1.0)) } else { lz * wc };
        [xc, yc, zc]
    };
    // Deterministically shift in-plane mid-side nodes by ±6% along each edge while keeping all
    // 6 outer planes and both interface planes exact flat planes (`x = 0, 1`, `y = 0, 1`, `z = 0, lz`).
    let mut sec_map = BTreeMap::new();
    let sec_elems = b.add_hex_block_q(&mut sec_map, 3, 3, 2, true, |ix, iy, iz| {
        let p0 = corner_pos(ix / 2, iy / 2, iz / 2);
        let p1 = corner_pos(ix.div_ceil(2), iy.div_ceil(2), iz.div_ceil(2));
        let odd_count = (ix % 2) + (iy % 2) + (iz % 2);
        let t = if odd_count == 1 { 0.56 } else { 0.5 };
        [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])]
    });
    let sec_nodes: Vec<u32> = sec_map.into_values().collect();

    let mut host_map = BTreeMap::new();
    let h_right = b.add_hex_block_q(&mut host_map, 2, 2, 1, true, |ix, iy, iz| [1.0 + (ix as f64) / 4.0, (iy as f64) / 4.0, lz * (iz as f64) / 2.0]);
    let h_top_l = b.add_hex_block_q(&mut host_map, 2, 2, 1, true, |ix, iy, iz| [(ix as f64) / 4.0, 1.0 + (iy as f64) / 4.0, lz * (iz as f64) / 2.0]);
    let h_top_r =
        b.add_hex_block_q(&mut host_map, 2, 2, 1, true, |ix, iy, iz| [1.0 + (ix as f64) / 4.0, 1.0 + (iy as f64) / 4.0, lz * (iz as f64) / 2.0]);
    let host_elems: Vec<u32> = [h_right, h_top_l, h_top_r].concat();
    let host_nodes: Vec<u32> = host_map.into_values().collect();

    let on_interface = |pts: &[[f64; 3]]| {
        let on_cap = pts.iter().all(|p| (p[1] - 1.0).abs() < tol && p[0] <= 1.0 + tol);
        let on_wall = pts.iter().all(|p| (p[0] - 1.0).abs() < tol && p[1] <= 1.0 + tol);
        on_cap || on_wall
    };
    let sec_faces = b.collect_faces(&sec_elems, on_interface);
    let main_faces = b.collect_faces(&host_elems, on_interface);
    let mut all_elems = sec_elems;
    all_elems.extend(host_elems);
    b.model.add_set("all", Set { elements: all_elems.clone(), ..Set::default() }).unwrap();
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

    let limits = Limits::default();
    let all_nodes: Vec<u32> = sec_nodes.iter().chain(&host_nodes).copied().collect();
    let e_s = STRESS / YOUNG;
    let nu_s = -POISSON * STRESS / YOUNG;
    for case in ["sigma_yy", "sigma_xx", "sigma_zz"] {
        let mut m = b.model.clone();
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
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.extend(["sym_x".into(), "sym_y".into(), "sym_z".into()]);
        let (axis, target_val, exact_sig) = match case {
            "sigma_xx" => (0usize, 2.0, [STRESS, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "sigma_yy" => (1usize, 2.0, [0.0, STRESS, 0.0, 0.0, 0.0, 0.0]),
            _ => (2usize, lz, [0.0, 0.0, STRESS, 0.0, 0.0, 0.0]),
        };
        let load_faces = faces_on_plane(&m, &all_elems, axis, target_val, tol);
        m.add_set("loaded", Set { faces: load_faces, ..Set::default() }).unwrap();
        m.add_load("tension", Load::Pressure { set: "loaded".into(), magnitude: -STRESS }).unwrap();
        step.loads.insert("tension".into());
        m.add_step(step, None).unwrap();

        let sol = solve_static(&m, Some("Load"), &limits).expect("solve_static shifted mids");
        let mut max_u_err = 0.0_f64;
        let mut max_u_ref = 0.0_f64;
        let mut max_sig_err = 0.0_f64;
        for (i, &nid) in sol.nodes.iter().enumerate() {
            let p = m.node(nid).unwrap().xyz;
            let ue = match case {
                "sigma_xx" => [e_s * p[0], nu_s * p[1], nu_s * p[2]],
                "sigma_yy" => [nu_s * p[0], e_s * p[1], nu_s * p[2]],
                _ => [nu_s * p[0], nu_s * p[1], e_s * p[2]],
            };
            for (k, &u_val) in ue.iter().enumerate() {
                max_u_err = max_u_err.max((sol.displacement[i][k] - u_val).abs());
                max_u_ref = max_u_ref.max(u_val.abs());
            }
            for (k, &s_val) in exact_sig.iter().enumerate() {
                max_sig_err = max_sig_err.max((sol.stress[i][k] - s_val).abs());
            }
        }
        let rel_u = max_u_err / max_u_ref.max(1.0e-30);
        let rel_sig = max_sig_err / STRESS;
        eprintln!("[skewed_8to1_shifted_mids {case}] rel_u={rel_u:.3e} rel_sig={rel_sig:.3e}");
        // Must beat old curved-edge sub=4 baseline (3.894e-4 / 2.328e-3) by orders of magnitude.
        assert!(rel_u < 1.0e-6, "skewed_8to1_shifted_mids {case}: rel_u={rel_u:.3e}");
        assert!(rel_sig < 1.0e-5, "skewed_8to1_shifted_mids {case}: rel_sig={rel_sig:.3e}");
    }
}

/// Issue #49 Item 2 & Issue #43: quantify lateral `sigma_xx` `T^T(-K u0_x)` residual and coverage
/// on an `n_phi = 16` curved cylinder wall (`r = 14 mm`, `20` vs `16` sectors).
#[test]
fn curved_cylinder_wall_nphi16_sigma_xx_residual_test() {
    let mut b = BlockBuilder::new();
    let r_tie = 14.0e-3_f64;
    let r_out = 22.0e-3_f64;
    let h_mid = 4.0e-3_f64;
    let h_top = 8.0e-3_f64;
    let tol = 1.0e-7;

    let mut sec_map = BTreeMap::new();
    let sec_elems = add_solid_cyl_ogrid(&mut b, &mut sec_map, r_tie, 0.0, h_mid, 5, 2, 2);
    let mut host_map = BTreeMap::new();
    let mut host_elems = add_hollow_cyl_sleeve(&mut b, &mut host_map, r_tie, r_out, 0.0, h_mid, 4, 2, 2);
    host_elems.extend(add_solid_cyl_ogrid(&mut b, &mut host_map, r_tie, h_mid, h_top, 4, 2, 2));
    host_elems.extend(add_hollow_cyl_sleeve(&mut b, &mut host_map, r_tie, r_out, h_mid, h_top, 4, 2, 2));

    let on_rim_interface = |pts: &[[f64; 3]]| {
        let on_cap = pts.iter().all(|p| (p[1] - h_mid).abs() < tol && p[0].hypot(p[2]) <= r_tie + tol);
        let on_wall = pts.iter().all(|p| (p[0].hypot(p[2]) - r_tie).abs() < tol && p[1] <= h_mid + tol);
        on_cap || on_wall
    };
    let sec_faces = b.collect_faces(&sec_elems, on_rim_interface);
    let main_faces = b.collect_faces(&host_elems, on_rim_interface);
    let mut all_elems = sec_elems;
    all_elems.extend(host_elems);
    let end_elems = all_elems.clone();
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
    b.model.add_tie("cyl_rim_tie", Tie { main: "main_rim".into(), secondary: "sec_rim".into(), position_tolerance: Some(0.5e-3) }).unwrap();
    b.model.add_step(Step::new("Diag", Procedure::Static {}), None).unwrap();

    let limits = Limits::default();
    let diag = diagnose_structural(&b.model, &limits).expect("diagnose_structural");
    let st = &diag.ties[0];
    assert_eq!(st.untied_nodes, 0);
    assert_eq!(st.negative_total_nodes, 0);

    // Compute exact equilibrium residual r_eq = -K u0_x and reduced residual T^T r_eq.
    // Convert MPa to Pa for SI check, or keep consistent MPa/m units: K * u0_x gives MN.
    let resolved = b.model.resolve().expect("resolve");
    let mesh = Mesh::new(&b.model, &resolved, limits.max_dofs).expect("Mesh::new");
    let step_ref = b.model.step("Diag").unwrap();
    let mut warns = Vec::new();
    let red = reduction_for_step(&b.model, &resolved, &mesh, step_ref, &limits, &mut warns).expect("reduction_for_step");

    let e_s = STRESS / YOUNG;
    let nu_s = -POISSON * STRESS / YOUNG;
    let label_to_slot: BTreeMap<u32, usize> = mesh.labels.iter().enumerate().map(|(slot, &nid)| (nid, slot)).collect();
    let eval_residuals = |u0_fn: &dyn Fn([f64; 3]) -> [f64; 3], end_pressure: Option<f64>| -> (Vec<f64>, Vec<f64>) {
        let mut u0 = vec![0.0_f64; mesh.dofs()];
        for (slot, &nid) in mesh.labels.iter().enumerate() {
            let p = b.model.node(nid).unwrap().xyz;
            let u = u0_fn(p);
            for (k, &kind) in [fieldcraft_fem::DofKind::Ux, fieldcraft_fem::DofKind::Uy, fieldcraft_fem::DofKind::Uz].iter().enumerate() {
                let d = mesh.dof(slot, kind).unwrap();
                u0[d] = u[k];
            }
        }
        let mut r_eq = vec![0.0_f64; mesh.dofs()];
        if let Some(p_mag) = end_pressure {
            for y_plane in [0.0, h_top] {
                for ef in faces_on_plane(&b.model, &end_elems, 1, y_plane, tol) {
                    let el = b.model.element(ef.element).unwrap();
                    let fc = el.kind.faces()[(ef.face - 1) as usize];
                    let face_nids: Vec<u32> = fc.iter().map(|&li| el.nodes[li]).collect();
                    let face_xyz: Vec<[f64; 3]> = face_nids.iter().map(|&nid| b.model.node(nid).unwrap().xyz).collect();
                    let f_nodes = fieldcraft_fem::face::pressure(&face_xyz, p_mag).unwrap();
                    for (&nid, f_vec) in face_nids.iter().zip(&f_nodes) {
                        let slot = label_to_slot[&nid];
                        for (k, &kind) in [fieldcraft_fem::DofKind::Ux, fieldcraft_fem::DofKind::Uy, fieldcraft_fem::DofKind::Uz].iter().enumerate() {
                            r_eq[mesh.dof(slot, kind).unwrap()] += f_vec[k];
                        }
                    }
                }
            }
        }
        let trans_kinds = fieldcraft_solver::system::translation_kinds(false, false);
        for el in &mesh.elements {
            let d_list = el.dofs(&mesh.layout, trans_kinds).unwrap();
            let k_el = el.kernel().unwrap().stiffness(&el.d).unwrap();
            let n = d_list.len();
            for i in 0..n {
                let mut sum = 0.0_f64;
                for j in 0..n {
                    sum += k_el.get(i, j) * u0[d_list[j]];
                }
                r_eq[d_list[i]] -= sum;
            }
        }
        let mut tt_r = vec![0.0_f64; red.neq()];
        for (d, &rd) in r_eq.iter().enumerate() {
            for (eq, w) in red.free_row(d) {
                tt_r[eq] += w * rd;
            }
        }
        (r_eq, tt_r)
    };

    // Convert internal force units (MPa * m^2 = MN) to Newtons (× 1e6).
    let scale_n = 1.0e6_f64;
    let is_wall_int = |p: [f64; 3]| (p[0].hypot(p[2]) - r_tie).abs() < 1e-4 && p[1] > 1e-4 && p[1] < h_mid - 1e-4;
    let is_cap_int = |p: [f64; 3]| (p[1] - h_mid).abs() < 1e-4 && p[0].hypot(p[2]) < r_tie - 1e-4;

    // 1. Lateral `sigma_xx` (non-zero traction on curved wall `r = r_tie`).
    let (r_eq_x, tt_r_x) = eval_residuals(&|p| [e_s * p[0], nu_s * p[1], nu_s * p[2]], None);
    let mut wall_raw_max_n = 0.0_f64;
    for (d, &rd) in r_eq_x.iter().enumerate() {
        if is_wall_int(mesh.xyz[d / 3]) {
            wall_raw_max_n = wall_raw_max_n.max(rd.abs() * scale_n);
        }
    }
    let (mut wall_x_max, mut wall_x_l2, mut cap_bleed_x_max) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (eq, &d) in red.eq_dof.iter().enumerate() {
        let p = mesh.xyz[d / 3];
        let val = tt_r_x[eq].abs() * scale_n;
        if is_wall_int(p) {
            wall_x_max = wall_x_max.max(val);
            wall_x_l2 += val * val;
        }
        if is_cap_int(p) {
            cap_bleed_x_max = cap_bleed_x_max.max(val);
        }
    }
    let wall_x_l2 = wall_x_l2.sqrt();
    eprintln!(
        "[curved_wall_n16 r=14mm sigma_xx] cov=[{:.6}, {:.6}] max_gap={:.3e} wall_raw_max={wall_raw_max_n:.4} N wall_Ttr_max={wall_x_max:.4} N wall_Ttr_l2={wall_x_l2:.4} N cap_bleed_max={cap_bleed_x_max:.4} N",
        st.min_coverage_ratio, st.max_coverage_ratio, st.max_normal_gap
    );
    assert!(wall_raw_max_n > 1.0, "vacuous curved-wall traction under sigma_xx: {wall_raw_max_n:.4} N");
    assert!(wall_x_max.is_finite() && wall_x_max < 10.0, "curved-wall sigma_xx residual unexpectedly high: {wall_x_max:.4} N");

    // 2. Axial `sigma_yy` (non-zero traction on flat curved-edge cap `y = h_mid`), including the
    //    consistent external end pressure `f_ext` on `y = 0, h_top` so unbalanced end forces do not
    //    alias into adjacent wall mid-side nodes through `T^T` back-transformation.
    let (r_eq_y, tt_r_y) = eval_residuals(&|p| [nu_s * p[0], e_s * p[1], nu_s * p[2]], Some(-STRESS));
    let mut cap_raw_max_n = 0.0_f64;
    for (d, &rd) in r_eq_y.iter().enumerate() {
        if is_cap_int(mesh.xyz[d / 3]) {
            cap_raw_max_n = cap_raw_max_n.max(rd.abs() * scale_n);
        }
    }
    let (mut cap_y_max, mut cap_y_l2, mut wall_bleed_y_max) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (eq, &d) in red.eq_dof.iter().enumerate() {
        let p = mesh.xyz[d / 3];
        let val = tt_r_y[eq].abs() * scale_n;
        if is_cap_int(p) {
            cap_y_max = cap_y_max.max(val);
            cap_y_l2 += val * val;
        }
        if is_wall_int(p) {
            wall_bleed_y_max = wall_bleed_y_max.max(val);
        }
    }
    let cap_y_l2 = cap_y_l2.sqrt();
    eprintln!(
        "[curved_wall_n16 r=14mm sigma_yy] cap_raw_max={cap_raw_max_n:.4} N cap_Ttr_max={cap_y_max:.4} N cap_Ttr_l2={cap_y_l2:.4} N wall_bleed_max={wall_bleed_y_max:.4} N"
    );
    assert!(st.min_coverage_ratio >= 0.998 && st.max_coverage_ratio <= 1.002, "cov=[{}, {}]", st.min_coverage_ratio, st.max_coverage_ratio);
    assert!(cap_raw_max_n > 1.0, "vacuous flat-cap traction under sigma_yy: {cap_raw_max_n:.4} N");
    assert!(cap_y_max.is_finite() && cap_y_max < 1.0, "flat curved-edge cap sigma_yy residual unexpectedly high: {cap_y_max:.4} N");
    assert!(wall_bleed_y_max.is_finite() && wall_bleed_y_max < 1.0, "curved-wall bleed under sigma_yy unexpectedly high: {wall_bleed_y_max:.4} N");
}
