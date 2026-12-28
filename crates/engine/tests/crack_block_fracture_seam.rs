//! Cross-crate exact-3D-equilibrium seam tests pairing real `fieldcraft_mesh::crack::generate_crack_block`
//! meshes with `fracture_engine` (`face_i` + `m_integral` + `face_j`).
//!
//! No FE solve is performed; analytical equilibrium stress/displacement fields eliminate any finite
//! element discretization error and isolate chord-sagitta cancellation, `kappa/h_3` curvature
//! terms, and moving-triad `phi` rotation on curved and elliptical crack fronts.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use fieldcraft_fem::quadrature::gauss_legendre;
use fieldcraft_fem::snapshot::GaussPointData;
use fieldcraft_mesh::crack::block::{CrackBlockMesh, CrackBlockParams, generate_crack_block};
use fieldcraft_mesh::crack::curves::{CrackFrontCurve, quarter_elliptical_corner};
use fieldcraft_model::{ElementKind, Model, TipMode};
use fracture_engine::domain::q_field::{FrontQOrder, PointwiseStyle, QProfile, element_q_values};
use fracture_engine::domain::rings::RingPlan;
use fracture_engine::driver::{DomainConfig, PreparedDomain, ResidualFormulation};
use fracture_engine::frame::curvature::{CurvatureFit, CurvatureMode, fit_station_curvature};
use fracture_engine::frame::front::{CrackFront, DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane};
use fracture_engine::frame::triad::{AdvanceHint, LocalTriad};
use fracture_engine::interaction::aux_fields::{AuxMode, eval_aux_field};
use fracture_engine::interaction::face_i::{evaluate_interaction_face_bar, reorder_face_nodes_l603};
use fracture_engine::result::{InteractionOutcome, KinematicsMode, PlaneConstraint, StepMetadata};
use fracture_engine::snapshot::analytical::AnalyticalSnapshot;
use fracture_engine::snapshot::context::{
    CrackFaceLoad, DomainSubsetCache, ElementEntry, FaceLoadKinematics, FaceTractionField, FractureContext, LoadSchedule, TractionSpec,
};

/// Concave circular arc in the X-Z plane (crack plane normal = +Y) where the crack-face seam
/// (`+b = n x t`) points radially outward away from the center of curvature (`kappa = -1/R`).
struct ConcaveArc {
    radius: f64,
    arc_len: f64,
}

impl CrackFrontCurve for ConcaveArc {
    fn eval(&self, s: f64) -> [f64; 3] {
        let theta = (s / self.arc_len) * (0.5 * PI);
        [self.radius * theta.cos(), 0.0, self.radius * theta.sin()]
    }

    fn tangent(&self, s: f64) -> [f64; 3] {
        let theta = (s / self.arc_len) * (0.5 * PI);
        [-theta.sin(), 0.0, theta.cos()]
    }

    fn surface_normal(&self, _s: f64) -> Option<[f64; 3]> {
        Some([0.0, 1.0, 0.0])
    }

    fn arc_length(&self) -> f64 {
        self.arc_len
    }

    fn is_closed(&self) -> bool {
        false
    }
}

fn block_to_ctx(
    mesh: &CrackBlockMesh,
    young: f64,
    poisson: f64,
    crack_face_traction: Option<TractionSpec>,
) -> (FractureContext, Vec<u32>, BTreeMap<u32, Vec<usize>>) {
    let mut ctx = FractureContext::default();
    let mut model = Model::default();
    for (i, &xyz) in mesh.points.iter().enumerate() {
        let nid = (i + 1) as u32;
        ctx.nodes.insert(nid, xyz);
        model.set_node(nid, xyz).unwrap();
    }
    for (ei, conn) in mesh.elements.iter().enumerate() {
        let eid = (ei + 1) as u32;
        let nodes: Vec<u32> = conn.iter().map(|&n| n + 1).collect();
        model.set_element(eid, ElementKind::Hex20, nodes.clone()).unwrap();
        ctx.elements.insert(eid, ElementEntry { kind: ElementKind::Hex20, nodes, rule: fieldcraft_fem::quadrature::Rule::Hex(3), young, poisson });
    }

    let front_nodes_vec: Vec<u32> = mesh.sets.node_sets["c_front"].iter().map(|&n| n + 1).collect();
    let ordered_front = fracture_engine::order_crack_front(&model, "c_front", &front_nodes_vec, false).unwrap();
    let mut front_nodes = Vec::with_capacity(ordered_front.corners.len() + ordered_front.midsides.len());
    for (i, &c) in ordered_front.corners.iter().enumerate() {
        front_nodes.push(c);
        if let Some(&m) = ordered_front.midsides.get(i) {
            front_nodes.push(m);
        }
    }

    let mut by_elem: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    if let Some(traction) = crack_face_traction {
        for &(eid0, fno1) in &mesh.sets.face_sets["c_crack_face"] {
            let eid = eid0 + 1;
            let fidx = usize::from(fno1) - 1;
            let idx = ctx.crack_faces.len();
            ctx.crack_faces.push(CrackFaceLoad {
                elem_label: eid,
                face_idx: fidx,
                traction: traction.clone(),
                schedule: LoadSchedule::GlobalLoadFactor,
                kinematics: FaceLoadKinematics::ReferenceDead,
            });
            by_elem.entry(eid).or_default().push(idx);
        }
    }
    (ctx, front_nodes, by_elem)
}

fn make_params(r_tube: f64, n_rings: usize, n_sectors: usize, n_phi: usize, tip_mode: TipMode) -> CrackBlockParams {
    CrackBlockParams {
        prefix: "c".into(),
        crack_plane_normal: [0.0, 1.0, 0.0],
        r_tube,
        n_rings,
        n_sectors,
        n_phi,
        ring_grading: 1.6,
        phi_clustering: 1.0,
        tip_mode,
        core_rings: n_rings.saturating_sub(1).max(1),
        halo_rings: 2,
        bore_faces: Vec::new(),
        host_cavity_edge_size: None,
        cavity_surface: None,
        cavity_box: None,
    }
}

fn geometry_cases() -> Vec<(&'static str, Box<dyn CrackFrontCurve>, f64, bool)> {
    vec![
        (
            "convex_circle_10mm",
            Box::new(quarter_elliptical_corner(0.010, 0.010, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap()),
            0.001,
            false,
        ),
        ("concave_circle_10mm", Box::new(ConcaveArc { radius: 0.010, arc_len: 0.010 * 0.5 * PI }), 0.001, false),
        (
            "b1_ellipse_ac0125_rmin0635",
            Box::new(quarter_elliptical_corner(0.005, 0.040, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap()),
            0.00025,
            true,
        ),
    ]
}

fn build_prepared_domain(front_nodes: Vec<u32>, n_rings: usize, curvature_mode: CurvatureMode, advance_hint: AdvanceHint) -> DomainConfig {
    DomainConfig {
        front_nodes,
        closed_loop: false,
        front_order: FrontOrder::Quadratic,
        crack_plane_normal: [0.0, 1.0, 0.0],
        advance_hint,
        tangent_override: None,
        curvature_mode,
        q_profile: QProfile::PointwiseStation { style: PointwiseStyle::Auto, order: FrontQOrder::Quadratic, include_midside_stations: false },
        min_ring: 1,
        max_ring: n_rings.min(3),
        summary_ring_range: (2, n_rings.min(3)),
        symmetry: SymmetryPlane::None,
        kinematics: KinematicsMode::SmallStrain,
        plane_constraint: PlaneConstraint::PlaneStrain,
        residual: ResidualFormulation::None,
        include_j_therm: false,
        box_tol_relat: DEFAULT_BOX_TOL_RELAT,
    }
}

fn advance_hint_for_geom(geom_name: &str) -> AdvanceHint {
    if geom_name == "concave_circle_10mm" { AdvanceHint::Direction([-1.0, 0.0, -1.0]) } else { AdvanceHint::AwayFromPoint([0.0, 0.0, 0.0]) }
}

#[test]
fn hydrostatic_bueckner_equilibrium_patch_seam() {
    let young = 195_000.0e6_f64;
    let poisson = 0.30_f64;
    let p0 = 100.0e6_f64;
    let w0 = 3.0 * (1.0 - 2.0 * poisson) / (2.0 * young) * p0 * p0;

    let mut failures = Vec::new();
    for (geom_name, curve, r_tube, is_b1_ellipse) in geometry_cases() {
        for tip_mode in [TipMode::CollapsedQuarterPoint, TipMode::CollapsedBluntingMidpoint] {
            for n_phi in [12_usize, 24] {
                let mut params = make_params(r_tube, 3, 8, n_phi, tip_mode);
                if is_b1_ellipse {
                    params.phi_clustering = 1.75;
                }
                let mesh = generate_crack_block(curve.as_ref(), &params).unwrap();
                let (ctx, front_nodes, _) = block_to_ctx(&mesh, young, poisson, Some(TractionSpec::UniformPressure(p0)));
                let snap = AnalyticalSnapshot::from_fields(
                    &ctx,
                    1.0,
                    1,
                    |xyz| GaussPointData {
                        xyz_ref: xyz,
                        f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        sigma: [-p0, -p0, -p0, 0.0, 0.0, 0.0],
                        w_elastic_0: w0,
                        w_plastic_0: 0.0,
                        plastic_strain: 0.0,
                        eps_thermal: [0.0; 6],
                        eps_initial: [0.0; 6],
                    },
                    |xyz| {
                        let s = -((1.0 - 2.0 * poisson) / young) * p0;
                        [s * xyz[0], s * xyz[1], s * xyz[2]]
                    },
                )
                .unwrap();

                let curv_mode = if is_b1_ellipse { CurvatureMode::Auto } else { CurvatureMode::Circular };
                let cfg = build_prepared_domain(front_nodes, params.n_rings, curv_mode, advance_hint_for_geom(geom_name));
                let domain = PreparedDomain::new(&ctx, cfg).unwrap();
                let res = domain.evaluate_all(&snap, StepMetadata { step_index: 1 }).unwrap();

                let k_scale = p0 * (PI * r_tube).sqrt();
                let t33_expected = -(1.0 - 2.0 * poisson) * p0;
                let n_st = res.stations.len();
                assert!(n_st >= 3, "{geom_name} {tip_mode:?} n_phi={n_phi}: expected >= 3 stations");
                for st in &res.stations[1..n_st - 1] {
                    let InteractionOutcome::Computed(inter) = &st.interaction else {
                        panic!("{geom_name} {tip_mode:?} st={}: interaction not computed", st.station_index);
                    };
                    for ring in &inter.rings {
                        let i_face = ring.i_face.expect("expected i_face breakdown on loaded crack face");
                        assert!(i_face[0].abs() > 0.0, "{geom_name} {tip_mode:?} R{}: non-trivial I_face required", ring.ring);
                        let ki_err = ring.k_i.abs() / k_scale;
                        // Tip-adjacent station `st=1` on the extreme `a/c=0.125` ellipse (`r_min=0.625 mm`)
                        // has `<= 0.25%` chord-curvature residual; all other stations stay `<= 0.15%`.
                        let ki_tol = if is_b1_ellipse && st.station_index == 1 { 2.5e-3 } else { 1.5e-3 };
                        if ki_err > ki_tol {
                            failures.push(format!(
                                "{geom_name} {tip_mode:?} n_phi={n_phi} st={} R{}: |K_I|/ks={ki_err:.4e}",
                                st.station_index, ring.ring
                            ));
                        }
                        assert!(ring.k_ii.abs() / k_scale <= 1.0e-3, "{geom_name} {tip_mode:?} R{} K_II={:.4e}", ring.ring, ring.k_ii);
                        assert!(ring.k_iii.abs() / k_scale <= 1.0e-3, "{geom_name} {tip_mode:?} R{} K_III={:.4e}", ring.ring, ring.k_iii);
                        if ring.ring >= 2 {
                            let t11_tol = if is_b1_ellipse && st.station_index == 1 {
                                2.0e-2
                            } else if is_b1_ellipse && st.station_index == 2 {
                                1.0e-2
                            } else {
                                2.0e-3
                            };
                            if ring.t_11.abs() / p0 > t11_tol {
                                failures.push(format!(
                                    "{geom_name} {tip_mode:?} n_phi={n_phi} st={} R{}: T11={:.4e}",
                                    st.station_index, ring.ring, ring.t_11
                                ));
                            }
                            if (ring.t_33 - t33_expected).abs() / p0 > t11_tol {
                                failures.push(format!(
                                    "{geom_name} {tip_mode:?} n_phi={n_phi} st={} R{}: T33={:.4e}",
                                    st.station_index, ring.ring, ring.t_33
                                ));
                            }
                        }
                    }
                    for jr in &st.rings {
                        let j_tol = if is_b1_ellipse && st.station_index == 1 {
                            5.0e-4
                        } else if is_b1_ellipse {
                            1.0e-4
                        } else {
                            1.0e-5
                        };
                        if jr.j_total.abs() / (w0 * r_tube) > j_tol {
                            failures.push(format!(
                                "{geom_name} {tip_mode:?} n_phi={n_phi} st={} R{}: |J|/(W*r)={:.4e}",
                                st.station_index,
                                jr.ring,
                                jr.j_total.abs() / (w0 * r_tube)
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "HYDRO failures ({}):\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn pure_i_face_seam_quadrature() {
    let young = 195_000.0e6_f64;
    let poisson = 0.30_f64;
    let g12 = gauss_legendre(12);
    let sqrt_2 = 2.0_f64.sqrt();

    let pressure_cases: Vec<(&str, fn([f64; 3]) -> f64)> = vec![("uniform", |_| 100.0e6), ("linear", |xyz| 80.0e6 + 1.5e9 * xyz[0] + 1.0e9 * xyz[2])];

    for (geom_name, curve, r_tube, is_b1_ellipse) in geometry_cases() {
        for tip_mode in [TipMode::CollapsedQuarterPoint, TipMode::CollapsedBluntingMidpoint] {
            let params = make_params(r_tube, 3, 8, 12, tip_mode);
            let mesh = generate_crack_block(curve.as_ref(), &params).unwrap();
            let qp = tip_mode == TipMode::CollapsedQuarterPoint;

            for &(p_name, p_fn) in &pressure_cases {
                let p_arc: std::sync::Arc<dyn Fn([f64; 3]) -> f64 + Send + Sync> = std::sync::Arc::new(p_fn);
                let (ctx, front_nodes, by_elem) = block_to_ctx(&mesh, young, poisson, Some(TractionSpec::Field(FaceTractionField::Pressure(p_arc))));
                let snap = AnalyticalSnapshot::from_fields(
                    &ctx,
                    1.0,
                    1,
                    |xyz| GaussPointData {
                        xyz_ref: xyz,
                        f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        sigma: [0.0; 6],
                        w_elastic_0: 0.0,
                        w_plastic_0: 0.0,
                        plastic_strain: 0.0,
                        eps_thermal: [0.0; 6],
                        eps_initial: [0.0; 6],
                    },
                    |_| [0.0; 3],
                )
                .unwrap();

                let front = CrackFront::build(
                    &ctx,
                    front_nodes.clone(),
                    false,
                    FrontOrder::Quadratic,
                    [0.0, 1.0, 0.0],
                    SymmetryPlane::None,
                    DEFAULT_BOX_TOL_RELAT,
                )
                .unwrap();
                let ring1_elems: BTreeSet<u32> = mesh.sets.element_sets["c_ring_1"].iter().map(|&e| e + 1).collect();
                let all_elems: Vec<u32> = ctx.elements.keys().copied().collect();
                let cache = DomainSubsetCache::populate(&ctx, &all_elems, &snap).unwrap();

                let front_coords: Vec<[f64; 3]> = front.front_nodes.iter().map(|n| ctx.nodes[n]).collect();
                let st_idx = 6_usize;
                let st_pt = front_coords[st_idx];
                let t3 = {
                    let prev = front_coords[st_idx - 2];
                    let next = front_coords[st_idx + 2];
                    let d = [next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]];
                    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    [d[0] / l, d[1] / l, d[2] / l]
                };
                let hint = advance_hint_for_geom(geom_name).resolve_for_station(st_idx, st_pt).unwrap();
                let triad = LocalTriad::from_normal_and_tangent(st_pt, [0.0, 1.0, 0.0], t3, hint).unwrap();
                let local_xz: Vec<[f64; 2]> = front_coords[st_idx - 2..=st_idx + 2]
                    .iter()
                    .map(|&p| {
                        let pl = triad.point_to_local(p);
                        [pl[0], pl[2]]
                    })
                    .collect();
                let seg_len = (local_xz[4][1] - local_xz[0][1]).abs();
                let curv_mode = if is_b1_ellipse { CurvatureMode::Auto } else { CurvatureMode::Circular };
                let curvature: CurvatureFit = fit_station_curvature(&local_xz, seg_len, curv_mode);

                let peak_nodes = BTreeSet::from([front_nodes[st_idx]]);
                let zero_nodes: BTreeSet<u32> = front_nodes.iter().copied().filter(|n| !peak_nodes.contains(n)).collect();
                let ring_plan = RingPlan { ring: 1, elements: ring1_elems.iter().copied().collect(), peak_nodes, zero_sheet_nodes: zero_nodes };

                let i_face = evaluate_interaction_face_bar(
                    &ctx,
                    &cache,
                    &triad,
                    &front,
                    &curvature,
                    &[],
                    &ring_plan,
                    &ring1_elems,
                    FrontQOrder::Quadratic,
                    young,
                    poisson,
                    PlaneConstraint::PlaneStrain,
                    &by_elem,
                )
                .unwrap();

                let mut ref_i1 = 0.0_f64;
                for &eid in &ring1_elems {
                    let Some(cf_indices) = by_elem.get(&eid) else { continue };
                    let entry = &ctx.elements[&eid];
                    let xyz_g: Vec<[f64; 3]> = entry.nodes.iter().map(|n| ctx.nodes[n]).collect();
                    let xyz_l: Vec<[f64; 3]> = xyz_g.iter().map(|&p| triad.point_to_local(p)).collect();
                    let q_elem = element_q_values(entry, &xyz_l, &ring_plan, &front, true, FrontQOrder::Quadratic);
                    let ave_x2 = xyz_l.iter().map(|p| p[1]).sum::<f64>() / (entry.nodes.len() as f64);
                    let on_top = ave_x2 >= 0.0;

                    for &cf_idx in cf_indices {
                        let cf = &ctx.crack_faces[cf_idx];
                        let local_face = entry.kind.faces()[cf.face_idx];
                        let reordered = reorder_face_nodes_l603(local_face, &xyz_l, &curvature, &[]).unwrap();
                        let q_face: Vec<f64> = reordered.iter().map(|&li| q_elem[li]).collect();
                        if q_face.iter().all(|&q| q.abs() <= 1e-15) {
                            continue;
                        }
                        let fxyz_g: Vec<[f64; 3]> = reordered.iter().map(|&li| xyz_g[li]).collect();
                        let fxyz_l: Vec<[f64; 3]> = reordered.iter().map(|&li| xyz_l[li]).collect();
                        let apply_duffy = !qp;
                        for &(eta_g, w_eta) in g12 {
                            let (eta, dj) = if apply_duffy {
                                let es = (eta_g + 1.0) / sqrt_2;
                                (es * es - 1.0, es * sqrt_2)
                            } else {
                                (eta_g, 1.0)
                            };
                            for &(xi, w_xi) in g12 {
                                let (n_f, dxi, deta) = quad8_shape(xi, eta);
                                let mut pg = [0.0; 3];
                                let mut pl = [0.0; 3];
                                let mut tx = [0.0; 3];
                                let mut te = [0.0; 3];
                                let mut gp_q = 0.0;
                                for i in 0..8 {
                                    gp_q += n_f[i] * q_face[i];
                                    for k in 0..3 {
                                        pg[k] += n_f[i] * fxyz_g[i][k];
                                        pl[k] += n_f[i] * fxyz_l[i][k];
                                        tx[k] += dxi[i] * fxyz_g[i][k];
                                        te[k] += deta[i] * fxyz_g[i][k];
                                    }
                                }
                                let cg = fieldcraft_fem::frame::cross(tx, te);
                                let jac = fieldcraft_fem::frame::norm(cg);
                                let n_hat = cg.map(|c| c / jac);
                                let p_val = p_fn(pg);
                                let t_l = triad.vector_to_local(n_hat.map(|c| -p_val * c));
                                let (_, phi, _) = curvature.project_local(pl, &[]);
                                let (sp, cp) = phi.sin_cos();
                                let t_tilde = [cp * t_l[0] + sp * t_l[2], t_l[1], -sp * t_l[0] + cp * t_l[2]];
                                let n0 = -0.5 * xi * (1.0 - xi);
                                let n1 = 0.5 * xi * (1.0 + xi);
                                let n4 = 1.0 - xi * xi;
                                let pf = [
                                    n0 * fxyz_l[0][0] + n1 * fxyz_l[1][0] + n4 * fxyz_l[4][0],
                                    n0 * fxyz_l[0][1] + n1 * fxyz_l[1][1] + n4 * fxyz_l[4][1],
                                    n0 * fxyz_l[0][2] + n1 * fxyz_l[1][2] + n4 * fxyz_l[4][2],
                                ];
                                let d = fieldcraft_fem::frame::sub(pl, pf);
                                let x_eff = cp * d[0] + sp * d[2];
                                let r_eff = x_eff.hypot(d[1]);
                                let theta = if on_top { PI } else { -PI };
                                let aux = eval_aux_field(AuxMode::ModeI, r_eff, theta, young, poisson, PlaneConstraint::PlaneStrain);
                                let t_dot_du = t_tilde[0] * aux.du_dx1[0] + t_tilde[1] * aux.du_dx1[1] + t_tilde[2] * aux.du_dx1[2];
                                ref_i1 += -t_dot_du * gp_q * jac * w_xi * w_eta * dj;
                            }
                        }
                    }
                }

                let rel_err = (i_face[0] - ref_i1).abs() / ref_i1.abs().max(1e-30);
                assert!(rel_err < 1.5e-3, "{geom_name} {tip_mode:?} {p_name}: i_face[0]={:.6e}, ref={ref_i1:.6e}, rel_err={rel_err:.3e}", i_face[0]);
                for (m, &val) in i_face.iter().enumerate().skip(1) {
                    assert!(val.abs() < 1.0e-12 * ref_i1.abs().max(1.0), "{geom_name} {tip_mode:?} {p_name} mode {m}: {val}");
                }
            }
        }
    }
}

fn quad8_shape(xi: f64, eta: f64) -> ([f64; 8], [f64; 8], [f64; 8]) {
    const CORNERS: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut n = [0.0; 8];
    let mut dxi = [0.0; 8];
    let mut deta = [0.0; 8];
    for (idx, (xi_i, eta_i)) in CORNERS.into_iter().enumerate() {
        let (a, b) = (1.0 + xi * xi_i, 1.0 + eta * eta_i);
        let c = xi * xi_i + eta * eta_i - 1.0;
        n[idx] = a * b * c / 4.0;
        dxi[idx] = xi_i * b * (2.0 * xi * xi_i + eta * eta_i) / 4.0;
        deta[idx] = eta_i * a * (xi * xi_i + 2.0 * eta * eta_i) / 4.0;
    }
    for (k, (xi_i, eta_i)) in [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)].into_iter().enumerate() {
        let idx = 4 + k;
        if xi_i == 0.0 {
            n[idx] = (1.0 - xi * xi) * (1.0 + eta * eta_i) / 2.0;
            dxi[idx] = -xi * (1.0 + eta * eta_i);
            deta[idx] = eta_i * (1.0 - xi * xi) / 2.0;
        } else {
            n[idx] = (1.0 + xi * xi_i) * (1.0 - eta * eta) / 2.0;
            dxi[idx] = xi_i * (1.0 - eta * eta) / 2.0;
            deta[idx] = -eta * (1.0 + xi * xi_i);
        }
    }
    (n, dxi, deta)
}

#[test]
fn uniform_cartesian_stress_patch_seam() {
    let young = 195_000.0e6_f64;
    let poisson = 0.30_f64;
    let sig0 = 100.0e6_f64;

    for (geom_name, curve, r_tube, is_b1_ellipse) in geometry_cases() {
        let mut params = make_params(r_tube, 3, 8, if is_b1_ellipse { 20 } else { 12 }, TipMode::CollapsedQuarterPoint);
        if is_b1_ellipse {
            // Match B1 ellipse tip clustering so the quartic curvature fit resolves r_min = 0.625 mm.
            params.phi_clustering = 1.75;
        }
        let mesh = generate_crack_block(curve.as_ref(), &params).unwrap();
        let (ctx, front_nodes, _) = block_to_ctx(&mesh, young, poisson, None);
        let curv_mode = if is_b1_ellipse { CurvatureMode::Auto } else { CurvatureMode::Circular };
        let cfg = build_prepared_domain(front_nodes, params.n_rings, curv_mode, advance_hint_for_geom(geom_name));
        let domain = PreparedDomain::new(&ctx, cfg).unwrap();

        // (a) Equibiaxial: s_xx = s_zz = sig0, s_yy = 0 -> T_11 = T_33 = sig0, K_I = K_II = K_III = J = 0.
        let w_eq = (1.0 - poisson) * sig0 * sig0 / young;
        let snap_eq = AnalyticalSnapshot::from_fields(
            &ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [sig0, 0.0, sig0, 0.0, 0.0, 0.0],
                w_elastic_0: w_eq,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            },
            |xyz| [(1.0 - poisson) * sig0 / young * xyz[0], -2.0 * poisson * sig0 / young * xyz[1], (1.0 - poisson) * sig0 / young * xyz[2]],
        )
        .unwrap();
        let res_eq = domain.evaluate_all(&snap_eq, StepMetadata { step_index: 1 }).unwrap();
        let k_scale = sig0 * (PI * r_tube).sqrt();
        let n_st = res_eq.stations.len();
        for st in &res_eq.stations[1..n_st - 1] {
            let InteractionOutcome::Computed(inter) = &st.interaction else {
                panic!("{geom_name} eq st={}: interaction not computed", st.station_index);
            };
            for ring in &inter.rings {
                if ring.ring == 1 {
                    continue; // Ring 1 has 1/r TStress singularity on 3x3x3 volume quadrature.
                }
                assert!(ring.k_i.abs() / k_scale <= 1.0e-3, "{geom_name} eq st={} R{} K_I={:.3e}", st.station_index, ring.ring, ring.k_i);
                assert!(ring.k_ii.abs() / k_scale <= 1.0e-3, "{geom_name} eq st={} R{} K_II={:.3e}", st.station_index, ring.ring, ring.k_ii);
                assert!(ring.k_iii.abs() / k_scale <= 1.0e-3, "{geom_name} eq st={} R{} K_III={:.3e}", st.station_index, ring.ring, ring.k_iii);
                let t_tol = if is_b1_ellipse { 6.0e-3 } else { 2.0e-3 };
                assert!((ring.t_11 - sig0).abs() / sig0 <= t_tol, "{geom_name} eq st={} R{} T11={:.4e}", st.station_index, ring.ring, ring.t_11);
                assert!((ring.t_33 - sig0).abs() / sig0 <= t_tol, "{geom_name} eq st={} R{} T33={:.4e}", st.station_index, ring.ring, ring.t_33);
            }
            for jr in &st.rings {
                if jr.ring >= 2 {
                    assert!(jr.j_total.abs() / (w_eq * r_tube) <= 1.0e-4, "{geom_name} eq st={} R{} J={:.3e}", st.station_index, jr.ring, jr.j_total);
                }
            }
        }

        // (b) Uniaxial: s_xx = sig0 -> T_11 = sig0 * (e_1 . e_x)^2, T_33 = sig0 * (e_3 . e_x)^2.
        let w_uni = sig0 * sig0 / (2.0 * young);
        let snap_uni = AnalyticalSnapshot::from_fields(
            &ctx,
            1.0,
            1,
            |xyz| GaussPointData {
                xyz_ref: xyz,
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [sig0, 0.0, 0.0, 0.0, 0.0, 0.0],
                w_elastic_0: w_uni,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            },
            |xyz| [sig0 / young * xyz[0], -poisson * sig0 / young * xyz[1], -poisson * sig0 / young * xyz[2]],
        )
        .unwrap();
        let res_uni = domain.evaluate_all(&snap_uni, StepMetadata { step_index: 1 }).unwrap();
        for st in &res_uni.stations[1..n_st - 1] {
            let InteractionOutcome::Computed(inter) = &st.interaction else {
                panic!("{geom_name} uni st={}: interaction not computed", st.station_index);
            };
            let (e1_x, e3_x) = if is_b1_ellipse {
                // Compare against the exact analytic ellipse normal/tangent at `st.coords`
                // (the central-difference triad tangent lags sharply turning a/c=0.125 fronts).
                let [x, _, z] = st.coords;
                let a_el = 0.005_f64;
                let c_el = 0.040_f64;
                let gx = x / (c_el * c_el);
                let gz = z / (a_el * a_el);
                let gl = gx.hypot(gz);
                (gx / gl, gz / gl)
            } else {
                (st.triad.axes[0][0], st.triad.axes[2][0])
            };
            let exp_t11 = sig0 * e1_x * e1_x;
            let exp_t33 = sig0 * e3_x * e3_x;
            for ring in &inter.rings {
                if ring.ring == 1 {
                    continue;
                }
                let uni_tol = if is_b1_ellipse && st.station_index == 1 {
                    0.15
                } else if is_b1_ellipse && st.station_index == 2 {
                    0.03
                } else {
                    1.0e-2
                };
                assert!(
                    (ring.t_11 - exp_t11).abs() / sig0 <= uni_tol,
                    "{geom_name} uni st={} R{}: T11={:.4e} vs exp={exp_t11:.4e} (e1_x={e1_x:.4})",
                    st.station_index,
                    ring.ring,
                    ring.t_11
                );
                assert!(
                    (ring.t_33 - exp_t33).abs() / sig0 <= uni_tol,
                    "{geom_name} uni st={} R{}: T33={:.4e} vs exp={exp_t33:.4e} (e3_x={e3_x:.4})",
                    st.station_index,
                    ring.ring,
                    ring.t_33
                );
            }
        }
    }
}
