//! Layer 1B Hex20 V&V suite: thermal gradients, follower crack-face tractions, and API 579 FAD checks.
//!
//! Tier 1 (`cargo test -p fieldcraft-engine --test vv_layer1b_thermal_follower`) runs the fast
//! clamped 6-Hex20 `continues_from` `prev_temps` parity smoke test.
//!
//! Tier 2 (`cargo test -p fieldcraft-engine --release --test vv_layer1b_thermal_follower -- --ignored --test-threads=1 --nocapture`)
//! runs `BM-L1B-01` through `BM-L1B-04`.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use fieldcraft_engine::Session;
use fieldcraft_engine::ffs::{
    FadConfig, FadOption, FfsRequest, KrSource, LrInput, Option2Curve, RingExclusion, StationSelection, ToughnessInput,
    evaluate_step_ffs_with_elastic,
};
use fieldcraft_engine::native_fracture::{NativeFractureSolution, run_native_fracture};
use fieldcraft_model::{
    BoundaryCondition, Directional, Elastic, ElementKind, Load, Material, NonlinearStatic, Procedure, Section, SectionKind, Set, Step, Target,
    Thermal,
};
use fieldcraft_solver::Limits;
use fracture_engine::{CrackFrontSpec, CrackFunctionType, DomainIntegralResult};
use serde_json::{Value, json};

static SOLVE_LOCK: Mutex<()> = Mutex::new(());

const YOUNG_MODULUS: f64 = 200.0e9;
const POISSON_RATIO: f64 = 0.3;
const THERMAL_ALPHA: f64 = 1.2e-5;
const REF_TEMP_K: f64 = 293.15;
const DELTA_T0_K: f64 = -100.0;

#[derive(Clone, Copy)]
enum LoadEndBc {
    TractionFree,
    UyZeroOnly,
}

struct SolveSummary {
    domains: Vec<DomainIntegralResult>,
}

fn benchmark_limits() -> Limits {
    Limits { max_factor_entries: 250_000_000, ..Limits::default() }
}

fn thread_count() -> usize {
    std::env::var("FIELDCRAFT_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(fieldcraft_parallel::default_threads)
}

fn warn_if_debug() {
    #[cfg(debug_assertions)]
    eprintln!("WARNING: running Tier 2 V&V benchmark in debug mode; use `--release` for <60s target.");
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kib);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn format_rss(rss_kib: Option<u64>) -> String {
    match rss_kib {
        Some(kib) => format!("{:.2} MiB ({kib} KiB)", kib as f64 / 1024.0),
        None => "n/a".to_string(),
    }
}

fn new_si_session() -> Session {
    let mut session = Session::default();
    session.execute("model.units", &json!({ "system": "m-kg-s-N-Pa" })).expect("model.units");
    session
}

fn replace_steel_material_and_solid_section(session: &mut Session, element_count: u32, with_thermal: bool) {
    let all_elems: Vec<u32> = (1..=element_count).collect();
    session.model.add_set("all_elems", Set { elements: all_elems, ..Set::default() }).expect("all_elems set");
    session
        .model
        .add_material(
            "Steel",
            Material {
                elastic: Some(Elastic::Isotropic { young: YOUNG_MODULUS, poisson: POISSON_RATIO }),
                thermal: if with_thermal {
                    Some(Thermal { expansion: Some(Directional::Isotropic(THERMAL_ALPHA)), reference_temperature: REF_TEMP_K, ..Thermal::default() })
                } else {
                    None
                },
                ..Default::default()
            },
        )
        .expect("Steel material");
    session
        .model
        .add_section(
            "solid",
            Section {
                set: "all_elems".into(),
                material: "Steel".into(),
                kind: SectionKind::Solid {},
                formulation: Default::default(),
                reference_point: None,
            },
        )
        .expect("solid section");
}

fn build_plate_through_plane_strain(load_end_bc: LoadEndBc, with_thermal: bool) -> (Session, Value, Vec<String>) {
    let mut session = new_si_session();
    let mesh_info = session
        .execute(
            "mesh.crack",
            &json!({
                "template": "plate_through",
                "wall_side": "id",
                "a": 0.5,
                "t": 0.2,
                "width": 1.0,
                "height": 2.0,
                "tip_connectivity": "untied",
                "midside_position": "midpoint",
                "n_rings": 5,
                "n_sectors": 6,
                "n_phi": 8,
                "phi_clustering": 1.0
            }),
        )
        .expect("mesh.crack plate_through");

    let n_elems = mesh_info["elements"].as_u64().expect("elements count") as u32;
    replace_steel_material_and_solid_section(&mut session, n_elems, with_thermal);

    let all_nodes: Vec<u32> = session.model.nodes().keys().copied().collect();
    session.model.add_set("all_nodes", Set { nodes: all_nodes, ..Set::default() }).expect("all_nodes set");
    session
        .model
        .add_boundary_condition(
            "bc_plane_strain_z",
            BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .expect("bc_plane_strain_z");

    let mut bcs = vec!["crack_sym_plane".to_string(), "crack_fix_rigid".to_string(), "bc_plane_strain_z".to_string()];
    if matches!(load_end_bc, LoadEndBc::UyZeroOnly) {
        session
            .model
            .add_boundary_condition(
                "bc_load_end_uy",
                BoundaryCondition::Displacement { target: Target::Set("load_end".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .expect("bc_load_end_uy");
        bcs.push("bc_load_end_uy".to_string());
    }

    (session, mesh_info, bcs)
}

fn apply_nodal_temperature_field(session: &mut Session, width: f64, prefix: &str) -> Vec<String> {
    let mut x_buckets: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
    for (&nid, node) in session.model.nodes() {
        let key = (node.xyz[0] * 1.0e12).round() as i64;
        x_buckets.entry(key).or_default().push(nid);
    }

    let mut load_names = Vec::with_capacity(x_buckets.len());
    for (idx, (x_key, nodes)) in x_buckets.into_iter().enumerate() {
        let x = x_key as f64 * 1.0e-12;
        let temp = REF_TEMP_K + DELTA_T0_K * (1.0 - 2.0 * x / width);
        let set_name = format!("{prefix}_set_{idx}");
        let load_name = format!("{prefix}_load_{idx}");
        session.model.add_set(&set_name, Set { nodes, ..Set::default() }).expect("temp bucket set");
        session.model.add_load(&load_name, Load::Temperature { target: Target::Set(set_name), value: temp }).expect("temp bucket load");
        load_names.push(load_name);
    }
    load_names
}

fn crack_spec(set: &str, rings: usize, function_type: CrackFunctionType) -> CrackFrontSpec {
    CrackFrontSpec {
        set: set.into(),
        normal: None,
        symmetric: None,
        rings: Some(rings),
        ring_start: Some(1),
        interaction_integral: Some(true),
        interaction_stress_state: None,
        function_type,
        every_step: None,
        increment_interval: None,
    }
}

fn print_report(label: &str, mesh_info: Option<&Value>, sol: &NativeFractureSolution, elapsed_secs: f64) {
    let rss = format_rss(peak_rss_kib());
    let mesh_str = mesh_info
        .map(|m| {
            format!(
                "nodes={} elems={} a/t={} r_box/a={} curvature_clamped={}",
                m["nodes"], m["elements"], m["a_over_t"], m["r_box_over_a"], m["curvature_clamped"]
            )
        })
        .unwrap_or_else(|| "mesh=synthetic".to_string());

    let nl_info = match &sol.static_result.nonlinear {
        Some(nl) => format!("nl_inc={} nl_frames={} nl_iters={}", nl.increments.len(), nl.frames.len(), nl.iterations),
        None => "nl=none".to_string(),
    };

    println!(
        "[{label}] {mesh_str} steps={} eqs={} {nl_info} elapsed={elapsed_secs:.3}s peak_rss={rss} static_warnings={} frac_warnings={}",
        sol.step_numbers.len(),
        sol.static_result.stats.equations,
        sol.static_result.warnings.len(),
        sol.warnings.len()
    );
    if let Some(first) = sol.fracture.first() {
        let rings_summary: Vec<String> = first
            .rings
            .iter()
            .map(|r| format!("r{}:J={:.6e},KI={}", r.ring, r.j, r.k_i.map(|v| format!("{v:.6e}")).unwrap_or_else(|| "None".into())))
            .collect();
        println!("[{label}] station0 ({}) {}", first.domain_id, rings_summary.join(" | "));
    }
}

fn run_and_drop(
    label: &str,
    session: &Session,
    step: &str,
    crack: &CrackFrontSpec,
    predecessor: Option<&fieldcraft_solver::StaticResult>,
    mesh_info: Option<&Value>,
) -> SolveSummary {
    let t0 = Instant::now();
    let sol = fieldcraft_parallel::with_threads(thread_count(), || {
        run_native_fracture(&session.model, step, Some(crack), predecessor, &benchmark_limits())
    })
    .unwrap_or_else(|e| panic!("[{label}] run_native_fracture failed: {e}"));
    let elapsed = t0.elapsed().as_secs_f64();
    print_report(label, mesh_info, &sol, elapsed);
    let summary = SolveSummary { domains: sol.fracture.clone() };
    drop(sol);
    summary
}

fn ring_spread_2_to_5(domain: &DomainIntegralResult) -> f64 {
    let vals: Vec<f64> = domain.rings.iter().filter(|r| (2..=5).contains(&r.ring)).map(|r| r.j).collect();
    assert_eq!(vals.len(), 4, "expected rings 2..=5 for {}, got {}", domain.domain_id, vals.len());
    let j_min = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let j_max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    (j_max - j_min).abs() / mean.abs().max(1.0e-30)
}

fn plane_strain_e_prime() -> f64 {
    YOUNG_MODULUS / (1.0 - POISSON_RATIO * POISSON_RATIO)
}

#[test]
fn tier1_continues_from_prev_temps_parity_smoke() {
    let mut session = new_si_session();
    let coords = [
        (1, [0.5, -0.5, 0.0]),
        (2, [1.0, -0.5, 0.0]),
        (3, [1.0, 0.0, 0.0]),
        (4, [0.5, 0.0, 0.0]),
        (5, [0.5, -0.5, 1.0]),
        (6, [1.0, -0.5, 1.0]),
        (7, [1.0, 0.0, 1.0]),
        (8, [0.5, 0.0, 1.0]),
        (9, [1.0, 0.5, 0.0]),
        (10, [0.5, 0.5, 0.0]),
        (11, [1.0, 0.5, 1.0]),
        (12, [0.5, 0.5, 1.0]),
        (13, [0.0, -0.5, 0.0]),
        (14, [0.0, 0.0, 0.0]),
        (15, [0.0, -0.5, 1.0]),
        (16, [0.0, 0.0, 1.0]),
        (17, [0.0, 0.0, 0.0]),
        (18, [0.0, 0.5, 0.0]),
        (19, [0.0, 0.0, 1.0]),
        (20, [0.0, 0.5, 1.0]),
        (21, [1.5, -0.5, 0.0]),
        (22, [1.5, 0.0, 0.0]),
        (23, [1.5, 0.5, 0.0]),
        (24, [1.5, -0.5, 1.0]),
        (25, [1.5, 0.0, 1.0]),
        (26, [1.5, 0.5, 1.0]),
    ];
    for (id, xyz) in coords {
        session.model.set_node(id, xyz).unwrap();
    }
    let hex8_conn = [
        vec![13, 1, 4, 14, 15, 5, 8, 16],
        vec![1, 2, 3, 4, 5, 6, 7, 8],
        vec![17, 4, 10, 18, 19, 8, 12, 20],
        vec![4, 3, 9, 10, 8, 7, 11, 12],
        vec![2, 21, 22, 3, 6, 24, 25, 7],
        vec![3, 22, 23, 9, 7, 25, 26, 11],
    ];
    const EDGES: [(usize, usize); 12] = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)];
    let mut next_id = 27_u32;
    let mut edge_mid: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut mid_of_front = None;
    for (idx, c8) in hex8_conn.iter().enumerate() {
        let mut c20 = c8.clone();
        for (ea, eb) in EDGES {
            let (a, b) = (c8[ea], c8[eb]);
            let key = (a.min(b), a.max(b));
            let mid = *edge_mid.entry(key).or_insert_with(|| {
                let pa = session.model.node(a).unwrap().xyz;
                let pb = session.model.node(b).unwrap().xyz;
                let id = next_id;
                next_id += 1;
                session.model.set_node(id, [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])]).unwrap();
                id
            });
            if key == (4, 8) {
                mid_of_front = Some(mid);
            }
            c20.push(mid);
        }
        session.model.set_element((idx + 1) as u32, ElementKind::Hex20, c20).unwrap();
    }

    replace_steel_material_and_solid_section(&mut session, 6, true);
    let all_nodes: Vec<u32> = (1..next_id).collect();
    session.model.add_set("all_nodes", Set { nodes: all_nodes, ..Set::default() }).unwrap();
    session.model.add_set("front", Set { nodes: vec![4, mid_of_front.unwrap(), 8], ..Set::default() }).unwrap();

    let mut y_clamped = Vec::new();
    let mut x_clamped = Vec::new();
    for (&nid, node) in session.model.nodes() {
        if (node.xyz[1].abs() - 0.5).abs() < 1.0e-12 {
            y_clamped.push(nid);
        }
        if (node.xyz[0] - 1.5).abs() < 1.0e-12 {
            x_clamped.push(nid);
        }
    }
    session.model.add_set("y_clamped", Set { nodes: y_clamped, ..Set::default() }).unwrap();
    session.model.add_set("x_clamped", Set { nodes: x_clamped, ..Set::default() }).unwrap();
    session
        .model
        .add_boundary_condition(
            "bc_y",
            BoundaryCondition::Displacement { target: Target::Set("y_clamped".into()), values: [None, Some(0.0), None, None, None, None] },
        )
        .unwrap();
    session
        .model
        .add_boundary_condition(
            "bc_z",
            BoundaryCondition::Displacement { target: Target::Set("all_nodes".into()), values: [None, None, Some(0.0), None, None, None] },
        )
        .unwrap();
    session
        .model
        .add_boundary_condition(
            "bc_x",
            BoundaryCondition::Displacement { target: Target::Set("x_clamped".into()), values: [Some(0.0), None, None, None, None, None] },
        )
        .unwrap();

    let temp_loads = apply_nodal_temperature_field(&mut session, 1.5, "smoke");

    let mut s_static = Step::new("StaticTherm", Procedure::Static {});
    let mut s_nl1 = Step::new(
        "NLStep1",
        Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, initial_increment: 1.0, max_increments: 1, ..Default::default() }),
    );
    let mut s_nl2 = Step::new(
        "NLStep2",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            continues_from: Some("NLStep1".into()),
            ..Default::default()
        }),
    );
    for bc in ["bc_y", "bc_z", "bc_x"] {
        s_static.boundary_conditions.insert(bc.into());
        s_nl1.boundary_conditions.insert(bc.into());
        s_nl2.boundary_conditions.insert(bc.into());
    }
    for load in &temp_loads {
        s_static.loads.insert(load.clone());
        s_nl1.loads.insert(load.clone());
        s_nl2.loads.insert(load.clone());
    }
    session.model.add_step(s_static, None).unwrap();
    session.model.add_step(s_nl1, None).unwrap();
    session.model.add_step(s_nl2, None).unwrap();

    let mut crack = crack_spec("front", 2, CrackFunctionType::Pointwise);
    crack.normal = Some([0.0, 1.0, 0.0]);
    crack.ring_start = None;

    let sol_static = run_native_fracture(&session.model, "StaticTherm", Some(&crack), None, &Limits::default()).unwrap();
    let sol_nl2 = run_native_fracture(&session.model, "NLStep2", Some(&crack), None, &Limits::default()).unwrap();
    assert_eq!(sol_static.fracture.len(), sol_nl2.fracture.len());
    assert!(!sol_static.fracture.is_empty());

    for (ds, dn) in sol_static.fracture.iter().zip(&sol_nl2.fracture) {
        assert!(ds.j_mean > 1.0e2, "expected non-trivial J > 100, got {}", ds.j_mean);
        let ki_s = ds.k_i_mean.expect("static k_i_mean");
        let ki_n = dn.k_i_mean.expect("nl2 k_i_mean");
        assert!(ki_s > 1.0e6, "expected non-trivial K_I > 1e6, got {ki_s}");
        let j_rel = (ds.j_mean - dn.j_mean).abs() / ds.j_mean.abs();
        let ki_rel = (ki_s - ki_n).abs() / ki_s.abs();
        assert!(j_rel <= 1.0e-10, "J parity mismatch: {j_rel}");
        assert!(ki_rel <= 1.0e-10, "K_I parity mismatch: {ki_rel}");
    }
}

#[test]
#[ignore = "Release V&V benchmark; run with --release -- --ignored --test-threads=1"]
fn bm_l1b_01_pressurized_sent_dead_vs_follower() {
    let _guard = SOLVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    warn_if_debug();

    // Tada, Paris & Irwin (2000) SENT: F(a/W = 0.5) = 2.8246
    const TADA_F_05: f64 = 2.8246;
    const A: f64 = 0.5;
    let p_small = 20.0e6;
    let k_tada = p_small * (std::f64::consts::PI * A).sqrt() * TADA_F_05;
    let e_prime = plane_strain_e_prime();

    let (mut session, mesh_info, bcs) = build_plate_through_plane_strain(LoadEndBc::TractionFree, false);
    session.model.add_load("face_small", Load::Pressure { set: "crack_face".into(), magnitude: p_small }).unwrap();
    let mut s_small = Step::new("SmallCrackFace", Procedure::Static {});
    for bc in &bcs {
        s_small.boundary_conditions.insert(bc.clone());
    }
    s_small.loads.insert("face_small".into());
    session.model.add_step(s_small, None).unwrap();

    let pw = run_and_drop(
        "BM-L1B-01-Small-Pointwise",
        &session,
        "SmallCrackFace",
        &crack_spec("crack_front", 5, CrackFunctionType::Pointwise),
        None,
        Some(&mesh_info),
    );
    assert_eq!(pw.domains.len(), 9, "expected 9 corner stations along PlateThrough front");
    let mut pw_ki_sum = 0.0;
    for d in &pw.domains {
        let ki = d.k_i_mean.expect("small-strain K_I");
        pw_ki_sum += ki;
        let ki_err = (ki - k_tada).abs() / k_tada;
        assert!(ki_err <= 0.02, "{}: K_I={ki:.6e} vs Tada={k_tada:.6e} (err={ki_err:.4})", d.domain_id);
        let j_from_k = ki * ki / e_prime;
        let j_err = (d.j_mean - j_from_k).abs() / j_from_k;
        assert!(j_err <= 0.02, "{}: J={:.6e} vs K_I^2/E'={j_from_k:.6e} (err={j_err:.4})", d.domain_id, d.j_mean);
        let spread = ring_spread_2_to_5(d);
        assert!(spread <= 0.015, "{}: Ring 2..5 spread={spread:.4} > 1.5%", d.domain_id);
    }
    let pw_ki_mean = pw_ki_sum / pw.domains.len() as f64;

    let fa = run_and_drop(
        "BM-L1B-01-Small-FrontAverage",
        &session,
        "SmallCrackFace",
        &crack_spec("crack_front", 5, CrackFunctionType::FrontAverage),
        None,
        Some(&mesh_info),
    );
    assert_eq!(fa.domains.len(), 1);
    let fa_ki = fa.domains[0].k_i_mean.expect("FrontAverage K_I");
    let fa_err = (fa_ki - pw_ki_mean).abs() / pw_ki_mean;
    assert!(fa_err <= 0.005, "FrontAverage K_I={fa_ki:.6e} vs Pointwise mean={pw_ki_mean:.6e} (err={fa_err:.4})");

    // High-load finite-strain divergence: DeformedFollower (Pressure) vs ReferenceDead (Traction), p/E = 5e-3 (1.0 GPa).
    let p_high = 1.0e9;
    session.model.add_load("face_follower", Load::Pressure { set: "crack_face".into(), magnitude: p_high }).unwrap();
    session.model.add_load("face_dead", Load::Traction { set: "crack_face".into(), vector: [0.0, p_high, 0.0] }).unwrap();

    let nl_proc = || {
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: true,
            initial_increment: 0.1,
            min_increment: 1.0e-4,
            max_increments: 50,
            max_iterations: 25,
            ..Default::default()
        })
    };
    let mut s_fol = Step::new("FollowerHigh", nl_proc());
    let mut s_dead = Step::new("DeadHigh", nl_proc());
    for bc in &bcs {
        s_fol.boundary_conditions.insert(bc.clone());
        s_dead.boundary_conditions.insert(bc.clone());
    }
    s_fol.loads.insert("face_follower".into());
    s_dead.loads.insert("face_dead".into());
    session.model.add_step(s_fol, None).unwrap();
    session.model.add_step(s_dead, None).unwrap();

    let crack_nl = crack_spec("crack_front", 5, CrackFunctionType::Pointwise);
    let dead = run_and_drop("BM-L1B-01-Dead", &session, "DeadHigh", &crack_nl, None, Some(&mesh_info));

    let t0 = Instant::now();
    let sol_fol = fieldcraft_parallel::with_threads(thread_count(), || {
        run_native_fracture(&session.model, "FollowerHigh", Some(&crack_nl), None, &benchmark_limits())
    })
    .expect("FollowerHigh run_native_fracture");
    print_report("BM-L1B-01-Follower", Some(&mesh_info), &sol_fol, t0.elapsed().as_secs_f64());

    assert_eq!(sol_fol.fracture.len(), dead.domains.len());
    assert!(
        sol_fol.warnings.iter().any(|w| w.contains("interaction integral skipped") && w.contains("finite_strain")),
        "expected finite_strain interaction-skip warning, got {:?}",
        sol_fol.warnings
    );
    for (df, dd) in sol_fol.fracture.iter().zip(&dead.domains) {
        assert!(df.k_i_mean.is_none(), "expected k_i_mean None under finite strain");
        let div = (df.j_mean - dd.j_mean).abs() / dd.j_mean.abs();
        assert!(div > 0.01, "{}: expected >1% follower vs dead J divergence, got {div:.4}", df.domain_id);
    }

    // Check engine::ffs -> ffs_part9 KrSource::Auto rejection vs KjPlaneStrain acceptance on FiniteStrain.
    let mut fad = FadConfig {
        option: FadOption::Option1,
        option2_curve: Option2Curve::ModelMaterial,
        elastic_step: None,
        elastic_load_scale: None,
        lr_input: LrInput::DirectLoadRatio { l_r_full: 0.5 },
        toughness: ToughnessInput::KMat { value: 100.0e6 },
        kr_source: KrSource::Auto,
        station_selection: StationSelection::Governing,
        sigma_ys: Some(400.0e6),
        sigma_uts: None,
        l_r_max: None,
        young: None,
        poisson: None,
    };
    let req_auto = FfsRequest {
        step: "FollowerHigh".into(),
        ring_exclusion: RingExclusion::Auto,
        active_frame: None,
        fad: Some(fad.clone()),
        domain_id: None,
        step1_is_elastic: None,
    };
    let ffs_err = evaluate_step_ffs_with_elastic(
        &session.model,
        &sol_fol.static_result,
        &sol_fol.fracture,
        &sol_fol.step_numbers,
        sol_fol.domains_truncated,
        &req_auto,
        None,
    )
    .unwrap_err();
    assert_eq!(ffs_err.path, Some("fad/kr_source"));

    fad.kr_source = KrSource::KjPlaneStrain;
    let req_kj = FfsRequest { fad: Some(fad), ..req_auto };
    let ffs_ok = evaluate_step_ffs_with_elastic(
        &session.model,
        &sol_fol.static_result,
        &sol_fol.fracture,
        &sol_fol.step_numbers,
        sol_fol.domains_truncated,
        &req_kj,
        None,
    )
    .expect("KjPlaneStrain FFS evaluation");
    let verdict = ffs_ok.fad.as_ref().expect("fad").active_verdict.as_ref().expect("active_verdict");
    assert_eq!(verdict.kr_source_used, KrSource::KjPlaneStrain);
    assert!(verdict.k_r.is_finite() && verdict.k_r > 0.0);
}

#[test]
#[ignore = "Release V&V benchmark; run with --release -- --ignored --test-threads=1"]
fn bm_l1b_02_api579_kcscle1_pipe_axial() {
    let _guard = SOLVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    warn_if_debug();

    const IN_TO_M: f64 = 0.0254;
    const PSI_TO_PA: f64 = 6_894.757_293_168_361;
    const KSI_SQRT_IN_TO_PA_SQRT_M: f64 = 1.098_843_426_631_766e6;

    let r_i = 60.0 * IN_TO_M;
    let t = 1.0 * IN_TO_M;
    let r_o = r_i + t;
    let a = 0.20 * IN_TO_M;
    let c = 1.60 * IN_TO_M;
    let length = 20.0 * IN_TO_M;
    let p = 275.0 * PSI_TO_PA;
    let axial_sigma = p * (r_i * r_i) / (r_o * r_o - r_i * r_i);

    let mut session = new_si_session();
    let mesh_info = session
        .execute(
            "mesh.crack",
            &json!({
                "template": "pipe_axial",
                "wall_side": "id",
                "a": a,
                "c": c,
                "t": t,
                "r_i": r_i,
                "length": length,
                "tip_connectivity": "untied",
                "midside_position": "midpoint",
                "n_rings": 5,
                "n_sectors": 6,
                "n_phi": 10,
                "phi_clustering": 1.0
            }),
        )
        .expect("mesh.crack pipe_axial");

    let n_elems = mesh_info["elements"].as_u64().expect("elements count") as u32;
    replace_steel_material_and_solid_section(&mut session, n_elems, false);

    session.model.add_load("bore_p", Load::Pressure { set: "bore_wall".into(), magnitude: p }).unwrap();
    session.model.add_load("crack_p", Load::Pressure { set: "crack_face".into(), magnitude: p }).unwrap();
    session.model.add_load("end_tension", Load::Pressure { set: "load_end".into(), magnitude: -axial_sigma }).unwrap();

    let mut step = Step::new("PipeLoad", Procedure::Static {});
    for bc in ["crack_sym_plane", "crack_sym_midplane", "crack_fix_rigid"] {
        step.boundary_conditions.insert(bc.into());
    }
    for load in ["bore_p", "crack_p", "end_tension"] {
        step.loads.insert(load.into());
    }
    session.model.add_step(step, None).unwrap();

    let res = run_and_drop(
        "BM-L1B-02-PipeAxial",
        &session,
        "PipeLoad",
        &crack_spec("crack_front", 5, CrackFunctionType::Pointwise),
        None,
        Some(&mesh_info),
    );

    let st_90 = res
        .domains
        .iter()
        .find(|d| d.front_nodes.iter().any(|&n| session.model.node(n).is_some_and(|nd| nd.xyz[0].abs() < 1.0e-6)))
        .expect("phi=90 deg station on sym_midplane (x=0)");
    let st_0 = res
        .domains
        .iter()
        .find(|d| d.front_nodes.iter().any(|&n| session.model.node(n).is_some_and(|nd| (nd.xyz[1].hypot(nd.xyz[2]) - r_i).abs() < 1.0e-4)))
        .expect("phi=0 deg station on bore_wall (r=r_i)");

    let ki_90_ksi = st_90.k_i_mean.expect("K_I(90)") / KSI_SQRT_IN_TO_PA_SQRT_M;
    let ki_0_ksi = st_0.k_i_mean.expect("K_I(0)") / KSI_SQRT_IN_TO_PA_SQRT_M;
    let ref_90_ksi = 15.613141;
    let ref_0_ksi = 5.426083;
    let err_90 = (ki_90_ksi - ref_90_ksi).abs() / ref_90_ksi;
    let err_0_pct = (ki_0_ksi - ref_0_ksi) / ref_0_ksi * 100.0;
    let spread_90 = ring_spread_2_to_5(st_90);

    println!(
        "[BM-L1B-02] curvature_clamped={} K_I(90)={ki_90_ksi:.4} ksi*sqrt(in) (ref={ref_90_ksi}, err={:.3}%) spread_90={:.3}% K_I(0)={ki_0_ksi:.4} ksi*sqrt(in) (ref={ref_0_ksi}, diff={err_0_pct:+.2}%)",
        mesh_info["curvature_clamped"],
        err_90 * 100.0,
        spread_90 * 100.0,
    );

    assert!(err_90 <= 0.02, "K_I(90)={ki_90_ksi:.4} vs API 579-2 {ref_90_ksi} (err={:.3}% > 2%)", err_90 * 100.0);
    assert!(spread_90 <= 0.015, "Ring 2..5 spread at phi=90 is {:.3}% > 1.5%", spread_90 * 100.0);
    assert!(ki_0_ksi > 0.0 && ki_0_ksi < ki_90_ksi, "expected 0 < K_I(0) < K_I(90), got {ki_0_ksi} vs {ki_90_ksi}");
}

#[test]
#[ignore = "Release V&V benchmark; run with --release -- --ignored --test-threads=1"]
fn bm_l1b_03_linear_thermal_gradient() {
    let _guard = SOLVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    warn_if_debug();

    let (mut session, mesh_info, bcs) = build_plate_through_plane_strain(LoadEndBc::UyZeroOnly, true);
    let temp_loads = apply_nodal_temperature_field(&mut session, 1.0, "bm03");

    let mut s_static = Step::new("ThermStatic", Procedure::Static {});
    let mut s_nl1 = Step::new(
        "ThermNL1",
        Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, initial_increment: 1.0, max_increments: 1, ..Default::default() }),
    );
    let mut s_nl2 = Step::new(
        "ThermNL2",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            continues_from: Some("ThermNL1".into()),
            ..Default::default()
        }),
    );
    for bc in &bcs {
        s_static.boundary_conditions.insert(bc.clone());
        s_nl1.boundary_conditions.insert(bc.clone());
        s_nl2.boundary_conditions.insert(bc.clone());
    }
    for load in &temp_loads {
        s_static.loads.insert(load.clone());
        s_nl1.loads.insert(load.clone());
        s_nl2.loads.insert(load.clone());
    }
    session.model.add_step(s_static, None).unwrap();
    session.model.add_step(s_nl1, None).unwrap();
    session.model.add_step(s_nl2, None).unwrap();

    let crack = crack_spec("crack_front", 5, CrackFunctionType::Pointwise);
    let th_static = run_and_drop("BM-L1B-03-Static", &session, "ThermStatic", &crack, None, Some(&mesh_info));
    let th_nl2 = run_and_drop("BM-L1B-03-NL2", &session, "ThermNL2", &crack, None, Some(&mesh_info));

    // BM-L1B-03c: separate Model for mesh-matched mechanical crack-face equivalent (per-x-column Load::Pressure).
    let (mut eq_session, eq_mesh_info, eq_bcs) = build_plate_through_plane_strain(LoadEndBc::UyZeroOnly, false);
    let crack_faces = eq_session.model.set("crack_face").expect("crack_face").faces.clone();
    let mut face_cols: BTreeMap<i64, Vec<fieldcraft_model::ElementFace>> = BTreeMap::new();
    for ef in crack_faces {
        let face_nodes = eq_session.model.face_nodes(ef).expect("face_nodes");
        let x_c = face_nodes.iter().map(|&nid| eq_session.model.node(nid).expect("node").xyz[0]).sum::<f64>() / face_nodes.len() as f64;
        face_cols.entry((x_c * 1.0e12).round() as i64).or_default().push(ef);
    }

    let mut eq_step = Step::new("MechEquiv", Procedure::Static {});
    for bc in &eq_bcs {
        eq_step.boundary_conditions.insert(bc.clone());
    }
    let coeff = YOUNG_MODULUS * THERMAL_ALPHA / (1.0 - POISSON_RATIO);
    for (idx, (x_key, faces)) in face_cols.into_iter().enumerate() {
        let x_c = x_key as f64 * 1.0e-12;
        let delta_t = DELTA_T0_K * (1.0 - 2.0 * x_c / 1.0);
        // Plane-strain constrained thermal stress sigma_yy^0 = -E*alpha/(1-nu) * delta_T;
        // positive Load::Pressure opens the crack face with p(x_c) = sigma_yy^0(x_c) = -coeff * delta_T.
        let p_c = -coeff * delta_t;
        let set_name = format!("cf_col_{idx}");
        let load_name = format!("cf_p_{idx}");
        eq_session.model.add_set(&set_name, Set { faces, ..Set::default() }).unwrap();
        eq_session.model.add_load(&load_name, Load::Pressure { set: set_name, magnitude: p_c }).unwrap();
        eq_step.loads.insert(load_name);
    }
    eq_session.model.add_step(eq_step, None).unwrap();
    let mech_eq = run_and_drop("BM-L1B-03c-MechEquiv", &eq_session, "MechEquiv", &crack, None, Some(&eq_mesh_info));

    let e_prime = plane_strain_e_prime();
    assert_eq!(th_static.domains.len(), th_nl2.domains.len());
    assert_eq!(th_static.domains.len(), mech_eq.domains.len());

    for ((ds, dn), dm) in th_static.domains.iter().zip(&th_nl2.domains).zip(&mech_eq.domains) {
        let spread = ring_spread_2_to_5(ds);
        assert!(spread <= 0.01, "{}: Ring 2..5 spread={spread:.4} > 1%", ds.domain_id);

        let ki_s = ds.k_i_mean.expect("thermal K_I");
        let kii_s = ds.k_ii_mean.expect("thermal K_II");
        let kiii_s = ds.k_iii_mean.expect("thermal K_III");
        assert!(kii_s.abs() / ki_s.abs() < 1.0e-6, "{}: K_II/K_I={}", ds.domain_id, kii_s.abs() / ki_s.abs());
        assert!(kiii_s.abs() / ki_s.abs() < 1.0e-6, "{}: K_III/K_I={}", ds.domain_id, kiii_s.abs() / ki_s.abs());

        let j_from_k = ki_s * ki_s / e_prime;
        let j_cons_err = (ds.j_mean - j_from_k).abs() / j_from_k;
        assert!(j_cons_err <= 0.01, "{}: J vs K_I^2/E' err={j_cons_err:.4} > 1%", ds.domain_id);

        let ki_n = dn.k_i_mean.expect("NL2 K_I");
        assert!((ds.j_mean - dn.j_mean).abs() / ds.j_mean.abs() <= 1.0e-10, "{}: Static vs NL2 J parity", ds.domain_id);
        assert!((ki_s - ki_n).abs() / ki_s.abs() <= 1.0e-10, "{}: Static vs NL2 K_I parity", ds.domain_id);

        let ki_m = dm.k_i_mean.expect("MechEquiv K_I");
        let eq_ki_err = (ki_s - ki_m).abs() / ki_m.abs();
        let eq_j_err = (ds.j_mean - dm.j_mean).abs() / dm.j_mean.abs();
        assert!(eq_ki_err <= 0.01, "{}: thermal vs mech-equiv K_I err={eq_ki_err:.4} > 1%", ds.domain_id);
        assert!(eq_j_err <= 0.01, "{}: thermal vs mech-equiv J err={eq_j_err:.4} > 1%", ds.domain_id);
    }
}

#[test]
#[ignore = "Release V&V benchmark; run with --release -- --ignored --test-threads=1"]
fn bm_l1b_04_thermal_plus_pressure_superposition() {
    let _guard = SOLVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    warn_if_debug();

    let (mut session, mesh_info, bcs) = build_plate_through_plane_strain(LoadEndBc::UyZeroOnly, true);
    let temp_loads = apply_nodal_temperature_field(&mut session, 1.0, "bm04");
    session.model.add_load("face_p", Load::Pressure { set: "crack_face".into(), magnitude: 100.0e6 }).unwrap();

    let mut s_therm = Step::new("ThermOnly", Procedure::Static {});
    let mut s_face = Step::new("FaceOnly", Procedure::Static {});
    let mut s_comb = Step::new("CombinedStatic", Procedure::Static {});
    let mut s_nl1 = Step::new(
        "CombNL1",
        Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, initial_increment: 1.0, max_increments: 1, ..Default::default() }),
    );
    let mut s_nl2 = Step::new(
        "CombNL2",
        Procedure::NonlinearStatic(NonlinearStatic {
            nonlinear_geometry: false,
            initial_increment: 1.0,
            max_increments: 1,
            continues_from: Some("CombNL1".into()),
            ..Default::default()
        }),
    );

    for bc in &bcs {
        s_therm.boundary_conditions.insert(bc.clone());
        s_face.boundary_conditions.insert(bc.clone());
        s_comb.boundary_conditions.insert(bc.clone());
        s_nl1.boundary_conditions.insert(bc.clone());
        s_nl2.boundary_conditions.insert(bc.clone());
    }
    for load in &temp_loads {
        s_therm.loads.insert(load.clone());
        s_comb.loads.insert(load.clone());
        s_nl1.loads.insert(load.clone());
        s_nl2.loads.insert(load.clone());
    }
    s_face.loads.insert("face_p".into());
    s_comb.loads.insert("face_p".into());
    s_nl2.loads.insert("face_p".into());

    session.model.add_step(s_therm, None).unwrap();
    session.model.add_step(s_face, None).unwrap();
    session.model.add_step(s_comb, None).unwrap();
    session.model.add_step(s_nl1, None).unwrap();
    session.model.add_step(s_nl2, None).unwrap();

    let crack = crack_spec("crack_front", 5, CrackFunctionType::Pointwise);
    let therm = run_and_drop("BM-L1B-04-ThermOnly", &session, "ThermOnly", &crack, None, Some(&mesh_info));
    let face = run_and_drop("BM-L1B-04-FaceOnly", &session, "FaceOnly", &crack, None, Some(&mesh_info));
    let comb = run_and_drop("BM-L1B-04-CombinedStatic", &session, "CombinedStatic", &crack, None, Some(&mesh_info));
    let nl2 = run_and_drop("BM-L1B-04-CombNL2", &session, "CombNL2", &crack, None, Some(&mesh_info));

    assert_eq!(therm.domains.len(), face.domains.len());
    assert_eq!(therm.domains.len(), comb.domains.len());
    assert_eq!(therm.domains.len(), nl2.domains.len());

    for (((dt, df), dc), dn) in therm.domains.iter().zip(&face.domains).zip(&comb.domains).zip(&nl2.domains) {
        assert!(dt.j_mean > 0.0 && df.j_mean > 0.0 && dc.j_mean > 0.0, "{}: expected positive J values", dc.domain_id);
        let kt = dt.k_i_mean.expect("K_therm");
        let kf = df.k_i_mean.expect("K_face");
        let kc = dc.k_i_mean.expect("K_comb");
        let kn = dn.k_i_mean.expect("K_nl2");

        let k_sup_err = (kc - (kt + kf)).abs() / kc.abs();
        assert!(k_sup_err < 1.0e-10, "{}: K_I superposition err={k_sup_err:.3e}", dc.domain_id);

        let j_quad = dt.j_mean + df.j_mean + 2.0 * (dt.j_mean * df.j_mean).sqrt();
        let j_quad_err = (dc.j_mean - j_quad).abs() / dc.j_mean.abs();
        assert!(j_quad_err <= 1.0e-4, "{}: quadratic J err={j_quad_err:.3e}", dc.domain_id);

        let nl_j_err = (dc.j_mean - dn.j_mean).abs() / dc.j_mean.abs();
        let nl_k_err = (kc - kn).abs() / kc.abs();
        assert!(nl_j_err <= 1.0e-10, "{}: CombinedStatic vs CombNL2 J err={nl_j_err:.3e}", dc.domain_id);
        assert!(nl_k_err <= 1.0e-10, "{}: CombinedStatic vs CombNL2 K_I err={nl_k_err:.3e}", dc.domain_id);
    }
}
