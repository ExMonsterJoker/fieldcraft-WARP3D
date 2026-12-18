//! WARP3D v18.5.0 ASCII `.inp` deck generator.
//!
//! Resolves the SI `Model` first for validation, converts quantities into the target
//! `Preset` through `DisplaySystem` (no hardcoded conversion factors), groups elements
//! contiguously by `(kind, section)` via `LabelMap`, and wraps all records at 72 chars.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_model::units::{DisplaySystem, Preset};
use fieldcraft_model::{
    BoundaryCondition, Elastic, ElementKind, HardeningPoint, Integration, Load, Model, Plastic, Procedure, Resolved, Step, Target,
};

use crate::fracture::emit_domain_commands;
use crate::syntax::{IdentNamespace, IdentSlot, push_comment, push_wrapped};
use crate::{CrackFrontSpec, LabelMap, Result, Warp3dError, WrittenDeck};

/// Map FieldCraft / Abaqus solid face numbers (1-based) to WARP3D face numbers.
///
/// FieldCraft Hex faces 4 (`+xi`) and 5 (`+eta`) are swapped relative to WARP3D `l3disop`/`q3disop`.
/// For [`ElementKind::Wedge6`], use [`warp3d_face_for_elem`] so the crack-front collapse rotation
/// is taken into account.
pub fn warp3d_face(kind: ElementKind, face: u8) -> Option<u8> {
    match kind {
        ElementKind::Hex8 | ElementKind::Hex20 => match face {
            1 => Some(1),
            2 => Some(2),
            3 => Some(3),
            4 => Some(5),
            5 => Some(4),
            6 => Some(6),
            _ => None,
        },
        ElementKind::Wedge6 => crate::wedge6::wedge6_warp3d_face(face, 0),
        ElementKind::Tet4 | ElementKind::Tet10 if (1..=4).contains(&face) => Some(face),
        _ => None,
    }
}

/// Map a 1-based FieldCraft face on `elem` to the corresponding 1-based WARP3D face, accounting
/// for crack-front-aligned cyclic rotation on [`ElementKind::Wedge6`].
pub(crate) fn warp3d_face_for_elem(elem: &fieldcraft_model::Element, face: u8, front_nodes: &BTreeSet<u32>) -> Option<u8> {
    match elem.kind {
        ElementKind::Wedge6 => {
            let rot = crate::wedge6::wedge6_collapse_rotation(&elem.nodes, front_nodes);
            crate::wedge6::wedge6_warp3d_face(face, rot)
        }
        _ => warp3d_face(elem.kind, face),
    }
}

pub(crate) fn piecewise_load_factor(points: &[[f64; 2]], t: f64) -> f64 {
    let Some(first) = points.first() else {
        return t;
    };
    if t <= first[0] {
        return first[1];
    }
    for win in points.windows(2) {
        if let &[[t0, f0], [t1, f1]] = win
            && t <= t1
        {
            let dt = t1 - t0;
            if dt.abs() <= 1.0e-15 {
                return f1;
            }
            return f0 + (f1 - f0) * ((t - t0) / dt);
        }
    }
    points.last().map_or(t, |p| p[1])
}

pub(crate) fn step_increment_count(step: &Step) -> usize {
    match &step.procedure {
        Procedure::Static {} => 1,
        Procedure::NonlinearStatic(nl) => ((1.0 / nl.initial_increment).round() as usize).clamp(1, nl.max_increments.max(1) as usize),
        _ => 1,
    }
}

pub(crate) fn select_step<'a>(model: &'a Model, requested: Option<&str>) -> std::result::Result<&'a Step, String> {
    if model.steps().is_empty() {
        return Err("model has no analysis steps".into());
    }
    match requested {
        Some(name) => model.steps().iter().find(|s| s.name == name).ok_or_else(|| format!("step `{name}` not found")),
        None if model.steps().len() == 1 => model.steps().first().ok_or_else(|| "model has no analysis steps".into()),
        None => Err("WARP3D runs one structural step per deck; pass a single step name via `steps: [\"...\"]`".into()),
    }
}

fn format_element_spec(kind: ElementKind, nlgeom: bool, integration: Integration, mat_ident: &str) -> (&'static str, String) {
    // INVARIANT (WARP3D Kinematics vs. Plasticity):
    // `linear` vs. `nonlinear` on `elements` controls *geometric* kinematics (small-strain vs.
    // finite-strain `nlgeom`), NOT material plasticity. API TR 579-A EPFM / Eq. (18) benchmarks
    // must use `linear` (small-strain) with `mises` plasticity; `nonlinear` causes severe
    // inner-ring blunting droop and geometric stiffening on sharp collapsed crack tips.
    let nl_kw = if nlgeom { "nonlinear" } else { "linear" };
    match kind {
        ElementKind::Hex8 | ElementKind::Wedge6 => {
            let order = match integration {
                // `l3disop` (8-node) needs B-bar with full 2x2x2 integration to avoid volumetric locking.
                Integration::Full => "order 2x2x2 bbar",
                Integration::Reduced => "order 1x1x1",
            };
            ("l3disop", format!("type l3disop {nl_kw} material {mat_ident} {order} center_output short"))
        }
        // INVARIANT (Hex20 / q3disop Reduced Integration):
        // Do NOT add `bbar` to `q3disop order 2x2x2` (nor switch to `order 3x3x3` without `bbar`).
        // Reduced 2x2x2 integration on 20-node quadratic bricks already prevents incompressible J2
        // locking; adding `bbar` on collapsed crack-tip Hex20 wedges alters the near-tip pressure
        // field and diverges from the proven API TR 579-A flat-plate deck (`order 2x2x2` only).
        ElementKind::Hex20 => ("q3disop", format!("type q3disop {nl_kw} material {mat_ident} order 2x2x2 center_output short")),
        ElementKind::Tet4 => ("tet4", format!("type tet4 {nl_kw} material {mat_ident} order 1pt center_output short")),
        ElementKind::Tet10 => ("tet10", format!("type tet10 {nl_kw} material {mat_ident} order 4pt center_output short")),
        _ => ("unknown", String::new()),
    }
}

/// Write a complete WARP3D v18.5.0 `.inp` deck for one structural step of `model` in the
/// consistent `units` system.
///
/// Resolving in SI first preserves FieldCraft's calibrated validation checks before converting
/// all geometry, materials, constraints, and loads via [`DisplaySystem`] for WARP3D's unitless
/// deck.
pub fn write_deck(model: &Model, step: Option<&str>, crack: Option<&CrackFrontSpec>, units: Preset) -> Result<WrittenDeck> {
    // 1. Validate & resolve in SI first via the shared pre-flight validator.
    let si_resolved = model.resolve()?;
    let report = crate::check::validate_resolved(model, &si_resolved, step, crack, None, crate::check::CheckScope::Export);
    if !report.ready {
        let reasons: BTreeSet<String> =
            report.diagnostics.iter().filter(|d| d.severity == crate::check::DiagnosticSeverity::Error).map(|d| d.message.clone()).collect();
        let joined = reasons.into_iter().collect::<Vec<_>>().join("; ");
        return Err(Warp3dError::Unsupported(joined));
    }
    let warnings: Vec<String> = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == crate::check::DiagnosticSeverity::Warning)
        .map(|d| if d.message.starts_with(&d.subject) { d.message.clone() } else { format!("{}: {}", d.subject, d.message) })
        .collect();

    // 2. Convert coordinates, material properties, BCs, and loads into `units`.
    let display = DisplaySystem::new(units);
    let expressed = model.converted(&|q, v| display.express(q, v).ok())?;
    let resolved: Resolved = expressed.resolve()?;

    let mut elem_section: BTreeMap<u32, String> = BTreeMap::new();
    for (sec_name, sec) in expressed.sections() {
        if let Some(rset) = resolved.sets.get(&sec.set) {
            for &eid in &rset.elements {
                elem_section.entry(eid).or_insert_with(|| sec_name.clone());
            }
        }
    }

    let step_ref = select_step(&expressed, step).map_err(Warp3dError::Unsupported)?;
    let is_linear_static = matches!(step_ref.procedure, Procedure::Static {});
    let collapse_map = crate::compute_tied_tip_collapse(model, &si_resolved);
    let label_map = LabelMap::from_model_with_collapse(&expressed, &collapse_map);

    let mut loading_ns = IdentNamespace::new(IdentSlot::Loading);
    let step_ident = loading_ns.alloc(&step_ref.name)?;

    // Assign WARP3D identifiers and curve IDs to used materials.
    let mut used_materials: BTreeSet<String> = BTreeSet::new();
    for sec in expressed.sections().values() {
        used_materials.insert(sec.material.clone());
    }
    let mut material_ns = IdentNamespace::new(IdentSlot::Material);
    let mut mat_idents: BTreeMap<String, String> = BTreeMap::new();
    let mut stress_strain_curves: Vec<(usize, &Elastic, &Vec<HardeningPoint>)> = Vec::new();
    let mut mat_curve_ids: BTreeMap<String, usize> = BTreeMap::new();

    for mat_name in &used_materials {
        let ident = material_ns.alloc(mat_name)?;
        mat_idents.insert(mat_name.clone(), ident);
        if !is_linear_static
            && let Some(mat) = expressed.material(mat_name)
            && let (Some(elastic), Some(Plastic::Table { points })) = (&mat.elastic, &mat.plastic)
        {
            let cid = stress_strain_curves.len() + 1;
            stress_strain_curves.push((cid, elastic, points));
            mat_curve_ids.insert(mat_name.clone(), cid);
        }
    }

    let (nlgeom, n_steps, max_iters, conv_tol, load_factors) = match &step_ref.procedure {
        Procedure::Static {} => (false, 1usize, 16u32, 1.0e-5, vec![1.0]),
        Procedure::NonlinearStatic(nl) => {
            let n = step_increment_count(step_ref);
            let mut factors = Vec::with_capacity(n);
            let mut prev_lam = 0.0;
            for k in 1..=n {
                let t = k as f64 / n as f64;
                let lam = match &nl.load_path {
                    Some(pts) => piecewise_load_factor(pts, t),
                    None => t,
                };
                factors.push(lam - prev_lam);
                prev_lam = lam;
            }
            (nl.nonlinear_geometry, n, nl.max_iterations.max(1), nl.tolerances.force, factors)
        }
        _ => (false, 1, 16, 1.0e-5, vec![1.0]),
    };

    // Assemble constraints per WARP3D node and inclined MPC lines.
    let mut nodal_bcs: BTreeMap<u32, [Option<f64>; 3]> = BTreeMap::new();
    let mut mpc_lines: Vec<String> = Vec::new();
    let mut seen_mpc_lines: BTreeSet<String> = BTreeSet::new();
    for bc_name in &step_ref.boundary_conditions {
        let Some(bc) = expressed.boundary_condition(bc_name) else {
            continue;
        };
        match bc {
            BoundaryCondition::Fixed { target: Target::Set(set_name) } => {
                if let Some(rset) = resolved.sets.get(set_name) {
                    for fc_node in &rset.nodes {
                        if let Some(&wn) = label_map.fc_node_to_warp.get(fc_node) {
                            let entry = nodal_bcs.entry(wn).or_insert([None; 3]);
                            *entry = [Some(0.0), Some(0.0), Some(0.0)];
                        }
                    }
                }
            }
            BoundaryCondition::Displacement { target: Target::Set(set_name), values } => {
                if let Some(rset) = resolved.sets.get(set_name) {
                    for fc_node in &rset.nodes {
                        if let Some(&wn) = label_map.fc_node_to_warp.get(fc_node) {
                            let entry = nodal_bcs.entry(wn).or_insert([None; 3]);
                            for dof in 0..3 {
                                if let Some(val) = values.get(dof).and_then(|v| *v)
                                    && let Some(slot) = entry.get_mut(dof)
                                {
                                    *slot = Some(val);
                                }
                            }
                        }
                    }
                }
            }
            BoundaryCondition::Symmetry { target: Target::Set(set_name), plane } => {
                if let Some(rset) = resolved.sets.get(set_name) {
                    if let Some(axis) = plane.axis() {
                        for fc_node in &rset.nodes {
                            if let Some(&wn) = label_map.fc_node_to_warp.get(fc_node)
                                && let Some(slot) = nodal_bcs.entry(wn).or_insert([None; 3]).get_mut(axis)
                            {
                                *slot = Some(0.0);
                            }
                        }
                    } else if let Some(n) = plane.unit_normal() {
                        for fc_node in &rset.nodes {
                            if let Some(&wn) = label_map.fc_node_to_warp.get(fc_node) {
                                let line = format!("  {wn} u {:.8e} + {wn} v {:.8e} + {wn} w {:.8e} = 0.0", n[0], n[1], n[2]);
                                if seen_mpc_lines.insert(line.clone()) {
                                    mpc_lines.push(line);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Resolve crack-front node set before load/incidence export so Wedge6 collapse rotation aligns
    // collapsed l3disop edges and quad face mappings consistently.
    let crack_front_nodes: BTreeSet<u32> =
        crack.and_then(|spec| resolved.sets.get(&spec.set)).map(|rset| rset.nodes.iter().copied().collect()).unwrap_or_default();

    // Collect nodal loads, pressures, tractions, and body forces.
    let mut nodal_forces: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut pressure_loads: Vec<(u32, u8, f64)> = Vec::new();
    let mut traction_loads: Vec<(u32, u8, [f64; 3])> = Vec::new();
    let mut body_forces: BTreeMap<u32, [f64; 3]> = BTreeMap::new();

    for load_name in &step_ref.loads {
        let Some(load) = expressed.load(load_name) else {
            continue;
        };
        match load {
            Load::Force { .. } => {
                if let Some(items) = resolved.nodal_loads.get(load_name) {
                    for (fc_node, vec) in items {
                        if let Some(&wn) = label_map.fc_node_to_warp.get(fc_node) {
                            let acc = nodal_forces.entry(wn).or_insert([0.0; 3]);
                            acc[0] += vec[0];
                            acc[1] += vec[1];
                            acc[2] += vec[2];
                        }
                    }
                }
            }
            Load::Traction { set, vector } => {
                let rset = resolved
                    .sets
                    .get(set)
                    .ok_or_else(|| Warp3dError::Unsupported(format!("surface traction load `{load_name}` references missing face set `{set}`")))?;
                if rset.faces.is_empty() {
                    return Err(Warp3dError::Unsupported(format!(
                        "surface traction load `{load_name}` requires non-empty element faces on set `{set}`"
                    )));
                }
                for face in &rset.faces {
                    let Some(elem) = expressed.element(face.element) else {
                        continue;
                    };
                    let Some(&we) = label_map.fc_elem_to_warp.get(&face.element) else {
                        continue;
                    };
                    let wface = warp3d_face_for_elem(elem, face.face, &crack_front_nodes).ok_or_else(|| {
                        Warp3dError::Unsupported(format!("invalid face {} on element {} ({})", face.face, face.element, elem.kind.name()))
                    })?;
                    traction_loads.push((we, wface, *vector));
                }
            }
            Load::Pressure { set, magnitude } => {
                if let Some(rset) = resolved.sets.get(set) {
                    for face in &rset.faces {
                        let Some(elem) = expressed.element(face.element) else {
                            continue;
                        };
                        let Some(&we) = label_map.fc_elem_to_warp.get(&face.element) else {
                            continue;
                        };
                        let wface = warp3d_face_for_elem(elem, face.face, &crack_front_nodes).ok_or_else(|| {
                            Warp3dError::Unsupported(format!("invalid face {} on element {} ({})", face.face, face.element, elem.kind.name()))
                        })?;
                        pressure_loads.push((we, wface, *magnitude));
                    }
                }
            }
            Load::BodyForce { set, vector } => {
                if let Some(rset) = resolved.sets.get(set) {
                    for &fc_elem in &rset.elements {
                        if let Some(&we) = label_map.fc_elem_to_warp.get(&fc_elem) {
                            let acc = body_forces.entry(we).or_insert([0.0; 3]);
                            acc[0] += vector[0];
                            acc[1] += vector[1];
                            acc[2] += vector[2];
                        }
                    }
                }
            }
            Load::Gravity { acceleration, set } => {
                let target_elems: Vec<u32> = match set.as_deref() {
                    Some(s) => resolved.sets.get(s).map(|rs| rs.elements.clone()).unwrap_or_default(),
                    None => expressed.elements().keys().copied().collect(),
                };
                for fc_elem in target_elems {
                    if let Some(&we) = label_map.fc_elem_to_warp.get(&fc_elem)
                        && let Some(sec_name) = elem_section.get(&fc_elem)
                        && let Some(sec) = expressed.section(sec_name)
                        && let Some(mat) = expressed.material(&sec.material)
                        && let Some(rho) = mat.density
                    {
                        let acc = body_forces.entry(we).or_insert([0.0; 3]);
                        acc[0] += rho * acceleration[0];
                        acc[1] += rho * acceleration[1];
                        acc[2] += rho * acceleration[2];
                    }
                }
            }
            _ => {}
        }
    }

    let has_loads = !nodal_forces.is_empty() || !pressure_loads.is_empty() || !traction_loads.is_empty() || !body_forces.is_empty();
    let has_constraints = !nodal_bcs.is_empty() || !mpc_lines.is_empty();
    let load_pat_ident = if has_loads { Some(loading_ns.alloc_load_pattern(&step_ident)?) } else { None };

    // 3. Emit WARP3D deck sections.
    let mut out = String::with_capacity(4096);
    out.push_str("! FieldCraft WARP3D v18.5.0 Input Deck\n");
    push_comment(&mut out, &format!("fieldcraft-step: {}", step_ref.name));
    out.push_str(&format!("! fieldcraft-units: {}\n", units.label()));
    loading_ns.push_provenance_comments(&mut out);
    material_ns.push_provenance_comments(&mut out);
    out.push_str("!\nstructure fc_model\n!\n");

    // WARP3D expects (total_strain, yield_stress) pairs, whereas FieldCraft stores plastic strain.
    // Emit curves before materials so `curve <id>` forward-references remain valid.
    // Per WARP3D 18.5.0 Manual §2.2.2, `stress-strain curve` expects total strains
    // (`eps = sigma / E + eps_p`), forbids `(0, 0)`, and treats Point 1 (`eps_p = 0`) as the
    // strictly linear-elastic proportional limit. Do not shift subsequent hardening points.
    for (cid, elastic, points) in &stress_strain_curves {
        let young = match elastic {
            Elastic::Isotropic { young, .. } => *young,
            _ => continue,
        };
        push_wrapped(&mut out, &format!("stress-strain curve {cid}"));
        let mut pairs = Vec::with_capacity(points.len());
        for pt in *points {
            let eps_total = pt.stress / young + pt.strain;
            pairs.push(format!("{eps_total:.8e} {:.8e}", pt.stress));
        }
        push_wrapped(&mut out, &format!("  {}", pairs.join(" ")));
    }

    for mat_name in &used_materials {
        let Some(mat) = expressed.material(mat_name) else {
            continue;
        };
        let Some(Elastic::Isotropic { young, poisson }) = mat.elastic else {
            continue;
        };
        let Some(m_ident) = mat_idents.get(mat_name) else {
            continue;
        };
        push_wrapped(&mut out, &format!("material {m_ident}"));
        // Set `rho 0.0` so quasi-static equilibrium omits inertial forces (gravity is emitted as body forces).
        if is_linear_static || mat.plastic.is_none() {
            push_wrapped(&mut out, &format!("  properties mises e {young:.8e} nu {poisson:.8} yld_pt 1.0e20 n_power 1.0 alpha 0.0 rho 0.0"));
        } else {
            match &mat.plastic {
                None => {}
                Some(Plastic::Bilinear { yield_stress, hardening_modulus, .. }) => {
                    // Convert FieldCraft plastic hardening modulus H to WARP3D total-strain tangent modulus E_t.
                    let tan_e = if *hardening_modulus <= 0.0 { 0.0 } else { (young * hardening_modulus) / (young + hardening_modulus) };
                    push_wrapped(
                        &mut out,
                        &format!("  properties bilinear e {young:.8e} nu {poisson:.8} yld_pt {yield_stress:.8e} tan_e {tan_e:.8e} alpha 0.0 rho 0.0"),
                    );
                }
                Some(Plastic::Table { .. }) => {
                    if let Some(&cid) = mat_curve_ids.get(mat_name) {
                        push_wrapped(&mut out, &format!("  properties mises e {young:.8e} nu {poisson:.8} curve {cid} alpha 0.0 rho 0.0"));
                    }
                }
                Some(Plastic::JohnsonCook { .. }) => {}
            }
        }
    }

    push_wrapped(&mut out, &format!("number of nodes {} elements {}", label_map.warp_node_to_fc.len(), expressed.elements().len()));

    // Elements grouped contiguously by (kind, section_name) matching LabelMap order.
    push_wrapped(&mut out, "elements");
    let mut group_start: Option<(u32, ElementKind, String)> = None;
    let mut prev_w_id = 0u32;

    let flush_group = |out: &mut String, start_w: u32, end_w: u32, kind: ElementKind, sec_name: &str| {
        let Some(sec) = expressed.section(sec_name) else {
            return;
        };
        let Some(m_ident) = mat_idents.get(&sec.material) else {
            return;
        };
        let (_, spec_str) = format_element_spec(kind, nlgeom, sec.formulation.integration, m_ident);
        let range = if start_w == end_w { format!("{start_w}") } else { format!("{start_w}-{end_w}") };
        push_wrapped(out, &format!("  {range} {spec_str}"));
    };

    for (idx, &fc_elem_id) in label_map.warp_elem_to_fc.iter().enumerate() {
        let w_id = (idx + 1) as u32;
        let Some(elem) = expressed.element(fc_elem_id) else {
            continue;
        };
        let sec_name = elem_section.get(&fc_elem_id).cloned().unwrap_or_default();
        match &group_start {
            Some((s_id, s_kind, s_sec)) if *s_kind == elem.kind && *s_sec == sec_name => {
                prev_w_id = w_id;
                let _ = s_id;
            }
            Some((s_id, s_kind, s_sec)) => {
                flush_group(&mut out, *s_id, prev_w_id, *s_kind, s_sec);
                group_start = Some((w_id, elem.kind, sec_name));
                prev_w_id = w_id;
            }
            None => {
                group_start = Some((w_id, elem.kind, sec_name));
                prev_w_id = w_id;
            }
        }
    }
    if let Some((s_id, s_kind, s_sec)) = group_start {
        flush_group(&mut out, s_id, prev_w_id, s_kind, &s_sec);
    }

    // Coordinates.
    push_wrapped(&mut out, "coordinates");
    for (idx, &fc_node_id) in label_map.warp_node_to_fc.iter().enumerate() {
        let w_id = idx + 1;
        if let Some(node) = expressed.node(fc_node_id) {
            push_wrapped(&mut out, &format!("  {w_id} {:.10e} {:.10e} {:.10e}", node.xyz[0], node.xyz[1], node.xyz[2]));
        }
    }

    // Element incidences (FieldCraft solid node order matches WARP3D directly; Wedge6 expands to collapsed l3disop).
    push_wrapped(&mut out, "incidences");
    for (idx, &fc_elem_id) in label_map.warp_elem_to_fc.iter().enumerate() {
        let w_id = idx + 1;
        if let Some(elem) = expressed.element(fc_elem_id) {
            let expanded_wedge;
            let fc_nodes: &[u32] = if elem.kind == ElementKind::Wedge6 {
                let rot = crate::wedge6::wedge6_collapse_rotation(&elem.nodes, &crack_front_nodes);
                expanded_wedge = crate::wedge6::expand_wedge6_to_l3disop(&elem.nodes, rot)
                    .ok_or_else(|| Warp3dError::Unsupported(format!("wedge6 element {fc_elem_id} requires 6 nodes")))?;
                &expanded_wedge
            } else {
                &elem.nodes
            };
            let mut node_strs = Vec::with_capacity(fc_nodes.len());
            for fc_node in fc_nodes {
                let wn = label_map
                    .fc_node_to_warp
                    .get(fc_node)
                    .copied()
                    .ok_or_else(|| Warp3dError::Unsupported(format!("element {fc_elem_id} references missing node {fc_node}")))?;
                node_strs.push(wn.to_string());
            }
            push_wrapped(&mut out, &format!("  {w_id} {}", node_strs.join(" ")));
        }
    }

    // Let WARP3D automatically partition elements into SIMD/OpenMP-friendly blocks of <= 128 elements.
    push_wrapped(&mut out, "blocking automatic size = 128 display");

    // Constraints.
    if has_constraints {
        push_wrapped(&mut out, "constraints");
        for (w_node, dofs) in &nodal_bcs {
            let mut parts = Vec::new();
            for (axis, kw) in ["u", "v", "w"].iter().enumerate() {
                if let Some(val) = dofs.get(axis).and_then(|v| *v) {
                    parts.push(format!("{kw} {val:.8e}"));
                }
            }
            if !parts.is_empty() {
                push_wrapped(&mut out, &format!("  {w_node} {}", parts.join(" ")));
            }
        }
        for mpc in &mpc_lines {
            push_wrapped(&mut out, mpc);
        }
    }

    // Load pattern.
    if let Some(pat) = load_pat_ident.as_deref() {
        push_wrapped(&mut out, &format!("loading {pat}"));
        if !nodal_forces.is_empty() {
            push_wrapped(&mut out, "  nodal loads");
            for (w_node, f) in &nodal_forces {
                let mut comps = Vec::new();
                if f[0].abs() > 0.0 {
                    comps.push(format!("force_x {:.8e}", f[0]));
                }
                if f[1].abs() > 0.0 {
                    comps.push(format!("force_y {:.8e}", f[1]));
                }
                if f[2].abs() > 0.0 {
                    comps.push(format!("force_z {:.8e}", f[2]));
                }
                if comps.is_empty() {
                    comps.push("force_x 0.0".into());
                }
                push_wrapped(&mut out, &format!("    {w_node} {}", comps.join(" ")));
            }
        }
        if !pressure_loads.is_empty() || !traction_loads.is_empty() || !body_forces.is_empty() {
            push_wrapped(&mut out, "  element loads");
            for &(w_elem, w_face, mag) in &pressure_loads {
                push_wrapped(&mut out, &format!("    {w_elem} face {w_face} pressure {mag:.8e}"));
            }
            for &(w_elem, w_face, t) in &traction_loads {
                push_wrapped(&mut out, &format!("    {w_elem} face {w_face} tractions tx {:.8e} ty {:.8e} tz {:.8e}", t[0], t[1], t[2]));
            }
            for (w_elem, b) in &body_forces {
                push_wrapped(&mut out, &format!("    {w_elem} body forces bx {:.8e} by {:.8e} bz {:.8e}", b[0], b[1], b[2]));
            }
        }
    }

    // Nonlinear driver loading + step schedule.
    push_wrapped(&mut out, &format!("loading {step_ident}"));
    push_wrapped(&mut out, "  nonlinear");
    let first_factor = load_factors.first().copied().unwrap_or(1.0);
    let uniform = load_factors.iter().all(|&f| (f - first_factor).abs() <= 1.0e-15);
    let emit_schedule_line = |out: &mut String, clause: &str, factor: f64| match (load_pat_ident.as_deref(), has_constraints) {
        (Some(pat), true) => push_wrapped(out, &format!("    {clause} {pat} {factor:.8e} constraints {factor:.8e}")),
        (Some(pat), false) => push_wrapped(out, &format!("    {clause} {pat} {factor:.8e}")),
        (None, _) => push_wrapped(out, &format!("    {clause} constraints {factor:.8e}")),
    };
    if uniform {
        let range = if n_steps == 1 { "step 1".into() } else { format!("steps 1-{n_steps}") };
        emit_schedule_line(&mut out, &range, first_factor);
    } else {
        for (idx, &factor) in load_factors.iter().enumerate() {
            emit_schedule_line(&mut out, &format!("step {}", idx + 1), factor);
        }
    }

    push_wrapped(&mut out, "nonlinear analysis parameters");
    push_wrapped(&mut out, "  solution technique sparse direct");
    push_wrapped(&mut out, &format!("  maximum iterations {max_iters}"));
    push_wrapped(&mut out, &format!("  convergence test norm res tol {conv_tol:.4e}"));
    // Large pseudo-time step suppresses spurious rate/inertia effects alongside `rho 0.0`.
    push_wrapped(&mut out, "  time step 1.0e06");
    push_wrapped(&mut out, "  trace solution on");
    push_wrapped(&mut out, "  extrapolate on");
    push_wrapped(&mut out, "  adaptive on");

    let eval_steps: BTreeSet<usize> =
        crack.map(|spec| crate::fracture::evaluated_increments(spec, n_steps).into_iter().collect()).unwrap_or_default();

    for k in 1..=n_steps {
        push_wrapped(&mut out, &format!("compute displacements for loading {step_ident} step {k}"));
        // NOTE (Benchmark I/O Cost):
        // Domain-integral (`J`, `K_I`) and Option 3 FAD evaluation read the `dump` output emitted by
        // `emit_domain_commands`, not these 4 flat-text field dumps. Emitting all 4 on every step
        // writes ~400 text files on a 99-step EPFM run; keep them gated/optional if adding a
        // fast-benchmark mode, while preserving them when full-field post-processing is needed.
        push_wrapped(&mut out, "output flat text nodal displacements");
        push_wrapped(&mut out, "output flat text nodal stresses");
        push_wrapped(&mut out, "output flat text nodal reactions");
        push_wrapped(&mut out, "output flat text element stresses");
        if let Some(spec) = crack
            && eval_steps.contains(&k)
        {
            emit_domain_commands(&mut out, &expressed, &resolved, step_ref, &label_map, spec)?;
        }
    }

    push_wrapped(&mut out, "stop");

    Ok(WrittenDeck { text: out, label_map, step_name: step_ref.name.clone(), step_count: n_steps, units, warnings })
}

#[cfg(test)]
mod tests {
    use fieldcraft_model::{
        BoundaryCondition, ElementKind, Hardening, Integration, Load, Material, Model, NonlinearStatic, Plastic, Procedure, Section, SectionKind,
        Set, Step, Target,
    };

    use super::*;
    use crate::CrackFunctionType;

    fn unit_hex8_model() -> Model {
        let mut model = Model::default();
        let coords = [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
        ];
        for (id, xyz) in coords {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        model
            .add_material(
                "Steel",
                Material { elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }), density: Some(7850.0), ..Default::default() },
            )
            .unwrap();
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("fix", Set { nodes: vec![1, 4, 5, 8], ..Set::default() }).unwrap();
        model.add_set("tip", Set { nodes: vec![2, 3, 6, 7], ..Set::default() }).unwrap();
        model
            .add_section(
                "solid",
                Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        model.add_boundary_condition("clamp", BoundaryCondition::Fixed { target: Target::Set("fix".into()) }).unwrap();
        model
            .add_load("pull", Load::Force { target: Target::Set("tip".into()), vector: [1000.0, 0.0, 0.0], distribution: Default::default() })
            .unwrap();
        let mut step = Step::new("Pull", Procedure::Static {});
        step.boundary_conditions.insert("clamp".into());
        step.loads.insert("pull".into());
        model.add_step(step, None).unwrap();
        model
    }

    #[test]
    fn write_deck_single_hex8_cantilever() {
        let model = unit_hex8_model();
        let written = write_deck(&model, None, None, Preset::MmTonneS).unwrap();
        assert_eq!(written.step_name, "Pull");
        assert_eq!(written.step_count, 1);
        assert!(written.text.contains("! fieldcraft-units: mm-t-s-N-MPa"));
        assert!(written.text.contains("type l3disop linear material Steel order 2x2x2 bbar"));
        assert!(written.text.contains("rho 0.0"));
        assert!(written.text.contains("time step 1.0e06"));
        assert!(written.text.contains("blocking automatic size = 128 display"));
        assert!(written.text.contains("output flat text nodal displacements"));
        assert!(written.text.contains("output flat text nodal stresses"));
        assert!(written.text.contains("output flat text nodal reactions"));
        assert!(written.text.contains("output flat text element stresses"));
        assert!(written.text.contains("stop\n"));
        for line in written.text.lines() {
            if !line.starts_with("! ") && line != "!" {
                assert!(line.len() <= 72, "line exceeded 72 chars ({}): {line}", line.len());
            }
        }
    }

    #[test]
    fn write_deck_hex20_tet4_tet10_gravity_and_face_swap() {
        let mut model = Model::default();
        // Hex8 elem 10 with face 4 pressure, Tet4 elem 20 with face 4 pressure.
        let coords = [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
            (9, [2.0, 0.0, 0.0]),
        ];
        for (id, xyz) in coords {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(10, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        model.set_element(20, ElementKind::Tet4, vec![2, 9, 3, 6]).unwrap();
        model
            .add_material(
                "Steel",
                Material {
                    elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }),
                    density: Some(8000.0),
                    plastic: Some(Plastic::Bilinear { yield_stress: 2.5e8, hardening_modulus: 2.1e9, hardening: Hardening::Isotropic }),
                    ..Default::default()
                },
            )
            .unwrap();
        model.add_set("all_elems", Set { elements: vec![10, 20], ..Set::default() }).unwrap();
        model.add_set("fix", Set { nodes: vec![1, 4, 5, 8], ..Set::default() }).unwrap();
        model
            .add_set(
                "press_faces",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 10, face: 4 }, fieldcraft_model::ElementFace { element: 20, face: 4 }],
                    ..Set::default()
                },
            )
            .unwrap();
        model
            .add_section(
                "s",
                Section {
                    set: "all_elems".into(),
                    material: "Steel".into(),
                    kind: SectionKind::Solid {},
                    formulation: fieldcraft_model::Formulation {
                        integration: Integration::Full,
                        incompatible_modes: false,
                        hybrid: false,
                        ..fieldcraft_model::Formulation::default()
                    },
                    reference_point: None,
                },
            )
            .unwrap();
        model.add_boundary_condition("clamp", BoundaryCondition::Fixed { target: Target::Set("fix".into()) }).unwrap();
        model.add_load("p", Load::Pressure { set: "press_faces".into(), magnitude: 1.0e5 }).unwrap();
        model.add_load("g", Load::Gravity { acceleration: [0.0, 0.0, -9.81], set: None }).unwrap();
        let mut step = Step::new(
            "NL",
            Procedure::NonlinearStatic(NonlinearStatic { initial_increment: 0.25, max_increments: 20, ..NonlinearStatic::default() }),
        );
        step.boundary_conditions.insert("clamp".into());
        step.loads.insert("p".into());
        step.loads.insert("g".into());
        model.add_step(step, None).unwrap();

        let written = write_deck(&model, Some("NL"), None, Preset::MKgS).unwrap();
        assert_eq!(written.step_count, 4);
        assert!(written.text.contains("properties bilinear"));
        assert!(written.text.contains("rho 0.0"));
        // Hex face 4 maps to WARP3D face 5; Tet face 4 stays 4.
        assert!(written.text.contains("1 face 5 pressure"));
        assert!(written.text.contains("2 face 4 pressure"));
        assert!(written.text.contains("body forces bx 0.00000000e0 by 0.00000000e0 bz"));
        assert!(written.text.contains("steps 1-4 NL_l 2.50000000e-1 constraints 2.50000000e-1"));
        assert!(written.text.contains("compute displacements for loading NL step 4"));
    }

    #[test]
    fn write_deck_tabular_plasticity_and_crack_refusals() {
        let mut model = unit_hex8_model();
        model
            .replace_material(
                "Steel",
                Material {
                    elastic: Some(Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }),
                    plastic: Some(Plastic::Table {
                        points: vec![HardeningPoint { strain: 0.0, stress: 2.0e8 }, HardeningPoint { strain: 0.05, stress: 4.0e8 }],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        let crack = CrackFrontSpec {
            set: "fix".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: Some(false),
            rings: Some(4),
            ring_start: None,
            interaction_integral: Some(true),
            interaction_stress_state: None,
            function_type: CrackFunctionType::FrontAverage,
            every_step: None,
            increment_interval: None,
        };
        // `fix` forms a quad loop [1,4,8,5], check open edge subset instead:
        model.add_set("front_edge", Set { nodes: vec![1, 5], ..Set::default() }).unwrap();
        let mut nl_step = Step::new("NL", Procedure::NonlinearStatic(NonlinearStatic::default()));
        nl_step.boundary_conditions.insert("clamp".into());
        nl_step.loads.insert("pull".into());
        model.add_step(nl_step, None).unwrap();
        let valid_crack = CrackFrontSpec { set: "front_edge".into(), ..crack };
        let written = write_deck(&model, Some("NL"), Some(&valid_crack), Preset::MKgS).unwrap();
        let logical = written.text.replace(" ,\n  ", " ");
        assert!(logical.contains("stress-strain curve 1"));
        assert!(logical.contains("curve 1 alpha 0.0 rho 0.0"));
        assert!(logical.contains("domain cf_0001"));
        assert!(logical.contains("function type d"));
        assert!(logical.contains("compute domain interaction integral"));
        for line in written.text.lines() {
            if !line.starts_with("! ") && line != "!" {
                assert!(line.len() <= 72, "line exceeded 72 chars ({}): {line}", line.len());
            }
        }
    }

    #[test]
    fn write_deck_static_step_ignores_material_plasticity() {
        let variants = [
            Plastic::Bilinear { yield_stress: 2.5e8, hardening_modulus: 2.0e9, hardening: Hardening::Isotropic },
            Plastic::Bilinear { yield_stress: 2.5e8, hardening_modulus: 2.0e9, hardening: Hardening::Kinematic },
            Plastic::Table { points: vec![HardeningPoint { strain: 0.0, stress: 2.5e8 }, HardeningPoint { strain: 0.05, stress: 4.0e8 }] },
            Plastic::JohnsonCook {
                a: 2.5e8,
                b: 1.0e8,
                n: 0.2,
                c: 0.0,
                m: 1.0,
                reference_strain_rate: 1.0,
                room_temperature: 293.15,
                melt_temperature: 1700.0,
                specific_heat: None,
                taylor_quinney: 0.9,
            },
        ];

        for plastic in variants {
            let mut model = unit_hex8_model();
            model
                .replace_material(
                    "Steel",
                    Material { elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }), plastic: Some(plastic), ..Default::default() },
                )
                .unwrap();

            let written = write_deck(&model, Some("Pull"), None, Preset::MKgS).unwrap();
            let logical = written.text.replace(" ,\n  ", " ");
            assert!(
                logical.contains("properties mises e 2.10000000e11 nu 0.30000000 yld_pt 1.0e20 n_power 1.0 alpha 0.0 rho 0.0"),
                "expected linear-elastic mises card in Static step: {logical}"
            );
            assert!(!logical.contains("stress-strain curve"), "Static step must omit stress-strain curves: {logical}");
            assert!(!logical.contains("properties bilinear"), "Static step must omit bilinear properties: {logical}");
            assert!(
                written.warnings.iter().any(|w| w.contains("ignored") && w.contains("nonlinear_static")),
                "expected plasticity-ignored warning, got {:?}",
                written.warnings
            );
        }
    }

    #[test]
    fn write_deck_hex20_q3disop_and_tet10_faces_1_to_4() {
        let mut model = Model::default();
        // Build a 20-node Hex20 at x in [0, 1] and a 10-node Tet10 at x in [2, 3].
        let hex_corners =
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        let mut hex_xyz = hex_corners.to_vec();
        hex_xyz.resize(20, [0.0; 3]);
        for e in ElementKind::Hex20.edges() {
            if let [a, b, m] = **e {
                hex_xyz[m] = [0, 1, 2].map(|i| 0.5 * (hex_corners[a][i] + hex_corners[b][i]));
            }
        }
        for (i, xyz) in hex_xyz.iter().enumerate() {
            model.set_node((i + 1) as u32, *xyz).unwrap();
        }
        model.set_element(100, ElementKind::Hex20, (1..=20).collect()).unwrap();

        let tet_corners = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0]];
        let mut tet_xyz = tet_corners.to_vec();
        tet_xyz.resize(10, [0.0; 3]);
        for e in ElementKind::Tet10.edges() {
            if let [a, b, m] = **e {
                tet_xyz[m] = [0, 1, 2].map(|i| 0.5 * (tet_corners[a][i] + tet_corners[b][i]));
            }
        }
        for (i, xyz) in tet_xyz.iter().enumerate() {
            model.set_node((101 + i) as u32, *xyz).unwrap();
        }
        model.set_element(200, ElementKind::Tet10, (101..=110).collect()).unwrap();

        model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }), ..Default::default() }).unwrap();
        model.add_set("all_elems", Set { elements: vec![100, 200], ..Set::default() }).unwrap();
        model.add_set("fix", Set { nodes: vec![1, 4, 5, 8, 101, 103, 104], ..Set::default() }).unwrap();
        model.add_set("hex_f4", Set { faces: vec![fieldcraft_model::ElementFace { element: 100, face: 4 }], ..Set::default() }).unwrap();
        model.add_set("hex_f5", Set { faces: vec![fieldcraft_model::ElementFace { element: 100, face: 5 }], ..Set::default() }).unwrap();
        for f in 1..=4 {
            model
                .add_set(&format!("tet_f{f}"), Set { faces: vec![fieldcraft_model::ElementFace { element: 200, face: f }], ..Set::default() })
                .unwrap();
        }
        model
            .add_section(
                "solid",
                Section { set: "all_elems".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();

        model.add_boundary_condition("clamp", BoundaryCondition::Fixed { target: Target::Set("fix".into()) }).unwrap();
        model.add_load("ph4", Load::Pressure { set: "hex_f4".into(), magnitude: 1.0e5 }).unwrap();
        model.add_load("ph5", Load::Pressure { set: "hex_f5".into(), magnitude: 2.0e5 }).unwrap();
        for f in 1..=4 {
            model.add_load(&format!("pt{f}"), Load::Pressure { set: format!("tet_f{f}"), magnitude: f64::from(f) * 1.0e4 }).unwrap();
        }
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("clamp".into());
        step.loads.insert("ph4".into());
        step.loads.insert("ph5".into());
        for f in 1..=4 {
            step.loads.insert(format!("pt{f}"));
        }
        model.add_step(step, None).unwrap();

        let written = write_deck(&model, Some("Load"), None, Preset::MKgS).unwrap();
        assert_eq!(written.label_map.warp_elem_to_fc, vec![100, 200]);
        let logical = written.text.replace(" ,\n  ", " ");
        assert!(logical.contains("1 type q3disop linear material Steel order 2x2x2 center_output short"), "{logical}");
        assert!(logical.contains("2 type tet10 linear material Steel order 4pt center_output short"), "{logical}");
        assert!(logical.contains("1 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20"), "{logical}");
        assert!(logical.contains("2 21 22 23 24 25 26 27 28 29 30"), "{logical}");
        // Hex20 faces 4 <-> 5 swap; Tet10 faces 1..=4 remain 1..=4.
        assert!(logical.contains("1 face 5 pressure 1.00000000e5"), "{logical}");
        assert!(logical.contains("1 face 4 pressure 2.00000000e5"), "{logical}");
        for f in 1..=4 {
            assert!(logical.contains(&format!("2 face {f} pressure")), "missing Tet10 face {f} in {logical}");
        }
        for line in written.text.lines() {
            if !line.starts_with("! ") && line != "!" {
                assert!(line.len() <= 72, "line exceeded 72 chars ({}): {line}", line.len());
            }
        }
    }

    #[test]
    fn write_deck_matches_validate_resolved_and_preserves_model_resolve_error() {
        // 1. Model::resolve() error still returns Warp3dError::Model.
        let mut unresolved = unit_hex8_model();
        unresolved.remove_section("solid").unwrap();
        assert!(matches!(write_deck(&unresolved, None, None, Preset::MKgS), Err(Warp3dError::Model(_))));

        // 2. Hard rejection parity (`Pyramid5`) with validate_resolved.
        let mut pyr_model = unit_hex8_model();
        pyr_model.set_element(2, ElementKind::Pyramid5, vec![1, 2, 3, 4, 5]).unwrap();
        pyr_model.replace_set("all", Set { elements: vec![1, 2], ..Set::default() }).unwrap();
        let resolved = pyr_model.resolve().unwrap();
        let report = crate::check::validate_resolved(&pyr_model, &resolved, None, None, None, crate::check::CheckScope::Export);
        assert!(!report.ready);
        assert!(matches!(write_deck(&pyr_model, None, None, Preset::MKgS), Err(Warp3dError::Unsupported(_))));

        // 3. Warning parity (incompatible modes + rotational DOF + plasticity in Static step).
        let mut warn_model = unit_hex8_model();
        warn_model
            .replace_material(
                "Steel",
                Material {
                    elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }),
                    density: Some(7850.0),
                    plastic: Some(Plastic::Bilinear { yield_stress: 2.5e8, hardening_modulus: 0.0, hardening: Hardening::Isotropic }),
                    ..Default::default()
                },
            )
            .unwrap();
        warn_model
            .replace_section(
                "solid",
                Section {
                    set: "all".into(),
                    material: "Steel".into(),
                    kind: SectionKind::Solid {},
                    formulation: fieldcraft_model::Formulation { incompatible_modes: true, ..Default::default() },
                    reference_point: None,
                },
            )
            .unwrap();
        warn_model
            .add_boundary_condition(
                "rot",
                BoundaryCondition::Displacement { target: Target::Set("tip".into()), values: [None, None, None, Some(0.01), None, None] },
            )
            .unwrap();
        let mut st = warn_model.step("Pull").unwrap().clone();
        st.boundary_conditions.insert("rot".into());
        warn_model.replace_step(st).unwrap();

        let si_res = warn_model.resolve().unwrap();
        let report_w = crate::check::validate_resolved(&warn_model, &si_res, None, None, None, crate::check::CheckScope::Export);
        let written = write_deck(&warn_model, None, None, Preset::MKgS).unwrap();
        assert_eq!(written.warnings.len(), report_w.warnings);
        assert!(written.warnings.iter().any(|w| w.contains("B-bar")));
        assert!(written.warnings.iter().any(|w| w.contains("rotations")));
        assert!(written.warnings.iter().any(|w| w.contains("plasticity")));
    }

    #[test]
    fn write_deck_every_step_emits_domain_inside_each_increment_only_when_enabled() {
        let mut model = unit_hex8_model();
        model.add_set("front_edge", Set { nodes: vec![1, 5], ..Set::default() }).unwrap();
        let mut step = Step::new(
            "NL",
            Procedure::NonlinearStatic(NonlinearStatic { initial_increment: 1.0 / 3.0, max_increments: 10, ..NonlinearStatic::default() }),
        );
        step.boundary_conditions.insert("clamp".into());
        step.loads.insert("pull".into());
        model.add_step(step, None).unwrap();

        let base_crack = CrackFrontSpec {
            set: "front_edge".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: Some(false),
            rings: Some(3),
            ring_start: None,
            interaction_integral: Some(false),
            interaction_stress_state: None,
            function_type: CrackFunctionType::FrontAverage,
            every_step: None,
            increment_interval: None,
        };

        let post_only = write_deck(&model, Some("NL"), Some(&base_crack), Preset::MKgS).unwrap();
        assert_eq!(post_only.step_count, 3);
        assert_eq!(post_only.text.matches("compute domain integral").count(), 1);
        let step3_pos = post_only.text.find("compute displacements for loading NL step 3").unwrap();
        let dom_pos = post_only.text.find("compute domain integral").unwrap();
        assert!(dom_pos > step3_pos);

        let per_step_crack = CrackFrontSpec { every_step: Some(true), ..base_crack };
        let per_step = write_deck(&model, Some("NL"), Some(&per_step_crack), Preset::MKgS).unwrap();
        assert_eq!(per_step.text.matches("compute domain integral").count(), 3);
        for k in 1..=3usize {
            let step_pat = format!("compute displacements for loading NL step {k}");
            let s_pos = per_step.text.find(&step_pat).unwrap();
            let next_pos = if k < 3 {
                per_step.text.find(&format!("compute displacements for loading NL step {}", k + 1)).unwrap()
            } else {
                per_step.text.find("stop").unwrap()
            };
            let slice = &per_step.text[s_pos..next_pos];
            assert_eq!(slice.matches("compute domain integral").count(), 1, "step {k} slice: {slice}");
        }

        // Anchored increment_interval=2 across 5 increments evaluates at {1, 2, 4, 5},
        // emitting ring_start..=rings and plane stress output for interaction integral.
        let mut model5 = unit_hex8_model();
        model5.add_set("front_edge", Set { nodes: vec![1, 5], ..Set::default() }).unwrap();
        let mut nl5 = Step::new(
            "NL5",
            Procedure::NonlinearStatic(NonlinearStatic { initial_increment: 0.2, max_increments: 10, ..NonlinearStatic::default() }),
        );
        nl5.boundary_conditions.insert("clamp".into());
        nl5.loads.insert("pull".into());
        model5.add_step(nl5, None).unwrap();
        let sparse_crack = CrackFrontSpec {
            set: "front_edge".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: Some(false),
            rings: Some(10),
            ring_start: Some(3),
            interaction_integral: Some(true),
            interaction_stress_state: Some(crate::InteractionStressState::PlaneStress),
            function_type: CrackFunctionType::FrontAverage,
            every_step: None,
            increment_interval: Some(2),
        };
        let sparse_deck = write_deck(&model5, Some("NL5"), Some(&sparse_crack), Preset::MKgS).unwrap();
        assert_eq!(sparse_deck.step_count, 5);
        assert!(sparse_deck.text.contains("q-values automatic rings 3-10\n"));
        assert!(sparse_deck.text.contains("plane stress output for interaction integral\n"));
        assert_eq!(sparse_deck.text.matches("compute domain interaction integral").count(), 4);
        for k in 1..=5usize {
            let s_pos = sparse_deck.text.find(&format!("compute displacements for loading NL5 step {k}")).unwrap();
            let next_pos = if k < 5 {
                sparse_deck.text.find(&format!("compute displacements for loading NL5 step {}", k + 1)).unwrap()
            } else {
                sparse_deck.text.find("stop").unwrap()
            };
            let slice = &sparse_deck.text[s_pos..next_pos];
            let expected = usize::from(matches!(k, 1 | 2 | 4 | 5));
            assert_eq!(slice.matches("compute domain interaction integral").count(), expected, "step {k} slice: {slice}");
        }
    }

    #[test]
    fn write_deck_wedge6_collapsed_l3disop_rotations_and_face_loads() {
        let mut model = Model::default();
        // Two wedges along Z (0..1) and one Hex8 sharing nodes 2, 3, 5, 6.
        // Wedge 1: nodes [1, 2, 3, 4, 5, 6], Wedge 2: nodes [1, 3, 7, 4, 6, 8].
        // With front on (1, 4): Wedge 1 axial edge (0, 3) -> rot 1; Wedge 2 axial edge (0, 3) -> rot 1.
        // With Wedge 3 using [7, 1, 8_?]: let's test rot=0, rot=1, rot=2 explicitly on 3 wedges.
        let coords = [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 0.0, 1.0]),
            (5, [1.0, 0.0, 1.0]),
            (6, [1.0, 1.0, 1.0]),
            (7, [0.0, 1.0, 0.0]),
            (8, [0.0, 1.0, 1.0]),
        ];
        for (id, xyz) in coords {
            model.set_node(id, xyz).unwrap();
        }
        // Wedge 10: axial edge (0,3)=(1,4) -> rot=1
        model.set_element(10, ElementKind::Wedge6, vec![1, 2, 3, 4, 5, 6]).unwrap();
        // Wedge 20: axial edge (1,4)=(1,4) -> rot=2
        model.set_element(20, ElementKind::Wedge6, vec![3, 1, 7, 6, 4, 8]).unwrap();
        // Hex 30 outside
        model.set_element(30, ElementKind::Hex8, vec![1, 2, 3, 7, 4, 5, 6, 8]).unwrap();

        model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }), ..Default::default() }).unwrap();
        model.add_set("all", Set { elements: vec![10, 20, 30], ..Set::default() }).unwrap();
        model.add_set("fix", Set { nodes: vec![2, 3, 5, 6], ..Set::default() }).unwrap();
        model.add_set("front", Set { nodes: vec![1, 4], ..Set::default() }).unwrap();
        model
            .add_set(
                "w1_quads",
                Set {
                    faces: vec![
                        fieldcraft_model::ElementFace { element: 10, face: 3 },
                        fieldcraft_model::ElementFace { element: 10, face: 4 },
                        fieldcraft_model::ElementFace { element: 10, face: 5 },
                    ],
                    ..Set::default()
                },
            )
            .unwrap();
        model
            .add_set(
                "w2_cap_and_quad",
                Set {
                    faces: vec![fieldcraft_model::ElementFace { element: 20, face: 1 }, fieldcraft_model::ElementFace { element: 20, face: 3 }],
                    ..Set::default()
                },
            )
            .unwrap();
        model
            .add_section(
                "solid",
                Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        model.add_boundary_condition("clamp", BoundaryCondition::Fixed { target: Target::Set("fix".into()) }).unwrap();
        model.add_load("p1", Load::Pressure { set: "w1_quads".into(), magnitude: 1.0e5 }).unwrap();
        model.add_load("t2", Load::Traction { set: "w2_cap_and_quad".into(), vector: [0.0, 2.0e5, 0.0] }).unwrap();
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("clamp".into());
        step.loads.insert("p1".into());
        step.loads.insert("t2".into());
        model.add_step(step, None).unwrap();

        // Without crack_front: default rot=0 collapses (w2, w5) = (3, 6) on Wedge 10 and (7, 8) on Wedge 20.
        let no_crack = write_deck(&model, None, None, Preset::MKgS).unwrap();
        assert!(no_crack.text.contains("type l3disop linear material Steel"));
        assert!(no_crack.text.contains("  2 1 2 3 3 4 5 6 6\n"));
        assert!(no_crack.text.contains("  3 3 1 7 7 6 4 8 8\n"));
        // rot=0 maps Wedge 10 faces 3,4,5 -> WARP3D 3,5,6; Wedge 20 face 1 -> 1, face 3 -> 3.
        assert!(no_crack.text.contains("2 face 3 pressure"));
        assert!(no_crack.text.contains("2 face 5 pressure"));
        assert!(no_crack.text.contains("2 face 6 pressure"));
        assert!(!no_crack.text.contains("2 face 4 pressure"));
        assert!(no_crack.text.contains("3 face 1 tractions"));
        assert!(no_crack.text.contains("3 face 3 tractions"));

        // With crack_front on (1, 4): Wedge 10 uses rot=1 (collapsing 1,4), Wedge 20 uses rot=2 (collapsing 1,4).
        let crack = CrackFrontSpec {
            set: "front".into(),
            normal: Some([0.0, 1.0, 0.0]),
            symmetric: Some(false),
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(false),
            interaction_stress_state: None,
            function_type: CrackFunctionType::FrontAverage,
            every_step: None,
            increment_interval: None,
        };
        let with_crack = write_deck(&model, None, Some(&crack), Preset::MKgS).unwrap();
        assert!(with_crack.text.contains("  2 2 3 1 1 5 6 4 4\n"));
        assert!(with_crack.text.contains("  3 7 3 1 1 8 6 4 4\n"));
        // Wedge 10 (rot=1) faces 3,4,5 -> WARP3D 6,3,5.
        assert!(with_crack.text.contains("2 face 6 pressure"));
        assert!(with_crack.text.contains("2 face 3 pressure"));
        assert!(with_crack.text.contains("2 face 5 pressure"));
        // Wedge 20 (rot=2) face 1 -> 1, face 3 -> 5.
        assert!(with_crack.text.contains("3 face 1 tractions"));
        assert!(with_crack.text.contains("3 face 5 tractions"));
        for line in with_crack.text.lines() {
            if !line.starts_with("! ") && line != "!" {
                assert!(line.len() <= 72, "line exceeded 72 chars ({}): {line}", line.len());
            }
        }
    }

    #[test]
    fn write_deck_load_traction_element_loads_and_single_unit_conversion() {
        let mut model = Model::default();
        for (id, xyz) in
            [(1, [0.0, 0.0, 0.0]), (2, [1.0, 0.0, 0.0]), (3, [1.0, 1.0, 0.0]), (4, [0.0, 0.0, 1.0]), (5, [1.0, 0.0, 1.0]), (6, [1.0, 1.0, 1.0])]
        {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(1, ElementKind::Wedge6, vec![1, 2, 3, 4, 5, 6]).unwrap();
        model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 2.1e11, poisson: 0.3 }), ..Default::default() }).unwrap();
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("fix", Set { nodes: vec![2, 3, 5, 6], ..Set::default() }).unwrap();
        model.add_set("loaded_face", Set { faces: vec![fieldcraft_model::ElementFace { element: 1, face: 3 }], ..Set::default() }).unwrap();
        model
            .add_section(
                "solid",
                Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        model.add_boundary_condition("clamp", BoundaryCondition::Fixed { target: Target::Set("fix".into()) }).unwrap();
        // Traction-only step: 100 MPa in Y (1.0e8 Pa SI -> 100.0 MPa in MmTonneS).
        model.add_load("trac", Load::Traction { set: "loaded_face".into(), vector: [0.0, 1.0e8, 0.0] }).unwrap();
        let mut step = Step::new("TracOnly", Procedure::Static {});
        step.boundary_conditions.insert("clamp".into());
        step.loads.insert("trac".into());
        model.add_step(step, None).unwrap();

        let written = write_deck(&model, None, None, Preset::MmTonneS).unwrap();
        assert!(written.text.contains("loading fc_load\n"), "traction-only step must emit loading block");
        assert!(written.text.contains("  element loads\n"));
        assert!(!written.text.contains("  nodal loads\n"), "face traction must not lower to nodal loads");
        // Verify single conversion: 1.0e8 Pa -> 100 MPa (1.00000000e2), NOT double-converted 1.0e-4.
        assert!(written.text.contains("    1 face 3 tractions tx 0.00000000e0 ty 1.00000000e2 tz 0.00000000e0\n"), "{}", written.text);

        // Round-trip back through reader::read_limited preserves Wedge6 and SI traction vector.
        let rt =
            crate::reader::read_limited("trac_rt.inp", written.text.as_bytes(), None, Preset::MKgS, crate::reader::ReadLimits::default()).unwrap();
        let elem = rt.model.element(1).unwrap();
        assert_eq!(elem.kind, ElementKind::Wedge6);
        assert_eq!(elem.nodes, vec![1, 2, 3, 4, 5, 6]);
        let has_traction = rt.model.loads().values().any(|l| matches!(l, Load::Traction { vector, .. } if (vector[1] - 1.0e8).abs() < 1.0));
        assert!(has_traction, "round-trip lost traction load: {:?}", rt.model.loads());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "heavy: cargo xtask test --heavy (CI heavy job)"]
    fn load_traction_live_warp3d_smoke() {
        use std::path::PathBuf;
        use std::sync::atomic::AtomicBool;

        // Build a conforming 3D SENT half-plate with 8 Wedge6 tip elements (testing rot 0, 1, 2)
        // and 12 outer Hex8 elements (x in [0, 1.0], y in [0, 1.0], z in [0, 0.5], crack y=0, x in [0, 0.5]).
        let build_sent_model = |use_traction: bool| -> Model {
            let mut model = Model::default();
            let layers = [0.0_f64, 0.25, 0.5];
            // Per Z layer k, 13 nodes:
            // 1: tip (0.5, 0.0)
            // 2..=6: rosette ring at x in {0.25, 0.5, 0.75}, y in {0.0, 0.25}:
            //   2:(0.75, 0.0), 3:(0.75, 0.25), 4:(0.5, 0.25), 5:(0.25, 0.25), 6:(0.25, 0.0)
            // 7..=13: outer boundary:
            //   7:(0.0, 0.0), 8:(0.0, 0.25), 9:(1.0, 0.0), 10:(1.0, 0.25),
            //   11:(0.0, 1.0), 12:(0.25, 1.0), 13:(0.5, 1.0), 14:(0.75, 1.0), 15:(1.0, 1.0)
            let xy = [
                (1u32, [0.5, 0.0]),
                (2, [0.75, 0.0]),
                (3, [0.75, 0.25]),
                (4, [0.5, 0.25]),
                (5, [0.25, 0.25]),
                (6, [0.25, 0.0]),
                (7, [0.0, 0.0]),
                (8, [0.0, 0.25]),
                (9, [1.0, 0.0]),
                (10, [1.0, 0.25]),
                (11, [0.0, 1.0]),
                (12, [0.25, 1.0]),
                (13, [0.5, 1.0]),
                (14, [0.75, 1.0]),
                (15, [1.0, 1.0]),
            ];
            let nid = |k: usize, local: u32| -> u32 { (k as u32) * 100 + local };
            for (k, &z) in layers.iter().enumerate() {
                for &(local, [x, y]) in &xy {
                    model.set_node(nid(k, local), [x, y, z]).unwrap();
                }
            }

            let mut all_elems = Vec::new();
            let mut crack_faces = Vec::new();
            let mut eid = 1u32;
            for k in 0..2usize {
                // 4 Wedge6 tip elements around tip node 1 (exercising rot = 1, 0, 2, 2):
                // W1: [1, 2, 3] (rot 1)
                model
                    .set_element(eid, ElementKind::Wedge6, vec![nid(k, 1), nid(k, 2), nid(k, 3), nid(k + 1, 1), nid(k + 1, 2), nid(k + 1, 3)])
                    .unwrap();
                all_elems.push(eid);
                eid += 1;
                // W2: [3, 4, 1] (rot 0)
                model
                    .set_element(eid, ElementKind::Wedge6, vec![nid(k, 3), nid(k, 4), nid(k, 1), nid(k + 1, 3), nid(k + 1, 4), nid(k + 1, 1)])
                    .unwrap();
                all_elems.push(eid);
                eid += 1;
                // W3: [5, 1, 4] (rot 2)
                model
                    .set_element(eid, ElementKind::Wedge6, vec![nid(k, 5), nid(k, 1), nid(k, 4), nid(k + 1, 5), nid(k + 1, 1), nid(k + 1, 4)])
                    .unwrap();
                all_elems.push(eid);
                eid += 1;
                // W4: [6, 1, 5] (rot 2; face 3 = [0,1,4,3] = nodes 6-1 on y=0 crack face)
                model
                    .set_element(eid, ElementKind::Wedge6, vec![nid(k, 6), nid(k, 1), nid(k, 5), nid(k + 1, 6), nid(k + 1, 1), nid(k + 1, 5)])
                    .unwrap();
                all_elems.push(eid);
                crack_faces.push(fieldcraft_model::ElementFace { element: eid, face: 3 });
                eid += 1;

                // 6 outer Hex8 elements:
                let hex_defs: [([u32; 4], bool); 6] = [
                    ([7, 6, 5, 8], true),    // crack face on y=0 (Hex8 face 3 = [0,1,5,4])
                    ([2, 9, 10, 3], false),  // ligament on y=0
                    ([8, 5, 12, 11], false), // top-left
                    ([5, 4, 13, 12], false), // top-mid-left
                    ([4, 3, 14, 13], false), // top-mid-right
                    ([3, 10, 15, 14], false),
                ];
                for (q, is_crack_face) in hex_defs {
                    model
                        .set_element(
                            eid,
                            ElementKind::Hex8,
                            vec![
                                nid(k, q[0]),
                                nid(k, q[1]),
                                nid(k, q[2]),
                                nid(k, q[3]),
                                nid(k + 1, q[0]),
                                nid(k + 1, q[1]),
                                nid(k + 1, q[2]),
                                nid(k + 1, q[3]),
                            ],
                        )
                        .unwrap();
                    all_elems.push(eid);
                    if is_crack_face {
                        crack_faces.push(fieldcraft_model::ElementFace { element: eid, face: 3 });
                    }
                    eid += 1;
                }
            }

            let mut ligament = Vec::new();
            let mut z_faces = Vec::new();
            let mut back_x = Vec::new();
            let mut front = Vec::new();
            for k in 0..=2usize {
                front.push(nid(k, 1));
                ligament.push(nid(k, 1));
                ligament.push(nid(k, 2));
                ligament.push(nid(k, 9));
                back_x.push(nid(k, 9));
                back_x.push(nid(k, 10));
                back_x.push(nid(k, 15));
                if k == 0 || k == 2 {
                    for &(local, _) in &xy {
                        z_faces.push(nid(k, local));
                    }
                }
            }

            model
                .add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }), ..Default::default() })
                .unwrap();
            model.add_set("all", Set { elements: all_elems, ..Set::default() }).unwrap();
            model.add_set("ligament", Set { nodes: ligament, ..Set::default() }).unwrap();
            model.add_set("z_faces", Set { nodes: z_faces, ..Set::default() }).unwrap();
            model.add_set("back_x", Set { nodes: back_x, ..Set::default() }).unwrap();
            model.add_set("crack_front", Set { nodes: front, ..Set::default() }).unwrap();
            model.add_set("crack_faces", Set { faces: crack_faces, ..Set::default() }).unwrap();
            model
                .add_section(
                    "solid",
                    Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
                )
                .unwrap();
            model
                .add_boundary_condition(
                    "sym_y",
                    BoundaryCondition::Symmetry { target: Target::Set("ligament".into()), plane: fieldcraft_model::Symmetry::Y },
                )
                .unwrap();
            model
                .add_boundary_condition(
                    "fix_z",
                    BoundaryCondition::Displacement { target: Target::Set("z_faces".into()), values: [None, None, Some(0.0), None, None, None] },
                )
                .unwrap();
            model
                .add_boundary_condition(
                    "fix_x",
                    BoundaryCondition::Displacement { target: Target::Set("back_x".into()), values: [Some(0.0), None, None, None, None, None] },
                )
                .unwrap();

            let p = 1.0e8_f64;
            if use_traction {
                model.add_load("cface_load", Load::Traction { set: "crack_faces".into(), vector: [0.0, p, 0.0] }).unwrap();
            } else {
                model.add_load("cface_load", Load::Pressure { set: "crack_faces".into(), magnitude: p }).unwrap();
            }
            let mut step = Step::new("Load", Procedure::Static {});
            step.boundary_conditions.insert("sym_y".into());
            step.boundary_conditions.insert("fix_z".into());
            step.boundary_conditions.insert("fix_x".into());
            step.loads.insert("cface_load".into());
            model.add_step(step, None).unwrap();
            model
        };

        let crack = CrackFrontSpec {
            set: "crack_front".into(),
            normal: None,
            symmetric: None,
            rings: Some(2),
            ring_start: None,
            interaction_integral: Some(false),
            interaction_stress_state: None,
            function_type: CrackFunctionType::Pointwise,
            every_step: None,
            increment_interval: None,
        };
        let cancel = AtomicBool::new(false);
        let require_warp3d = std::env::var_os("FIELDCRAFT_REQUIRE_WARP3D").is_some();

        let run_or_skip = |m: &Model| -> Option<crate::Warp3dSolution> {
            match crate::runner::run_warp3d(m, "Load", Some(&crack), 2, None, &cancel) {
                Ok(sol) => Some(sol),
                Err(Warp3dError::BinaryNotFound(msg)) if !require_warp3d => {
                    eprintln!("load_traction_live_warp3d_smoke: skipping cleanly ({msg})");
                    None
                }
                Err(Warp3dError::SolverFailed { ref log_tail, .. }) if log_tail.contains("libimf.so") => {
                    let win_bin = PathBuf::from(std::env::var_os("WARP3D_HOME").unwrap()).join("run_windows").join("warp3d.exe");
                    Some(crate::runner::run_warp3d_with_bin(m, "Load", Some(&crack), 2, None, &cancel, &win_bin).unwrap())
                }
                Err(e) => panic!("WARP3D Load::Traction smoke failed: {e}"),
            }
        };

        let m_trac = build_sent_model(true);
        let Some(sol_trac) = run_or_skip(&m_trac) else {
            return;
        };
        let m_press = build_sent_model(false);
        let sol_press = run_or_skip(&m_press).unwrap();

        assert_eq!(sol_trac.fracture.len(), 3);
        assert_eq!(sol_press.fracture.len(), 3);
        for (dt, dp) in sol_trac.fracture.iter().zip(sol_press.fracture.iter()) {
            assert!(dt.j_mean > 0.0, "expected positive J from Load::Traction, got {:?}", dt);
            let rel = (dt.j_mean - dp.j_mean).abs() / dp.j_mean;
            assert!(rel < 1.0e-3, "traction J={} vs pressure J={} (rel={rel})", dt.j_mean, dp.j_mean);
        }
    }

    fn unit_tensile_hex8_model(step_name: &str, mat_name: &str, with_load: bool) -> Model {
        let mut model = Model::default();
        for (id, xyz) in [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
        ] {
            model.set_node(id, xyz).unwrap();
        }
        model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        model.add_material(mat_name, Material { elastic: Some(Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }), ..Default::default() }).unwrap();
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("bottom", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
        model.add_set("top", Set { nodes: vec![5, 6, 7, 8], ..Set::default() }).unwrap();
        model
            .add_section(
                "solid",
                Section { set: "all".into(), material: mat_name.into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        model.add_boundary_condition("fix_bot", BoundaryCondition::Fixed { target: Target::Set("bottom".into()) }).unwrap();
        let mut step = Step::new(step_name, Procedure::Static {});
        step.boundary_conditions.insert("fix_bot".into());
        if with_load {
            model
                .add_load("pull_z", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 1.0e6], distribution: Default::default() })
                .unwrap();
            step.loads.insert("pull_z".into());
        } else {
            model
                .add_boundary_condition(
                    "pull_disp",
                    BoundaryCondition::Displacement { target: Target::Set("top".into()), values: [None, None, Some(1.0e-3), None, None, None] },
                )
                .unwrap();
            step.boundary_conditions.insert("pull_disp".into());
        }
        model.add_step(step, None).unwrap();
        model
    }

    #[test]
    fn write_deck_ident_hygiene_and_header_ordering() {
        // 1. Long step names decouple load pattern to `fc_load` and record provenance after units.
        for (raw_step, expected_step) in [("Pressurize", "Pressuri"), ("DisplacementStep", "Displace")] {
            let m = unit_tensile_hex8_model(raw_step, "Steel", true);
            let w = write_deck(&m, None, None, Preset::MKgS).unwrap();
            let lines: Vec<&str> = w.text.lines().collect();
            assert_eq!(lines[0], "! FieldCraft WARP3D v18.5.0 Input Deck");
            assert_eq!(lines[1], format!("! fieldcraft-step: {raw_step}"));
            assert_eq!(lines[2], "! fieldcraft-units: m-kg-s-N-Pa");
            assert_eq!(lines[3], format!("! fieldcraft-ident: {raw_step} -> {expected_step}"));
            assert!(w.text.contains("loading fc_load\n"));
            assert!(w.text.contains(&format!("loading {expected_step}\n")));
            assert!(w.text.contains("    step 1 fc_load 1.00000000e0 constraints 1.00000000e0\n"));
        }

        // 2. Displacement-BC-only step (has_loads == false) never emits a load pattern or `fc_load`.
        let no_load = unit_tensile_hex8_model("Pressurize", "Steel", false);
        let w_no_load = write_deck(&no_load, None, None, Preset::MKgS).unwrap();
        assert!(!w_no_load.text.contains("fc_load"));
        assert!(w_no_load.text.contains("loading Pressuri\n"));
        assert!(w_no_load.text.contains("    step 1 constraints 1.00000000e0\n"));

        // 3. Step named `fc_load` with loads deduplicates load pattern to `fc_loa_2`.
        let m_fc = unit_tensile_hex8_model("fc_load", "Steel", true);
        let w_fc = write_deck(&m_fc, None, None, Preset::MKgS).unwrap();
        assert!(w_fc.text.contains("loading fc_loa_2\n"));
        assert!(w_fc.text.contains("loading fc_load\n"));

        // 4. Independent namespaces keep `"Steel"` step and `"Steel"` material untouched.
        let m_steel = unit_tensile_hex8_model("Steel", "Steel", true);
        let w_steel = write_deck(&m_steel, None, None, Preset::MKgS).unwrap();
        assert!(!w_steel.text.contains("! fieldcraft-ident:"));
        assert!(w_steel.text.contains("material Steel\n"));
        assert!(w_steel.text.contains("loading Steel_l\n"));
        assert!(w_steel.text.contains("loading Steel\n"));

        // 5. Max-length (64-char) step name clamps `! fieldcraft-step:` cleanly to <= 80 bytes.
        let long_step = format!("Step-{}", "x".repeat(59));
        let m_long = unit_tensile_hex8_model(&long_step, "Steel", true);
        let w_long = write_deck(&m_long, None, None, Preset::MKgS).unwrap();
        let h_lines: Vec<&str> = w_long.text.lines().collect();
        assert!(h_lines[1].starts_with("! fieldcraft-step: Step-"));
        assert_eq!(h_lines[1].len(), crate::syntax::MAX_WARP3D_COMMENT_LEN);
        assert_eq!(h_lines[2], "! fieldcraft-units: m-kg-s-N-Pa");
        for line in &h_lines {
            if line.starts_with('!') {
                assert!(*line == "!" || line.starts_with("! "));
                assert!(line.len() <= crate::syntax::MAX_WARP3D_COMMENT_LEN);
            }
        }

        // 6. >150 long colliding materials keep `! fieldcraft-units:` on line 3 before provenance.
        let mut many = Model::default();
        for (id, xyz) in [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
        ] {
            many.set_node(id, xyz).unwrap();
        }
        for idx in 0..160u32 {
            let eid = idx + 1;
            many.set_element(eid, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
            let mat_name = format!("Aluminum_6061_T6_Long_Alloy_Spec_Number_{idx:03}");
            many.add_material(&mat_name, Material { elastic: Some(Elastic::Isotropic { young: 7.0e10, poisson: 0.33 }), ..Default::default() })
                .unwrap();
            let set_name = format!("set_{idx:03}");
            many.add_set(&set_name, Set { elements: vec![eid], ..Set::default() }).unwrap();
            many.add_section(
                &format!("sec_{idx:03}"),
                Section { set: set_name, material: mat_name, kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        }
        many.add_set("bot", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
        many.add_boundary_condition("fix", BoundaryCondition::Fixed { target: Target::Set("bot".into()) }).unwrap();
        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("fix".into());
        many.add_step(step, None).unwrap();

        let w_many = write_deck(&many, None, None, Preset::MmTonneS).unwrap();
        let m_lines: Vec<&str> = w_many.text.lines().collect();
        assert_eq!(m_lines[2], "! fieldcraft-units: mm-t-s-N-MPa");
        let prov_count = m_lines.iter().filter(|l| l.starts_with("! fieldcraft-ident: ")).count();
        assert_eq!(prov_count, 160);
        for l in m_lines.iter().filter(|l| l.starts_with("! fieldcraft-ident: ")) {
            assert!(l.len() <= crate::syntax::MAX_WARP3D_COMMENT_LEN);
            assert!(l.contains(" -> "));
        }
        assert_eq!(crate::reader::scan_units_header(w_many.text.as_bytes()).unwrap(), Some((Preset::MmTonneS, 3)));
    }

    #[test]
    fn write_deck_roundtrip_hygiene_steps_and_materials() {
        let cases = [
            ("Pressurize", "Steel", "Steel"),
            ("ConstraintsStep", "Aluminum_6061-T6-Plate-Extra-Long-Spec-Name-A", "Aluminum_6061_T6_Plate_E"),
            ("Step-Line-Long", "constraints", "w_constraints"),
        ];
        for (step_name, mat_name, expected_mat) in cases {
            let model = unit_tensile_hex8_model(step_name, mat_name, true);
            let written = write_deck(&model, None, None, Preset::InLbfS).unwrap();
            let imported =
                crate::reader::read_limited("hygiene_rt.inp", written.text.as_bytes(), None, Preset::MKgS, crate::reader::ReadLimits::default())
                    .unwrap();
            assert_eq!(imported.units, Preset::InLbfS);
            assert_eq!(imported.units_source, crate::reader::UnitsSource::Header);
            assert_eq!(imported.model.nodes().len(), 8);
            assert_eq!(imported.model.elements().len(), 1);
            assert_eq!(imported.model.element(1).unwrap().kind, ElementKind::Hex8);
            assert!(imported.model.material(expected_mat).is_some(), "missing material `{expected_mat}` on round-trip");
            assert!(imported.model.sections().values().any(|s| s.material == expected_mat));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "heavy: cargo xtask test --heavy (CI heavy job)"]
    fn warp3d_ident_live_smoke() {
        use std::path::PathBuf;
        use std::sync::atomic::AtomicBool;

        let cancel = AtomicBool::new(false);
        let require_warp3d = std::env::var_os("FIELDCRAFT_REQUIRE_WARP3D").is_some();
        let run_or_skip = |m: &Model, step_name: &str| -> Option<crate::Warp3dSolution> {
            match crate::runner::run_warp3d(m, step_name, None, 2, None, &cancel) {
                Ok(sol) => Some(sol),
                Err(Warp3dError::BinaryNotFound(msg)) if !require_warp3d => {
                    eprintln!("warp3d_ident_live_smoke: skipping cleanly ({msg})");
                    None
                }
                Err(Warp3dError::SolverFailed { ref log_tail, .. }) if log_tail.contains("libimf.so") => {
                    let win_bin = PathBuf::from(std::env::var_os("WARP3D_HOME").unwrap()).join("run_windows").join("warp3d.exe");
                    Some(crate::runner::run_warp3d_with_bin(m, step_name, None, 2, None, &cancel, &win_bin).unwrap())
                }
                Err(e) => panic!("WARP3D ident smoke failed for `{step_name}`: {e}"),
            }
        };

        let top_w_disps = |sol: &crate::Warp3dSolution| -> Vec<f64> {
            [5u32, 6, 7, 8]
                .into_iter()
                .map(|nid| {
                    let pos = sol.static_result.nodes.iter().position(|&id| id == nid).unwrap();
                    sol.static_result.displacement[pos][2]
                })
                .collect()
        };

        let baseline_model = unit_tensile_hex8_model("Load", "Steel", true);
        let Some(baseline) = run_or_skip(&baseline_model, "Load") else {
            return;
        };
        let base_w = top_w_disps(&baseline);
        assert!(base_w.iter().all(|&w| w > 0.0), "expected positive tensile displacement, got {base_w:?}");

        for (step_name, mat_name) in
            [("Pressurize", "Steel"), ("ConstraintsStep", "Steel"), ("Loading", "Steel"), ("Step", "Steel"), ("Load", "steel_alt")]
        {
            let m = unit_tensile_hex8_model(step_name, mat_name, true);
            let sol = run_or_skip(&m, step_name).unwrap();
            let got_w = top_w_disps(&sol);
            for (g, b) in got_w.iter().zip(base_w.iter()) {
                let rel = (g - b).abs() / b.abs().max(1.0e-30);
                assert!(rel < 1.0e-12, "step `{step_name}` mat `{mat_name}` w={g} vs baseline={b} (rel={rel})");
            }
        }

        // Case-colliding materials `Steel` and `steel` in one model must deduplicate and solve cleanly.
        let mut two_mat = unit_tensile_hex8_model("Load", "Steel", true);
        for (id, xyz) in [(9, [2.0, 0.0, 0.0]), (10, [2.0, 1.0, 0.0]), (11, [2.0, 0.0, 1.0]), (12, [2.0, 1.0, 1.0])] {
            two_mat.set_node(id, xyz).unwrap();
        }
        two_mat.set_element(2, ElementKind::Hex8, vec![2, 9, 10, 3, 6, 11, 12, 7]).unwrap();
        two_mat.add_material("steel", Material { elastic: Some(Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }), ..Default::default() }).unwrap();
        two_mat.add_set("e2", Set { elements: vec![2], ..Set::default() }).unwrap();
        two_mat
            .add_section(
                "solid2",
                Section { set: "e2".into(), material: "steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        let sol_two = run_or_skip(&two_mat, "Load").unwrap();
        let two_w = top_w_disps(&sol_two);
        assert!(two_w.iter().all(|&w| w > 0.0), "case-colliding materials failed to load cleanly: {two_w:?}");
    }

    #[test]
    fn write_deck_collapses_tied_tip_nodes_and_deduplicates_mpcs() {
        let mut model = Model::default();
        // 20-node Hex20 with node 21 coincident with node 1 (tip) and node 22 coincident with node 4 (tip).
        let base_hex20 = [
            (1u32, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [1.0, 1.0, 0.0]),
            (4, [0.0, 1.0, 0.0]),
            (5, [0.0, 0.0, 1.0]),
            (6, [1.0, 0.0, 1.0]),
            (7, [1.0, 1.0, 1.0]),
            (8, [0.0, 1.0, 1.0]),
            (9, [0.5, 0.0, 0.0]),
            (10, [1.0, 0.5, 0.0]),
            (11, [0.5, 1.0, 0.0]),
            (12, [0.0, 0.5, 0.0]),
            (13, [0.5, 0.0, 1.0]),
            (14, [1.0, 0.5, 1.0]),
            (15, [0.5, 1.0, 1.0]),
            (16, [0.0, 0.5, 1.0]),
            (17, [0.0, 0.0, 0.5]),
            (18, [1.0, 0.0, 0.5]),
            (19, [1.0, 1.0, 0.5]),
            (20, [0.0, 1.0, 0.5]),
            (21, [0.0, 0.0, 0.0]),
            (22, [0.0, 1.0, 0.0]),
        ];
        for (id, xyz) in base_hex20 {
            model.set_node(id, xyz).unwrap();
        }
        // Element 1 uses nodes 21, 22 in place of 1, 4 (distinct in L0, coincident in coordinates).
        model.set_element(1, ElementKind::Hex20, vec![21, 2, 3, 22, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]).unwrap();
        model.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        model.add_set("crack_front", Set { nodes: vec![1, 4], ..Set::default() }).unwrap();
        model.add_set("crack_tip_tied", Set { nodes: vec![1, 4, 21, 22], ..Set::default() }).unwrap();
        model.add_set("fix_inclined", Set { nodes: vec![1, 21], ..Set::default() }).unwrap();
        model.add_set("fix_base", Set { nodes: vec![2, 3], ..Set::default() }).unwrap();
        model.add_set("top", Set { nodes: vec![6, 7], ..Set::default() }).unwrap();
        model.add_material("Steel", Material { elastic: Some(Elastic::Isotropic { young: 2.0e11, poisson: 0.3 }), ..Default::default() }).unwrap();
        model
            .add_section(
                "solid",
                Section { set: "all".into(), material: "Steel".into(), kind: SectionKind::Solid {}, formulation: Default::default(), reference_point: None },
            )
            .unwrap();
        model.add_boundary_condition("clamp", BoundaryCondition::Fixed { target: Target::Set("fix_base".into()) }).unwrap();
        model
            .add_boundary_condition(
                "mpc_sym",
                BoundaryCondition::Symmetry {
                    target: Target::Set("fix_inclined".into()),
                    plane: fieldcraft_model::Symmetry::Normal([1.0, 1.0, 0.0]),
                },
            )
            .unwrap();
        model
            .add_load("pull", Load::Force { target: Target::Set("top".into()), vector: [0.0, 0.0, 100.0], distribution: Default::default() })
            .unwrap();

        let mut step = Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("clamp".into());
        step.boundary_conditions.insert("mpc_sym".into());
        step.loads.insert("pull".into());
        model.add_step(step, None).unwrap();

        let deck = write_deck(&model, Some("Load"), None, Preset::MKgS).unwrap();
        assert_eq!(deck.label_map.warp_node_to_fc.len(), 20);
        assert!(deck.text.contains("number of nodes 20 elements 1"), "{}", deck.text);
        // Nodes 21 and 22 collapsed onto canonical nodes 1 and 4 -> incidences contain 1 and 4.
        let inc_section = deck.text.split("incidences").nth(1).unwrap().split("blocking").next().unwrap();
        assert!(inc_section.contains(" 1 2 3 4 "), "expected Fig. 4.8b collapsed incidence, got:\n{inc_section}");
        // MPC line for node 1 (from both 1 and 21) is emitted once.
        let mpc_count = deck.text.lines().filter(|l| l.contains(" u ") && l.contains(" v ") && l.contains("= 0.0")).count();
        assert_eq!(mpc_count, 1, "expected deduplicated MPC line, got:\n{}", deck.text);
    }
}
