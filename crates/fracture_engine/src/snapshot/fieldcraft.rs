//! Isolated `fieldcraft-model` adapter and consistent 4x4 Gauss crack-face traction helper.

use std::collections::{BTreeMap, BTreeSet};

use fem::quadrature::{Rule, gauss_legendre};
use model::{
    Distribution, Elastic, ElementFace, ElementKind, Formulation, InitialField, Integration, Load, Model, Procedure, SectionKind, Set, Step, Target,
    steps::MAX_STEP_ITEMS,
};

use crate::snapshot::context::{CrackFaceLoad, ElementEntry, FaceLoadKinematics, FaceTractionField, FractureContext, LoadSchedule, TractionSpec};
use crate::snapshot::halo::HexHalo;
use crate::{FractureError, Result};

/// Opaque token returned by [`apply_consistent_face_tractions`] so solver loads and
/// `J_face`/`I_face` surface integrands derive from a single source of truth.
#[derive(Debug, Clone)]
pub struct CrackFaceTractionSet {
    faces: Vec<(u32, usize)>,
    field: FaceTractionField,
    registered_load_names: Vec<String>,
}

impl CrackFaceTractionSet {
    /// `(elem_label, face_idx)` pairs (0-based `face_idx`) covered by this traction set.
    pub fn faces(&self) -> &[(u32, usize)] {
        &self.faces
    }

    /// Load names registered on `model` and `step.loads`.
    pub fn registered_load_names(&self) -> &[String] {
        &self.registered_load_names
    }
}

/// Quad4 / Quad8 shape functions `(N, dN/dxi, dN/deta)` matching `model::nodal::quadrilateral`.
pub(crate) fn quad_face_shape(nodes: usize, xi: f64, eta: f64) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if !matches!(nodes, 4 | 8) {
        return Err(FractureError::InvalidInput(format!("quadrilateral face must have 4 or 8 nodes, got {nodes}")));
    }
    const CORNERS: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut n = Vec::with_capacity(nodes);
    let mut dxi = Vec::with_capacity(nodes);
    let mut deta = Vec::with_capacity(nodes);

    for (xi_i, eta_i) in CORNERS {
        let (a, b) = (1.0 + xi * xi_i, 1.0 + eta * eta_i);
        if nodes == 4 {
            n.push(a * b / 4.0);
            dxi.push(xi_i * b / 4.0);
            deta.push(eta_i * a / 4.0);
        } else {
            let c = xi * xi_i + eta * eta_i - 1.0;
            n.push(a * b * c / 4.0);
            dxi.push(xi_i * b * (2.0 * xi * xi_i + eta * eta_i) / 4.0);
            deta.push(eta_i * a * (xi * xi_i + 2.0 * eta * eta_i) / 4.0);
        }
    }

    if nodes == 8 {
        for (xi_i, eta_i) in [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)] {
            if xi_i == 0.0 {
                n.push((1.0 - xi * xi) * (1.0 + eta * eta_i) / 2.0);
                dxi.push(-xi * (1.0 + eta * eta_i));
                deta.push(eta_i * (1.0 - xi * xi) / 2.0);
            } else {
                n.push((1.0 + xi * xi_i) * (1.0 - eta * eta) / 2.0);
                dxi.push(xi_i * (1.0 - eta * eta) / 2.0);
                deta.push(-eta * (1.0 + xi * xi_i));
            }
        }
    }

    Ok((n, dxi, deta))
}

/// Integrate spatially varying crack-face pressure or traction using 4x4 Gauss quadrature
/// and register consistent nodal `Load::Force` items on `model` and `step`.
pub fn apply_consistent_face_tractions(
    model: &mut Model,
    step: &mut Step,
    faces: &[ElementFace],
    field: FaceTractionField,
    name_prefix: &str,
) -> Result<CrackFaceTractionSet> {
    if faces.is_empty() {
        return Err(FractureError::InvalidInput("apply_consistent_face_tractions requires at least one ElementFace".into()));
    }

    let g4 = gauss_legendre(4);
    let mut nodal_forces: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
    let mut face_pairs = Vec::with_capacity(faces.len());

    for ef in faces {
        let elem = model.element(ef.element).ok_or_else(|| FractureError::InvalidInput(format!("missing element {}", ef.element)))?;
        if !matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) {
            return Err(FractureError::InvalidInput(format!("element {} has unsupported kind {:?} for crack-face tractions", ef.element, elem.kind)));
        }
        let face_idx = usize::from(ef.face)
            .checked_sub(1)
            .ok_or_else(|| FractureError::InvalidInput(format!("1-based face index must be >= 1 on element {}", ef.element)))?;
        let local_face = elem
            .kind
            .faces()
            .get(face_idx)
            .ok_or_else(|| FractureError::InvalidInput(format!("face {} out of range for element {} ({:?})", ef.face, ef.element, elem.kind)))?;
        face_pairs.push((ef.element, face_idx));

        let mut face_node_labels = Vec::with_capacity(local_face.len());
        let mut face_xyz = Vec::with_capacity(local_face.len());
        for &local_idx in *local_face {
            let node_label = elem
                .nodes
                .get(local_idx)
                .copied()
                .ok_or_else(|| FractureError::InvalidInput(format!("local node index {local_idx} out of range on element {}", ef.element)))?;
            let node = model.node(node_label).ok_or_else(|| FractureError::InvalidInput(format!("missing node {node_label}")))?;
            face_node_labels.push(node_label);
            face_xyz.push(node.xyz);
        }

        for &(eta, w_eta) in g4 {
            for &(xi, w_xi) in g4 {
                let (n, dxi, deta) = quad_face_shape(face_xyz.len(), xi, eta)?;
                let mut x = [0.0_f64; 3];
                let mut t_xi = [0.0_f64; 3];
                let mut t_eta = [0.0_f64; 3];
                for ((p, ni), (dxi_i, deta_i)) in face_xyz.iter().zip(&n).zip(dxi.iter().zip(&deta)) {
                    for k in 0..3 {
                        x[k] += ni * p[k];
                        t_xi[k] += dxi_i * p[k];
                        t_eta[k] += deta_i * p[k];
                    }
                }
                let cross =
                    [t_xi[1] * t_eta[2] - t_xi[2] * t_eta[1], t_xi[2] * t_eta[0] - t_xi[0] * t_eta[2], t_xi[0] * t_eta[1] - t_xi[1] * t_eta[0]];
                let norm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
                if !norm.is_finite() || norm <= 0.0 {
                    return Err(FractureError::InvalidInput(format!("degenerate face Jacobian on element {} face {}", ef.element, ef.face)));
                }
                let n_hat = [cross[0] / norm, cross[1] / norm, cross[2] / norm];
                let d_area = norm * w_xi * w_eta;
                let traction = field.evaluate_traction(x, n_hat);
                if traction.iter().any(|c| !c.is_finite()) {
                    return Err(FractureError::InvalidInput(format!("non-finite traction evaluated on element {} face {}", ef.element, ef.face)));
                }
                for (&node_label, &ni) in face_node_labels.iter().zip(&n) {
                    let entry = nodal_forces.entry(node_label).or_insert([0.0; 3]);
                    for k in 0..3 {
                        entry[k] += ni * traction[k] * d_area;
                    }
                }
            }
        }
    }

    let nonzero_forces: Vec<(u32, [f64; 3])> = nodal_forces.into_iter().filter(|(_, f)| f[0] != 0.0 || f[1] != 0.0 || f[2] != 0.0).collect();

    let existing = step.loads.len();
    let adding = nonzero_forces.len();
    if existing + adding > MAX_STEP_ITEMS {
        return Err(FractureError::StepLoadLimitExceeded { existing, adding, limit: MAX_STEP_ITEMS });
    }

    let mut registered_load_names = Vec::with_capacity(adding);
    for (node_label, force_vec) in nonzero_forces {
        let set_name = format!("{name_prefix}_n{node_label}");
        let load_name = format!("{name_prefix}_f{node_label}");
        model.add_set(&set_name, Set { nodes: vec![node_label], ..Set::default() })?;
        model.add_load(&load_name, Load::Force { target: Target::Set(set_name), vector: force_vec, distribution: Distribution::PerNode })?;
        step.loads.insert(load_name.clone());
        registered_load_names.push(load_name);
    }

    Ok(CrackFaceTractionSet { faces: face_pairs, field, registered_load_names })
}

/// Adapter building a [`FractureContext`] from a `fieldcraft_model::Model`.
pub struct FieldCraftContext;

impl FieldCraftContext {
    /// Build a [`FractureContext`] from `model` for `step_name`, reading native
    /// `Load::Pressure` and `Load::Traction` entries named in `crack_face_load_names`.
    pub fn from_model(model: &Model, step_name: &str, crack_face_load_names: &[&str], initial_stress_active: bool) -> Result<FractureContext> {
        Self::from_model_with_tractions(model, step_name, crack_face_load_names, &[], initial_stress_active)
    }

    /// Build a [`FractureContext`] from `model` for `step_name`, combining native
    /// crack-face loads and [`CrackFaceTractionSet`] tokens.
    pub fn from_model_with_tractions(
        model: &Model,
        step_name: &str,
        native_crack_face_load_names: &[&str],
        traction_sets: &[&CrackFaceTractionSet],
        initial_stress_active: bool,
    ) -> Result<FractureContext> {
        build_context(model, step_name, None, native_crack_face_load_names, traction_sets, initial_stress_active)
    }

    /// Build a [`FractureContext`] restricted to `halo` (elements, nodes, their sections/materials,
    /// and crack-face loads whose elements belong to `halo.elements`).
    pub fn from_model_halo(
        model: &Model,
        step_name: &str,
        halo: &HexHalo,
        crack_face_load_names: &[&str],
        initial_stress_active: bool,
    ) -> Result<FractureContext> {
        build_context(model, step_name, Some(halo), crack_face_load_names, &[], initial_stress_active)
    }
}

fn build_context(
    model: &Model,
    step_name: &str,
    halo: Option<&HexHalo>,
    native_crack_face_load_names: &[&str],
    traction_sets: &[&CrackFaceTractionSet],
    initial_stress_active: bool,
) -> Result<FractureContext> {
    let resolved = model.resolve()?;
    let step = model.step(step_name).ok_or_else(|| FractureError::InvalidInput(format!("missing step `{step_name}`")))?;

    let mut nodes = BTreeMap::new();
    match halo {
        Some(h) => {
            for &node_label in &h.nodes {
                let node = model.node(node_label).ok_or_else(|| FractureError::InvalidInput(format!("missing halo node {node_label}")))?;
                nodes.insert(node_label, node.xyz);
            }
        }
        None => {
            for (&node_label, node) in model.nodes() {
                nodes.insert(node_label, node.xyz);
            }
        }
    }

    let elem_to_section = map_elements_to_sections(model.sections(), &resolved.sets)?;

    let mut elements = BTreeMap::new();
    let convert_elem = |elem_label: u32, elem: &model::Element| -> Result<ElementEntry> {
        if !matches!(elem.kind, ElementKind::Hex8 | ElementKind::Hex20) {
            return Err(FractureError::InvalidInput(format!("element {elem_label} has unsupported kind {:?}", elem.kind)));
        }
        let section = elem_to_section
            .get(&elem_label)
            .copied()
            .ok_or_else(|| FractureError::InvalidInput(format!("element {elem_label} has no assigned section")))?;
        if !matches!(section.kind, SectionKind::Solid {}) {
            return Err(FractureError::InvalidInput(format!("element {elem_label} section is not Solid")));
        }
        let material = model
            .material(&section.material)
            .ok_or_else(|| FractureError::InvalidInput(format!("missing material `{}` for element {elem_label}", section.material)))?;
        let Some(Elastic::Isotropic { young, poisson }) = material.elastic else {
            return Err(FractureError::InvalidInput(format!("element {elem_label} material `{}` must be isotropic elastic", section.material)));
        };
        let rule = resolve_rule(elem.kind, &section.formulation)?;
        Ok(ElementEntry { kind: elem.kind, nodes: elem.nodes.clone(), rule, young, poisson })
    };
    match halo {
        Some(h) => {
            for &elem_label in &h.elements {
                let elem = model.element(elem_label).ok_or_else(|| FractureError::InvalidInput(format!("missing halo element {elem_label}")))?;
                elements.insert(elem_label, convert_elem(elem_label, elem)?);
            }
        }
        None => {
            for (&elem_label, elem) in model.elements() {
                elements.insert(elem_label, convert_elem(elem_label, elem)?);
            }
        }
    }

    let in_scope = |elem_label: u32| halo.is_none_or(|h| h.elements.contains(&elem_label));
    let pressure_kinematics = match &step.procedure {
        Procedure::NonlinearStatic(nl) if nl.nonlinear_geometry => FaceLoadKinematics::DeformedFollower,
        _ => FaceLoadKinematics::ReferenceDead,
    };
    let mut crack_faces = Vec::new();
    for &load_name in native_crack_face_load_names {
        if !step.loads.contains(load_name) {
            return Err(FractureError::InvalidInput(format!("crack-face load `{load_name}` is not active in step `{step_name}`")));
        }
        let load = model.load(load_name).ok_or_else(|| FractureError::InvalidInput(format!("missing load `{load_name}`")))?;
        let schedule = resolve_load_schedule(model, step, load_name)?;
        match load {
            Load::Pressure { set, magnitude } => {
                let rset = resolved.sets.get(set).ok_or_else(|| FractureError::InvalidInput(format!("missing set `{set}`")))?;
                for ef in &rset.faces {
                    if !in_scope(ef.element) {
                        continue;
                    }
                    let face_idx = usize::from(ef.face)
                        .checked_sub(1)
                        .ok_or_else(|| FractureError::InvalidInput(format!("1-based face index must be >= 1 on element {}", ef.element)))?;
                    crack_faces.push(CrackFaceLoad {
                        elem_label: ef.element,
                        face_idx,
                        traction: TractionSpec::UniformPressure(*magnitude),
                        schedule: schedule.clone(),
                        kinematics: pressure_kinematics,
                    });
                }
            }
            Load::Traction { set, vector } => {
                let rset = resolved.sets.get(set).ok_or_else(|| FractureError::InvalidInput(format!("missing set `{set}`")))?;
                for ef in &rset.faces {
                    if !in_scope(ef.element) {
                        continue;
                    }
                    let face_idx = usize::from(ef.face)
                        .checked_sub(1)
                        .ok_or_else(|| FractureError::InvalidInput(format!("1-based face index must be >= 1 on element {}", ef.element)))?;
                    crack_faces.push(CrackFaceLoad {
                        elem_label: ef.element,
                        face_idx,
                        traction: TractionSpec::UniformTraction(*vector),
                        schedule: schedule.clone(),
                        kinematics: FaceLoadKinematics::ReferenceDead,
                    });
                }
            }
            other => {
                return Err(FractureError::InvalidInput(format!("native crack-face load `{load_name}` must be Pressure or Traction, got {other:?}")));
            }
        }
    }

    for token in traction_sets {
        let mut schedules = BTreeSet::new();
        let mut resolved_schedule = None;
        for load_name in &token.registered_load_names {
            if !step.loads.contains(load_name) {
                return Err(FractureError::InvalidInput(format!("traction-set load `{load_name}` is not active in step `{step_name}`")));
            }
            let sched = resolve_load_schedule(model, step, load_name)?;
            let key = format!("{sched:?}");
            schedules.insert(key);
            if resolved_schedule.is_none() {
                resolved_schedule = Some(sched);
            }
        }
        if schedules.len() > 1 {
            return Err(FractureError::UnsupportedLoadSchedule {
                load_name: token.registered_load_names.first().cloned().unwrap_or_default(),
                reason: "traction set loads have inconsistent schedules".into(),
            });
        }
        let schedule = resolved_schedule.unwrap_or(LoadSchedule::GlobalLoadFactor);
        for &(elem_label, face_idx) in &token.faces {
            if !in_scope(elem_label) {
                continue;
            }
            crack_faces.push(CrackFaceLoad {
                elem_label,
                face_idx,
                traction: TractionSpec::Field(token.field.clone()),
                schedule: schedule.clone(),
                kinematics: FaceLoadKinematics::ReferenceDead,
            });
        }
    }

    let has_initial_stress = initial_stress_active || model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. }));

    let ctx = FractureContext { nodes, elements, crack_faces, initial_stress_active: has_initial_stress };
    ctx.validate()?;
    Ok(ctx)
}

fn map_elements_to_sections<'a>(
    sections: &'a BTreeMap<String, model::Section>,
    resolved_sets: &BTreeMap<String, model::ResolvedSet>,
) -> Result<BTreeMap<u32, &'a model::Section>> {
    let mut elem_to_section: BTreeMap<u32, (&str, &'a model::Section)> = BTreeMap::new();
    for (sec_name, section) in sections {
        if let Some(rset) = resolved_sets.get(&section.set) {
            for &elem_label in &rset.elements {
                if let Some((prev_name, prev_sec)) = elem_to_section.insert(elem_label, (sec_name.as_str(), section))
                    && prev_name != sec_name.as_str()
                {
                    return Err(FractureError::InvalidInput(format!(
                        "element {elem_label} assigned to overlapping sections `{prev_name}` (material `{}`) and `{sec_name}` (material `{}`)",
                        prev_sec.material, section.material
                    )));
                }
            }
        }
    }
    Ok(elem_to_section.into_iter().map(|(k, (_, sec))| (k, sec)).collect())
}

fn resolve_rule(kind: ElementKind, formulation: &Formulation) -> Result<Rule> {
    match (kind, formulation.integration) {
        (ElementKind::Hex8, Integration::Full) => Ok(Rule::Hex(2)),
        (ElementKind::Hex20, Integration::Full) => Ok(Rule::Hex(3)),
        (ElementKind::Hex20, Integration::Reduced) => Ok(Rule::Hex(2)),
        (k, int) => Err(FractureError::InvalidInput(format!("unsupported element/integration combination: {k:?} with {int:?}"))),
    }
}

fn resolve_load_schedule(model: &Model, step: &Step, load_name: &str) -> Result<LoadSchedule> {
    if model.load_amplitude(load_name).is_some() {
        return Err(FractureError::UnsupportedLoadSchedule {
            load_name: load_name.to_owned(),
            reason: "model-level load amplitudes are not supported on crack-face loads".into(),
        });
    }
    match &step.procedure {
        Procedure::Static {} => Ok(LoadSchedule::GlobalLoadFactor),
        Procedure::NonlinearStatic(nl) => {
            if let Some(path) = nl.load_paths.get(load_name) {
                if nl.load_path.is_some() || nl.arc_length.is_some() {
                    return Err(FractureError::UnsupportedLoadSchedule {
                        load_name: load_name.to_owned(),
                        reason: "per-load `load_paths` cannot be combined with step `load_path` or `arc_length`".into(),
                    });
                }
                Ok(LoadSchedule::PiecewiseLinear(path.clone()))
            } else {
                Ok(LoadSchedule::GlobalLoadFactor)
            }
        }
        other => Err(FractureError::UnsupportedLoadSchedule {
            load_name: load_name.to_owned(),
            reason: format!("unsupported step procedure {other:?} for crack-face loads"),
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use model::{Material, NonlinearStatic, Section};

    fn single_hex8_model() -> Model {
        let mut m = Model::default();
        for (i, xyz) in
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
                .into_iter()
                .enumerate()
        {
            m.set_node((i + 1) as u32, xyz).unwrap();
        }
        m.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        m.add_material("steel", Material { elastic: Some(Elastic::Isotropic { young: 200_000.0, poisson: 0.3 }), ..Material::default() }).unwrap();
        m.add_set("all", Set { elements: vec![1], ..Set::default() }).unwrap();
        m.add_set("crack_face", Set { faces: vec![ElementFace { element: 1, face: 1 }], ..Set::default() }).unwrap();
        m.add_section(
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
        m.add_load("p_face", Load::Pressure { set: "crack_face".into(), magnitude: 10.0 }).unwrap();
        m.add_load("t_face", Load::Traction { set: "crack_face".into(), vector: [0.0, 10.0, 0.0] }).unwrap();
        let mut s_lin = Step::new("Lin", Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, ..NonlinearStatic::default() }));
        s_lin.loads.insert("p_face".into());
        m.add_step(s_lin, None).unwrap();

        let mut s_nl = Step::new("NL", Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: true, ..NonlinearStatic::default() }));
        s_nl.loads.insert("p_face".into());
        s_nl.loads.insert("t_face".into());
        m.add_step(s_nl, None).unwrap();
        m
    }

    #[test]
    fn from_model_with_tractions_maps_face_load_kinematics() {
        let m = single_hex8_model();
        let ctx_lin = FieldCraftContext::from_model_with_tractions(&m, "Lin", &["p_face"], &[], false).unwrap();
        assert_eq!(ctx_lin.crack_faces[0].kinematics, FaceLoadKinematics::ReferenceDead);

        let ctx_nl = FieldCraftContext::from_model_with_tractions(&m, "NL", &["p_face", "t_face"], &[], false).unwrap();
        assert_eq!(ctx_nl.crack_faces[0].kinematics, FaceLoadKinematics::DeformedFollower);
        assert_eq!(ctx_nl.crack_faces[1].kinematics, FaceLoadKinematics::ReferenceDead);
    }

    #[test]
    fn from_model_with_tractions_rejects_overlapping_sections_allows_same_section_dup() {
        let mut m_dup = single_hex8_model();
        m_dup.add_set("all_dup", Set { elements: vec![1, 1], ..Set::default() }).unwrap();
        m_dup
            .replace_section(
                "solid",
                Section {
                    set: "all_dup".into(),
                    material: "steel".into(),
                    kind: SectionKind::Solid {},
                    formulation: Formulation::default(),
                    reference_point: None,
                },
            )
            .unwrap();
        assert!(FieldCraftContext::from_model_with_tractions(&m_dup, "Lin", &[], &[], false).is_ok());

        let mut m_ov = single_hex8_model();
        m_ov.add_material("aluminum", Material { elastic: Some(Elastic::Isotropic { young: 70_000.0, poisson: 0.33 }), ..Material::default() })
            .unwrap();
        m_ov.add_set("overlap", Set { elements: vec![1], ..Set::default() }).unwrap();
        m_ov.add_section(
            "solid_alt",
            Section {
                set: "overlap".into(),
                material: "aluminum".into(),
                kind: SectionKind::Solid {},
                formulation: Formulation::default(),
                reference_point: None,
            },
        )
        .unwrap();
        let err = FieldCraftContext::from_model_with_tractions(&m_ov, "Lin", &[], &[], false);
        assert!(matches!(
            err,
            Err(FractureError::ModelError(e)) if e.to_string().contains("solid") && e.to_string().contains("solid_alt")
        ));

        let resolved_sets = BTreeMap::from([
            ("all".into(), model::ResolvedSet { elements: vec![1], ..model::ResolvedSet::default() }),
            ("overlap".into(), model::ResolvedSet { elements: vec![1], ..model::ResolvedSet::default() }),
        ]);
        let helper_err = map_elements_to_sections(m_ov.sections(), &resolved_sets);
        assert!(matches!(
            helper_err,
            Err(FractureError::InvalidInput(msg))
                if msg.contains("solid")
                    && msg.contains("steel")
                    && msg.contains("solid_alt")
                    && msg.contains("aluminum")
        ));
    }
}
