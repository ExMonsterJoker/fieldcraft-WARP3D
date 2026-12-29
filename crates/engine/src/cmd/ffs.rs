//! `results.ffs`: crack-front fracture profiles, ring-exclusion diagnostics, API 579 Option 1/2/3
//! Failure Assessment Diagram (FAD) evaluation, and RFC 4180 CSV export.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::ffs::{
    ConstraintConfig, DiagnosticSeverity, FadConfig, FadOption, FadPoint, FfsDiagnostic, FfsReport, FfsRequest, KrSource, LimitingMode, LrInput,
    MAX_DIAGNOSTICS, MethodAPsf, Option2Curve, ReactionComponent, RingExclusion, SecondaryMode, SecondaryOverride, SecondaryPhiConfig,
    SecondaryScaling, SpreadStatus, StationProfile, StationSelection, StressState, TempSource, ToughnessInput, Ucs66Curve, UpperShelfCap,
};
use fieldcraft_io::roots::Access;
use fieldcraft_model::units::Quantity;
use fieldcraft_model::{BoundaryCondition, Load, Model, Procedure, Step, Target};
use serde_json::{Map, Value, json};

use super::results::{Cell, Table, titled};
use crate::schema::ProblemKind;
use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

pub const FFS: CommandSpec = CommandSpec {
    id: "results.ffs",
    label: "Fitness-for-Service (FAD)",
    params: r#"{"step": "Load", "frame": null, "domain_id": "cf_0001", "exclude_inner_rings": "auto", "fad": {"option": "option1", "option2_source": "model_material", "ramberg_alpha": 1.0, "ramberg_n": 5.0, "elastic_step": null, "elastic_load_scale": null, "lr_mode": "reference_stress", "sigma_ref_full": 150.0, "l_r_full": 0.5, "bc_set": "clamp", "reaction_component": "magnitude", "limit_load": 100000.0, "toughness_mode": "k_mat", "k_mat": 100.0, "j_ic": 45.0, "j_ic_plane_strain": true, "kr_source": "auto", "station_mode": "governing", "domain_id": "cf_0001", "sigma_ys": 400.0, "sigma_uts": 550.0, "l_r_max": 1.18, "young": 210000.0, "poisson": 0.3}, "path": "ffs_report.csv"} — evaluate ring-filtered crack-front fracture profiles (J, K_J, K_I, K_II, K_III, T-stress, ring spread, active-step rings), single-station `step_history`, `evaluated_steps`, `step1_is_elastic`, and optional API 579-1 / ASME FFS-1 Option 1, Option 2, or Option 3 Failure Assessment Diagram trajectory and active-frame station verdicts in display units. Optional `path` writes an RFC 4180 CSV report (`trajectory` rows across increments followed by `station` rows at the active frame) in display units. Replies with the FfsReport (plus `path`, `rows`, `columns` when CSV is written)."#,
    form: Some(super::forms::RESULTS_FFS),
    kind: CommandKind::Session,
    requires: &[crate::requirement::Requirement::ResultOrFracture],
    run: run_ffs,
};

const MAX_FRAME_INDEX: usize = 1_000_000_000;
const LOAD_SCALE_REL_TOL: f64 = 1.0e-9; // unit-factors: dimensionless proportionality tolerance
const ZERO_VAL_TOL: f64 = 1.0e-15;
const NORMAL_CMP_TOL: f64 = 1.0e-12; // unit-factors: dimensionless unit-normal comparison tolerance

const ALLOWED_FAD_KEYS: &[&str] = &[
    "option",
    "option2_source",
    "ramberg_alpha",
    "ramberg_n",
    "elastic_step",
    "elastic_load_scale",
    "lr_mode",
    "sigma_ref_full",
    "l_r_full",
    "bc_set",
    "reaction_component",
    "limit_load",
    "toughness_mode",
    "k_mat",
    "j_ic",
    "j_ic_plane_strain",
    "kr_source",
    "station_mode",
    "domain_id",
    "sigma_ys",
    "sigma_uts",
    "l_r_max",
    "young",
    "poisson",
    "ucs_curve",
    "low_sulfur",
    "assessment_temp",
    "cvn",
    "test_temp",
    "cvn_sigma_ys",
    "specimen_width",
    "t_28j",
    "cv_us",
    "t_0",
    "toughness_prob",
    "b_eff",
    "mixed_mode",
    "upper_shelf_cap",
    "constraint",
    "method_a_psf",
    "secondary_override",
    "secondary_phi",
    "temp_source",
    "sigma_ys_curve",
];

pub(super) fn run_ffs(s: &mut Session, p: &Value) -> Result<Value> {
    let Some(obj) = p.as_object() else {
        return Err(EngineError::param("", ProblemKind::NotAnObject));
    };
    if let Some(problem) = crate::schema::problems(super::forms::RESULTS_FFS, p).into_iter().next() {
        return Err(EngineError::Param(problem));
    }

    let requested_step = match obj.get("step") {
        None | Some(Value::Null) => None,
        Some(Value::String(st)) => {
            let trimmed = st.trim();
            if trimmed.is_empty() {
                return Err(EngineError::invalid("step", "step name must not be empty"));
            }
            Some(trimmed.to_string())
        }
        Some(_) => return Err(EngineError::param("step", ProblemKind::NotText)),
    };

    let active_frame = match obj.get("frame") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n <= MAX_FRAME_INDEX)
                .ok_or_else(|| EngineError::param("frame", ProblemKind::NotAWholeNumber { min: 0, max: MAX_FRAME_INDEX as i64 }))?,
        ),
    };

    let domain_id = match obj.get("domain_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(dom)) => {
            let trimmed = dom.trim();
            if trimmed.is_empty() {
                return Err(EngineError::invalid("domain_id", "domain ID must not be empty"));
            }
            Some(trimmed.to_string())
        }
        Some(_) => return Err(EngineError::param("domain_id", ProblemKind::NotText)),
    };

    let ring_exclusion = parse_ring_exclusion(obj.get("exclude_inner_rings"))?;
    let fad = parse_fad_config(obj.get("fad"))?;

    if let Some(top_dom) = domain_id.as_deref()
        && let Some(fad_dom) = obj
            .get("fad")
            .and_then(Value::as_object)
            .and_then(|f| f.get("domain_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        && top_dom != fad_dom
    {
        return Err(EngineError::invalid(
            "domain_id",
            format!("conflicting `domain_id` (`{top_dom}`) and `fad/domain_id` (`{fad_dom}`); specify matching values or omit one"),
        ));
    }

    let csv_path = match obj.get("path") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(EngineError::invalid("path", "enter a CSV file path"));
            }
            Some(trimmed.to_string())
        }
        Some(_) => return Err(EngineError::param("path", ProblemKind::NotText)),
    };

    let step_name = resolve_fracture_step(s, requested_step.as_deref())?;
    let sr = match s.result(&step_name).map(|r| r.kind()) {
        Some(crate::results::Kind::Static(sr)) => sr,
        Some(_) => {
            return Err(EngineError::Params(format!("step `{step_name}` is not a static step with fracture results")));
        }
        None => {
            if s.fracture_history(&step_name).is_some_and(|h| h.has_domains()) {
                return Err(EngineError::Params(format!(
                    "fracture results for step `{step_name}` are current, but static field results are missing; re-solve or import results to run FFS/FAD"
                )));
            }
            if s.fracture_histories.contains_key(&step_name) {
                return Err(EngineError::Params(format!(
                    "the fracture result of step `{step_name}` is stale (the model changed since it was solved); solve it again"
                )));
            }
            return Err(EngineError::Params(format!(
                "no fracture results are stored for step `{step_name}`; solve or import a model with a crack_front first"
            )));
        }
    };
    let Some(fh) = s.fracture_history(&step_name) else {
        if s.fracture_histories.contains_key(&step_name) {
            return Err(EngineError::Params(format!(
                "the fracture result of step `{step_name}` is stale (the model changed since it was solved); solve it again"
            )));
        }
        return Err(EngineError::Params(format!(
            "no fracture results are stored for step `{step_name}`; solve or import a model with a crack_front first"
        )));
    };
    if !fh.has_domains() {
        return Err(EngineError::Params(format!(
            "no fracture results are stored for step `{step_name}`; solve or import a model with a crack_front first"
        )));
    }

    let req = FfsRequest { step: step_name.clone(), ring_exclusion, active_frame, fad, domain_id, step1_is_elastic: fh.step1_is_elastic };

    let mut manual_override_scale: Option<f64> = None;
    let (mut report, all_profiles) = if let Some(fad_cfg) = req.fad.as_ref() {
        if let Some(elastic_name) = fad_cfg.elastic_step.as_deref() {
            if elastic_name == step_name {
                return Err(EngineError::invalid("fad/elastic_step", "`elastic_step` cannot be the same as `step`"));
            }
            let Some(elastic_step_def) = s.model.step(elastic_name) else {
                return Err(EngineError::invalid("fad/elastic_step", format!("elastic reference step `{elastic_name}` does not exist")));
            };
            if !matches!(elastic_step_def.procedure, Procedure::Static {}) {
                return Err(EngineError::invalid(
                    "fad/elastic_step",
                    format!("elastic reference step `{elastic_name}` must be a linear-elastic `static` step"),
                ));
            }
            let Some(epfm_step_def) = s.model.step(&step_name) else {
                return Err(EngineError::invalid("fad/elastic_step", format!("EPFM step `{step_name}` does not exist in model")));
            };
            if s.result(elastic_name).is_none() || s.fracture_history(elastic_name).is_none_or(|h| !h.has_domains()) {
                if s.fracture_history(elastic_name).is_some_and(|h| h.has_domains()) {
                    return Err(EngineError::invalid(
                        "fad/elastic_step",
                        format!("fracture results for elastic step `{elastic_name}` are current, but static field results are missing; re-solve or import results to run FFS/FAD"),
                    ));
                }
                if s.fracture_histories.contains_key(elastic_name) {
                    return Err(EngineError::invalid(
                        "fad/elastic_step",
                        format!("the fracture result of elastic step `{elastic_name}` is stale; solve it again"),
                    ));
                }
                return Err(EngineError::invalid("fad/elastic_step", format!("no fracture results are stored for elastic step `{elastic_name}`")));
            }
            let Some(elastic_fh) = s.fracture_history(elastic_name) else {
                return Err(EngineError::invalid("fad/elastic_step", format!("no fracture results are stored for elastic step `{elastic_name}`")));
            };
            let load_scale = verify_elastic_step_load_scale(&s.model, epfm_step_def, elastic_step_def, fad_cfg.elastic_load_scale)?;
            if fad_cfg.elastic_load_scale.is_some() {
                manual_override_scale = Some(load_scale);
            }
            crate::ffs::evaluate_step_ffs_from_history(&s.model, sr, fh, &req, Some((elastic_fh, load_scale)))
        } else {
            if fad_cfg.elastic_load_scale.is_some() {
                return Err(EngineError::invalid("fad/elastic_load_scale", "`elastic_load_scale` requires `fad/elastic_step`"));
            }
            crate::ffs::evaluate_step_ffs_from_history(&s.model, sr, fh, &req, None)
        }
    } else {
        crate::ffs::evaluate_step_ffs_from_history(&s.model, sr, fh, &req, None)
    }
    .map_err(|e| match e.path {
        Some(path) => EngineError::invalid(path, e.message),
        None => EngineError::Params(e.message),
    })?;

    if let Some(scale) = manual_override_scale
        && report.diagnostics.len() < MAX_DIAGNOSTICS
    {
        report.diagnostics.push(FfsDiagnostic {
            severity: DiagnosticSeverity::Warning,
            code: Cow::Borrowed("ffs.option3_manual_load_scale"),
            message: format!("using manual Option 3 elastic load scale s = {scale} (automatic load proportionality check overridden)"),
        });
    }

    let mut out = serde_json::to_value(&report).map_err(|e| EngineError::Params(format!("failed to serialize FFS report: {e}")))?;

    if let Some(raw_path) = csv_path {
        let checked = s.checked_path(&raw_path, Access::Write)?;
        let display = s.units().clone();
        let table = ffs_csv_table(&report, &all_profiles, &display)?;
        fieldcraft_io::fs::write_output(std::path::Path::new(&checked), table.csv().as_bytes())?;
        out["path"] = json!(checked);
        out["rows"] = json!(table.rows.len());
        out["columns"] = json!(table.header);
    }

    Ok(out)
}

pub(super) fn resolve_fracture_step(s: &Session, requested: Option<&str>) -> Result<String> {
    if let Some(name) = requested {
        if s.fracture_history(name).is_some_and(|h| h.has_domains()) {
            return Ok(name.to_string());
        }
        if s.fracture_histories.contains_key(name) {
            return Err(EngineError::Params(format!(
                "the fracture result of step `{name}` is stale (the model changed since it was solved); solve it again"
            )));
        }
        if s.latest_result(name).is_some() {
            return Err(EngineError::Params(format!(
                "no fracture results are stored for step `{name}`; solve or import a model with a crack_front first"
            )));
        }
        return Err(EngineError::Params(format!(
            "no fracture results are stored for unknown step `{name}`; solve or import a model with a crack_front first"
        )));
    }
    if let Some(v) = &s.results_view
        && s.fracture_history(&v.step).is_some_and(|h| h.has_domains())
        && s.result(&v.step).is_some()
    {
        return Ok(v.step.clone());
    }
    let steps = s.current_fracture_steps();
    match steps.as_slice() {
        [only] => Ok((*only).to_string()),
        [] => {
            if !s.fracture_histories.is_empty() {
                Err(EngineError::Params("fracture results are stale (the model changed since they were solved); solve again".into()))
            } else {
                Err(EngineError::Params("no fracture results are stored; solve or import a model with a crack_front first".into()))
            }
        }
        _ => Err(EngineError::Params("multiple steps have fracture results; specify `step`".into())),
    }
}

pub(super) fn parse_ring_exclusion(v: Option<&Value>) -> Result<RingExclusion> {
    match v {
        None | Some(Value::Null) => Ok(RingExclusion::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(RingExclusion::Auto),
            "0" => Ok(RingExclusion::Count { count: 0 }),
            "1" => Ok(RingExclusion::Count { count: 1 }),
            "2" => Ok(RingExclusion::Count { count: 2 }),
            "3" => Ok(RingExclusion::Count { count: 3 }),
            "4" => Ok(RingExclusion::Count { count: 4 }),
            _ => Err(EngineError::param("exclude_inner_rings", ProblemKind::NotAChoice)),
        },
        Some(_) => Err(EngineError::param("exclude_inner_rings", ProblemKind::NotAChoice)),
    }
}

pub(super) fn opt_str<'a>(obj: &'a Map<String, Value>, key: &str, path: &str) -> Result<Option<&'a str>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(EngineError::param(path, ProblemKind::NotText)),
    }
}

pub(super) fn req_f64(obj: &Map<String, Value>, key: &str, path: &str) -> Result<f64> {
    match obj.get(key) {
        None | Some(Value::Null) => Err(EngineError::param(path, ProblemKind::Required)),
        Some(v) => v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| EngineError::param(path, ProblemKind::NotANumber)),
    }
}

pub(super) fn opt_f64(obj: &Map<String, Value>, key: &str, path: &str) -> Result<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().filter(|x| x.is_finite()).map(Some).ok_or_else(|| EngineError::param(path, ProblemKind::NotANumber)),
    }
}

pub(super) fn check_gt(val: f64, lo: f64, path: &str) -> Result<f64> {
    if val <= lo {
        return Err(EngineError::param(path, ProblemKind::NotAbove(lo)));
    }
    Ok(val)
}

pub(super) fn check_ge(val: f64, lo: f64, path: &str) -> Result<f64> {
    if val < lo {
        return Err(EngineError::param(path, ProblemKind::Below(lo)));
    }
    Ok(val)
}

fn opt_bool(obj: &Map<String, Value>, key: &str, path: &str, default: bool) -> Result<bool> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(EngineError::param(path, ProblemKind::NotABool)),
    }
}

pub(super) fn parse_fad_config(v: Option<&Value>) -> Result<Option<FadConfig>> {
    let Some(val) = v else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let Some(fobj) = val.as_object() else {
        return Err(EngineError::param("fad", ProblemKind::NotAnObject));
    };

    for key in fobj.keys() {
        if !ALLOWED_FAD_KEYS.contains(&key.as_str()) {
            return Err(EngineError::invalid("fad", format!("unknown parameter `{key}` inside `fad`")));
        }
    }

    let option = match opt_str(fobj, "option", "fad/option")? {
        None | Some("option1") => FadOption::Option1,
        Some("option2") => FadOption::Option2,
        Some("option3") => FadOption::Option3,
        Some(_) => return Err(EngineError::param("fad/option", ProblemKind::NotAChoice)),
    };

    let elastic_step = match fobj.get("elastic_step") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(EngineError::invalid("fad/elastic_step", "`elastic_step` must not be empty"));
            }
            Some(trimmed.to_string())
        }
        Some(_) => return Err(EngineError::param("fad/elastic_step", ProblemKind::NotText)),
    };
    let elastic_load_scale =
        opt_f64(fobj, "elastic_load_scale", "fad/elastic_load_scale")?.map(|v| check_gt(v, 0.0, "fad/elastic_load_scale")).transpose()?;

    let option2_source_str = opt_str(fobj, "option2_source", "fad/option2_source")?.unwrap_or("model_material");
    let option2_curve = match option2_source_str {
        "model_material" => {
            if let Some(alpha) = opt_f64(fobj, "ramberg_alpha", "fad/ramberg_alpha")? {
                check_gt(alpha, 0.0, "fad/ramberg_alpha")?;
            }
            if let Some(n) = opt_f64(fobj, "ramberg_n", "fad/ramberg_n")? {
                check_gt(n, 1.0, "fad/ramberg_n")?;
            }
            Option2Curve::ModelMaterial
        }
        "ramberg_osgood" => {
            let alpha = check_gt(req_f64(fobj, "ramberg_alpha", "fad/ramberg_alpha")?, 0.0, "fad/ramberg_alpha")?;
            let n = check_gt(req_f64(fobj, "ramberg_n", "fad/ramberg_n")?, 1.0, "fad/ramberg_n")?;
            Option2Curve::RambergOsgood { alpha, n }
        }
        _ => return Err(EngineError::param("fad/option2_source", ProblemKind::NotAChoice)),
    };

    let lr_mode_str = opt_str(fobj, "lr_mode", "fad/lr_mode")?.unwrap_or("reference_stress");
    let lr_input = match lr_mode_str {
        "reference_stress" => {
            let sigma_ref_full = check_ge(req_f64(fobj, "sigma_ref_full", "fad/sigma_ref_full")?, 0.0, "fad/sigma_ref_full")?;
            LrInput::ReferenceStress { sigma_ref_full }
        }
        "direct_load_ratio" => {
            let l_r_full = check_ge(req_f64(fobj, "l_r_full", "fad/l_r_full")?, 0.0, "fad/l_r_full")?;
            LrInput::DirectLoadRatio { l_r_full }
        }
        "reaction_ratio" => {
            let bc_set = match fobj.get("bc_set") {
                None | Some(Value::Null) => return Err(EngineError::param("fad/bc_set", ProblemKind::Required)),
                Some(Value::String(s)) if s.trim().is_empty() => return Err(EngineError::param("fad/bc_set", ProblemKind::Required)),
                Some(Value::String(s)) => s.trim().to_string(),
                Some(_) => return Err(EngineError::param("fad/bc_set", ProblemKind::NotText)),
            };
            let component = match opt_str(fobj, "reaction_component", "fad/reaction_component")? {
                None | Some("magnitude") => ReactionComponent::Magnitude,
                Some("x") => ReactionComponent::X,
                Some("y") => ReactionComponent::Y,
                Some("z") => ReactionComponent::Z,
                Some(_) => return Err(EngineError::param("fad/reaction_component", ProblemKind::NotAChoice)),
            };
            let limit_load = check_gt(req_f64(fobj, "limit_load", "fad/limit_load")?, 0.0, "fad/limit_load")?;
            LrInput::ReactionRatio { bc_set, component, limit_load }
        }
        _ => return Err(EngineError::param("fad/lr_mode", ProblemKind::NotAChoice)),
    };

    let opt_prob = || -> Result<Option<f64>> {
        match opt_f64(fobj, "toughness_prob", "fad/toughness_prob")? {
            None => Ok(None),
            Some(p) if p <= 0.0 => Err(EngineError::param("fad/toughness_prob", ProblemKind::NotAbove(0.0))),
            Some(p) if p >= 1.0 => Err(EngineError::invalid("fad/toughness_prob", "failure probability must be strictly between 0.0 and 1.0")),
            Some(p) => Ok(Some(p)),
        }
    };
    let opt_b_eff = || -> Result<Option<f64>> { opt_f64(fobj, "b_eff", "fad/b_eff")?.map(|v| check_gt(v, 0.0, "fad/b_eff")).transpose() };

    let temp_source = match opt_str(fobj, "temp_source", "fad/temp_source")? {
        None | Some("scalar") => TempSource::Scalar,
        Some("station_field") => TempSource::StationField,
        Some(_) => return Err(EngineError::param("fad/temp_source", ProblemKind::NotAChoice)),
    };

    let parse_assessment_temp = || -> Result<Option<f64>> {
        let t = opt_f64(fobj, "assessment_temp", "fad/assessment_temp")?.map(|v| check_gt(v, 0.0, "fad/assessment_temp")).transpose()?;
        if temp_source == TempSource::Scalar && t.is_none() {
            return Err(EngineError::param("fad/assessment_temp", ProblemKind::Required));
        }
        Ok(t)
    };

    let toughness_mode_str = opt_str(fobj, "toughness_mode", "fad/toughness_mode")?.unwrap_or("k_mat");
    let toughness = match toughness_mode_str {
        "k_mat" => {
            let value = check_gt(req_f64(fobj, "k_mat", "fad/k_mat")?, 0.0, "fad/k_mat")?;
            ToughnessInput::KMat { value }
        }
        "j_ic" => {
            let value = check_gt(req_f64(fobj, "j_ic", "fad/j_ic")?, 0.0, "fad/j_ic")?;
            let plane_strain = opt_bool(fobj, "j_ic_plane_strain", "fad/j_ic_plane_strain", true)?;
            ToughnessInput::JIc { value, plane_strain }
        }
        "asme_exemption" => {
            let curve = match opt_str(fobj, "ucs_curve", "fad/ucs_curve")?.unwrap_or("b") {
                "a" => Ucs66Curve::A,
                "b" => Ucs66Curve::B,
                "c" => Ucs66Curve::C,
                "d" => Ucs66Curve::D,
                _ => return Err(EngineError::param("fad/ucs_curve", ProblemKind::NotAChoice)),
            };
            let low_sulfur = opt_bool(fobj, "low_sulfur", "fad/low_sulfur", false)?;
            let assessment_temp_k = parse_assessment_temp()?;
            ToughnessInput::AsmeExemption { curve, low_sulfur, assessment_temp_k, prob: opt_prob()?, b_eff_m: opt_b_eff()? }
        }
        "cvn_option_b" => {
            let cvn_j = check_gt(req_f64(fobj, "cvn", "fad/cvn")?, 0.0, "fad/cvn")?;
            let test_temp_k = check_gt(req_f64(fobj, "test_temp", "fad/test_temp")?, 0.0, "fad/test_temp")?;
            let sigma_ys_pa = opt_f64(fobj, "cvn_sigma_ys", "fad/cvn_sigma_ys")?.map(|v| check_gt(v, 0.0, "fad/cvn_sigma_ys")).transpose()?;
            let specimen_width_m =
                opt_f64(fobj, "specimen_width", "fad/specimen_width")?.map(|v| check_gt(v, 0.0, "fad/specimen_width")).transpose()?;
            let assessment_temp_k = parse_assessment_temp()?;
            ToughnessInput::CvnOptionB {
                cvn_j,
                test_temp_k,
                sigma_ys_pa,
                specimen_width_m,
                assessment_temp_k,
                prob: opt_prob()?,
                b_eff_m: opt_b_eff()?,
            }
        }
        "cvn_option_c" => {
            let t_28j_k = check_gt(req_f64(fobj, "t_28j", "fad/t_28j")?, 0.0, "fad/t_28j")?;
            let cv_us_j = opt_f64(fobj, "cv_us", "fad/cv_us")?.map(|v| check_gt(v, 0.0, "fad/cv_us")).transpose()?;
            let assessment_temp_k = parse_assessment_temp()?;
            ToughnessInput::CvnOptionC { t_28j_k, cv_us_j, assessment_temp_k, prob: opt_prob()?, b_eff_m: opt_b_eff()? }
        }
        "master_curve" => {
            let t0_k = check_gt(req_f64(fobj, "t_0", "fad/t_0")?, 0.0, "fad/t_0")?;
            let assessment_temp_k = parse_assessment_temp()?;
            ToughnessInput::MasterCurve { t0_k, assessment_temp_k, prob: opt_prob()?, b_eff_m: opt_b_eff()? }
        }
        _ => return Err(EngineError::param("fad/toughness_mode", ProblemKind::NotAChoice)),
    };

    let kr_source = match opt_str(fobj, "kr_source", "fad/kr_source")? {
        None | Some("auto") => KrSource::Auto,
        Some("elastic_ki") => KrSource::ElasticKi,
        Some("linear_scaled_step1_ki") => KrSource::LinearScaledStep1Ki,
        Some("kj_plane_strain") => KrSource::KjPlaneStrain,
        Some("kj_plane_stress") => KrSource::KjPlaneStress,
        Some("elastic_je") => KrSource::ElasticJe,
        Some(_) => return Err(EngineError::param("fad/kr_source", ProblemKind::NotAChoice)),
    };

    let station_selection = match opt_str(fobj, "station_mode", "fad/station_mode")? {
        None | Some("governing") => StationSelection::Governing,
        Some("domain_id") => {
            let domain_id = match fobj.get("domain_id") {
                None | Some(Value::Null) => return Err(EngineError::param("fad/domain_id", ProblemKind::Required)),
                Some(Value::String(s)) if s.trim().is_empty() => return Err(EngineError::param("fad/domain_id", ProblemKind::Required)),
                Some(Value::String(s)) => s.trim().to_string(),
                Some(_) => return Err(EngineError::param("fad/domain_id", ProblemKind::NotText)),
            };
            StationSelection::DomainId { domain_id }
        }
        Some("annex9i") => StationSelection::Annex9I,
        Some(_) => return Err(EngineError::param("fad/station_mode", ProblemKind::NotAChoice)),
    };

    let sigma_ys = opt_f64(fobj, "sigma_ys", "fad/sigma_ys")?.map(|v| check_gt(v, 0.0, "fad/sigma_ys")).transpose()?;
    let sigma_uts = opt_f64(fobj, "sigma_uts", "fad/sigma_uts")?.map(|v| check_gt(v, 0.0, "fad/sigma_uts")).transpose()?;
    let l_r_max = opt_f64(fobj, "l_r_max", "fad/l_r_max")?.map(|v| check_ge(v, 1.0, "fad/l_r_max")).transpose()?;
    let young = opt_f64(fobj, "young", "fad/young")?.map(|v| check_gt(v, 0.0, "fad/young")).transpose()?;
    let poisson = match opt_f64(fobj, "poisson", "fad/poisson")? {
        None => None,
        Some(nu) if nu <= -1.0 => return Err(EngineError::param("fad/poisson", ProblemKind::NotAbove(-1.0))),
        Some(nu) if nu >= 0.5 => return Err(EngineError::invalid("fad/poisson", "Poisson's ratio must be strictly between -1.0 and 0.5")),
        Some(nu) => Some(nu),
    };

    let mixed_mode = opt_bool(fobj, "mixed_mode", "fad/mixed_mode", false)?;

    let upper_shelf_cap = match fobj.get("upper_shelf_cap") {
        None | Some(Value::Null) => None,
        Some(Value::Object(uobj)) => {
            let kind = opt_str(uobj, "type", "fad/upper_shelf_cap/type")?
                .ok_or_else(|| EngineError::param("fad/upper_shelf_cap/type", ProblemKind::Required))?;
            Some(match kind {
                "fixed" => {
                    let k_max_pa_sqrt_m = check_gt(req_f64(uobj, "k_max", "fad/upper_shelf_cap/k_max")?, 0.0, "fad/upper_shelf_cap/k_max")?;
                    UpperShelfCap::Fixed { k_max_pa_sqrt_m }
                }
                "wallin_j1mm" => {
                    let use_energy_j =
                        check_gt(req_f64(uobj, "use_energy", "fad/upper_shelf_cap/use_energy")?, 0.0, "fad/upper_shelf_cap/use_energy")?;
                    let lower_bound_5pct = opt_bool(uobj, "lower_bound_5pct", "fad/upper_shelf_cap/lower_bound_5pct", true)?;
                    UpperShelfCap::WallinJ1mm { use_energy_j, lower_bound_5pct }
                }
                _ => return Err(EngineError::param("fad/upper_shelf_cap/type", ProblemKind::NotAChoice)),
            })
        }
        Some(_) => return Err(EngineError::param("fad/upper_shelf_cap", ProblemKind::NotAnObject)),
    };

    let constraint = match fobj.get("constraint") {
        None | Some(Value::Null) => None,
        Some(Value::Object(cobj)) => {
            let kind =
                opt_str(cobj, "type", "fad/constraint/type")?.ok_or_else(|| EngineError::param("fad/constraint/type", ProblemKind::Required))?;
            Some(match kind {
                "api579_annex9h" => {
                    let delta_t0_min_k = opt_f64(cobj, "delta_t0_min", "fad/constraint/delta_t0_min")?;
                    ConstraintConfig::Api579Annex9H { delta_t0_min_k }
                }
                _ => return Err(EngineError::param("fad/constraint/type", ProblemKind::NotAChoice)),
            })
        }
        Some(_) => return Err(EngineError::param("fad/constraint", ProblemKind::NotAnObject)),
    };

    let method_a_psf = match fobj.get("method_a_psf") {
        None | Some(Value::Null) => None,
        Some(Value::Object(mobj)) => {
            let psf_p =
                opt_f64(mobj, "psf_p", "fad/method_a_psf/psf_p")?.map(|v| check_ge(v, 1.0, "fad/method_a_psf/psf_p")).transpose()?.unwrap_or(1.0);
            let psf_sr =
                opt_f64(mobj, "psf_sr", "fad/method_a_psf/psf_sr")?.map(|v| check_ge(v, 1.0, "fad/method_a_psf/psf_sr")).transpose()?.unwrap_or(1.0);
            let psf_k =
                opt_f64(mobj, "psf_k", "fad/method_a_psf/psf_k")?.map(|v| check_ge(v, 1.0, "fad/method_a_psf/psf_k")).transpose()?.unwrap_or(1.0);
            Some(MethodAPsf { psf_p, psf_sr, psf_k })
        }
        Some(_) => return Err(EngineError::param("fad/method_a_psf", ProblemKind::NotAnObject)),
    };

    let secondary_override = match fobj.get("secondary_override") {
        None | Some(Value::Null) => None,
        Some(Value::Object(sobj)) => {
            let mode = match opt_str(sobj, "mode", "fad/secondary_override/mode")?.unwrap_or("additive") {
                "additive" => SecondaryMode::Additive,
                "partitioned" => SecondaryMode::Partitioned,
                _ => return Err(EngineError::param("fad/secondary_override/mode", ProblemKind::NotAChoice)),
            };
            let scaling = match opt_str(sobj, "scaling", "fad/secondary_override/scaling")?.unwrap_or("constant") {
                "constant" => SecondaryScaling::Constant,
                "proportional_to_load_factor" => SecondaryScaling::ProportionalToLoadFactor,
                _ => return Err(EngineError::param("fad/secondary_override/scaling", ProblemKind::NotAChoice)),
            };
            let k_i_sr = req_f64(sobj, "k_i_sr", "fad/secondary_override/k_i_sr")?;
            let sigma_ref_sr =
                check_ge(req_f64(sobj, "sigma_ref_sr", "fad/secondary_override/sigma_ref_sr")?, 0.0, "fad/secondary_override/sigma_ref_sr")?;
            let t_11_sr = opt_f64(sobj, "t_11_sr", "fad/secondary_override/t_11_sr")?;
            let flaw_size_m = opt_f64(sobj, "flaw_size", "fad/secondary_override/flaw_size")?
                .map(|v| check_gt(v, 0.0, "fad/secondary_override/flaw_size"))
                .transpose()?;
            let plane_strain = opt_bool(sobj, "plane_strain", "fad/secondary_override/plane_strain", true)?;
            Some(SecondaryOverride { mode, scaling, k_i_sr, sigma_ref_sr, t_11_sr, flaw_size_m, plane_strain })
        }
        Some(_) => return Err(EngineError::param("fad/secondary_override", ProblemKind::NotAnObject)),
    };

    let secondary_phi = match fobj.get("secondary_phi") {
        None | Some(Value::Null) => None,
        Some(Value::Object(sobj)) => {
            for k in sobj.keys() {
                if !matches!(k.as_str(), "flaw_size" | "plane_strain" | "sigma_ref_sr") {
                    return Err(EngineError::invalid(format!("fad/secondary_phi/{k}"), format!("unknown `secondary_phi` field `{k}`")));
                }
            }
            let flaw_size_m =
                opt_f64(sobj, "flaw_size", "fad/secondary_phi/flaw_size")?.map(|v| check_gt(v, 0.0, "fad/secondary_phi/flaw_size")).transpose()?;
            let plane_strain = opt_bool(sobj, "plane_strain", "fad/secondary_phi/plane_strain", true)?;
            let sigma_ref_sr = opt_f64(sobj, "sigma_ref_sr", "fad/secondary_phi/sigma_ref_sr")?
                .map(|v| check_gt(v, 0.0, "fad/secondary_phi/sigma_ref_sr"))
                .transpose()?;
            Some(SecondaryPhiConfig { flaw_size_m, plane_strain, sigma_ref_sr })
        }
        Some(_) => return Err(EngineError::param("fad/secondary_phi", ProblemKind::NotAnObject)),
    };

    let sigma_ys_curve = match fobj.get("sigma_ys_curve") {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => {
            if arr.len() > 256 {
                return Err(EngineError::param("fad/sigma_ys_curve", ProblemKind::TooManyRows { max: 256 }));
            }
            let mut pts = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(pair) = item.as_array() else {
                    return Err(EngineError::param("fad/sigma_ys_curve", ProblemKind::NotAVector { len: 2 }));
                };
                if pair.len() != 2 {
                    return Err(EngineError::invalid("fad/sigma_ys_curve", "each point must be [temperature_k, sigma_ys_pa]"));
                }
                let t = pair[0].as_f64().ok_or_else(|| EngineError::param("fad/sigma_ys_curve", ProblemKind::NotANumber))?;
                let ys = pair[1].as_f64().ok_or_else(|| EngineError::param("fad/sigma_ys_curve", ProblemKind::NotANumber))?;
                pts.push([check_gt(t, 0.0, "fad/sigma_ys_curve")?, check_gt(ys, 0.0, "fad/sigma_ys_curve")?]);
            }
            Some(pts)
        }
        Some(_) => return Err(EngineError::invalid("fad/sigma_ys_curve", "expected an array of [temperature, yield_strength] pairs")),
    };

    let mut fad = FadConfig::new(lr_input, toughness);
    fad.option = option;
    fad.option2_curve = option2_curve;
    fad.elastic_step = elastic_step;
    fad.elastic_load_scale = elastic_load_scale;
    fad.kr_source = kr_source;
    fad.station_selection = station_selection;
    fad.sigma_ys = sigma_ys;
    fad.sigma_uts = sigma_uts;
    fad.l_r_max = l_r_max;
    fad.young = young;
    fad.poisson = poisson;
    fad.mixed_mode = mixed_mode;
    fad.upper_shelf_cap = upper_shelf_cap;
    fad.constraint = constraint;
    fad.method_a_psf = method_a_psf;
    fad.secondary_override = secondary_override;
    fad.secondary_phi = secondary_phi;
    fad.temp_source = temp_source;
    fad.sigma_ys_curve = sigma_ys_curve;
    Ok(Some(fad))
}

fn canonical_sym_normal(n: [f64; 3]) -> [f64; 3] {
    let sign = if n[0].abs() > NORMAL_CMP_TOL {
        n[0].signum()
    } else if n[1].abs() > NORMAL_CMP_TOL {
        n[1].signum()
    } else if n[2].abs() > NORMAL_CMP_TOL {
        n[2].signum()
    } else {
        1.0
    };
    [n[0] * sign, n[1] * sign, n[2] * sign]
}

fn record_scale_ratio(expected_scale: &mut Option<f64>, epfm_val: f64, elastic_val: f64, context: &str) -> Result<()> {
    if !epfm_val.is_finite() || !elastic_val.is_finite() {
        return Err(EngineError::invalid("fad/elastic_step", format!("{context} has non-finite load/displacement value")));
    }
    if elastic_val.abs() <= ZERO_VAL_TOL {
        if epfm_val.abs() <= ZERO_VAL_TOL {
            return Ok(());
        }
        return Err(EngineError::invalid("fad/elastic_step", format!("{context} is zero in elastic step but non-zero in EPFM step")));
    }
    if epfm_val.abs() <= ZERO_VAL_TOL {
        return Err(EngineError::invalid("fad/elastic_step", format!("{context} is non-zero in elastic step but zero in EPFM step")));
    }
    let ratio = epfm_val / elastic_val;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(EngineError::invalid(
            "fad/elastic_step",
            format!("{context} has non-positive scale ratio ({ratio:.4e}) between EPFM and elastic steps"),
        ));
    }
    match *expected_scale {
        None => *expected_scale = Some(ratio),
        Some(s) => {
            let rel = (ratio - s).abs() / s.abs().max(ZERO_VAL_TOL);
            if rel > LOAD_SCALE_REL_TOL {
                return Err(EngineError::invalid(
                    "fad/elastic_step",
                    format!(
                        "{context} scale ratio {ratio:.8e} differs from {s:.8e} (relative diff {rel:.2e} > {LOAD_SCALE_REL_TOL:.1e}); pass `fad/elastic_load_scale` to override"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn verify_elastic_step_load_scale(model: &Model, epfm_step: &Step, elastic_step: &Step, manual_scale: Option<f64>) -> Result<f64> {
    if let Some(s) = manual_scale
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(EngineError::invalid("fad/elastic_load_scale", "`elastic_load_scale` must be a positive finite number"));
    }

    #[derive(Default)]
    struct StepBcSummary<'a> {
        fixed: Vec<&'a Target>,
        symmetry: Vec<(&'a Target, [f64; 3])>,
        zero_disp: Vec<(&'a Target, usize)>,
        nonzero_disp: BTreeMap<(&'a Target, usize), f64>,
        other_count: usize,
    }

    let collect_bcs = |step: &Step| -> Result<StepBcSummary<'_>> {
        let mut out = StepBcSummary::default();
        for bc_name in &step.boundary_conditions {
            let Some(bc) = model.boundary_condition(bc_name) else {
                continue;
            };
            match bc {
                BoundaryCondition::Fixed { target } => out.fixed.push(target),
                BoundaryCondition::Symmetry { target, plane } => {
                    let Some(n) = plane.unit_normal() else {
                        return Err(EngineError::invalid("fad/elastic_step", format!("symmetry BC `{bc_name}` has invalid normal")));
                    };
                    out.symmetry.push((target, canonical_sym_normal(n)));
                }
                BoundaryCondition::Displacement { target, values } => {
                    for (dof, val_opt) in values.iter().take(3).enumerate() {
                        if let Some(val) = *val_opt {
                            if val.abs() <= ZERO_VAL_TOL {
                                out.zero_disp.push((target, dof));
                            } else {
                                out.nonzero_disp.insert((target, dof), val);
                            }
                        }
                    }
                }
                _ => out.other_count += 1,
            }
        }
        out.fixed.sort();
        out.fixed.dedup();
        out.zero_disp.sort();
        out.zero_disp.dedup();
        out.symmetry.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1[0].total_cmp(&b.1[0])));
        Ok(out)
    };

    let ep_bcs = collect_bcs(epfm_step)?;
    let el_bcs = collect_bcs(elastic_step)?;

    if ep_bcs.fixed != el_bcs.fixed || ep_bcs.zero_disp != el_bcs.zero_disp || ep_bcs.other_count != el_bcs.other_count {
        return Err(EngineError::invalid(
            "fad/elastic_step",
            format!("boundary conditions on `{}` and `{}` do not match structurally", epfm_step.name, elastic_step.name),
        ));
    }
    if ep_bcs.symmetry.len() != el_bcs.symmetry.len()
        || ep_bcs.symmetry.iter().zip(el_bcs.symmetry.iter()).any(|((t1, n1), (t2, n2))| {
            t1 != t2 || (0..3).any(|i| (n1.get(i).copied().unwrap_or(0.0) - n2.get(i).copied().unwrap_or(0.0)).abs() > NORMAL_CMP_TOL)
        })
    {
        return Err(EngineError::invalid(
            "fad/elastic_step",
            format!("symmetry boundary conditions on `{}` and `{}` do not match structurally", epfm_step.name, elastic_step.name),
        ));
    }

    if let Some(s) = manual_scale {
        return Ok(s);
    }

    let mut scale: Option<f64> = None;

    if ep_bcs.nonzero_disp.len() != el_bcs.nonzero_disp.len() {
        return Err(EngineError::invalid(
            "fad/elastic_step",
            format!("non-zero prescribed displacements on `{}` and `{}` do not match 1:1", epfm_step.name, elastic_step.name),
        ));
    }
    for ((k, ep_v), (ek, el_v)) in ep_bcs.nonzero_disp.iter().zip(el_bcs.nonzero_disp.iter()) {
        if k != ek {
            return Err(EngineError::invalid(
                "fad/elastic_step",
                format!("non-zero prescribed displacement targets on `{}` and `{}` do not match", epfm_step.name, elastic_step.name),
            ));
        }
        record_scale_ratio(&mut scale, *ep_v, *el_v, "prescribed displacement")?;
    }

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum LoadKey {
        Force(Target, u8),
        Moment(Target, u8),
        Traction(String),
        Pressure(String),
        BodyForce(String),
        Gravity(Option<String>),
    }

    let dist_tag = |d: fieldcraft_model::Distribution| -> u8 {
        match d {
            fieldcraft_model::Distribution::Total => 0,
            fieldcraft_model::Distribution::PerNode => 1,
        }
    };

    let collect_loads = |step: &Step| -> Result<BTreeMap<LoadKey, Vec<[f64; 3]>>> {
        let mut map: BTreeMap<LoadKey, Vec<[f64; 3]>> = BTreeMap::new();
        for load_name in &step.loads {
            let Some(load) = model.load(load_name) else {
                continue;
            };
            let (key, vec) = match load {
                Load::Force { target, vector, distribution } => (LoadKey::Force(target.clone(), dist_tag(*distribution)), *vector),
                Load::Moment { target, vector, distribution } => (LoadKey::Moment(target.clone(), dist_tag(*distribution)), *vector),
                Load::Traction { set, vector } => (LoadKey::Traction(set.clone()), *vector),
                Load::Pressure { set, magnitude } => (LoadKey::Pressure(set.clone()), [*magnitude, 0.0, 0.0]),
                Load::BodyForce { set, vector } => (LoadKey::BodyForce(set.clone()), *vector),
                Load::Gravity { acceleration, set } => (LoadKey::Gravity(set.clone()), *acceleration),
                _ => {
                    return Err(EngineError::invalid(
                        "fad/elastic_step",
                        format!("load `{load_name}` is not supported for automatic Option 3 load-scale verification"),
                    ));
                }
            };
            map.entry(key).or_default().push(vec);
        }
        for vecs in map.values_mut() {
            vecs.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])).then_with(|| a[2].total_cmp(&b[2])));
        }
        Ok(map)
    };

    let ep_loads = collect_loads(epfm_step)?;
    let el_loads = collect_loads(elastic_step)?;

    if ep_loads.len() != el_loads.len() {
        return Err(EngineError::invalid("fad/elastic_step", format!("loads on `{}` and `{}` do not match 1:1", epfm_step.name, elastic_step.name)));
    }

    for ((ep_k, ep_vecs), (el_k, el_vecs)) in ep_loads.iter().zip(el_loads.iter()) {
        if ep_k != el_k || ep_vecs.len() != el_vecs.len() {
            return Err(EngineError::invalid(
                "fad/elastic_step",
                format!("loads on `{}` and `{}` do not match 1:1", epfm_step.name, elastic_step.name),
            ));
        }
        for (ep_v, el_v) in ep_vecs.iter().zip(el_vecs.iter()) {
            let ep_nonzero = ep_v.iter().any(|c| c.abs() > ZERO_VAL_TOL);
            let el_nonzero = el_v.iter().any(|c| c.abs() > ZERO_VAL_TOL);
            if !ep_nonzero && !el_nonzero {
                return Err(EngineError::invalid("fad/elastic_step", "zero-magnitude load pairs cannot establish an Option 3 load scale"));
            }
            for i in 0..3 {
                record_scale_ratio(&mut scale, ep_v[i], el_v[i], "load")?;
            }
        }
    }

    scale.ok_or_else(|| {
        EngineError::invalid(
            "fad/elastic_step",
            format!(
                "could not determine positive load scale between `{}` and `{}`; add proportional loads/displacements or pass `fad/elastic_load_scale`",
                epfm_step.name, elastic_step.name
            ),
        )
    })
}

fn spread_status_str(s: SpreadStatus) -> &'static str {
    match s {
        SpreadStatus::Good => "good",
        SpreadStatus::Caution => "caution",
        SpreadStatus::Poor => "poor",
        SpreadStatus::Unverified => "unverified",
    }
}

pub(super) fn limiting_mode_str(m: LimitingMode) -> &'static str {
    match m {
        LimitingMode::Unloaded => "unloaded",
        LimitingMode::Fracture => "fracture",
        LimitingMode::ElasticPlastic => "elastic_plastic",
        LimitingMode::PlasticCollapse => "plastic_collapse",
    }
}

fn ffs_csv_table(report: &FfsReport, all_profiles: &[StationProfile], display: &fieldcraft_model::DisplaySystem) -> Result<Table> {
    let len_unit = display.symbol(Quantity::Length);
    let j_unit = display.symbol(Quantity::ForcePerLength);
    let p_unit = display.symbol(Quantity::Pressure);
    let dt_unit = display.symbol(Quantity::TemperatureDifference);
    let (k_scale, k_unit) = crate::units::stress_sqrt_length_scale(crate::units::si(), display);
    let k_mat_uncapped_cell = report.fad.as_ref().and_then(|f| f.k_mat_uncapped).map_or(Cell::Empty, |v| {
        let scaled = v * k_scale;
        if scaled.is_finite() { Cell::Number(scaled) } else { Cell::Empty }
    });

    let header = vec![
        "record_type".to_string(),
        "step".to_string(),
        "increment".to_string(),
        "warp_step".to_string(),
        "load_factor".to_string(),
        "domain_id".to_string(),
        "front_nodes".to_string(),
        "focus_node".to_string(),
        titled("s_length", Some(len_unit)),
        "s_norm".to_string(),
        "kept_rings".to_string(),
        "total_rings".to_string(),
        titled("j_mean", Some(j_unit)),
        titled("j_min", Some(j_unit)),
        titled("j_max", Some(j_unit)),
        "ring_spread".to_string(),
        "spread_status".to_string(),
        titled("k_i_mean", Some(&k_unit)),
        titled("k_j_plane_strain", Some(&k_unit)),
        titled("k_j_plane_stress", Some(&k_unit)),
        titled("t_11_mean", Some(p_unit)),
        "l_r".to_string(),
        "k_r".to_string(),
        "k_r_allow".to_string(),
        titled("k_eff", Some(&k_unit)),
        "reserve_factor".to_string(),
        "safety_margin".to_string(),
        "acceptable".to_string(),
        "limiting_mode".to_string(),
        "epfm_k_j_ratio".to_string(),
        "epfm_j_ratio".to_string(),
        "k_r_elastic".to_string(),
        "k_r_epfm".to_string(),
        "f_opt3".to_string(),
        "interaction_stress_state".to_string(),
        titled("k_ii_mean", Some(&k_unit)),
        titled("k_iii_mean", Some(&k_unit)),
        titled("t_33_mean", Some(p_unit)),
        titled("k_mat_uncapped", Some(&k_unit)),
        titled("delta_t0", Some(dt_unit)),
        "phi_factor".to_string(),
        "k_r_primary".to_string(),
        "k_r_secondary".to_string(),
        titled("assessment_temp", Some(display.symbol(Quantity::Temperature))),
        titled("k_mat", Some(&k_unit)),
        titled("sigma_ys", Some(p_unit)),
    ];

    let express = |q: Quantity, v: f64| -> Result<Cell> {
        if !v.is_finite() {
            return Ok(Cell::Empty);
        }
        let shown = display.express(q, v).map_err(|e| EngineError::Params(format!("unit conversion error: {e}")))?;
        Ok(if shown.is_finite() { Cell::Number(shown) } else { Cell::Empty })
    };
    let opt_express = |q: Quantity, v: Option<f64>| -> Result<Cell> {
        match v {
            Some(x) => express(q, x),
            None => Ok(Cell::Empty),
        }
    };
    let opt_num = |v: Option<f64>| -> Cell {
        match v {
            Some(x) if x.is_finite() => Cell::Number(x),
            _ => Cell::Empty,
        }
    };
    let req_num = |v: f64| -> Cell { if v.is_finite() { Cell::Number(v) } else { Cell::Empty } };
    let opt_k = |v: Option<f64>| -> Cell {
        match v.map(|x| x * k_scale) {
            Some(x) if x.is_finite() => Cell::Number(x),
            _ => Cell::Empty,
        }
    };

    let push_row = |rows: &mut Vec<Vec<Cell>>,
                    record_type: &str,
                    increment: usize,
                    warp_step: usize,
                    load_factor: f64,
                    domain_id: &str,
                    prof: Option<&StationProfile>,
                    pt: Option<&FadPoint>|
     -> Result<()> {
        let front_nodes = prof
            .map(|pr| pr.front_nodes.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))
            .filter(|s| !s.is_empty())
            .map_or(Cell::Empty, Cell::Text);
        let focus_node = prof.and_then(|pr| pr.focus_node).map_or(Cell::Empty, |n| Cell::Number(f64::from(n)));
        let s_length = prof.map_or(Ok(Cell::Empty), |pr| opt_express(Quantity::Length, pr.s_length))?;
        let s_norm = prof.map_or(Cell::Empty, |pr| req_num(pr.s_norm));
        let kept_rings = prof.map_or(Cell::Empty, |pr| Cell::Number(pr.kept_rings as f64));
        let total_rings = prof.map_or(Cell::Empty, |pr| Cell::Number(pr.total_rings as f64));
        let j_mean = prof.map_or(Ok(Cell::Empty), |pr| express(Quantity::ForcePerLength, pr.j_mean))?;
        let j_min = prof.map_or(Ok(Cell::Empty), |pr| express(Quantity::ForcePerLength, pr.j_min))?;
        let j_max = prof.map_or(Ok(Cell::Empty), |pr| express(Quantity::ForcePerLength, pr.j_max))?;
        let ring_spread = prof.map_or(Cell::Empty, |pr| opt_num(pr.ring_spread));
        let spread_status = prof.map_or(Cell::Empty, |pr| Cell::Text(spread_status_str(pr.spread_status).to_string()));
        let k_i_mean = prof.map_or(Cell::Empty, |pr| opt_k(pr.k_i_mean));
        let k_j_strain = prof.map_or(Cell::Empty, |pr| opt_k(pr.k_j_plane_strain));
        let k_j_stress = prof.map_or(Cell::Empty, |pr| opt_k(pr.k_j_plane_stress));
        let t_11_mean = prof.map_or(Ok(Cell::Empty), |pr| opt_express(Quantity::Pressure, pr.t_11_mean))?;
        let stress_state = prof.and_then(|pr| pr.interaction_stress_state).map_or(Cell::Empty, |st| {
            Cell::Text(
                match st {
                    StressState::PlaneStrain => "plane_strain",
                    StressState::PlaneStress => "plane_stress",
                }
                .to_string(),
            )
        });
        let k_ii_mean = prof.map_or(Cell::Empty, |pr| opt_k(pr.k_ii_mean));
        let k_iii_mean = prof.map_or(Cell::Empty, |pr| opt_k(pr.k_iii_mean));
        let t_33_mean = prof.map_or(Ok(Cell::Empty), |pr| opt_express(Quantity::Pressure, pr.t_33_mean))?;

        let (
            l_r,
            k_r,
            k_r_allow,
            k_eff,
            rf,
            margin,
            acceptable,
            limiting_mode,
            epfm_kj,
            epfm_j,
            k_r_el,
            k_r_ep,
            f_opt3,
            delta_t0,
            phi_factor,
            k_r_primary,
            k_r_secondary,
            assessment_temp,
            k_mat_col,
            sigma_ys_col,
        ) = if let Some(fp) = pt {
            (
                req_num(fp.l_r),
                req_num(fp.k_r),
                req_num(fp.k_r_allow),
                opt_k(fp.k_eff),
                opt_num(fp.reserve_factor),
                opt_num(fp.safety_margin),
                Cell::Text(fp.acceptable.to_string()),
                Cell::Text(limiting_mode_str(fp.limiting_mode).to_string()),
                opt_num(fp.epfm_k_j_ratio),
                opt_num(fp.epfm_j_ratio),
                opt_num(fp.k_r_elastic),
                opt_num(fp.k_r_epfm),
                opt_num(fp.f_opt3),
                opt_express(Quantity::TemperatureDifference, fp.delta_t0_k)?,
                opt_num(fp.phi_factor),
                opt_num(fp.k_r_primary),
                opt_num(fp.k_r_secondary),
                opt_express(Quantity::Temperature, fp.assessment_temp_k)?,
                opt_k(fp.k_mat),
                opt_express(Quantity::Pressure, fp.sigma_ys)?,
            )
        } else {
            (
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
                Cell::Empty,
            )
        };

        rows.push(vec![
            Cell::Text(record_type.to_string()),
            Cell::Text(report.step.clone()),
            Cell::Number(increment as f64),
            Cell::Number(warp_step as f64),
            req_num(load_factor),
            Cell::Text(domain_id.to_string()),
            front_nodes,
            focus_node,
            s_length,
            s_norm,
            kept_rings,
            total_rings,
            j_mean,
            j_min,
            j_max,
            ring_spread,
            spread_status,
            k_i_mean,
            k_j_strain,
            k_j_stress,
            t_11_mean,
            l_r,
            k_r,
            k_r_allow,
            k_eff,
            rf,
            margin,
            acceptable,
            limiting_mode,
            epfm_kj,
            epfm_j,
            k_r_el,
            k_r_ep,
            f_opt3,
            stress_state,
            k_ii_mean,
            k_iii_mean,
            t_33_mean,
            k_mat_uncapped_cell.clone(),
            delta_t0,
            phi_factor,
            k_r_primary,
            k_r_secondary,
            assessment_temp,
            k_mat_col,
            sigma_ys_col,
        ]);
        Ok(())
    };

    let mut profile_by_key: BTreeMap<(usize, &str), &StationProfile> = BTreeMap::new();
    for p in all_profiles {
        profile_by_key.insert((p.increment, p.domain_id.as_str()), p);
    }

    let trajectory_len = report.fad.as_ref().map_or(0, |f| f.trajectory.len());
    let mut rows = Vec::with_capacity(trajectory_len + report.active_profiles.len());

    if let Some(fad) = &report.fad {
        for pt in &fad.trajectory {
            let prof = profile_by_key.get(&(pt.step_number, pt.domain_id.as_str())).copied();
            push_row(&mut rows, "trajectory", pt.increment, pt.step_number, pt.load_factor, &pt.domain_id, prof, Some(pt))?;
        }
        let station_pts: BTreeMap<&str, &FadPoint> = fad.active_stations.iter().map(|pt| (pt.domain_id.as_str(), pt)).collect();
        for prof in &report.active_profiles {
            let pt = station_pts.get(prof.domain_id.as_str()).copied();
            let inc =
                pt.map_or_else(|| if report.is_nonlinear { report.active_frame.unwrap_or(report.active_warp_step) } else { 1 }, |p| p.increment);
            let lf = pt.map_or(report.active_load_factor, |p| p.load_factor);
            push_row(&mut rows, "station", inc, prof.increment, lf, &prof.domain_id, Some(prof), pt)?;
        }
    } else {
        let default_inc = if report.is_nonlinear { report.active_frame.unwrap_or(report.active_warp_step) } else { 1 };
        for prof in &report.active_profiles {
            push_row(&mut rows, "station", default_inc, prof.increment, report.active_load_factor, &prof.domain_id, Some(prof), None)?;
        }
    }

    Ok(Table { header, rows })
}

#[cfg(test)]
pub(super) mod tests {
    use crate::ffs::{DomainIntegralResult, RingIntegral};
    use fieldcraft_model::units::{DisplaySystem, Preset, Quantity};
    use fieldcraft_solver::{StaticResult, nonlinear};
    use serde_json::json;

    use crate::ffs::{RingExclusion, material_defaults, reaction_bc_sets, summarize_fracture_spread};
    use crate::schema::{field_at, prefill};
    use crate::units::stress_sqrt_length_scale;
    use crate::{EngineError, Session, StepResult};

    pub(in crate::cmd) fn seeded_fracture_session(nonlinear_steps: bool) -> Session {
        let mut s = Session::default();
        s.run_script(&json!([
            {"command": "model.units", "params": {"system": "m-kg-s-N-Pa"}},
            {"command": "mesh.node.add", "params": {"label": 1, "xyz": [0.0, 0.0, 0.0]}},
            {"command": "mesh.node.add", "params": {"label": 2, "xyz": [0.1, 0.0, 0.0]}},
            {"command": "mesh.node.add", "params": {"label": 3, "xyz": [0.1, 0.1, 0.0]}},
            {"command": "mesh.node.add", "params": {"label": 4, "xyz": [0.0, 0.1, 0.0]}},
            {"command": "mesh.node.add", "params": {"label": 5, "xyz": [0.0, 0.0, 0.1]}},
            {"command": "mesh.node.add", "params": {"label": 6, "xyz": [0.1, 0.0, 0.1]}},
            {"command": "mesh.node.add", "params": {"label": 7, "xyz": [0.1, 0.1, 0.1]}},
            {"command": "mesh.node.add", "params": {"label": 8, "xyz": [0.0, 0.1, 0.1]}},
            {"command": "mesh.element.add", "params": {"label": 1, "kind": "hex8", "nodes": [1, 2, 3, 4, 5, 6, 7, 8]}},
            {"command": "model.set.create", "params": {"name": "all", "elements": [1]}},
            {"command": "model.set.create", "params": {"name": "clamp", "nodes": [1, 2, 3, 4]}},
            {"command": "model.set.create", "params": {"name": "load_face", "nodes": [5, 6, 7, 8]}},
            {"command": "model.set.create", "params": {"name": "front", "nodes": [1, 2]}},
            {"command": "model.material.create", "params": {"name": "Steel", "elastic": {"type": "isotropic", "young": 200.0e9, "poisson": 0.3}}},
            {"command": "model.material.plasticity", "params": {"name": "Steel", "plastic": {"type": "bilinear", "yield_stress": 400.0e6, "hardening_modulus": 2.0e9, "hardening": "isotropic"}}},
            {"command": "model.section.create", "params": {"name": "solid", "set": "all", "material": "Steel", "kind": {"type": "solid"}}},
            {"command": "model.boundary_condition.create", "params": {"name": "fix", "type": "fixed", "target": {"set": "clamp"}}},
            {"command": "model.load.create", "params": {"name": "pull", "type": "force", "target": {"set": "load_face"}, "vector": [0.0, 0.0, 100.0e3]}},
            {"command": "model.step.create", "params": {"name": "Load", "procedure": if nonlinear_steps { json!({"type": "nonlinear_static", "nonlinear_geometry": false, "max_increments": 2}) } else { json!({"type": "static"}) }, "boundary_conditions": ["fix"], "loads": ["pull"]}}
        ]))
        .unwrap();

        let nodes = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut sr = StaticResult {
            step: "Load".into(),
            nodes,
            displacement: vec![[0.0; 3]; 8],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0, 0.0, -25.0e3]; 4].into_iter().chain(vec![[0.0; 3]; 4]).collect(),
            reaction_moment: vec![],
            stress: vec![],
            von_mises: vec![],
            elements: vec![],
            shells: vec![],
            beams: vec![],
            reference_points: vec![],
            applied_total: [0.0, 0.0, 100.0e3],
            reaction_total: [0.0, 0.0, -100.0e3],
            stats: Default::default(),
            warnings: vec![],
            temperature: None,
            nonlinear: None,
            contacts: vec![],
            thermal_state: None,
            plastic_strain: Vec::new(),
            table_ranges: vec![],
        };

        let mut domains = Vec::new();
        let make_dom = |domain_id: &str, step: usize, node: u32, j_base: f64, k_base: f64| DomainIntegralResult {
            domain_id: domain_id.into(),
            step,
            front_nodes: vec![node],
            s_position: None,
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            advance: [0.0, 0.0, 1.0],
            area_aq: 1.0e-4,
            rings: vec![
                RingIntegral {
                    ring: 1,
                    j: j_base * 0.85,
                    k_i: Some(k_base * 0.85),
                    k_ii: Some(k_base * 0.085),
                    k_iii: Some(k_base * 0.0425),
                    t_11: Some(-10.0e6),
                    t_33: Some(-3.0e6),
                },
                RingIntegral {
                    ring: 2,
                    j: j_base,
                    k_i: Some(k_base),
                    k_ii: Some(k_base * 0.1),
                    k_iii: Some(k_base * 0.05),
                    t_11: Some(-12.0e6),
                    t_33: Some(-4.0e6),
                },
                RingIntegral {
                    ring: 3,
                    j: j_base * 1.02,
                    k_i: Some(k_base * 1.02),
                    k_ii: Some(k_base * 0.102),
                    k_iii: Some(k_base * 0.051),
                    t_11: Some(-12.2e6),
                    t_33: Some(-4.1e6),
                },
            ],
            j_mean: j_base,
            j_min: j_base * 0.85,
            j_max: j_base * 1.02,
            ring_spread: Some(0.17),
            j_total: None,
            k_j_plane_strain: Some(k_base * 1.02),
            k_j_plane_stress: Some(k_base),
            k_i_mean: Some(k_base),
            k_ii_mean: Some(k_base * 0.1),
            k_iii_mean: Some(k_base * 0.05),
            t_11_mean: Some(-12.0e6),
            t_33_mean: Some(-4.0e6),
            interaction_stress_state: Some(fracture_engine::InteractionStressState::PlaneStrain),
        };

        let step_numbers = if nonlinear_steps {
            let f0 = nonlinear::Frame {
                load_factor: 0.0,
                displacement: vec![[0.0; 3]; 8],
                reaction: vec![],
                reference_points: vec![],
                stress: vec![],
                contacts: vec![],
                plastic_strain: vec![],
                element_plastic_strain: vec![],
            };
            let f1 = nonlinear::Frame {
                load_factor: 0.5,
                displacement: vec![[0.0; 3]; 8],
                reaction: vec![(0, [0.0, 0.0, -12.5e3]), (1, [0.0, 0.0, -12.5e3]), (2, [0.0, 0.0, -12.5e3]), (3, [0.0, 0.0, -12.5e3])],
                reference_points: vec![],
                stress: vec![],
                contacts: vec![],
                plastic_strain: vec![],
                element_plastic_strain: vec![],
            };
            let f2 = nonlinear::Frame {
                load_factor: 1.0,
                displacement: vec![[0.0; 3]; 8],
                reaction: vec![(0, [0.0, 0.0, -25.0e3]), (1, [0.0, 0.0, -25.0e3]), (2, [0.0, 0.0, -25.0e3]), (3, [0.0, 0.0, -25.0e3])],
                reference_points: vec![],
                stress: vec![],
                contacts: vec![],
                plastic_strain: vec![],
                element_plastic_strain: vec![],
            };
            sr.nonlinear = Some(nonlinear::History {
                step0: None,
                frames: vec![f0, f1, f2],
                end_state: Default::default(),
                increments: vec![
                    nonlinear::Increment {
                        number: 1,
                        load_factor: 0.5,
                        size: 0.5,
                        iterations: vec![],
                        converged: true,
                        cutback: None,
                        negative_pivots: 0,
                        augmentations: 0,
                    },
                    nonlinear::Increment {
                        number: 2,
                        load_factor: 1.0,
                        size: 0.5,
                        iterations: vec![],
                        converged: true,
                        cutback: None,
                        negative_pivots: 0,
                        augmentations: 0,
                    },
                ],
                iterations: 5,
                critical_points: vec![],
            });
            domains.push(make_dom("cf_0001", 1, 1, 5_000.0, 30.0e6));
            domains.push(make_dom("cf_0002", 1, 2, 6_000.0, 35.0e6));
            domains.push(make_dom("cf_0001", 2, 1, 15_000.0, 50.0e6));
            domains.push(make_dom("cf_0002", 2, 2, 22_000.0, 62.0e6));
            vec![1, 2]
        } else {
            domains.push(make_dom("cf_0001", 1, 1, 15_000.0, 50.0e6));
            domains.push(make_dom("cf_0002", 1, 2, 22_000.0, 62.0e6));
            vec![1]
        };

        s.store_result(StepResult::Implicit(fieldcraft_solver::StepResult::Static(sr)));
        let definition = fieldcraft_io::results::definition_hash(&s.model, "Load", &s.sources);
        let crack_set = s.crack_set_entry(Some("front"));
        let hist = crate::native_fracture::normalize_warp3d_fracture_history(
            "Load",
            s.result("Load")
                .and_then(|r| match r.kind() {
                    crate::results::Kind::Static(sr) => Some(sr),
                    _ => None,
                })
                .unwrap(),
            &domains,
            &step_numbers,
            false,
            Some(true),
            definition,
            crack_set,
        )
        .unwrap();
        s.store_fracture_history(hist);
        s
    }

    #[test]
    fn results_ffs_hostile_params_resolve_via_field_at() {
        let mut s = seeded_fracture_session(false);
        let form = crate::cmd::forms::RESULTS_FFS;
        let base = prefill(form, &json!({}));
        let hostile = [json!("x"), json!(-1), json!(0), json!(0.5), json!(1e300), json!([]), json!({}), json!(null), json!(true)];

        let mut checked_param_errors = 0usize;
        let mut check_call = |payload: serde_json::Value| {
            if let Err(EngineError::Param(e)) = s.execute("results.ffs", &payload) {
                checked_param_errors += 1;
                assert!(e.field.is_some(), "missing field handle for `{}` on {payload}", e.path);
                assert!(field_at(form, &e.path).is_some(), "path `{}` not found by field_at for {payload}", e.path);
            }
        };

        // Top-level non-path fields.
        for key in ["step", "frame", "domain_id", "exclude_inner_rings", "fad"] {
            for v in &hostile {
                let mut p = base.clone();
                p[key] = v.clone();
                check_call(p);
            }
        }
        check_call(json!({"step": ""}));
        check_call(json!({"domain_id": ""}));
        check_call(json!({"path": ""}));
        check_call(json!({"domain_id": "cf_missing"}));
        check_call(json!({
            "domain_id": "cf_0001",
            "fad": {
                "lr_mode": "direct_load_ratio",
                "l_r_full": 0.5,
                "toughness_mode": "k_mat",
                "k_mat": 100.0e6,
                "station_mode": "domain_id",
                "domain_id": "cf_0002"
            }
        }));

        // All nested `fad/*` subfields.
        let valid_fad = json!({
            "option": "option2",
            "option2_source": "ramberg_osgood",
            "ramberg_alpha": 1.0,
            "ramberg_n": 5.0,
            "lr_mode": "reference_stress",
            "sigma_ref_full": 150.0e6,
            "toughness_mode": "k_mat",
            "k_mat": 100.0e6,
            "kr_source": "auto",
            "station_mode": "governing",
            "sigma_ys": 400.0e6,
            "sigma_uts": 550.0e6,
            "l_r_max": 1.18,
            "young": 200.0e9,
            "poisson": 0.3
        });
        let nested_keys = [
            "option",
            "option2_source",
            "ramberg_alpha",
            "ramberg_n",
            "elastic_step",
            "elastic_load_scale",
            "lr_mode",
            "sigma_ref_full",
            "l_r_full",
            "bc_set",
            "reaction_component",
            "limit_load",
            "toughness_mode",
            "k_mat",
            "j_ic",
            "j_ic_plane_strain",
            "kr_source",
            "station_mode",
            "domain_id",
            "sigma_ys",
            "sigma_uts",
            "l_r_max",
            "young",
            "poisson",
            "temp_source",
            "sigma_ys_curve",
            "unknown_key",
        ];
        for key in nested_keys {
            for v in &hostile {
                let mut fad = valid_fad.clone();
                fad[key] = v.clone();
                check_call(json!({"fad": fad}));
            }
        }
        // Cross-field missing/invalid subfields must attribute to exact `fad/<subkey>`.
        for (fad, expected_path) in [
            (json!({"lr_mode": "direct_load_ratio", "toughness_mode": "k_mat", "k_mat": 100.0e6}), "fad/l_r_full"),
            (json!({"lr_mode": "reaction_ratio", "limit_load": 100.0e3, "toughness_mode": "k_mat", "k_mat": 100.0e6}), "fad/bc_set"),
            (json!({"lr_mode": "reaction_ratio", "bc_set": "clamp", "toughness_mode": "k_mat", "k_mat": 100.0e6}), "fad/limit_load"),
            (json!({"lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "j_ic"}), "fad/j_ic"),
            (
                json!({"option": "option2", "option2_source": "ramberg_osgood", "lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6}),
                "fad/ramberg_alpha",
            ),
            (
                json!({"lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6, "station_mode": "domain_id"}),
                "fad/domain_id",
            ),
            (json!({"lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6, "poisson": 0.5}), "fad/poisson"),
            (
                json!({"lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6, "sigma_ys": 500.0e6, "sigma_uts": 400.0e6}),
                "fad/sigma_uts",
            ),
            (
                json!({"option": "option3", "elastic_load_scale": 2.0, "lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6}),
                "fad/elastic_load_scale",
            ),
            (
                json!({"option": "option3", "elastic_step": "Load", "lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6}),
                "fad/elastic_step",
            ),
            (
                json!({"option": "option3", "kr_source": "kj_plane_strain", "lr_mode": "direct_load_ratio", "l_r_full": 0.5, "toughness_mode": "k_mat", "k_mat": 100.0e6}),
                "fad/kr_source",
            ),
        ] {
            let err = s.execute("results.ffs", &json!({"fad": fad})).unwrap_err();
            assert!(matches!(err, EngineError::Param(ref p) if p.path == expected_path), "expected `{expected_path}`, got {err:?}");
            checked_param_errors += 1;
        }
        assert!(checked_param_errors > 100);
    }

    #[test]
    fn results_ffs_json_unit_conversion_and_csv_export_across_presets() {
        let mut s = seeded_fracture_session(true);
        let dir = std::env::temp_dir().join(format!("fieldcraft-ffs-cmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for preset in Preset::ALL {
            let sys_name = preset.label();
            s.execute("model.units", &json!({"system": sys_name})).unwrap();
            let display = DisplaySystem::new(preset);
            let si = DisplaySystem::new(Preset::MKgS);
            let (k_scale, k_unit) = stress_sqrt_length_scale(&si, &display);

            let csv_path = dir.join(format!("ffs_{sys_name}.csv"));
            let k_mat_display = 100.0e6 * k_scale;
            let limit_load_display = display.express(Quantity::Force, 200.0e3).unwrap();

            let reply = s
                .execute(
                    "results.ffs",
                    &json!({
                        "step": "Load",
                        "exclude_inner_rings": "auto",
                        "fad": {
                            "option": "option2",
                            "option2_source": "model_material",
                            "lr_mode": "reaction_ratio",
                            "bc_set": "clamp",
                            "reaction_component": "z",
                            "limit_load": limit_load_display,
                            "toughness_mode": "k_mat",
                            "k_mat": k_mat_display,
                            "kr_source": "auto",
                            "station_mode": "governing"
                        },
                        "path": csv_path
                    }),
                )
                .unwrap();

            // Reply values converted cleanly to active display units.
            assert_eq!(reply["units"]["stress_intensity"], k_unit);
            assert_eq!(reply["units"]["force"], display.symbol(Quantity::Force));
            assert_eq!(reply["units"]["pressure"], display.symbol(Quantity::Pressure));
            assert_eq!(reply["units"]["length"], display.symbol(Quantity::Length));
            assert_eq!(reply["units"]["force_per_length"], display.symbol(Quantity::ForcePerLength));

            let got_k_mat = reply["fad"]["k_mat"].as_f64().unwrap();
            assert!((got_k_mat - k_mat_display).abs() <= 1e-6 * k_mat_display.abs().max(1.0));
            assert_eq!(reply["step1_is_elastic"], true);
            assert_eq!(reply["evaluated_steps"].as_array().unwrap().len(), 2);
            assert_eq!(reply["step_history_domain_id"], "cf_0002");
            let hist = reply["step_history"].as_array().unwrap();
            assert_eq!(hist.len(), 2);
            let expected_hist_j0 = display.express(Quantity::ForcePerLength, 6_000.0 * 1.01).unwrap();
            let got_hist_j0 = hist[0]["j_mean"].as_f64().unwrap();
            assert!((got_hist_j0 - expected_hist_j0).abs() <= 1e-6 * expected_hist_j0.abs().max(1.0), "{hist:?}");
            let expected_hist_kii0 = 35.0e6 * 0.1 * 1.01 * k_scale;
            let got_hist_kii0 = hist[0]["k_ii_mean"].as_f64().unwrap();
            assert!((got_hist_kii0 - expected_hist_kii0).abs() <= 1e-6 * expected_hist_kii0.abs().max(1.0), "{hist:?}");
            let expected_ring_j = display.express(Quantity::ForcePerLength, 15_000.0).unwrap();
            let got_ring_j = reply["active_profiles"][0]["rings"][1]["j"].as_f64().unwrap();
            assert!((got_ring_j - expected_ring_j).abs() <= 1e-6 * expected_ring_j.abs().max(1.0));
            let expected_ring_t33 = display.express(Quantity::Pressure, -4.0e6).unwrap();
            let got_ring_t33 = reply["active_profiles"][0]["rings"][1]["t_33"].as_f64().unwrap();
            assert!((got_ring_t33 - expected_ring_t33).abs() <= 1e-6 * expected_ring_t33.abs().max(1.0));
            assert_eq!(reply["fad"]["trajectory"].as_array().unwrap().len(), 2); // increments 1, 2
            assert_eq!(reply["fad"]["active_stations"].as_array().unwrap().len(), 2);
            assert_eq!(reply["rows"], 4); // 2 trajectory + 2 active stations

            // CSV headers and unit-converted values match display system.
            let csv = std::fs::read_to_string(&csv_path).unwrap();
            let mut lines = csv.lines();
            let header = lines.next().unwrap();
            assert!(header.starts_with("record_type,step,increment,warp_step,load_factor,domain_id,front_nodes,focus_node,"), "{header}");
            assert!(header.contains(&format!("s_length [{}]", display.symbol(Quantity::Length))), "{header}");
            assert!(header.contains(&format!("j_mean [{}]", display.symbol(Quantity::ForcePerLength))), "{header}");
            assert!(header.contains(&format!("k_i_mean [{k_unit}]")), "{header}");
            assert!(header.contains(&format!("k_eff [{k_unit}]")), "{header}");
            assert!(header.contains(&format!("t_11_mean [{}]", display.symbol(Quantity::Pressure))), "{header}");
            let dt_unit = display.symbol(Quantity::TemperatureDifference);
            let t_unit = display.symbol(Quantity::Temperature);
            let p_unit = display.symbol(Quantity::Pressure);
            let expected_tail = format!(
                ",interaction_stress_state,k_ii_mean [{k_unit}],k_iii_mean [{k_unit}],t_33_mean [{p_unit}],k_mat_uncapped [{k_unit}],delta_t0 [{dt_unit}],phi_factor,k_r_primary,k_r_secondary,assessment_temp [{t_unit}],k_mat [{k_unit}],sigma_ys [{p_unit}]",
            );
            assert!(header.ends_with(&expected_tail), "{header}");
            let data_rows: Vec<&str> = lines.collect();
            assert_eq!(data_rows.len(), 4);
            assert!(data_rows[0].starts_with("trajectory,Load,1,"));
            assert!(data_rows[1].starts_with("trajectory,Load,2,"));
            assert!(data_rows[2].starts_with("station,Load,2,"));
            assert!(data_rows[3].starts_with("station,Load,2,"));
            assert!(data_rows[2].contains(",plane_strain,"), "{}", data_rows[2]);
        }

        // Underlying stored fracture data remains SI.
        let si_stored: Vec<_> = s.fracture_history("Load").unwrap().iter_domains().collect();
        assert!((si_stored[0].j_mean - 5_000.0).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ffs_facade_and_crack_front_every_step_parsing() {
        let s = seeded_fracture_session(false);
        let defs = material_defaults(&s, "Load").unwrap();
        assert_eq!(defs.young, Some(200.0e9));
        assert_eq!(defs.poisson, Some(0.3));
        assert_eq!(defs.sigma_ys, Some(400.0e6));
        assert!(defs.has_plasticity);
        assert!(defs.option2_supported);

        let domains: Vec<_> = s.fracture_history("Load").unwrap().iter_domains().cloned().collect();
        let (profiles, spread, _, _) = summarize_fracture_spread(&s.model, &domains, RingExclusion::Auto);
        assert_eq!(profiles.len(), 2);
        // Auto exclusion on 3 rings drops ring 1 (0.85), leaving rings 2..=3 (1.00..1.02) -> ~2% spread.
        let spread = spread.expect("multi-ring spread");
        assert!(spread < 0.05, "spread={spread}");

        let bc_sets = reaction_bc_sets(&s, "Load");
        assert_eq!(bc_sets, vec!["clamp".to_string()]);

        // crack_front.every_step parsing.
        let p_true = json!({"crack_front": {"set": "front", "every_step": true}});
        let parsed_true = crate::cmd::deck::parse_crack_front_with(&p_true, false).unwrap().unwrap();
        assert_eq!(parsed_true.every_step, Some(true));

        let p_omitted = json!({"crack_front": {"set": "front"}});
        let parsed_omitted = crate::cmd::deck::parse_crack_front_with(&p_omitted, false).unwrap().unwrap();
        assert_eq!(parsed_omitted.every_step, None);

        let p_bad = json!({"crack_front": {"set": "front", "every_step": "yes"}});
        let err = crate::cmd::deck::parse_crack_front_with(&p_bad, false).unwrap_err();
        assert!(matches!(err, EngineError::Param(ref pr) if pr.path == "crack_front/every_step"), "{err:?}");
    }

    #[test]
    fn results_ffs_option3_paired_mode_a_load_scale_csv_and_mode_b() {
        let mut s = seeded_fracture_session(true);
        // Add a paired linear-elastic Static step `Elastic` with 1/25th of `Load`'s force (s = 25.0).
        s.run_script(&json!([
            {"command": "model.load.create", "params": {"name": "pull_unit", "type": "force", "target": {"set": "load_face"}, "vector": [0.0, 0.0, 4.0e3]}},
            {"command": "model.step.create", "params": {"name": "Elastic", "procedure": {"type": "static"}, "boundary_conditions": ["fix"], "loads": ["pull_unit"]}}
        ]))
        .unwrap();
        // Re-solve `Load`? No, adding a step doesn't invalidate `Load`'s definition_hash, only `Load` stays valid.
        // Store StaticResult + fracture data for `Elastic`:
        let nodes = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let e_sr = StaticResult {
            step: "Elastic".into(),
            nodes,
            displacement: vec![[0.0; 3]; 8],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0, 0.0, -1.0e3]; 4].into_iter().chain(vec![[0.0; 3]; 4]).collect(),
            reaction_moment: vec![],
            stress: vec![],
            von_mises: vec![],
            elements: vec![],
            shells: vec![],
            beams: vec![],
            reference_points: vec![],
            applied_total: [0.0, 0.0, 4.0e3],
            reaction_total: [0.0, 0.0, -4.0e3],
            stats: Default::default(),
            warnings: vec![],
            temperature: None,
            nonlinear: None,
            contacts: vec![],
            thermal_state: None,
            plastic_strain: Vec::new(),
            table_ranges: vec![],
        };
        let make_e_dom = |domain_id: &str, node: u32, j_val: f64| DomainIntegralResult {
            domain_id: domain_id.into(),
            step: 1,
            front_nodes: vec![node],
            s_position: None,
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0],
            advance: [0.0, 0.0, 1.0],
            area_aq: 1.0e-4,
            rings: vec![
                RingIntegral { ring: 1, j: j_val * 0.85, k_i: None, k_ii: None, k_iii: None, t_11: None, t_33: None },
                RingIntegral { ring: 2, j: j_val, k_i: None, k_ii: None, k_iii: None, t_11: None, t_33: None },
                RingIntegral { ring: 3, j: j_val * 1.02, k_i: None, k_ii: None, k_iii: None, t_11: None, t_33: None },
            ],
            j_mean: j_val,
            j_min: j_val * 0.85,
            j_max: j_val * 1.02,
            ring_spread: Some(0.17),
            j_total: None,
            k_j_plane_strain: None,
            k_j_plane_stress: None,
            k_i_mean: None,
            k_ii_mean: None,
            k_iii_mean: None,
            t_11_mean: None,
            t_33_mean: None,
            interaction_stress_state: None,
        };
        s.store_result(StepResult::Implicit(fieldcraft_solver::StepResult::Static(e_sr)));
        // J_e(1.0) = (25.0 * 1.0)^2 * J_unit => choose J_unit = 16.0 -> J_e(1.0) = 10_000.0 (< J_ep = 15_000 / 22_000)
        let e_def = fieldcraft_io::results::definition_hash(&s.model, "Elastic", &s.sources);
        let e_set = s.crack_set_entry(Some("front"));
        let e_hist = crate::native_fracture::normalize_warp3d_fracture_history(
            "Elastic",
            s.result("Elastic")
                .and_then(|r| match r.kind() {
                    crate::results::Kind::Static(sr) => Some(sr),
                    _ => None,
                })
                .unwrap(),
            &[make_e_dom("cf_0001", 1, 16.0), make_e_dom("cf_0002", 2, 20.0)],
            &[1],
            false,
            Some(true),
            e_def,
            e_set,
        )
        .unwrap();
        s.store_fracture_history(e_hist);

        // Helper discovers `Elastic` for `Load`, and excludes `Elastic` when queried for `Elastic`.
        assert_eq!(crate::ffs::elastic_reference_steps(&s, "Load"), vec!["Elastic".to_string()]);
        assert!(crate::ffs::elastic_reference_steps(&s, "Elastic").is_empty());

        let dir = std::env::temp_dir().join(format!("fieldcraft-ffs-opt3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Mode A across Preset::ALL with CSV export.
        for preset in Preset::ALL {
            let sys_name = preset.label();
            s.execute("model.units", &json!({"system": sys_name})).unwrap();
            let display = DisplaySystem::new(preset);
            let si = DisplaySystem::new(Preset::MKgS);
            let (k_scale, _) = stress_sqrt_length_scale(&si, &display);
            let csv_path = dir.join(format!("opt3_{sys_name}.csv"));
            let k_mat_display = 100.0e6 * k_scale;

            let rep = s
                .execute(
                    "results.ffs",
                    &json!({
                        "step": "Load",
                        "fad": {
                            "option": "option3",
                            "elastic_step": "Elastic",
                            "lr_mode": "direct_load_ratio",
                            "l_r_full": 0.9,
                            "toughness_mode": "k_mat",
                            "k_mat": k_mat_display
                        },
                        "path": csv_path
                    }),
                )
                .unwrap();
            assert_eq!(rep["fad"]["option"], "option3");
            assert_eq!(rep["fad"]["active_verdict"]["kr_source_used"], "elastic_je");
            let env = rep["fad"]["envelope"].as_array().unwrap();
            assert_eq!(env[0], json!([0.0, 1.0]));
            assert_eq!(rep["rows"], 4);
            let csv = std::fs::read_to_string(&csv_path).unwrap();
            assert!(csv.contains("trajectory,Load,2,"));
            assert!(csv.contains("station,Load,2,"));
        }

        // Mode B (elastic_step = null) works when step1_is_elastic == Some(true), fails when Some(false).
        let rep_b = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option3",
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 0.9,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap();
        assert_eq!(rep_b["fad"]["option"], "option3");

        if let Some((_, fd)) = s.fracture_histories.get_mut("Load") {
            std::sync::Arc::make_mut(fd).step1_is_elastic = Some(false);
        }
        let err_b = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option3",
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 0.9,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap_err();
        assert!(matches!(err_b, EngineError::Param(ref p) if p.path == "fad/elastic_step"), "{err_b:?}");

        // Mode A still works when step1_is_elastic == Some(false), and manual `elastic_load_scale` emits warning.
        let rep_override = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option3",
                        "elastic_step": "Elastic",
                        "elastic_load_scale": 25.0,
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 0.9,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap();
        assert!(
            rep_override["diagnostics"].as_array().unwrap().iter().any(|d| d["code"] == "ffs.option3_manual_load_scale"),
            "{:?}",
            rep_override["diagnostics"]
        );

        // Option 2 with paired elastic_step uses elastic_je even when step1_is_elastic == Some(false).
        let rep_opt2_el = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option2",
                        "elastic_step": "Elastic",
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 0.9,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap();
        assert_eq!(rep_opt2_el["fad"]["option"], "option2");
        assert_eq!(rep_opt2_el["fad"]["active_verdict"]["kr_source_used"], "elastic_je");
        assert!(
            !rep_opt2_el["diagnostics"].as_array().unwrap().iter().any(|d| d["code"] == "ffs.epfm_double_count"),
            "{:?}",
            rep_opt2_el["diagnostics"]
        );

        // Non-proportional load (extra load on Elastic) refused unless overridden, and mismatched fixed BC refused even with override.
        s.run_script(&json!([
            {"command": "model.load.create", "params": {"name": "pull_extra", "type": "force", "target": {"set": "load_face"}, "vector": [1.0e3, 0.0, 0.0]}},
            {"command": "model.step.edit", "params": {"name": "Elastic", "loads": ["pull_unit", "pull_extra"]}}
        ]))
        .unwrap();
        // Refresh Elastic result so it isn't stale:
        let e_sr2 = StaticResult {
            step: "Elastic".into(),
            nodes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            displacement: vec![[0.0; 3]; 8],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0; 3]; 8],
            reaction_moment: vec![],
            stress: vec![],
            von_mises: vec![],
            elements: vec![],
            shells: vec![],
            beams: vec![],
            reference_points: vec![],
            applied_total: [0.0; 3],
            reaction_total: [0.0; 3],
            stats: Default::default(),
            warnings: vec![],
            temperature: None,
            nonlinear: None,
            contacts: vec![],
            thermal_state: None,
            plastic_strain: Vec::new(),
            table_ranges: vec![],
        };
        s.store_result(StepResult::Implicit(fieldcraft_solver::StepResult::Static(e_sr2)));
        let e_def2 = fieldcraft_io::results::definition_hash(&s.model, "Elastic", &s.sources);
        let e_set2 = s.crack_set_entry(Some("front"));
        let e_hist2 = crate::native_fracture::normalize_warp3d_fracture_history(
            "Elastic",
            s.result("Elastic")
                .and_then(|r| match r.kind() {
                    crate::results::Kind::Static(sr) => Some(sr),
                    _ => None,
                })
                .unwrap(),
            &[make_e_dom("cf_0001", 1, 16.0), make_e_dom("cf_0002", 2, 20.0)],
            &[1],
            false,
            Some(true),
            e_def2,
            e_set2,
        )
        .unwrap();
        s.store_fracture_history(e_hist2);

        let err_nonprop = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option3",
                        "elastic_step": "Elastic",
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 0.9,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap_err();
        assert!(matches!(err_nonprop, EngineError::Param(ref p) if p.path == "fad/elastic_step"), "{err_nonprop:?}");

        // Mismatched fixed BCs refused even when elastic_load_scale is provided.
        s.run_script(&json!([
            {"command": "model.boundary_condition.create", "params": {"name": "fix2", "type": "fixed", "target": {"set": "load_face"}}},
            {"command": "model.step.edit", "params": {"name": "Elastic", "boundary_conditions": ["fix", "fix2"]}}
        ]))
        .unwrap();
        let e_sr3 = StaticResult {
            step: "Elastic".into(),
            nodes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            displacement: vec![[0.0; 3]; 8],
            rotation: vec![[0.0; 3]; 8],
            reaction: vec![[0.0; 3]; 8],
            reaction_moment: vec![],
            stress: vec![],
            von_mises: vec![],
            elements: vec![],
            shells: vec![],
            beams: vec![],
            reference_points: vec![],
            applied_total: [0.0; 3],
            reaction_total: [0.0; 3],
            stats: Default::default(),
            warnings: vec![],
            temperature: None,
            nonlinear: None,
            contacts: vec![],
            thermal_state: None,
            plastic_strain: Vec::new(),
            table_ranges: vec![],
        };
        s.store_result(StepResult::Implicit(fieldcraft_solver::StepResult::Static(e_sr3)));
        let e_def3 = fieldcraft_io::results::definition_hash(&s.model, "Elastic", &s.sources);
        let e_set3 = s.crack_set_entry(Some("front"));
        let e_hist3 = crate::native_fracture::normalize_warp3d_fracture_history(
            "Elastic",
            s.result("Elastic")
                .and_then(|r| match r.kind() {
                    crate::results::Kind::Static(sr) => Some(sr),
                    _ => None,
                })
                .unwrap(),
            &[make_e_dom("cf_0001", 1, 16.0), make_e_dom("cf_0002", 2, 20.0)],
            &[1],
            false,
            Some(true),
            e_def3,
            e_set3,
        )
        .unwrap();
        s.store_fracture_history(e_hist3);
        let err_bc = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option3",
                        "elastic_step": "Elastic",
                        "elastic_load_scale": 25.0,
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 0.9,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap_err();
        assert!(matches!(err_bc, EngineError::Param(ref p) if p.path == "fad/elastic_step"), "{err_bc:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn results_ffs_skips_failed_cutback_attempts() {
        let mut s = seeded_fracture_session(true);
        let Some((_, r_arc)) = s.results.get_mut("Load") else {
            panic!("missing Load static result");
        };
        let StepResult::Implicit(fieldcraft_solver::StepResult::Static(sr)) = std::sync::Arc::make_mut(r_arc) else {
            panic!("expected StaticResult");
        };
        let hist = sr.nonlinear.as_mut().unwrap();
        // Insert a failed cutback attempt at number=2 (load_factor=0.95) and shift converged step 2 -> number=3.
        hist.increments[1].number = 3;
        hist.increments.insert(
            1,
            fieldcraft_solver::nonlinear::Increment {
                number: 2,
                load_factor: 0.95,
                size: 0.45,
                iterations: vec![],
                converged: false,
                cutback: Some("cutback".into()),
                negative_pivots: 0,
                augmentations: 0,
            },
        );
        let (_, fd) = s.fracture_histories.get_mut("Load").unwrap();
        for frame in &mut std::sync::Arc::make_mut(fd).frames {
            if frame.frame_index == 2 {
                frame.frame_index = 3;
                for st in &mut frame.stations {
                    if st.domain.step == 2 {
                        st.domain.step = 3;
                    }
                }
            }
        }

        let rep = s
            .execute(
                "results.ffs",
                &json!({
                    "step": "Load",
                    "fad": {
                        "option": "option2",
                        "lr_mode": "direct_load_ratio",
                        "l_r_full": 1.0,
                        "toughness_mode": "k_mat",
                        "k_mat": 100.0
                    }
                }),
            )
            .unwrap();
        let traj = rep["fad"]["trajectory"].as_array().unwrap();
        assert_eq!(traj.len(), 2);
        assert_eq!(traj[0]["load_factor"].as_f64().unwrap(), 0.5);
        assert_eq!(traj[1]["load_factor"].as_f64().unwrap(), 1.0);
        assert_eq!(traj[1]["increment"], 3);
        assert_eq!(traj[1]["kr_source_used"], "linear_scaled_step1_ki");
    }

    #[test]
    fn fad_sigma_ys_curve_rejects_non_array_and_too_many_rows() {
        use crate::schema::ProblemKind;
        use serde_json::Value;

        let non_array = json!({
            "lr_mode": "direct_load_ratio",
            "l_r_full": 0.5,
            "toughness_mode": "k_mat",
            "k_mat": 100.0,
            "sigma_ys_curve": "not_an_array"
        });
        let err = super::parse_fad_config(Some(&non_array)).unwrap_err();
        assert!(
            matches!(err, EngineError::Param(ref p) if p.path == "fad/sigma_ys_curve" && matches!(p.kind, ProblemKind::Invalid(_))),
            "expected Invalid problem for non-array sigma_ys_curve, got {err:?}"
        );

        let rows: Vec<Value> = (0..257).map(|i| json!([200.0 + i as f64, 400.0e6])).collect();
        let too_many = json!({
            "lr_mode": "direct_load_ratio",
            "l_r_full": 0.5,
            "toughness_mode": "k_mat",
            "k_mat": 100.0,
            "sigma_ys_curve": rows
        });
        let err_rows = super::parse_fad_config(Some(&too_many)).unwrap_err();
        assert!(
            matches!(err_rows, EngineError::Param(ref p) if p.path == "fad/sigma_ys_curve" && matches!(p.kind, ProblemKind::TooManyRows { max: 256 })),
            "expected TooManyRows problem for >256 rows, got {err_rows:?}"
        );
    }

    #[test]
    fn fad_secondary_phi_schema_and_parsing() {
        let valid = json!({
            "lr_mode": "direct_load_ratio",
            "l_r_full": 0.5,
            "toughness_mode": "k_mat",
            "k_mat": 100.0e6,
            "secondary_phi": {
                "flaw_size": 0.015,
                "plane_strain": false,
                "sigma_ref_sr": 80.0e6
            }
        });
        let cfg = super::parse_fad_config(Some(&valid)).unwrap().unwrap();
        let phi = cfg.secondary_phi.expect("expected secondary_phi");
        assert!((phi.flaw_size_m.unwrap() - 0.015).abs() < 1e-12);
        assert!(!phi.plane_strain);
        assert!((phi.sigma_ref_sr.unwrap() - 80.0e6).abs() < 1e-12);

        for (bad_phi, expected_path) in [
            (json!({"unknown_key": 1.0}), "fad/secondary_phi/unknown_key"),
            (json!({"flaw_size": 0.0}), "fad/secondary_phi/flaw_size"),
            (json!({"sigma_ref_sr": 0.0}), "fad/secondary_phi/sigma_ref_sr"),
            (json!({"plane_strain": "no"}), "fad/secondary_phi/plane_strain"),
            (json!("not_an_object"), "fad/secondary_phi"),
        ] {
            let v = json!({
                "lr_mode": "direct_load_ratio",
                "l_r_full": 0.5,
                "toughness_mode": "k_mat",
                "k_mat": 100.0e6,
                "secondary_phi": bad_phi
            });
            let err = super::parse_fad_config(Some(&v)).unwrap_err();
            assert!(matches!(err, EngineError::Param(ref pr) if pr.path == expected_path), "expected {expected_path}, got {err:?}");
        }
        assert!(crate::schema::field_at(crate::cmd::forms::RESULTS_FFS, "fad/secondary_phi/flaw_size").is_some());
        assert!(crate::schema::field_at(crate::cmd::forms::RESULTS_FFS, "fad/secondary_phi/plane_strain").is_some());
        assert!(crate::schema::field_at(crate::cmd::forms::RESULTS_FFS, "fad/secondary_phi/sigma_ref_sr").is_some());
    }
}
