//! `results.ffs.mat`: API 579-1 (2021) Annex 9J Minimum Allowable Temperature (MAT)
//! and Maximum Permissible Pressure (MPT) sweep with RFC 4180 CSV export.

use fieldcraft_io::roots::Access;
use fieldcraft_model::units::Quantity;
use serde_json::{Value, json};

use super::ffs::{check_gt, limiting_mode_str, opt_f64, parse_fad_config, parse_ring_exclusion, req_f64, resolve_fracture_step};
use super::results::{Cell, Table, titled};
use crate::ffs::{MatPointStatus, MatReport, MatRequest, evaluate_step_mat};
use crate::schema::ProblemKind;
use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

pub const FFS_MAT: CommandSpec = CommandSpec {
    id: "results.ffs.mat",
    label: "Annex 9J MAT/MPT Sweep",
    params: r#"{"step": "Load", "frame": null, "domain_id": null, "exclude_inner_rings": "auto", "fad": {"option": "option1", "lr_mode": "reference_stress", "sigma_ref_full": 150.0, "toughness_mode": "master_curve", "t_0": -50.0, "assessment_temp": 0.0, "sigma_ys": 400.0, "sigma_uts": 550.0}, "mat_sweep": {"t_min": -100.0, "t_max": 50.0, "n_points": 25, "ref_pressure": 10.0}, "path": "mat_report.csv"} — evaluate an API 579-1 (2021) Annex 9J Minimum Allowable Temperature (MAT) and Maximum Permissible Pressure (MPT) sweep across a bounded temperature grid on a linear `Static` step (or verified elastic Step-1 frame) in display units. Optional `path` writes an RFC 4180 CSV report in display units."#,
    form: Some(super::forms::RESULTS_FFS_MAT),
    kind: CommandKind::Session,
    requires: &[crate::requirement::Requirement::Result],
    run: run_ffs_mat,
};

const MAX_FRAME_INDEX: usize = 1_000_000_000;

fn run_ffs_mat(s: &mut Session, p: &Value) -> Result<Value> {
    let Some(obj) = p.as_object() else {
        return Err(EngineError::param("", ProblemKind::NotAnObject));
    };
    if let Some(problem) = crate::schema::problems(super::forms::RESULTS_FFS_MAT, p).into_iter().next() {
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
        Some(Value::String(st)) => {
            let trimmed = st.trim();
            if trimmed.is_empty() { None } else { Some(trimmed.to_string()) }
        }
        Some(_) => return Err(EngineError::param("domain_id", ProblemKind::NotText)),
    };

    let csv_path = match obj.get("path") {
        None | Some(Value::Null) => None,
        Some(Value::String(st)) if st.trim().is_empty() => None,
        Some(Value::String(st)) => Some(st.trim().to_string()),
        Some(_) => return Err(EngineError::param("path", ProblemKind::NotText)),
    };

    let ring_exclusion = parse_ring_exclusion(obj.get("exclude_inner_rings"))?;
    let fad = parse_fad_config(obj.get("fad"))?.ok_or_else(|| EngineError::param("fad", ProblemKind::Required))?;

    let sweep_obj = match obj.get("mat_sweep") {
        None | Some(Value::Null) => return Err(EngineError::param("mat_sweep", ProblemKind::Required)),
        Some(Value::Object(m)) => m,
        Some(_) => return Err(EngineError::param("mat_sweep", ProblemKind::NotAnObject)),
    };
    let t_min_k = check_gt(req_f64(sweep_obj, "t_min", "mat_sweep/t_min")?, 0.0, "mat_sweep/t_min")?;
    let t_max_k = check_gt(req_f64(sweep_obj, "t_max", "mat_sweep/t_max")?, 0.0, "mat_sweep/t_max")?;
    if t_max_k < t_min_k {
        return Err(EngineError::invalid("mat_sweep/t_max", "`t_max` must be greater than or equal to `t_min`"));
    }
    let n_points = match sweep_obj.get("n_points") {
        None | Some(Value::Null) => 25,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| EngineError::param("mat_sweep/n_points", ProblemKind::NotAWholeNumber { min: 2, max: 100 }))?;
            if !(2..=100).contains(&n) {
                return Err(EngineError::invalid("mat_sweep/n_points", "sweep points must be between 2 and 100"));
            }
            n
        }
    };
    let ref_pressure_pa =
        opt_f64(sweep_obj, "ref_pressure", "mat_sweep/ref_pressure")?.map(|v| check_gt(v, 0.0, "mat_sweep/ref_pressure")).transpose()?;

    let step_name = resolve_fracture_step(s, requested_step.as_deref())?;
    let req = MatRequest { step: step_name, ring_exclusion, active_frame, domain_id, t_min_k, t_max_k, n_points, ref_pressure_pa, fad };

    let report = evaluate_step_mat(s, &req).map_err(|e| match e.path {
        Some(path) => EngineError::invalid(path, e.message),
        None => EngineError::Params(e.message),
    })?;

    let mut out = serde_json::to_value(&report).map_err(|e| EngineError::Params(format!("failed to serialize MAT report: {e}")))?;

    if let Some(raw_path) = csv_path {
        let checked = s.checked_path(&raw_path, Access::Write)?;
        let display = s.units().clone();
        let table = mat_csv_table(&report, &display)?;
        fieldcraft_io::fs::write_output(std::path::Path::new(&checked), table.csv().as_bytes())?;
        out["path"] = json!(checked);
        out["rows"] = json!(table.rows.len());
        out["columns"] = json!(table.header);
    }

    Ok(out)
}

fn mat_status_str(st: MatPointStatus) -> &'static str {
    match st {
        MatPointStatus::Converged => "converged",
        MatPointStatus::SecondaryFractureAtZeroLoad => "secondary_fracture_at_zero_load",
        MatPointStatus::LimitLoadGoverned => "limit_load_governed",
        MatPointStatus::DidNotConverge => "did_not_converge",
    }
}

fn mat_csv_table(report: &MatReport, display: &fieldcraft_model::DisplaySystem) -> Result<Table> {
    let temp_unit = display.symbol(Quantity::Temperature);
    let dt_unit = display.symbol(Quantity::TemperatureDifference);
    let p_unit = display.symbol(Quantity::Pressure);
    let (k_scale, k_unit) = crate::units::stress_sqrt_length_scale(crate::units::si(), display);

    let header = vec![
        "step".to_string(),
        "warp_step".to_string(),
        "increment".to_string(),
        titled("temp", Some(temp_unit)),
        titled("k_mat", Some(&k_unit)),
        titled("k_mat_uncapped", Some(&k_unit)),
        titled("delta_t0", Some(dt_unit)),
        "max_load_factor".to_string(),
        titled("p_allow", Some(p_unit)),
        "limiting_mode".to_string(),
        "status".to_string(),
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
    let opt_k = |v: Option<f64>| -> Cell {
        match v.map(|x| x * k_scale) {
            Some(x) if x.is_finite() => Cell::Number(x),
            _ => Cell::Empty,
        }
    };
    let opt_num = |v: Option<f64>| -> Cell {
        match v {
            Some(x) if x.is_finite() => Cell::Number(x),
            _ => Cell::Empty,
        }
    };

    let increment_num = report.active_frame.unwrap_or(report.active_warp_step) as f64;
    let mut rows = Vec::with_capacity(report.points.len());
    for pt in &report.points {
        rows.push(vec![
            Cell::Text(report.step.clone()),
            Cell::Number(report.active_warp_step as f64),
            Cell::Number(increment_num),
            express(Quantity::Temperature, pt.temp_k)?,
            opt_k(Some(pt.k_mat_pa_sqrt_m)),
            opt_k(pt.k_mat_uncapped_pa_sqrt_m),
            opt_express(Quantity::TemperatureDifference, pt.delta_t0_k)?,
            opt_num(pt.max_load_factor),
            opt_express(Quantity::Pressure, pt.p_allow_pa)?,
            Cell::Text(limiting_mode_str(pt.limiting_mode).to_string()),
            Cell::Text(mat_status_str(pt.status).to_string()),
        ]);
    }

    Ok(Table { header, rows })
}

#[cfg(test)]
mod tests {
    use fieldcraft_model::DisplaySystem;
    use fieldcraft_model::units::{Preset, Quantity};
    use serde_json::json;

    use crate::EngineError;
    use crate::cmd::ffs::tests::seeded_fracture_session;

    #[test]
    fn results_ffs_mat_unit_conversion_and_csv_export_across_presets() {
        for preset in Preset::ALL {
            let mut s = seeded_fracture_session(false);
            s.execute("model.units", &json!({"system": preset.label()})).unwrap();
            let dir = std::env::temp_dir().join(format!("fc_mat_test_{:?}", preset));
            let _ = std::fs::create_dir_all(&dir);
            let csv_path = dir.join("mat.csv");

            let display = DisplaySystem::new(preset);
            let t0_disp = display.express(Quantity::Temperature, 223.15).unwrap();
            let tmin_disp = display.express(Quantity::Temperature, 173.15).unwrap();
            let tmax_disp = display.express(Quantity::Temperature, 293.15).unwrap();
            let sig_disp = display.express(Quantity::Pressure, 200.0e6).unwrap();
            let uts_disp = display.express(Quantity::Pressure, 550.0e6).unwrap();
            let pref_disp = display.express(Quantity::Pressure, 10.0e6).unwrap();

            let reply = s
                .execute(
                    "results.ffs.mat",
                    &json!({
                        "step": "Load",
                        "fad": {
                            "option": "option1",
                            "lr_mode": "reference_stress",
                            "sigma_ref_full": sig_disp,
                            "toughness_mode": "master_curve",
                            "t_0": t0_disp,
                            "assessment_temp": tmax_disp,
                            "sigma_uts": uts_disp,
                        },
                        "mat_sweep": {
                            "t_min": tmin_disp,
                            "t_max": tmax_disp,
                            "n_points": 5,
                            "ref_pressure": pref_disp,
                        },
                        "path": csv_path.to_string_lossy().to_string(),
                    }),
                )
                .unwrap();

            assert_eq!(reply["points"].as_array().unwrap().len(), 5);
            let csv = std::fs::read_to_string(&csv_path).unwrap();
            let header = csv.lines().next().unwrap();
            assert!(header.starts_with("step,warp_step,increment,temp ["), "{header}");
            assert!(header.ends_with(",limiting_mode,status"), "{header}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn results_ffs_mat_hostile_params_resolve_via_field_at() {
        let mut s = seeded_fracture_session(false);
        s.execute("model.units", &json!({"system": Preset::MmTonneS.label()})).unwrap();
        let cases = [
            (
                "mat_sweep/t_min",
                json!({"fad": {"toughness_mode": "master_curve", "t_0": -50.0, "assessment_temp": 0.0, "sigma_ref_full": 100.0}, "mat_sweep": {"t_min": -300.0, "t_max": 20.0}}),
            ),
            (
                "mat_sweep/n_points",
                json!({"fad": {"toughness_mode": "master_curve", "t_0": -50.0, "assessment_temp": 0.0, "sigma_ref_full": 100.0}, "mat_sweep": {"t_min": -100.0, "t_max": 20.0, "n_points": 1}}),
            ),
            (
                "fad/option",
                json!({"fad": {"option": "option3", "toughness_mode": "master_curve", "t_0": -50.0, "assessment_temp": 0.0, "sigma_ref_full": 100.0}, "mat_sweep": {"t_min": -100.0, "t_max": 20.0}}),
            ),
        ];
        for (expected_path, params) in cases {
            let err = s.execute("results.ffs.mat", &params).unwrap_err();
            let EngineError::Param(problem) = err else {
                panic!("expected EngineError::Param for {expected_path}, got {err:?}");
            };
            assert_eq!(problem.path, expected_path);
            assert!(crate::schema::field_at(crate::cmd::forms::RESULTS_FFS_MAT, &problem.path).is_some(), "missing field_at for {}", problem.path);
        }
    }
}
