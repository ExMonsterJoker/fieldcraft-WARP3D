//! Stepped two-tier CAD crack-cavity commands (`geometry.crack_cavity`,
//! `geometry.crack_cavity.delete`).
//!
//! Registered in `SI_MESH` (`Frame::Si`) in [`crate::units`]: bare numbers are interpreted as
//! SI metres and tagged unit strings (for example `"10 mm"`) are parsed via [`crate::units::read`].
//! All stage failures are reported through [`EngineError::invalid`] with canonical `<stage>: ...`
//! prefix strings (`curve_validation`, `cavity_cutter`, `cavity_subtract`, `cavity_face_naming`,
//! `host_surface_check`).

use std::sync::Arc;

use fieldcraft_geometry::cavity::{CavityCutReport, FaceNamingDiff};
use fieldcraft_mesh::crack::compile_crack_cavity_curve_with_prefix;
use fieldcraft_model::units::{Quantity, geometry_length};
use fieldcraft_model::{CavityFingerprint, CrackCavityRecord, CrackCurveInput, MAX_CRACK_CURVE_POINTS, check_name};
use serde_json::{Value, json};

use crate::requirement::Requirement;
use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

pub const CRACK_CAVITY: CommandSpec = CommandSpec {
    id: "geometry.crack_cavity",
    label: "Cut Crack Cavity",
    params: r#"{"prefix": "c1", "host_body": "Nozzle", "curve": {"kind": "constructor", "curve_kind": "quarter_elliptical_corner|semi_elliptical_surface|embedded_elliptical|through_wall", "a": length, "c"?: length, "t"?: length, "point": [x, y, z], "tangent": [tx, ty, tz], "crack_normal": [nx, ny, nz]} | {"kind": "points", "points": [[x, y, z], ...], "start_tangent"?: [tx, ty, tz], "end_tangent"?: [tx, ty, tz], "closed"?: false, "wake_polygon"?: [[u, v], ...]}, "r_box"?: length, "delta_out"?: length, "replace"?: false} — compiles a planar G1 biarc crack curve and subtracts a stepped two-tier FAZ cavity (Cut 1 biarc strip + Cut 2 overlapped wake slit, union-then-cut) from an uncut host body in memory. Tags tied walls `crack_cavity:<prefix>*` and wake walls `crack_wake_{pos,neg}:<prefix>`, records a `CrackCavityRecord` with its `CavityFingerprint` on the model, and uses `Frame::Si` (bare numbers in SI metres; tagged strings like `"10 mm"` supported). Atomic rollback on `replace: true` if compilation, cutting, or face naming fails."#,
    form: Some(super::forms::CRACK_CAVITY),
    kind: CommandKind::Model,
    requires: &[Requirement::Design],
    run: create,
};

pub const CRACK_CAVITY_DELETE: CommandSpec = CommandSpec {
    id: "geometry.crack_cavity.delete",
    label: "Delete Crack Cavity",
    params: r#"{"prefix": "c1"} — removes the recorded `CrackCavityRecord` for `prefix` and replays the open design cleanly without that cavity"#,
    form: Some(super::forms::CRACK_CAVITY_DELETE),
    kind: CommandKind::Model,
    requires: &[],
    run: delete,
};

fn parse_si_length(v: &Value, path: &str, stage: &str) -> Result<f64> {
    let si = crate::units::read(v, Quantity::Length, crate::units::si())
        .ok_or_else(|| EngineError::invalid(path, format!("{stage}: expected a finite length in SI metres or a unit-tagged string")))?
        .map_err(|e| EngineError::invalid(path, format!("{stage}: {e}")))?;
    if !si.is_finite() {
        return Err(EngineError::invalid(path, format!("{stage}: length must be finite")));
    }
    Ok(si)
}

fn parse_opt_si_length(p: &Value, key: &str, stage: &str) -> Result<Option<f64>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(parse_si_length(v, key, stage)?)),
    }
}

fn parse_si_xyz(v: &Value, path: &str, stage: &str) -> Result<[f64; 3]> {
    let arr = v.as_array().ok_or_else(|| EngineError::invalid(path, format!("{stage}: expected [x, y, z]")))?;
    let [x, y, z] = arr.as_slice() else {
        return Err(EngineError::invalid(path, format!("{stage}: expected exactly 3 coordinates")));
    };
    Ok([
        parse_si_length(x, &format!("{path}/0"), stage)?,
        parse_si_length(y, &format!("{path}/1"), stage)?,
        parse_si_length(z, &format!("{path}/2"), stage)?,
    ])
}

fn parse_si_vec2(v: &Value, path: &str, stage: &str) -> Result<[f64; 2]> {
    let arr = v.as_array().ok_or_else(|| EngineError::invalid(path, format!("{stage}: expected [u, v]")))?;
    let [u, w] = arr.as_slice() else {
        return Err(EngineError::invalid(path, format!("{stage}: expected exactly 2 coordinates")));
    };
    Ok([parse_si_length(u, &format!("{path}/0"), stage)?, parse_si_length(w, &format!("{path}/1"), stage)?])
}

fn parse_dir3(v: &Value, path: &str, stage: &str) -> Result<[f64; 3]> {
    let arr = v.as_array().ok_or_else(|| EngineError::invalid(path, format!("{stage}: expected [dx, dy, dz]")))?;
    let [x, y, z] = arr.as_slice() else {
        return Err(EngineError::invalid(path, format!("{stage}: expected exactly 3 components")));
    };
    let out = [
        x.as_f64().filter(|c| c.is_finite()).ok_or_else(|| EngineError::invalid(path, format!("{stage}: direction components must be finite")))?,
        y.as_f64().filter(|c| c.is_finite()).ok_or_else(|| EngineError::invalid(path, format!("{stage}: direction components must be finite")))?,
        z.as_f64().filter(|c| c.is_finite()).ok_or_else(|| EngineError::invalid(path, format!("{stage}: direction components must be finite")))?,
    ];
    Ok(out)
}

fn parse_curve_input(v: &Value) -> Result<CrackCurveInput> {
    let obj = v.as_object().ok_or_else(|| EngineError::invalid("curve", "curve_validation: `curve` must be an object"))?;
    let kind =
        obj.get("kind").and_then(Value::as_str).ok_or_else(|| EngineError::invalid("curve/kind", "curve_validation: `curve.kind` is required"))?;

    match kind {
        "constructor" => {
            let curve_kind = obj
                .get("curve_kind")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| EngineError::invalid("curve/curve_kind", "curve_validation: `curve.curve_kind` is required"))?
                .to_string();
            parse_constructor_curve(obj, curve_kind)
        }
        "quarter_elliptical_corner" | "semi_elliptical_surface" | "embedded_elliptical" | "through_wall" => {
            parse_constructor_curve(obj, kind.to_string())
        }
        "points" => {
            let raw_pts = obj
                .get("points")
                .and_then(Value::as_array)
                .ok_or_else(|| EngineError::invalid("curve/points", "curve_validation: `curve.points` must be an array of [x, y, z]"))?;
            if raw_pts.len() > MAX_CRACK_CURVE_POINTS {
                return Err(EngineError::invalid(
                    "curve/points",
                    format!("curve_validation: curve.points holds at most {MAX_CRACK_CURVE_POINTS} points, got {}", raw_pts.len()),
                ));
            }
            let points = raw_pts
                .iter()
                .enumerate()
                .map(|(i, item)| parse_si_xyz(item, &format!("curve/points/{i}"), "curve_validation"))
                .collect::<Result<Vec<_>>>()?;
            let start_tangent = match obj.get("start_tangent") {
                None | Some(Value::Null) => None,
                Some(t) => Some(parse_dir3(t, "curve/start_tangent", "curve_validation")?),
            };
            let end_tangent = match obj.get("end_tangent") {
                None | Some(Value::Null) => None,
                Some(t) => Some(parse_dir3(t, "curve/end_tangent", "curve_validation")?),
            };
            let closed = match obj.get("closed") {
                None | Some(Value::Null) => false,
                Some(b) => b.as_bool().ok_or_else(|| EngineError::invalid("curve/closed", "curve_validation: `curve.closed` must be a boolean"))?,
            };
            let wake_polygon = match obj.get("wake_polygon") {
                None | Some(Value::Null) => None,
                Some(wp) => {
                    let arr = wp.as_array().ok_or_else(|| {
                        EngineError::invalid("curve/wake_polygon", "curve_validation: `curve.wake_polygon` must be an array of [u, v]")
                    })?;
                    if arr.len() > MAX_CRACK_CURVE_POINTS {
                        return Err(EngineError::invalid(
                            "curve/wake_polygon",
                            format!("curve_validation: curve.wake_polygon holds at most {MAX_CRACK_CURVE_POINTS} vertices, got {}", arr.len()),
                        ));
                    }
                    let poly = arr
                        .iter()
                        .enumerate()
                        .map(|(i, item)| parse_si_vec2(item, &format!("curve/wake_polygon/{i}"), "curve_validation"))
                        .collect::<Result<Vec<_>>>()?;
                    Some(poly)
                }
            };
            Ok(CrackCurveInput::Points { points, start_tangent, end_tangent, closed, wake_polygon })
        }
        other => Err(EngineError::invalid(
            "curve/kind",
            format!("curve_validation: unknown curve kind `{other}`; expected `constructor`, a constructor name, or `points`"),
        )),
    }
}

fn parse_constructor_curve(obj: &serde_json::Map<String, Value>, curve_kind: String) -> Result<CrackCurveInput> {
    let a = parse_si_length(
        obj.get("a").ok_or_else(|| EngineError::invalid("curve/a", "curve_validation: `curve.a` is required"))?,
        "curve/a",
        "curve_validation",
    )?;
    let c = match obj.get("c") {
        None | Some(Value::Null) => a,
        Some(v) => parse_si_length(v, "curve/c", "curve_validation")?,
    };
    let t = match obj.get("t") {
        None | Some(Value::Null) => a,
        Some(v) => parse_si_length(v, "curve/t", "curve_validation")?,
    };
    let point = parse_si_xyz(
        obj.get("point").ok_or_else(|| EngineError::invalid("curve/point", "curve_validation: `curve.point` is required"))?,
        "curve/point",
        "curve_validation",
    )?;
    let tangent = parse_dir3(
        obj.get("tangent").ok_or_else(|| EngineError::invalid("curve/tangent", "curve_validation: `curve.tangent` is required"))?,
        "curve/tangent",
        "curve_validation",
    )?;
    let crack_normal = parse_dir3(
        obj.get("crack_normal").ok_or_else(|| EngineError::invalid("curve/crack_normal", "curve_validation: `curve.crack_normal` is required"))?,
        "curve/crack_normal",
        "curve_validation",
    )?;
    Ok(CrackCurveInput::Constructor { curve_kind, a, c, t, point, tangent, crack_normal })
}

fn stage_mesh_error(path: &str, err: fieldcraft_mesh::Error) -> EngineError {
    let msg = err.to_string();
    let staged = if msg.starts_with("curve_validation:") || msg.starts_with("cavity_cutter:") { msg } else { format!("curve_validation: {msg}") };
    EngineError::invalid(path, staged)
}

fn stage_geom_error(path: &str, err: fieldcraft_geometry::Error) -> EngineError {
    let msg = err.to_string();
    let staged = if msg.starts_with("cavity_cutter:")
        || msg.starts_with("cavity_subtract:")
        || msg.starts_with("cavity_face_naming:")
        || msg.starts_with("host_surface_check:")
    {
        msg
    } else {
        format!("cavity_subtract: {msg}")
    };
    EngineError::invalid(path, staged)
}

fn diff_json(diff: &FaceNamingDiff) -> Value {
    json!({
        "added": diff.added,
        "split": diff.split,
        "preserved": diff.preserved,
        "missing": diff.missing,
    })
}

fn fingerprint_json(fp: &CavityFingerprint) -> Value {
    json!({
        "volume_delta": fp.volume_delta,
        "cavity_face_count": fp.cavity_face_count,
        "wake_face_count": fp.wake_face_count,
        "surface_checksum": fp.surface_checksum,
    })
}

fn create(s: &mut Session, p: &Value) -> Result<Value> {
    let prefix = p
        .get("prefix")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .ok_or_else(|| EngineError::invalid("prefix", "curve_validation: `prefix` is required"))?
        .to_string();
    check_name("crack cavity", &prefix).map_err(|e| EngineError::invalid("prefix", format!("curve_validation: {e}")))?;

    let host_body = p
        .get("host_body")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .ok_or_else(|| EngineError::invalid("host_body", "host_surface_check: `host_body` is required"))?
        .to_string();

    let replace = match p.get("replace") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| EngineError::invalid("replace", "curve_validation: `replace` must be true or false"))?,
    };

    let existed = s.model.crack_cavity(&prefix).is_some();
    if existed && !replace {
        return Err(EngineError::invalid(
            "prefix",
            format!("cavity_cutter: crack cavity `{prefix}` already exists; choose another prefix or pass `replace: true`"),
        ));
    }

    let design = s.design.clone().ok_or_else(|| EngineError::invalid("host_body", "host_surface_check: no design is open"))?;
    if design.body(&host_body).is_none() {
        return Err(EngineError::invalid("host_body", format!("host_surface_check: host body `{host_body}` not found in the open design")));
    }

    let curve_val = p.get("curve").ok_or_else(|| EngineError::invalid("curve", "curve_validation: `curve` is required"))?;
    let curve_input = parse_curve_input(curve_val)?;
    let r_box_override = parse_opt_si_length(p, "r_box", "curve_validation")?;
    let delta_out_override = parse_opt_si_length(p, "delta_out", "cavity_cutter")?;
    if let Some(d) = delta_out_override
        && d <= 0.0
    {
        return Err(EngineError::invalid("delta_out", "cavity_cutter: `delta_out` must be positive"));
    }

    // Geometry kernel linear tolerance converted from mm to SI metres.
    let weld_distance = geometry_length(fieldcraft_geometry::LINEAR_TOLERANCE);
    let compiled =
        compile_crack_cavity_curve_with_prefix(&prefix, &curve_input, r_box_override, weld_distance).map_err(|e| stage_mesh_error("curve", e))?;

    let delta_out = delta_out_override.unwrap_or(compiled.delta_out);
    let placeholder_fp = CavityFingerprint { volume_delta: 0.0, cavity_face_count: 0, wake_face_count: 0, surface_checksum: 0 };
    let mut candidate = CrackCavityRecord {
        prefix: prefix.clone(),
        host_body: host_body.clone(),
        plane_origin: compiled.plane_origin,
        plane_u: compiled.plane_u,
        plane_v: compiled.plane_v,
        plane_normal: compiled.plane_normal,
        curve_input,
        biarcs: compiled.biarcs,
        r_box: compiled.r_box,
        eps_slit: compiled.eps_slit,
        delta_out,
        d_buf: compiled.d_buf,
        wake_polygon: compiled.wake_polygon,
        wall_descriptors: compiled.wall_descriptors,
        fingerprint: placeholder_fp,
    };
    candidate.validate().map_err(|e| EngineError::invalid("curve", format!("curve_validation: {e}")))?;

    // Stage candidate Model & replay Design atomically (never mutate `s` until cut + naming pass).
    let mut candidate_model = s.model.clone();
    if existed {
        candidate_model.replace_crack_cavity(candidate.clone()).map_err(|e| EngineError::invalid("prefix", format!("cavity_cutter: {e}")))?;
    } else {
        candidate_model.add_crack_cavity(candidate.clone()).map_err(|e| EngineError::invalid("prefix", format!("cavity_cutter: {e}")))?;
    }

    let cut_design = super::datum::partitioned(&design, &candidate_model).map_err(|e| match e {
        EngineError::Geometry(ge) => stage_geom_error("host_body", ge),
        other => EngineError::invalid("host_body", format!("cavity_subtract: {other}")),
    })?;

    let report: CavityCutReport = cut_design
        .cavity_cuts
        .iter()
        .find(|r| r.prefix == prefix)
        .cloned()
        .ok_or_else(|| EngineError::invalid("prefix", format!("cavity_face_naming: missing CavityCutReport for `{prefix}`")))?;

    candidate.fingerprint = report.fingerprint;
    candidate.validate().map_err(|e| EngineError::invalid("prefix", format!("cavity_face_naming: {e}")))?;
    candidate_model.replace_crack_cavity(candidate.clone()).map_err(|e| EngineError::invalid("prefix", format!("cavity_face_naming: {e}")))?;

    // Commit staged Model and Design only after cut + face naming + validation succeed.
    super::instances::sync_model_instances(&mut candidate_model, &cut_design, true)?;
    s.model = candidate_model;
    s.design = Some(Arc::new(cut_design));

    Ok(json!({
        "prefix": report.prefix,
        "host_body": report.host_body,
        "replaced": existed,
        "volume_delta": report.volume_delta,
        "cavity_faces": report.cavity_faces,
        "wake_faces": report.wake_faces,
        "min_fillet_clearance": report.min_fillet_clearance,
        "face_naming_diff": diff_json(&report.face_naming_diff),
        "cavity_fingerprint": fingerprint_json(&report.fingerprint),
        "r_box": candidate.r_box,
        "eps_slit": candidate.eps_slit,
        "delta_out": candidate.delta_out,
        "d_buf": candidate.d_buf,
        "biarc_count": candidate.biarcs.len(),
    }))
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let prefix = match p.get("prefix") {
        None | Some(Value::Null) => return Err(EngineError::param("prefix", crate::schema::ProblemKind::Required)),
        Some(v) => match v.as_str().map(str::trim) {
            Some("") => return Err(EngineError::param("prefix", crate::schema::ProblemKind::Required)),
            Some(name) => name.to_string(),
            None => return Err(EngineError::param("prefix", crate::schema::ProblemKind::NotAName)),
        },
    };

    let mut candidate_model = s.model.clone();
    candidate_model.remove_crack_cavity(&prefix)?;

    if let Some(design) = s.design.clone() {
        let cut_design = super::datum::partitioned(&design, &candidate_model).map_err(|e| match e {
            EngineError::Geometry(ge) => stage_geom_error("host_body", ge),
            other => EngineError::invalid("host_body", format!("cavity_subtract: {other}")),
        })?;
        let gone: Vec<String> = design.bodies.iter().filter(|b| cut_design.body(&b.name).is_none()).map(|b| b.name.clone()).collect();
        super::instances::sync_model_instances(&mut candidate_model, &cut_design, true)?;
        let cleared = super::replace::clear(&mut candidate_model, gone.iter().map(String::as_str));
        s.model = candidate_model;
        s.design = Some(Arc::new(cut_design));
        let bodies: Vec<String> = s.design.iter().flat_map(|d| d.bodies.iter().map(|b| b.name.clone())).collect();
        let outdated = s.mesh_outdated();
        let reply = json!({
            "deleted": prefix,
            "bodies": bodies,
            "outdated": outdated,
        });
        return Ok(cleared.report_if_any(s, reply));
    }

    s.model = candidate_model;
    Ok(json!({
        "deleted": prefix,
        "bodies": [],
        "outdated": s.mesh_outdated(),
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn block_session(x: f64, y: f64, z: f64) -> Session {
        let dir = std::env::temp_dir().join(format!("fieldcraft-cavity-cmd-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plate.solidcraft");
        let bytes = fieldcraft_geometry::sample::plate_design(&fieldcraft_geometry::sample::Plate {
            width: x,
            depth: y,
            thickness: z,
            hole_diameter: (y * 0.2).max(1.0),
            hole_halves: false,
        })
        .unwrap();
        std::fs::write(&path, bytes).unwrap();
        let mut s = Session::default();
        s.execute("geometry.open", &json!({"path": path.to_str().unwrap()})).unwrap();
        s
    }

    #[test]
    fn si_mesh_frame_reads_bare_numbers_as_metres_and_tagged_strings() {
        assert_eq!(crate::units::frame("geometry.crack_cavity"), crate::units::Frame::Si);
        assert_eq!(crate::units::frame("geometry.crack_cavity.delete"), crate::units::Frame::Si);

        let bare = parse_si_length(&json!(0.01), "curve/a", "curve_validation").unwrap();
        let tagged = parse_si_length(&json!("10 mm"), "curve/a", "curve_validation").unwrap();
        assert!((bare - 0.01).abs() < 1e-12);
        assert!((tagged - 0.01).abs() < 1e-12);
    }

    #[test]
    fn replace_true_rolls_back_atomically_on_failure() {
        let mut s = block_session(100.0, 100.0, 40.0);
        let body = s.design.as_ref().unwrap().bodies[0].name.clone();
        // A failing initial create leaves the model empty.
        let initial = json!({
            "prefix": "c1",
            "host_body": body,
            "curve": {
                "kind": "points",
                "points": [[0.01, 0.0, 0.04]],
                "crack_normal": [0.0, 1.0, 0.0]
            }
        });
        let err = s.execute("geometry.crack_cavity", &initial).unwrap_err();
        assert!(err.to_string().contains("curve_validation") || err.to_string().contains("cavity_"), "{err}");
        assert!(s.model.crack_cavities().is_empty());

        let bad_replace = json!({
            "prefix": "c1",
            "host_body": "NoSuchBody",
            "replace": true,
            "curve": {
                "kind": "quarter_elliptical_corner",
                "a": "10 mm",
                "c": "20 mm",
                "t": "25 mm",
                "point": [0.0, 0.0, 0.0],
                "tangent": [1.0, 0.0, 0.0],
                "crack_normal": [0.0, 1.0, 0.0]
            }
        });
        let err2 = s.execute("geometry.crack_cavity", &bad_replace).unwrap_err();
        assert!(err2.to_string().contains("host_surface_check"), "{err2}");
        assert!(s.model.crack_cavities().is_empty());
    }

    #[test]
    fn hostile_params_never_panic() {
        let mut s = block_session(100.0, 100.0, 40.0);
        let body = s.design.as_ref().unwrap().bodies[0].name.clone();
        for bad in [
            json!({}),
            json!({"prefix": "c1", "host_body": body}),
            json!({"prefix": "c1", "host_body": body, "curve": {"kind": "bogus"}}),
            json!({"prefix": "c1", "host_body": body, "curve": {"kind": "points", "points": [[0.0, 0.0, 0.0]]}}),
            json!({"prefix": "c1", "host_body": body, "curve": {"kind": "quarter_elliptical_corner", "a": -0.01, "point": [0, 0, 0], "tangent": [1, 0, 0], "crack_normal": [0, 1, 0]}}),
            json!({"prefix": "c1", "host_body": body, "delta_out": -1.0, "curve": {"kind": "quarter_elliptical_corner", "a": 0.01, "c": 0.02, "t": 0.025, "point": [0, 0, 0], "tangent": [1, 0, 0], "crack_normal": [0, 1, 0]}}),
        ] {
            assert!(s.execute("geometry.crack_cavity", &bad).is_err(), "expected error for {bad}");
        }
        assert!(s.model.crack_cavities().is_empty());
    }

    #[test]
    fn create_replace_rollback_and_delete_restores_uncut_body() {
        let mut s = block_session(100.0, 100.0, 40.0);
        let body = s.design.as_ref().unwrap().bodies[0].name.clone();
        let uncut_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;

        let create_req = json!({
            "prefix": "c1",
            "host_body": body,
            "curve": {
                "kind": "constructor",
                "curve_kind": "semi_elliptical_surface",
                "a": "10 mm",
                "c": "15 mm",
                "t": "40 mm",
                "point": ["25 mm", "20 mm", "40 mm"],
                "tangent": [1.0, 0.0, 0.0],
                "crack_normal": [0.0, 1.0, 0.0]
            }
        });
        let reply = s.execute("geometry.crack_cavity", &create_req).unwrap();
        let volume_delta = reply["volume_delta"].as_f64().unwrap();
        assert!(volume_delta > 0.0, "expected positive volume_delta, got {reply}");
        let cavity_faces = reply["cavity_faces"].as_array().unwrap();
        let wake_faces = reply["wake_faces"].as_array().unwrap();
        assert!(cavity_faces.iter().any(|v| v.as_str().is_some_and(|n| n.starts_with("crack_cavity:c1"))), "cavity_faces: {cavity_faces:?}");
        assert!(wake_faces.iter().any(|v| v.as_str().is_some_and(|n| n.starts_with("crack_wake_pos:c1"))), "wake_faces: {wake_faces:?}");
        assert!(wake_faces.iter().any(|v| v.as_str().is_some_and(|n| n.starts_with("crack_wake_neg:c1"))), "wake_faces: {wake_faces:?}");

        let cut_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;
        assert!(cut_vol < uncut_vol, "expected cut volume ({cut_vol}) < uncut volume ({uncut_vol})");
        let saved_record = s.model.crack_cavity("c1").cloned().unwrap();

        // A failing replace: true must leave both the recorded cavity and the cut body untouched.
        let bad_replace = json!({
            "prefix": "c1",
            "host_body": "NoSuchBody",
            "replace": true,
            "curve": {
                "kind": "constructor",
                "curve_kind": "semi_elliptical_surface",
                "a": "10 mm",
                "c": "15 mm",
                "t": "40 mm",
                "point": [0.025, 0.020, 0.040],
                "tangent": [-1.0, 0.0, 0.0],
                "crack_normal": [0.0, 1.0, 0.0]
            }
        });
        assert!(s.execute("geometry.crack_cavity", &bad_replace).is_err());
        assert_eq!(s.model.crack_cavity("c1"), Some(&saved_record));
        let after_failed_replace_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;
        assert!((after_failed_replace_vol - cut_vol).abs() < 1e-6, "expected preserved cut volume: {after_failed_replace_vol} vs {cut_vol}");

        // Deleting the cavity must restore the uncut host body volume and clear cavity_cuts.
        let del = s.execute("geometry.crack_cavity.delete", &json!({"prefix": "c1"})).unwrap();
        assert_eq!(del["deleted"], "c1");
        assert!(s.model.crack_cavity("c1").is_none());
        assert!(s.design.as_ref().unwrap().cavity_cuts.is_empty());
        let restored_vol = s.design.as_ref().unwrap().bodies[0].measure().unwrap().volume;
        assert!((restored_vol - uncut_vol).abs() < 1e-4, "expected restored uncut volume ({uncut_vol}), got {restored_vol}");
    }
}
