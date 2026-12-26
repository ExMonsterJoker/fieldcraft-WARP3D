use super::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
fn folder() -> PathBuf {
    let path = std::env::temp_dir().join(format!("fieldcraft-deck-read-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn bar() -> Session {
    let mut s = Session::default();
    super::super::define::tests::tagged_bar(&mut s);
    s.run_script(&json!([
        {"command":"model.units","params":{"system":"mm-t-s-N-MPa"}},
        {"command":"model.set.create","params":{"name":"all","geometry":[{"body":"Bar"}]}},
        {"command":"model.set.create","params":{"name":"root","geometry":[{"body":"Bar","face":"left"}]}},
        {"command":"model.set.create","params":{"name":"end","geometry":[{"body":"Bar","face":"right"}]}},
        {"command":"model.material.create","params":{"name":"Steel","elastic":{"type":"isotropic","young":"210 GPa","poisson":0.3},"density":"7850 kg/m^3"}},
        {"command":"model.section.create","params":{"name":"BarSection","set":"all","material":"Steel","kind":{"type":"solid"},"formulation":{"incompatible_modes":true}}}
    ])).unwrap();
    constrain(&mut s);
    s
}

fn constrain(s: &mut Session) {
    s.run_script(&json!([
        {"command":"model.boundary_condition.create","params":{"name":"clamp","type":"fixed","target":{"set":"root"}}},
        {"command":"model.load.create","params":{"name":"push","type":"force","target":{"set":"end"},"vector":["0 N","0 N","-100 N"]}},
        {"command":"model.step.create","params":{"name":"Bend","procedure":{"type":"static"},"boundary_conditions":["clamp"],"loads":["push"]}}
    ]))
    .unwrap();
}

fn assert_unchanged(s: &Session, before: &Session) {
    assert_eq!(s.model, before.model);
    assert_eq!(s.document(), before.document());
    assert_eq!(s.journal, before.journal);
    assert_eq!(s.results_report(), before.results_report());
    assert_eq!(s.results.len(), before.results.len());
    for (name, (revision, result)) in &before.results {
        let (kept_revision, kept) = s.results.get(name).unwrap();
        assert_eq!(revision, kept_revision);
        assert!(std::sync::Arc::ptr_eq(result, kept));
    }
    assert_eq!(s.undo_depth(), before.undo_depth());
    assert_eq!(s.revision(), before.revision());
    assert_eq!(s.opened(), before.opened());
    assert_eq!(s.is_dirty(), before.is_dirty());
    assert_eq!(s.file_access, before.file_access);
    assert_eq!(s.view, before.view);
    assert_eq!(s.design.is_some(), before.design.is_some());
    if let (Some(kept), Some(original)) = (&s.design, &before.design) {
        assert!(std::sync::Arc::ptr_eq(kept, original));
    }
}

#[test]
fn read_replaces_only_after_success_and_writer_history_solves_the_same() {
    let dir = folder();
    let path = dir.join("original.inp");
    let mut s = bar();
    let original = s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
    s.execute("deck.write", &json!({"format":"abaqus","path":path})).unwrap();
    s.path = Some(dir.join("previous.fieldcraft").to_string_lossy().into_owned());
    let result = s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    assert_eq!(result["nodes"], 12);
    assert_eq!(result["elements"]["hex8"], 2);
    assert_eq!(result["steps"], 1);
    assert_eq!(result["boundary_conditions"], 1);
    assert_eq!(result["loads"], 1);
    assert_eq!(result["units"], "mm-t-s-N-MPa");
    assert_eq!(result["history_imported"], true);
    assert!(!s.model.steps().is_empty() && !s.model.loads().is_empty() && !s.model.boundary_conditions().is_empty());
    assert_eq!(s.undo_depth(), (0, 0));
    assert!(s.journal.is_empty() && s.path.is_none() && s.result("Bend").is_none() && s.is_dirty());
    assert!(s.design.is_none() && s.surfaces.is_empty());
    let resumed = s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
    let before = original["max_displacement"]["value"].as_f64().unwrap();
    let after = resumed["max_displacement"]["value"].as_f64().unwrap();
    assert!((before - after).abs() <= before.abs() * 1e-12, "{before} vs {after}");
    assert_eq!(original["max_displacement"]["node"], resumed["max_displacement"]["node"]);
}

#[test]
fn writer_roundtrips_fixed_and_symmetry_conditions_with_shared_nodes() {
    let dir = folder();
    let path = dir.join("shared-boundary.inp");
    let mut s = bar();
    s.execute("model.boundary_condition.create", &json!({"name":"sym","type":"symmetry","target":{"set":"all"},"plane":"x"})).unwrap();
    s.execute("model.step.activate", &json!({"step":"Bend","boundary_conditions":["sym"]})).unwrap();
    let original = s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
    s.execute("deck.write", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    assert_eq!(s.model.steps().len(), 1);
    assert_eq!(s.model.steps()[0].boundary_conditions.len(), 2);
    assert!(
        s.model
            .boundary_conditions()
            .values()
            .any(|bc| matches!(bc, fieldcraft_model::BoundaryCondition::Fixed { target: fieldcraft_model::Target::Set(set) } if set == "root"))
    );
    assert!(s.model.boundary_conditions().values().any(|bc| matches!(bc, fieldcraft_model::BoundaryCondition::Symmetry { target: fieldcraft_model::Target::Set(set), plane: fieldcraft_model::Symmetry::X } if set == "all")));
    let resumed = s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
    let before = original["max_displacement"]["value"].as_f64().unwrap();
    let after = resumed["max_displacement"]["value"].as_f64().unwrap();
    assert!((before - after).abs() <= before.abs() * 1e-12, "{before} vs {after}");
    assert_eq!(original["max_displacement"]["node"], resumed["max_displacement"]["node"]);
}

#[test]
fn command_built_four_node_total_force_roundtrips_through_multiple_steps() {
    let dir = folder();
    let path = dir.join("multi-step.inp");
    let mut s = bar();
    s.execute("model.step.create", &json!({"name":"Hold","procedure":{"type":"static"},"boundary_conditions":["clamp"],"loads":["push"]})).unwrap();
    s.execute("model.step.create", &json!({"name":"Modes","procedure":{"type":"frequency","modes":2},"boundary_conditions":["clamp"]})).unwrap();
    s.execute("deck.write", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    assert_eq!(s.model.steps().iter().map(|step| step.name.as_str()).collect::<Vec<_>>(), ["Bend", "Hold", "Modes"]);
    assert_eq!(s.model.boundary_conditions().len(), 1);
    assert_eq!(s.model.loads().len(), 1);
    let Some(fieldcraft_model::Load::Force {
        target: fieldcraft_model::Target::Set(set),
        vector,
        distribution: fieldcraft_model::Distribution::PerNode,
    }) = s.model.loads().values().next()
    else {
        panic!("{:?}", s.model.loads());
    };
    assert_eq!(set, "end");
    assert_eq!(*vector, [0.0, 0.0, -25.0]);
    assert_eq!(s.model.set(set).map(|set| set.nodes.len()), Some(4));
    assert_eq!(s.model.steps()[0].loads, s.model.steps()[1].loads);
    assert!(s.execute("solve.static", &json!({"step":"Hold"})).is_ok());
}

#[test]
fn every_read_error_keeps_model_results_path_undo_and_unsaved_work() {
    let dir = folder();
    let path = dir.join("bad.inp");
    let mut s = bar();
    s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
    s.execute("file.save_as", &json!({"path":dir.join("saved.fieldcraft"),"results":true})).unwrap();
    s.execute("mesh.node.add", &json!({"label":99,"xyz":["5 mm","0 mm","0 mm"]})).unwrap();
    assert!(s.is_dirty());
    let before = s.clone();
    for text in [
        "",
        "*HEADING\nTitle\n",
        "*UNKNOWN\ndata\n",
        "*NSET,NSET=Empty\n",
        "*NODE\n0,0,0,0",
        "*NODE\n1,0,0,0\n*ELEMENT,TYPE=C3D4\n1,1,2,3,4",
        "*INCLUDE,INPUT=secret.inp",
        "*STEP\n*NODE\n9,1,2,3",
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(s.execute("deck.read", &json!({"format":"abaqus","path":path})).is_err(), "{text}");
        assert_unchanged(&s, &before);
    }
    std::fs::write(&path, [0xff, 0xfe]).unwrap();
    for params in [
        json!({"format":"abaqus","path":path}),
        json!({"format":"nastran","path":path}),
        json!({"format":"abaqus"}),
        json!({"format":"abaqus","path":dir}),
        json!({"format":"abaqus","path":"/dev/zero"}),
        json!({"format":"abaqus","path":"x".repeat(100_000)}),
        json!({"format":"abaqus","path":path,"units":"guess"}),
    ] {
        assert!(s.execute("deck.read", &params).is_err());
        assert_unchanged(&s, &before);
    }
    // The existing undo stack is still usable, not merely the same depth.
    s.execute("edit.undo", &json!({})).unwrap();
    assert!(s.model.node(99).is_none());
}

#[test]
fn cooperative_read_cancellation_preserves_the_whole_previous_session() {
    let dir = folder();
    let path = dir.join("original.inp");
    let mut s = bar();
    s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
    s.execute("deck.write", &json!({"format":"abaqus","path":path})).unwrap();
    s.path = Some(dir.join("prior.fieldcraft").to_string_lossy().into_owned());
    let before = s.clone();
    let progress = fieldcraft_model::progress::Progress::new();
    progress.cancel();
    let error =
        fieldcraft_model::progress::scoped(Some(progress), || s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})))
            .unwrap_err();
    assert!(error.is_cancelled(), "{error}");
    assert_unchanged(&s, &before);
    // Neither cancellation nor its reporter poisons the next ordinary import.
    assert!(s.execute("deck.read", &json!({"format":"abaqus","path":path})).is_ok());
}

#[test]
fn read_roots_default_units_and_unknown_output_are_explicit() {
    let dir = folder();
    let allowed = dir.join("allowed");
    std::fs::create_dir(&allowed).unwrap();
    let path = allowed.join("mesh.inp");
    let outside = dir.join("outside.inp");
    let text = format!("*NODE\n1,1,0,0\n{}", "*IGNORED\n".repeat(120));
    std::fs::write(&path, &text).unwrap();
    std::fs::write(&outside, &text).unwrap();
    let mut s = bar();
    s.execute("model.units", &json!({"system":"in-lbf-s-psi","overrides":{"length":"mm"}})).unwrap();
    s.file_access = fieldcraft_io::roots::Roots::new(Some(&allowed), None).unwrap();
    let before = s.clone();
    assert!(s.execute("deck.read", &json!({"format":"abaqus","path":outside})).is_err());
    assert_unchanged(&s, &before);
    let reply = s.execute("deck.read", &json!({"format":"abaqus","path":path})).unwrap();
    assert_eq!(reply["units"], "in-lbf-s-psi");
    assert_eq!(reply["unknown_count"], 120);
    assert_eq!(reply["unknown"].as_array().unwrap().len(), 100);
    let inch = fieldcraft_model::units::Quantity::Length.parse("1 in", crate::units::si()).unwrap();
    assert_eq!(s.model.node(1).unwrap().xyz, [inch, 0., 0.]);
    assert_eq!(s.file_access, before.file_access);
}

#[test]
fn the_session_import_caps_bound_the_read() {
    let dir = folder();
    let path = dir.join("original.inp");
    let mut s = bar();
    s.execute("deck.write", &json!({"format":"abaqus","path":path})).unwrap();
    for limits in [
        crate::Limits { max_import_nodes: 11, ..crate::Limits::default() },
        crate::Limits { max_import_elements: 1, ..crate::Limits::default() },
        crate::Limits { max_import_members: 4, ..crate::Limits::default() },
    ] {
        s.limits = limits;
        let before = s.clone();
        let error = s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap_err().to_string();
        assert!(error.contains("limit"), "{error}");
        assert_unchanged(&s, &before);
    }
    s.limits = crate::Limits { max_import_nodes: 12, max_import_elements: 2, ..crate::Limits::default() };
    assert!(s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).is_ok());
    assert_eq!(s.limits.max_import_nodes, 12, "the new document keeps the session's caps");
}

/// Relative agreement of a solve before and after a write → read round trip: the deck carries
/// every number exactly (`numbers_read_back_exactly` in the decks tests), so the two solves differ
/// only by round-off; the bar the other round-trip tests here use.
const ROUND_TRIP: f64 = 1e-12;

/// Equal within [`ROUND_TRIP`] relative to `scale`, the magnitude the values are measured against.
fn close(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= scale * ROUND_TRIP
}

/// The oracle's recipe with `solve.static` and (optionally) the commands it names dropped, plus `model.units`
/// first so its millimetre and MPa numbers mean what they say.
fn recipe_commands(recipe: &str, dropped: impl Fn(&Value) -> bool) -> Value {
    let commands: Vec<Value> = serde_json::from_str::<Vec<Value>>(recipe).unwrap().into_iter().filter(|command| !dropped(command)).collect();
    let mut script = vec![json!({"command":"model.units","params":{"system":"mm-t-s-N-MPa"}})];
    script.extend(commands);
    Value::Array(script)
}

fn is_command(command: &Value, id: &str) -> bool {
    command["command"].as_str() == Some(id)
}

/// Two oracle recipes in generalized plane strain: the model's section, reference point and reference-point
/// loads survive deck.write and deck.read, and the static solve gives the same displacements.
#[test]
fn generalized_plane_strain_oracle_models_read_back_and_solve_the_same() {
    let cases = [
        ("tension", include_str!("../../../../../tests/oracle/generalized-plane-strain-tension/recipe.json")),
        ("bending", include_str!("../../../../../tests/oracle/generalized-plane-strain-bending/recipe.json")),
    ];
    for (case, recipe) in cases {
        let dir = folder();
        let path = dir.join(format!("{case}.inp"));
        let mut s = Session::default();
        s.run_script(&recipe_commands(recipe, |command| is_command(command, "solve.static"))).unwrap();
        let before_point = s.model.reference_points().values().next().cloned().unwrap();
        let original = s.execute("solve.static", &json!({})).unwrap();
        s.execute("deck.write", &json!({"format":"abaqus","path":path})).unwrap();
        s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();

        let points: Vec<_> = s.model.reference_points().values().collect();
        assert_eq!(points.len(), 1, "{case}: one reference point");
        assert_eq!(points[0].label, before_point.label, "{case}: label");
        assert!(points[0].xyz.iter().zip(before_point.xyz).all(|(a, b)| close(*a, b, 1.0)), "{case}: xyz {:?}", points[0].xyz);
        let sections: Vec<_> = s.model.sections().values().collect();
        assert_eq!(sections.len(), 1, "{case}: one section");
        assert!(matches!(sections[0].kind, fieldcraft_model::SectionKind::GeneralizedPlaneStrain { .. }), "{case}");
        assert!(sections[0].reference_point.is_some(), "{case}: the section names its reference point");
        let loads_on_point = s.model.steps()[0]
            .loads
            .iter()
            .filter(|name| {
                use fieldcraft_model::{Load, Target};
                matches!(
                    s.model.load(name),
                    Some(Load::Force { target: Target::ReferencePoint(_), .. } | Load::Moment { target: Target::ReferencePoint(_), .. })
                )
            })
            .count();
        assert!(loads_on_point >= 1, "{case}: a load on the reference point");

        let resumed = s.execute("solve.static", &json!({})).unwrap();
        let scale = original["max_displacement"]["value"].as_f64().unwrap();
        assert_eq!(original["max_displacement"]["node"], resumed["max_displacement"]["node"], "{case}");
        assert!(close(scale, resumed["max_displacement"]["value"].as_f64().unwrap(), scale), "{case}: max displacement");
        let (before, after) = (&original["reference_points"][0]["displacement"], &resumed["reference_points"][0]["displacement"]);
        for (a, b) in before.as_array().unwrap().iter().zip(after.as_array().unwrap()) {
            assert!(close(a.as_f64().unwrap(), b.as_f64().unwrap(), scale), "{case}: reference point {before} vs {after}");
        }
    }
}

/// The NAFEMS LE7 axisymmetric shell (its pressure swapped for a ring force) keeps its shell section and its
/// beam2 meridian through deck.write and deck.read, and solves the same.
#[test]
fn axisymmetric_shell_model_reads_back_and_solves_the_same() {
    let dir = folder();
    let path = dir.join("shell.inp");
    let recipe = include_str!("../../../../../tests/oracle/nafems-le7-axisymmetric-shell/recipe.json");
    let dropped = |command: &Value| {
        is_command(command, "solve.static") || is_command(command, "model.step.create") || command["params"]["name"].as_str() == Some("pressure")
    };
    let mut script = recipe_commands(recipe, dropped);
    let ring = json!([
        {"command":"model.load.create","params":{"name":"ring","type":"force","target":{"set":"F"},"vector":[1.0,0,0]}},
        {"command":"model.step.create","params":{"name":"Ring","procedure":{"type":"static"},"boundary_conditions":["F","A"],"loads":["ring"]}}
    ]);
    script.as_array_mut().unwrap().extend(ring.as_array().unwrap().iter().cloned());
    let mut s = Session::default();
    s.run_script(&script).unwrap();
    let section = s.model.sections().values().next().unwrap().clone();
    let original = s.execute("solve.static", &json!({"step":"Ring"})).unwrap();
    s.execute("deck.write", &json!({"format":"abaqus","path":path})).unwrap();
    s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();

    let read = s.model.sections().values().next().unwrap();
    match (&read.kind, &section.kind) {
        (
            fieldcraft_model::SectionKind::AxisymmetricShell { thickness: got },
            fieldcraft_model::SectionKind::AxisymmetricShell { thickness: want },
        ) => {
            assert!(close(*got, *want, *want), "thickness {got} vs {want}");
        }
        other => panic!("section kind: {other:?}"),
    }
    assert!(s.model.elements().values().all(|element| element.kind == fieldcraft_model::ElementKind::Beam2), "every element is beam2");
    let resumed = s.execute("solve.static", &json!({"step":"Ring"})).unwrap();
    let scale = original["max_displacement"]["value"].as_f64().unwrap();
    assert_eq!(original["max_displacement"]["node"], resumed["max_displacement"]["node"]);
    assert!(close(scale, resumed["max_displacement"]["value"].as_f64().unwrap(), scale), "max displacement");
}

/// The solved displacement of every node of `step`, in node order.
fn displacement_field(s: &Session, step: &str) -> Vec<(u32, [f64; 3])> {
    match s.result(step).map(|r| r.as_ref()) {
        Some(crate::StepResult::Implicit(fieldcraft_solver::StepResult::Static(r))) => {
            r.nodes.iter().copied().zip(r.displacement.iter().copied()).collect()
        }
        other => panic!("no static result for {step}: {}", other.is_some()),
    }
}

/// Solves the first step of an oracle recipe, writes the model, reads it back and solves it again: every node's
/// displacement must agree component by component, sign included. Returns the two solves' replies and the largest
/// displacement component.
fn assert_same_field_after_round_trip(case: &str, recipe: &str) -> (Value, Value, f64) {
    let path = folder().join(format!("{case}.inp"));
    let mut s = Session::default();
    s.run_script(&recipe_commands(recipe, |command| is_command(command, "solve.static"))).unwrap();
    let step = s.model.steps()[0].name.clone();
    let original = s.execute("solve.static", &json!({ "step": step })).unwrap();
    let before = displacement_field(&s, &step);
    s.execute("deck.write", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    let read = s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    assert_eq!(read["history_imported"], true, "{case}: {read}");
    let resumed = s.execute("solve.static", &json!({ "step": step })).unwrap();
    let after = displacement_field(&s, &step);
    let scale = before.iter().flat_map(|(_, u)| u.iter().map(|v| v.abs())).fold(0.0, f64::max);
    assert!(scale > 0.0, "{case}");
    assert_eq!(before.len(), after.len(), "{case}");
    for ((n, u), (m, v)) in before.iter().zip(&after) {
        assert_eq!(n, m, "{case}");
        for k in 0..3 {
            assert!(close(u[k], v[k], scale), "{case}: node {n} component {k}: {} vs {}", u[k], v[k]);
        }
    }
    (original, resumed, scale)
}

/// NAFEMS LE7 with axisymmetric shells under its internal pressure (element `*DLOAD` P) solves to the same displacement field, node by node and sign by sign, after a round trip: a pressure read with the wrong sign or on the wrong edges would move it.
#[test]
fn pressurised_axisymmetric_shell_model_solves_the_same_field() {
    let recipe = include_str!("../../../../../tests/oracle/nafems-le7-axisymmetric-shell/recipe.json");
    assert_same_field_after_round_trip("le7-shell", recipe);
}

/// Lamé's closed-ended cylinder in generalized plane strain, its bore pressure a `*DSLOAD` P on element edges and its cap force on the reference point, solves to the same field and the same reference-point motion after a round trip.
#[test]
fn pressurised_generalized_plane_strain_model_solves_the_same_field() {
    let recipe = include_str!("../../../../../tests/oracle/lame-cylinder-generalized-plane-strain/recipe.json");
    let (before, after, scale) = assert_same_field_after_round_trip("lame-cpeg", recipe);
    let motion = |reply: &Value| reply["reference_points"][0]["displacement"].as_array().unwrap().clone();
    let (before, after) = (motion(&before), motion(&after));
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(&after) {
        assert!(close(a.as_f64().unwrap(), b.as_f64().unwrap(), scale), "reference point {before:?} vs {after:?}");
    }
}

/// A row on the set of every node, reference node included, splits by direction: 1-2 reach the mesh and 3-5 the reference point. With the plate held in plane, the thickness force stretches it by F·L/(D·A), D the constrained modulus.
#[test]
fn generalized_plane_strain_rows_on_a_set_with_the_reference_node_solve_to_theory() {
    let deck = "*NODE\n1,0.,0.,0.\n2,2.,0.,0.\n3,2.,1.,0.\n4,0.,1.,0.\n900,1.,0.5,0.\n*NSET,NSET=NALL\n1,2,3,4,900\n*ELEMENT,TYPE=CPEG4,ELSET=all\n1,1,2,3,4\n*MATERIAL,NAME=Steel\n*ELASTIC\n210000.,0.3\n*DENSITY\n7.85e-9\n*SOLID SECTION,ELSET=all,MATERIAL=Steel,REF NODE=900\n2.\n*STEP,NAME=Load\n*STATIC\n*BOUNDARY\nNALL,1,2,0.\n*CLOAD\nNALL,3,5.\n*END STEP\n";
    let path = folder().join("wider-set.inp");
    std::fs::write(&path, deck).unwrap();
    let mut s = Session::default();
    s.execute("deck.read", &json!({"format":"abaqus","path":path,"units":"mm-t-s-N-MPa"})).unwrap();
    let reply = s.execute("solve.static", &json!({"step":"Load"})).unwrap();
    let (young, nu, thickness, area, force) = (210_000.0_f64, 0.3_f64, 2.0, 2.0, 5.0);
    let constrained = young * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let expected = force * thickness / (constrained * area);
    let uz = reply["reference_points"][0]["displacement"][2].as_f64().unwrap();
    assert!(close(uz, expected, expected), "Uz {uz} vs {expected}");
}

#[cfg(feature = "warp3d")]
fn bar_full_hex8() -> Session {
    let mut s = Session::default();
    super::super::define::tests::tagged_bar(&mut s);
    s.run_script(&json!([
        {"command":"model.units","params":{"system":"mm-t-s-N-MPa"}},
        {"command":"model.set.create","params":{"name":"all","geometry":[{"body":"Bar"}]}},
        {"command":"model.set.create","params":{"name":"root","geometry":[{"body":"Bar","face":"left"}]}},
        {"command":"model.set.create","params":{"name":"end","geometry":[{"body":"Bar","face":"right"}]}},
        {"command":"model.material.create","params":{"name":"Steel","elastic":{"type":"isotropic","young":"210 GPa","poisson":0.3},"density":"7850 kg/m^3"}},
        {"command":"model.section.create","params":{"name":"BarSection","set":"all","material":"Steel","kind":{"type":"solid"}}}
    ])).unwrap();
    constrain(&mut s);
    s
}

#[cfg(feature = "warp3d")]
mod warp3d_tests {
    use super::*;

    #[test]
    fn warp3d_write_then_read_round_trips_and_solves_identically_after_reconstraining() {
        let dir = folder();
        let path = dir.join("bar_warp3d.inp");
        let mut s = bar_full_hex8();
        let original = s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
        s.execute("deck.write", &json!({"format":"warp3d","path":path})).unwrap();
        s.path = Some(dir.join("previous.fieldcraft").to_string_lossy().into_owned());

        let result = s.execute("deck.read", &json!({"format":"warp3d","path":path,"units":null})).unwrap();
        assert_eq!(result["format"], "warp3d");
        assert_eq!(result["units"], "mm-t-s-N-MPa");
        assert_eq!(result["units_source"], "header");
        assert_eq!(result["nodes"], 12);
        assert_eq!(result["elements"]["hex8"], 2);
        assert_eq!(result["boundary_conditions"], 1);
        assert_eq!(result["loads"], 1);
        assert_eq!(result["includes_read"], json!([]));
        assert_eq!(result["history_imported"], false);
        assert_eq!(result["stopped_at"]["reason"], "compute");
        assert_eq!(result["stopped_at"]["file"], "bar_warp3d.inp");
        assert!(result["stopped_at"]["line"].as_u64().unwrap() > 0);
        assert!(!result["unknown"].as_array().unwrap().iter().any(|u| u["keyword"] == "compute"));
        assert_eq!(result["post_compute"]["compute_count"], 1);
        assert_eq!(result["post_compute"]["output_count"], 4);
        assert_eq!(result["post_compute"]["domain_count"], 0);
        assert_eq!(result["post_compute"]["unopened_includes"], json!([]));
        assert_eq!(result["post_compute"]["unopened_include_count"], 0);
        assert_eq!(result["post_compute"]["mutations"], json!([]));
        assert_eq!(result["post_compute"]["truncated"], false);
        assert!(s.model.steps().is_empty());
        assert_eq!(s.model.boundary_conditions().len(), 1);
        assert_eq!(s.model.loads().len(), 1);
        assert_eq!(s.undo_depth(), (0, 0));
        assert!(s.journal.is_empty() && s.path.is_none() && s.result("Bend").is_none() && s.is_dirty());

        let bcs: Vec<String> = s.model.boundary_conditions().keys().cloned().collect();
        let lds: Vec<String> = s.model.loads().keys().cloned().collect();
        s.execute("model.step.create", &json!({"name":"Bend","procedure":{"type":"static"},"boundary_conditions":bcs,"loads":lds})).unwrap();
        let resumed = s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
        let before = original["max_displacement"]["value"].as_f64().unwrap();
        let after = resumed["max_displacement"]["value"].as_f64().unwrap();
        assert!((before - after).abs() <= before.abs() * 1e-7, "{before} vs {after}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warp3d_units_precedence_null_empty_refusal_and_header_validation() {
        let dir = folder();
        let mut s = bar_full_hex8();
        s.execute("model.units", &json!({"system":"in-lbf-s-psi","overrides":{"length":"mm"}})).unwrap();
        let before = s.clone();

        // 1. Explicit units > Header > Session, and `"units": null` acts as omitted for both formats.
        let header_path = dir.join("with_header.inp");
        std::fs::write(
        &header_path,
        "! fieldcraft-units: m-kg-s-N-Pa\nmaterial S\n  properties linear e 2e11 nu 0.3\ncoordinates\n  1 2.0 0.0 0.0\n  2 3.0 0.0 0.0\n  3 2.0 1.0 0.0\n  4 2.0 0.0 1.0\nincidences\n  1 1 2 3 4\nelements\n  1 type tet4 linear material S\n",
    )
    .unwrap();
        let abaqus_null_path = dir.join("abaqus_null.inp");
        std::fs::write(&abaqus_null_path, "*NODE\n1,1,0,0\n").unwrap();

        // Explicit overrides header.
        let mut s_exp = bar_full_hex8();
        let r_exp = s_exp.execute("deck.read", &json!({"format":"warp3d","path":header_path,"units":"mm-t-s-N-MPa"})).unwrap();
        assert_eq!(r_exp["units"], "mm-t-s-N-MPa");
        assert_eq!(r_exp["units_source"], "explicit");
        assert!((s_exp.model.node(1).unwrap().xyz[0] - 0.002).abs() < 1e-12);

        // `units: null` auto-detects header.
        let mut s_hdr = bar_full_hex8();
        let r_hdr = s_hdr.execute("deck.read", &json!({"format":"warp3d","path":header_path,"units":null})).unwrap();
        assert_eq!(r_hdr["units"], "m-kg-s-N-Pa");
        assert_eq!(r_hdr["units_source"], "header");
        assert!((s_hdr.model.node(1).unwrap().xyz[0] - 2.0).abs() < 1e-12);
        assert!(r_hdr.get("unknown").is_some());
        assert!(r_hdr.get("post_compute").is_none());

        // `units: null` on Abaqus falls back to session preset without leaking WARP3D-only fields.
        let mut s_abq = bar_full_hex8();
        s_abq.execute("model.units", &json!({"system":"in-lbf-s-psi"})).unwrap();
        let r_abq = s_abq.execute("deck.read", &json!({"format":"abaqus","path":abaqus_null_path,"units":null})).unwrap();
        assert_eq!(r_abq["units"], "in-lbf-s-psi");
        assert!(r_abq.get("units_source").is_none());
        assert!(r_abq.get("stopped_at").is_none());
        assert!(r_abq.get("includes_read").is_none());
        assert!(r_abq.get("post_compute").is_none());

        // 2. Headerless WARP3D falls back to session display preset (ignoring overrides) and warns.
        let headerless = dir.join("headerless.inp");
        std::fs::write(&headerless, "coordinates\n  1 1.0 0.0 0.0\n").unwrap();
        let r_sess = s.execute("deck.read", &json!({"format":"warp3d","path":headerless})).unwrap();
        assert_eq!(r_sess["units"], "in-lbf-s-psi");
        assert_eq!(r_sess["units_source"], "session");
        assert!(r_sess.get("post_compute").is_none());
        assert!(r_sess["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap_or("").contains("in-lbf-s-psi")));
        let inch = fieldcraft_model::units::Quantity::Length.parse("1 in", crate::units::si()).unwrap();
        assert_eq!(s.model.node(1).unwrap().xyz, [inch, 0.0, 0.0]);

        // 3. Malformed header & empty-model deck leave prior session untouched.
        let mut s_guard = before.clone();
        let bad_hdr = dir.join("bad_hdr.inp");
        std::fs::write(&bad_hdr, "! fieldcraft-units: nope\ncoordinates\n  1 0 0 0\n").unwrap();
        let err = s_guard.execute("deck.read", &json!({"format":"warp3d","path":bad_hdr})).unwrap_err();
        assert!(matches!(err, EngineError::Params(_)), "{err:?}");
        assert_unchanged(&s_guard, &before);

        let empty_deck = dir.join("empty.inp");
        std::fs::write(&empty_deck, "structure empty\nblocking automatic\ncompute displacements\n").unwrap();
        let err = s_guard.execute("deck.read", &json!({"format":"warp3d","path":empty_deck})).unwrap_err();
        assert!(matches!(&err, EngineError::Param(p) if p.path == "path"), "{err:?}");
        assert_unchanged(&s_guard, &before);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warp3d_comments_encoding_errors_and_cancellation() {
        let dir = folder();
        let mut s = bar_full_hex8();
        s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
        let before = s.clone();

        // Latin-1 inside col-1 & `$` comments succeeds; active Latin-1 fails with Params (not Param).
        let latin1_ok = dir.join("latin1_ok.inp");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"! Latin-1 comment \xff\xfe\n");
        bytes.extend_from_slice(b"! fieldcraft-units: m-kg-s-N-Pa\n");
        bytes.extend_from_slice(b"coordinates $ post-dollar \xff\n  1 1.0 2.0 3.0\n");
        std::fs::write(&latin1_ok, &bytes).unwrap();
        assert!(s.execute("deck.read", &json!({"format":"warp3d","path":latin1_ok})).is_ok());

        let mut s = before.clone();
        let latin1_bad = dir.join("latin1_bad.inp");
        std::fs::write(&latin1_bad, b"coordinates\n  1 0.0 0.0 \xff\n").unwrap();
        let err = s.execute("deck.read", &json!({"format":"warp3d","path":latin1_bad})).unwrap_err();
        assert!(matches!(err, EngineError::Params(_)), "{err:?}");
        assert_unchanged(&s, &before);

        // Unsupported feature maps to EngineError::Deck(Unsupported { format: "warp3d", .. }), not Param.
        let unsup = dir.join("unsup.inp");
        std::fs::write(&unsup, "restart\n").unwrap();
        let err = s.execute("deck.read", &json!({"format":"warp3d","path":unsup})).unwrap_err();
        assert!(matches!(err, EngineError::Deck(fieldcraft_decks::Error::Unsupported { format: "warp3d", .. })), "{err:?}");
        assert_unchanged(&s, &before);

        // Limit maps to EngineError::Deck(Limit(_)).
        s.limits.max_import_members = 2;
        let bomb = dir.join("bomb.inp");
        std::fs::write(&bomb, "list n 1-100\n").unwrap();
        let err = s.execute("deck.read", &json!({"format":"warp3d","path":bomb})).unwrap_err();
        assert!(matches!(err, EngineError::Deck(fieldcraft_decks::Error::Limit(_))), "{err:?}");
        s.limits = before.limits;
        assert_unchanged(&s, &before);

        // `EngineError::Param` only for `format`, `path`, `units`.
        for (expected_key, bad_params) in [
            ("format", json!({"format":"nope","path":latin1_ok})),
            ("path", json!({"format":"warp3d","path":""})),
            ("units", json!({"format":"warp3d","path":latin1_ok,"units":"bad"})),
            ("units", json!({"format":"warp3d","path":latin1_ok,"units":42})),
        ] {
            let err = s.execute("deck.read", &bad_params).unwrap_err();
            assert!(matches!(&err, EngineError::Param(p) if p.path == expected_key), "{expected_key}: {err:?}");
            assert_unchanged(&s, &before);
        }

        // Cooperative cancellation preserves prior session.
        let mut big = String::from("! fieldcraft-units: m-kg-s-N-Pa\ncoordinates\n");
        for i in 1..=600 {
            big.push_str(&format!("  {i} 0.0 0.0 0.0\n"));
        }
        let cancel_path = dir.join("cancel.inp");
        std::fs::write(&cancel_path, &big).unwrap();
        let progress = fieldcraft_model::progress::Progress::new();
        progress.cancel();
        let err = fieldcraft_model::progress::scoped(Some(progress), || s.execute("deck.read", &json!({"format":"warp3d","path":cancel_path})))
            .unwrap_err();
        assert!(err.is_cancelled(), "{err}");
        assert_unchanged(&s, &before);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warp3d_includes_macros_bcs_loads_and_resolve() {
        let dir = folder();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("params.inp"), "*parameter E0 = '2.0e11' Y0 = '2.0e8' NEXP = '5'\n").unwrap();
        std::fs::write(
            dir.join("sub/mesh.inp"),
            "coordinates\n  1 0 0 0\n  2 1 0 0\n  3 1 1 0\n  4 0 1 0\n  5 0 0 1\n  6 1 0 1\n  7 1 1 1\n  8 0 1 1\nincidences\n  1 1 2 3 4 5 6 7 8\n",
        )
        .unwrap();
        std::fs::write(dir.join("bcs_loads.inp"), "constraints\n  plane x=0 fixed\nloading p\n  element loads\n    1 face 4 pressure 100.0\n")
            .unwrap();

        let root = dir.join("root");
        std::fs::write(
        &root,
        "! fieldcraft-units: m-kg-s-N-Pa\n*input from 'params.inp'\nmaterial M\n  properties mises e @E0 nu 0.3 yld_pt @Y0 n_power @NEXP\nelements\n  1 type l3disop linear material M\n*input from 'sub/mesh.inp'\n*input 'bcs_loads.inp\ncompute displacements\n*input 'post_compute_missing.inp'\n",
    )
    .unwrap();

        let mut s = Session::default();
        let reply = s.execute("deck.read", &json!({"format":"warp3d","path":root})).unwrap();
        assert_eq!(reply["boundary_conditions"], 1);
        assert_eq!(reply["loads"], 1);
        assert_eq!(reply["includes_read"], json!(["params.inp", "sub/mesh.inp", "bcs_loads.inp"]));
        assert_eq!(reply["post_compute"]["unopened_includes"], json!(["post_compute_missing.inp"]));
        assert_eq!(reply["post_compute"]["unopened_include_count"], 1);

        let bcs: Vec<String> = s.model.boundary_conditions().keys().cloned().collect();
        let lds: Vec<String> = s.model.loads().keys().cloned().collect();
        s.execute("model.step.create", &json!({"name":"S1","procedure":{"type":"static"},"boundary_conditions":bcs,"loads":lds})).unwrap();
        assert!(s.model.resolve().is_ok(), "{:?}", s.model.check());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warp3d_include_confinement_redacts_host_paths_and_keeps_session() {
        let dir = folder();
        let deck_dir = dir.join("deck");
        let outside_dir = dir.join("outside");
        std::fs::create_dir_all(&deck_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::write(outside_dir.join("secret.inp"), "coordinates\n  1 0 0 0\n").unwrap();

        let mut s = bar_full_hex8();
        s.execute("solve.static", &json!({"step":"Bend"})).unwrap();
        let before = s.clone();
        let dir_str = dir.to_string_lossy().into_owned();

        // Unsafe lexical targets, Windows device names, ADS, and `~/`
        for bad_inc in ["../outside/secret.inp", "~/secret.inp", "/etc/passwd", "CON", "NUL.inp", "sub.inp:stream"] {
            let root = deck_dir.join("root.inp");
            std::fs::write(&root, format!("*input '{bad_inc}'\n")).unwrap();
            let err = s.execute("deck.read", &json!({"format":"warp3d","path":root})).unwrap_err();
            assert!(matches!(err, EngineError::File(fieldcraft_io::Error::Refused(_))), "{bad_inc}: {err:?}");
            assert!(!err.to_string().contains(&dir_str), "host path leaked for `{bad_inc}`: {err}");
            assert_unchanged(&s, &before);
        }

        // Cycle detection -> Refused
        std::fs::write(deck_dir.join("a.inp"), "*input 'b.inp'\n").unwrap();
        std::fs::write(deck_dir.join("b.inp"), "*input 'a.inp'\n").unwrap();
        let cyc = deck_dir.join("cyc.inp");
        std::fs::write(&cyc, "*input 'a.inp'\n").unwrap();
        let err = s.execute("deck.read", &json!({"format":"warp3d","path":cyc})).unwrap_err();
        assert!(matches!(err, EngineError::File(fieldcraft_io::Error::Refused(_))), "{err:?}");
        assert!(!err.to_string().contains(&dir_str), "host path leaked in cycle error: {err}");
        assert_unchanged(&s, &before);

        // Symlink escape inside `deck_dir` pointing to `outside_dir/secret.inp`
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside_dir.join("secret.inp"), deck_dir.join("sym.inp")).unwrap();
            let sym_root = deck_dir.join("sym_root.inp");
            std::fs::write(&sym_root, "*input 'sym.inp'\n").unwrap();
            let err = s.execute("deck.read", &json!({"format":"warp3d","path":sym_root})).unwrap_err();
            assert!(matches!(err, EngineError::File(fieldcraft_io::Error::Refused(_))), "{err:?}");
            assert!(!err.to_string().contains(&dir_str), "host path leaked in symlink error: {err}");
            assert_unchanged(&s, &before);
        }

        // Confined `s.file_access = Roots::new(Some(&deck_dir), None)` allows relative include inside `deck_dir`.
        let sub_dir = deck_dir.join("sub");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::write(sub_dir.join("ok.inp"), "coordinates\n  1 0 0 0\n").unwrap();
        let ok_root = deck_dir.join("ok_confined.inp");
        std::fs::write(&ok_root, "! fieldcraft-units: m-kg-s-N-Pa\n*input 'sub/ok.inp'\n").unwrap();
        let mut s_conf = before.clone();
        s_conf.file_access = fieldcraft_io::roots::Roots::new(Some(&deck_dir), None).unwrap();
        assert!(s_conf.execute("deck.read", &json!({"format":"warp3d","path":ok_root})).is_ok());

        // Cumulative 64 MiB cap across root + include: 33 MiB root + 33 MiB include -> Limit without leaking host path.
        let big_inc = deck_dir.join("big_inc.inp");
        let big_root = deck_dir.join("big_root.inp");
        let pad = vec![b'!'; 33 * 1024 * 1024];
        let mut inc_bytes = pad.clone();
        inc_bytes.extend_from_slice(b"\ncoordinates\n  1 0 0 0\n");
        std::fs::write(&big_inc, &inc_bytes).unwrap();
        let mut root_bytes = pad;
        root_bytes.extend_from_slice(b"\n! fieldcraft-units: m-kg-s-N-Pa\n*input 'big_inc.inp'\n");
        std::fs::write(&big_root, &root_bytes).unwrap();
        let err = s.execute("deck.read", &json!({"format":"warp3d","path":big_root})).unwrap_err();
        assert!(matches!(err, EngineError::Deck(fieldcraft_decks::Error::Limit(_))), "{err:?}");
        assert!(!err.to_string().contains(&dir_str), "host path leaked in limit error: {err}");
        assert_unchanged(&s, &before);

        // Bare-filename `deck_dir_for` fallback to `"."` and `wasm_include_refused`:
        assert_eq!(super::deck_dir_for(Path::new("root.inp")), Path::new("."));
        let wasm_err = super::wasm_include_refused("sub.inp").unwrap_err();
        assert!(matches!(wasm_err, fieldcraft_warp3d::reader::ReadError::IncludeRefused(_)), "{wasm_err:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warp3d_post_compute_benchmark_mutations_and_wasm_include_parity() {
        let dir = folder();
        let prefix = "\
! fieldcraft-units: m-kg-s-N-Pa
material Steel
  properties linear e 2.1e11 nu 0.3
coordinates
  1 0 0 0
  2 1 0 0
  3 0 1 0
  4 0 0 1
incidences
  1 1 2 3 4
elements
  1 type tet4 linear material Steel
constraints
  1 u 0 v 0 w 0
loading pull
  nodal loads
    2 force_x 10.0
";

        // 1. Clean-room 65-step fracture deck modeled on API TR 579-A Benchmark 2:
        //    2 pre-freeze skipped blocks (`blocking`, `nonlinear analysis parameters`),
        //    65 `compute displacements` + 65 `domain` + `compute domain integral` blocks.
        let mut bench = format!("{prefix}blocking automatic\nnonlinear analysis parameters\n  maximum iterations 5\n");
        for step in 1..=65 {
            bench.push_str(&format!(
                "compute displacements for loading drv step {step}\n\
             domain d_{step:02}\n\
               elements 1\n\
               list 'front'\n\
             compute domain integral\n\
             output flat text nodal displacements\n"
            ));
        }
        let bench_path = dir.join("bench65.inp");
        std::fs::write(&bench_path, &bench).unwrap();

        let mut s = Session::default();
        let r_bench = s.execute("deck.read", &json!({"format": "warp3d", "path": bench_path})).unwrap();
        assert_eq!(r_bench["unknown_count"], 2);
        assert!(!r_bench["unknown"].as_array().unwrap().iter().any(|u| u["keyword"] == "compute"));
        assert_eq!(r_bench["post_compute"]["compute_count"], 65);
        assert_eq!(r_bench["post_compute"]["domain_count"], 65);
        assert_eq!(r_bench["post_compute"]["output_count"], 65);
        assert_eq!(r_bench["post_compute"]["mutations"], json!([]));
        assert_eq!(r_bench["history_imported"], false);

        // 2. Clean-room staged `release constraints` deck: root file omits `"file"` on mutation.
        let staged_path = dir.join("staged.inp");
        std::fs::write(
            &staged_path,
            format!(
                "{prefix}compute displacements for loading drv step 1\n\
             release constraints steps 1\n\
               2 u v w\n\
             compute displacements for loading drv step 2\n"
            ),
        )
        .unwrap();
        let r_staged = s.execute("deck.read", &json!({"format": "warp3d", "path": staged_path})).unwrap();
        let muts = r_staged["post_compute"]["mutations"].as_array().unwrap();
        assert_eq!(muts.len(), 1);
        assert_eq!(muts[0]["kind"], "release_constraints");
        assert_eq!(muts[0]["count"], 1);
        assert!(muts[0].get("file").is_none());
        assert!(muts[0]["line"].as_u64().unwrap() > 0);
        assert!(r_staged["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap_or("").contains("release_constraints")));

        // 3. WASM-parity include handling: post-compute `*input` never invokes `wasm_include_refused`,
        //    while pre-compute `*input` still fails with `IncludeRefused`.
        let pre_wasm = format!("{prefix}*input 'pre.inp'\ncompute displacements\n");
        let pre_err = fieldcraft_warp3d::reader::read_with_includes(
            "pre_wasm.inp",
            pre_wasm.as_bytes(),
            None,
            fieldcraft_model::units::Preset::MKgS,
            fieldcraft_warp3d::reader::ReadLimits::default(),
            |req| super::wasm_include_refused(req.target),
        )
        .unwrap_err();
        assert!(matches!(pre_err, fieldcraft_warp3d::reader::ReadError::IncludeRefused(_)), "{pre_err:?}");

        let post_wasm = format!("{prefix}compute displacements\n*input 'post.inp'\n");
        let post_ok = fieldcraft_warp3d::reader::read_with_includes(
            "post_wasm.inp",
            post_wasm.as_bytes(),
            None,
            fieldcraft_model::units::Preset::MKgS,
            fieldcraft_warp3d::reader::ReadLimits::default(),
            |req| super::wasm_include_refused(req.target),
        )
        .unwrap();
        let pc = post_ok.post_compute.expect("post_compute");
        assert_eq!(pc.unopened_includes, vec!["post.inp"]);
        assert_eq!(pc.unopened_include_count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
