//! The solved results of a model file: per solved step what its solver reported, with the hash of the
//! definition it was solved from, so a model opens with its results and shows them without solving again.
//!
//! Format 7 packs them as a results store ([`crate::packed`]); formats 3 to 6 kept them in `results.bin`, read by
//! [`legacy`]. Every result is checked by its kind's check ([`crate::rstore::kinds::check_solved`]) before it is
//! written, and a result read back from format 7 is checked the same way before it is used.

pub mod legacy;

use fieldcraft_explicit::ExplicitResult;
use fieldcraft_lbm::FluidResult;
use fieldcraft_model::Model;
use fieldcraft_solver::StepResult;
use sha2::{Digest, Sha256};

use crate::{Error, Geometry, MAX_FILE_BYTES, Result};

/// The part's name in a format 3 to 6 file.
pub const PART: &str = "results.bin";

/// Largest results part read or written.
pub const MAX_BYTES: u64 = MAX_FILE_BYTES;

/// Most steps a results part holds.
pub const MAX_STEPS: usize = 10_000;

/// Most cells of a stored fluid grid.
pub const MAX_CELLS: usize = u32::MAX as usize;

/// Optional JSON sidecar holding per-frame, per-station fracture histories (`FORMAT_VERSION >= 7`).
pub const FRACTURE_PART: &str = "fracture.json";
/// Size cap on `fracture.json` (`64 MiB`).
pub const MAX_FRACTURE_PART_BYTES: u64 = 64 << 20;

fn default_one() -> f64 {
    1.0
}

/// Solve-time primary/secondary splitting provenance stored in format-7 `fracture.json`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SplitProvenance {
    #[serde(default)]
    pub primary_override_bcs: Vec<String>,
    #[serde(default)]
    pub thermal_as_primary: bool,
}

/// Per-ring Mode-I split driving forces (`K_I` and `T_11`) persisted on [`StationFractureRecord`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SplitRingSample {
    pub ring: usize,
    pub k_i_primary: f64,
    pub k_i_secondary: f64,
    pub t_11_primary: f64,
    pub t_11_secondary: f64,
}

/// Per-step fracture history wrapping `fracture_engine::DomainIntegralResult` without modifying
/// the upstream `WARP3D-RUST` type.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StepFractureHistory {
    pub step: String,
    pub frames: Vec<FrameFractureRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_provenance: Option<SplitProvenance>,
    /// Sparse primary-only nodal translational reactions `R_P = K u_P - f_P` (when `F_P` is
    /// constant across frames).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_reaction: Option<Vec<(u32, [f64; 3])>>,
}

/// One frame (steady state or transient time step) of crack-front domain integral results.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FrameFractureRecord {
    pub frame_index: usize,
    pub time_s: Option<f64>,
    #[serde(default = "default_one")]
    pub load_factor: f64,
    pub stations: Vec<StationFractureRecord>,
    /// Per-frame sparse primary-only reactions when `thermal_as_primary: true` varies `F_P(t_k)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_reaction: Option<Vec<(u32, [f64; 3])>>,
}

/// One crack-front station's domain integral result and local temperature at a frame.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StationFractureRecord {
    pub domain_id: String,
    pub temperature_k: Option<f64>,
    pub domain: fracture_engine::DomainIntegralResult,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_rings: Option<Vec<SplitRingSample>>,
}

/// Encode `StepFractureHistory` entries to JSON, enforcing [`MAX_FRACTURE_PART_BYTES`].
pub fn encode_fracture_history(histories: &[StepFractureHistory]) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(histories).map_err(|e| Error::Invalid(format!("`{FRACTURE_PART}`: {e}")))?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX_FRACTURE_PART_BYTES {
        return Err(Error::Limit(format!(
            "`{FRACTURE_PART}` is {} bytes (at most {MAX_FRACTURE_PART_BYTES} bytes); decimate frames via heat_frames",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Decode `StepFractureHistory` entries from `fracture.json`.
pub fn decode_fracture_history(bytes: &[u8]) -> Result<Vec<StepFractureHistory>> {
    if bytes.len() as u64 > MAX_FRACTURE_PART_BYTES {
        return Err(Error::Limit(format!("`{FRACTURE_PART}` exceeds {MAX_FRACTURE_PART_BYTES} bytes")));
    }
    serde_json::from_slice(bytes).map_err(|e| Error::Invalid(format!("`{FRACTURE_PART}`: {e}")))
}

/// A step's result as a solver reported it.
#[derive(Debug, Clone, PartialEq)]
pub enum Solved {
    /// A static, frequency, buckling, heat transfer, cavity, harmonic, magnetostatic or driven step.
    Implicit(StepResult),
    Explicit(ExplicitResult),
    Fluid(Box<FluidResult>),
    FluidFv(Box<fieldcraft_fv::result::FvResult>),
}

/// A step's result to write, borrowed.
#[derive(Debug, Clone, Copy)]
pub enum SolvedRef<'a> {
    Implicit(&'a StepResult),
    Explicit(&'a ExplicitResult),
    Fluid(&'a FluidResult),
    FluidFv(&'a fieldcraft_fv::result::FvResult),
}

impl Solved {
    pub fn as_ref(&self) -> SolvedRef<'_> {
        match self {
            Solved::Implicit(r) => SolvedRef::Implicit(r),
            Solved::Explicit(r) => SolvedRef::Explicit(r),
            Solved::Fluid(r) => SolvedRef::Fluid(r),
            Solved::FluidFv(r) => SolvedRef::FluidFv(r),
        }
    }

    pub fn step(&self) -> &str {
        self.as_ref().step()
    }
}

impl<'a> SolvedRef<'a> {
    pub fn step(&self) -> &'a str {
        match self {
            SolvedRef::Implicit(r) => r.step(),
            SolvedRef::Explicit(r) => &r.step,
            SolvedRef::Fluid(r) => &r.step,
            SolvedRef::FluidFv(r) => &r.step,
        }
    }
}

/// A step's result as a file holds it: the definition it was solved from, by its hash.
#[derive(Debug, Clone, PartialEq)]
pub struct Stored {
    /// [`definition_hash`] when the step was solved.
    pub definition: [u8; 32],
    pub result: Solved,
}

/// A step's result to write.
#[derive(Debug, Clone, Copy)]
pub struct StoredRef<'a> {
    pub definition: [u8; 32],
    pub result: SolvedRef<'a>,
}

/// The SHA-256 of what solving step `step` of `model` reads ([`Model::step_inputs`]: the mesh,
/// the definitions the step uses and the step itself) and of the geometry files the model is
/// built on (by their content's hash; a fluid step's obstacles come from them), or `None` when
/// there is no such step. A result whose step's hash is the same describes the model as it is.
pub fn definition_hash(model: &Model, step: &str, geometry: &Geometry) -> Option<[u8; 32]> {
    /// Hashes what is written to it.
    struct HashWriter(Sha256);
    impl std::io::Write for HashWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.update(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let inputs = model.step_inputs(step)?;
    let mut h = HashWriter(Sha256::new());
    serde_json::to_writer(&mut h, &inputs).ok()?;
    for source in geometry.design.iter().chain(&geometry.meshes) {
        h.0.update(b"\0");
        h.0.update(source.sha256().as_bytes());
    }
    Some(h.0.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fieldcraft_model::{InitialField, Load, NonlinearStatic, Procedure, Set, Step, Target};
    use std::collections::BTreeMap;

    #[test]
    fn definition_hash_tracks_static_initial_temperature_and_temperature_loads() {
        let mut model = Model::default();
        model.set_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_set("all", Set { nodes: vec![1], ..Set::default() }).unwrap();
        model.set_initial_field("t0", InitialField::Temperature { values: BTreeMap::from([(1, 20.0)]), source: String::new() }).unwrap();
        model.add_load("heat", Load::Temperature { target: Target::Set("all".into()), value: 100.0 }).unwrap();

        let mut s_static = Step::new("Static", Procedure::Static {});
        s_static.loads.insert("heat".into());
        model.add_step(s_static, None).unwrap();

        let mut s_nl = Step::new("NL", Procedure::NonlinearStatic(NonlinearStatic::default()));
        s_nl.loads.insert("heat".into());
        model.add_step(s_nl, None).unwrap();

        let geom = Geometry::default();
        let h_static_0 = definition_hash(&model, "Static", &geom).unwrap();
        let h_nl_0 = definition_hash(&model, "NL", &geom).unwrap();

        // Changing InitialField::Temperature changes Static's definition_hash.
        model.set_initial_field("t0", InitialField::Temperature { values: BTreeMap::from([(1, 35.0)]), source: String::new() }).unwrap();
        let h_static_init = definition_hash(&model, "Static", &geom).unwrap();
        assert_ne!(h_static_0, h_static_init, "Static definition_hash must change when InitialField::Temperature changes");

        // Changing Load::Temperature changes both Static and NonlinearStatic definition_hash.
        model.replace_load("heat", Load::Temperature { target: Target::Set("all".into()), value: 150.0 }).unwrap();
        let h_static_load = definition_hash(&model, "Static", &geom).unwrap();
        let h_nl_load = definition_hash(&model, "NL", &geom).unwrap();
        assert_ne!(h_static_init, h_static_load, "Static definition_hash must change when Load::Temperature changes");
        assert_ne!(h_nl_0, h_nl_load, "NonlinearStatic definition_hash must change when Load::Temperature changes");
    }
}
