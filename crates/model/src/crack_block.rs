//! Metadata records for curve-swept crack blocks (`mesh.crack_block`).
//!
//! Each generated crack block keeps 20 distinct node IDs per Ring-1 `Hex20` wedge in [`Model`]
//! and stores only lightweight metadata here (`FORMAT_VERSION = 7` compatible via
//! `#[serde(default, skip_serializing_if = "Vec::is_empty")]`).

use serde::{Deserialize, Serialize};

use crate::{Error, MAX_COORD, MAX_DEFINITIONS, Model, Result, check_name, context};

/// Crack-tip ring-1 topology and singularity mode for curve-swept `Hex20`/`Hex20R` blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TipMode {
    /// Collapsed wedge with 20 distinct node IDs per element, radial mid-sides at `L/4`, straight
    /// Ring-1 outer circumferential chords (`delta = 0`), and solver-level `<prefix>_tip_tied`
    /// DOF equality reduction (Barsoum 1977; Manu 1983; Dhondt 1993).
    #[default]
    CollapsedQuarterPoint,
    /// Collapsed wedge with 20 distinct untied coincident node IDs per element and radial
    /// mid-sides at `L/2` for small-strain EPFM blunting (`Hex20R`).
    CollapsedBluntingMidpoint,
    /// Uncollapsed tubular notch with positive root radius `rho_0` (metres, SI).
    KeyholeRootRadius(f64),
}

impl TipMode {
    /// Validates parameters carried by the tip mode.
    pub fn validate(self) -> Result<()> {
        if let TipMode::KeyholeRootRadius(rho_0) = self
            && (!rho_0.is_finite() || rho_0 <= 0.0 || rho_0 > MAX_COORD)
        {
            return Err(Error::Invalid(format!("keyhole root radius rho_0 must be finite, positive, and <= {MAX_COORD}, got {rho_0}")));
        }
        Ok(())
    }

    /// Whether Ring-1 uses collapsed wedge elements.
    pub fn is_collapsed(self) -> bool {
        !matches!(self, TipMode::KeyholeRootRadius(_))
    }

    /// Whether Ring-1 is an uncollapsed keyhole notch with `rho_0 > 0`.
    pub fn is_keyhole(self) -> bool {
        matches!(self, TipMode::KeyholeRootRadius(_))
    }

    /// Keyhole root radius in SI metres, if [`TipMode::KeyholeRootRadius`].
    pub fn keyhole_radius(self) -> Option<f64> {
        match self {
            TipMode::KeyholeRootRadius(rho_0) => Some(rho_0),
            _ => None,
        }
    }

    /// Whether this mode emits `<prefix>_tip_tied` for solver-level equality reduction.
    pub fn emits_tip_tied(self) -> bool {
        matches!(self, TipMode::CollapsedQuarterPoint)
    }

    /// Fractional position along Ring-1 radial edges from the tip (`0.25` for quarter-point).
    pub fn radial_midside_fraction(self) -> f64 {
        match self {
            TipMode::CollapsedQuarterPoint => 0.25,
            TipMode::CollapsedBluntingMidpoint | TipMode::KeyholeRootRadius(_) => 0.5,
        }
    }
}

/// Fingerprint of a load cloned onto exposed crack-block faces, used by `replace: true` to warn
/// when a user has edited the cloned load since generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClonedLoadRef {
    pub name: String,
    pub fingerprint: String,
}

impl ClonedLoadRef {
    pub fn validate(&self) -> Result<()> {
        check_name("cloned load", &self.name)?;
        if self.fingerprint.trim().is_empty() {
            return Err(Error::Invalid(format!("cloned load `{}` fingerprint must not be empty", self.name)));
        }
        Ok(())
    }
}

/// Durable metadata describing one generated curve-swept crack block in [`Model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrackBlockRecord {
    pub prefix: String,
    pub host_body: String,
    pub tip_mode: TipMode,
    pub cavity_face: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cloned_loads: Vec<ClonedLoadRef>,
}

impl CrackBlockRecord {
    pub fn validate(&self) -> Result<()> {
        check_name("crack block", &self.prefix)?;
        if self.host_body.trim().is_empty() {
            return Err(Error::Invalid("host_body must not be empty".into()));
        }
        if self.cavity_face.trim().is_empty() {
            return Err(Error::Invalid("cavity_face must not be empty".into()));
        }
        self.tip_mode.validate()?;
        for load in &self.cloned_loads {
            load.validate()?;
        }
        Ok(())
    }
}

impl Model {
    /// All generated crack-block metadata records, sorted by prefix.
    pub fn crack_blocks(&self) -> &[CrackBlockRecord] {
        &self.crack_blocks
    }

    /// Look up a crack-block metadata record by prefix.
    pub fn crack_block(&self, prefix: &str) -> Option<&CrackBlockRecord> {
        self.crack_blocks.iter().find(|r| r.prefix == prefix)
    }

    /// Register a new crack-block metadata record (unique prefix, deterministic sort order).
    pub fn add_crack_block(&mut self, record: CrackBlockRecord) -> Result<()> {
        record.validate().map_err(|e| context("crack block", &record.prefix, e))?;
        if self.crack_blocks.iter().any(|r| r.prefix == record.prefix) {
            return Err(Error::Invalid(format!("crack block `{}` already exists", record.prefix)));
        }
        if self.crack_blocks.len() >= MAX_DEFINITIONS {
            return Err(Error::Limit(format!("a model holds at most {MAX_DEFINITIONS} of each kind of definition")));
        }
        let pos = self.crack_blocks.partition_point(|r| r.prefix < record.prefix);
        self.crack_blocks.insert(pos, record);
        Ok(())
    }

    /// Replace an existing crack-block metadata record matching `record.prefix`.
    pub fn replace_crack_block(&mut self, record: CrackBlockRecord) -> Result<()> {
        record.validate().map_err(|e| context("crack block", &record.prefix, e))?;
        let slot = self
            .crack_blocks
            .iter_mut()
            .find(|r| r.prefix == record.prefix)
            .ok_or_else(|| Error::NotFound(format!("crack block `{}`", record.prefix)))?;
        *slot = record;
        Ok(())
    }

    /// Remove the crack-block metadata record with `prefix`.
    pub fn remove_crack_block(&mut self, prefix: &str) -> Result<CrackBlockRecord> {
        let idx = self.crack_blocks.iter().position(|r| r.prefix == prefix).ok_or_else(|| Error::NotFound(format!("crack block `{prefix}`")))?;
        Ok(self.crack_blocks.remove(idx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tip_mode_validates_keyhole_radius() {
        assert!(TipMode::CollapsedQuarterPoint.validate().is_ok());
        assert!(TipMode::CollapsedBluntingMidpoint.validate().is_ok());
        assert!(TipMode::KeyholeRootRadius(1e-5).validate().is_ok());
        for bad in [0.0, -1e-5, f64::NAN, f64::INFINITY, MAX_COORD * 2.0] {
            assert!(TipMode::KeyholeRootRadius(bad).validate().is_err(), "expected error for {bad}");
        }
        assert!(TipMode::CollapsedQuarterPoint.emits_tip_tied());
        assert!(!TipMode::CollapsedBluntingMidpoint.emits_tip_tied());
        assert!(!TipMode::KeyholeRootRadius(1e-4).emits_tip_tied());
        assert_eq!(TipMode::CollapsedQuarterPoint.radial_midside_fraction(), 0.25);
        assert_eq!(TipMode::CollapsedBluntingMidpoint.radial_midside_fraction(), 0.5);
    }

    #[test]
    fn crack_block_records_round_trip_and_back_compat() {
        // Older serialized JSON without `crack_blocks` deserializes to empty Vec.
        let legacy: Model = serde_json::from_str("{}").unwrap();
        assert!(legacy.crack_blocks().is_empty());
        let encoded_legacy = serde_json::to_string(&legacy).unwrap();
        assert!(!encoded_legacy.contains("crack_blocks"));

        let mut m = Model::default();
        let rec = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "nozzle".into(),
            tip_mode: TipMode::KeyholeRootRadius(2.5e-5),
            cavity_face: "cavity_1".into(),
            cloned_loads: vec![ClonedLoadRef { name: "c1_load_p".into(), fingerprint: "deadbeef".into() }],
        };
        m.add_crack_block(rec.clone()).unwrap();
        assert!(m.add_crack_block(rec.clone()).is_err());
        assert_eq!(m.crack_block("c1"), Some(&rec));
        assert_eq!(m.definition_counts().iter().find(|(k, _)| *k == "crack_blocks"), Some(&("crack_blocks", 1)));

        let text = serde_json::to_string(&m).unwrap();
        let back: Model = serde_json::from_str(&text).unwrap();
        assert_eq!(back.crack_blocks(), m.crack_blocks());

        let mut updated = rec;
        updated.tip_mode = TipMode::CollapsedQuarterPoint;
        m.replace_crack_block(updated.clone()).unwrap();
        assert_eq!(m.crack_block("c1"), Some(&updated));
        assert_eq!(m.remove_crack_block("c1").unwrap(), updated);
        assert!(m.remove_crack_block("c1").is_err());
    }

    #[test]
    fn crack_block_records_reject_hostile_inputs() {
        let mut m = Model::default();
        let bad_prefix = CrackBlockRecord {
            prefix: "1bad prefix".into(),
            host_body: "body".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "face".into(),
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(bad_prefix).is_err());
        let empty_host = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "   ".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "face".into(),
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(empty_host).is_err());
        let bad_rho = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "body".into(),
            tip_mode: TipMode::KeyholeRootRadius(f64::NAN),
            cavity_face: "face".into(),
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(bad_rho).is_err());
        let bad_load = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "body".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "face".into(),
            cloned_loads: vec![ClonedLoadRef { name: "c1_l".into(), fingerprint: "".into() }],
        };
        assert!(m.add_crack_block(bad_load).is_err());
    }
}
