//! Versioned, deterministic `FractureStepResult` DTOs for Layer 2 (`crates/ffs_part9`) (Stage 1).

use serde::{Deserialize, Serialize};

use crate::error::MechanicalOnlyDiagnostic;
use crate::frame::triad::LocalTriad;

/// Schema version for [`FractureStepResult`].
pub const RESULT_SCHEMA_VERSION: u32 = 1;

/// Kinematics formulation for domain `J`-integral evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KinematicsMode {
    SmallStrain,
    FiniteStrain,
}

/// Plane constraint used for `K <-> J` conversions (`E'` selector).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneConstraint {
    PlaneStrain,
    PlaneStress,
}

/// Caller-supplied step metadata attached to [`FractureStepResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepMetadata {
    pub step_index: usize,
}

/// Per-ring normalized domain `J`-integral breakdown at one crack-front station.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingJTerms {
    pub ring: usize,
    pub j_mech: f64,
    pub j_therm: f64,
    pub j_init_or_j7_j8: f64,
    pub j_face: f64,
    pub j_total: f64,
    pub a_q: f64,
    pub symmetry_factor: f64,
}

/// Per-ring interaction-integral breakdown at one crack-front station (Stage 2/3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionRingTerms {
    pub ring: usize,
    pub k_i: f64,
    pub k_ii: f64,
    pub k_iii: f64,
    pub t_11: f64,
    pub t_33: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_mech: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_therm: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_init: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub i_face: Option<[f64; 4]>,
}

/// Summary interaction-integral results at one crack-front station (Stage 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionStationResult {
    pub rings: Vec<InteractionRingTerms>,
    pub k_i: f64,
    pub k_ii: f64,
    pub k_iii: f64,
    pub t_11: f64,
    pub t_33: f64,
    pub j_from_k: f64,
    pub energy_consistency_rel_err: Option<f64>,
}

/// Outcome of interaction-integral evaluation at a station.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionOutcome {
    NotRequested,
    Computed(InteractionStationResult),
    Inapplicable(MechanicalOnlyDiagnostic),
}

/// Per-station fracture mechanics output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationResult {
    pub station_index: usize,
    pub front_node: u32,
    pub coords: [f64; 3],
    pub arc_length: f64,
    pub triad: LocalTriad,
    pub kappa: f64,
    pub e33: f64,
    pub rings: Vec<RingJTerms>,
    pub j_mean: f64,
    pub k_j: f64,
    pub ring_spread_pct: Option<f64>,
    pub interaction: InteractionOutcome,
}

/// Acceptance thresholds for [`DomainDiagnostics`] (percent units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiagnosticThresholds {
    /// Max outer-ring `J` spread, percent. LEFM benchmarks typically `< 1.0`.
    pub max_ring_spread_pct: f64,
    /// Max `|J_domain - J_from_K| / |J_domain|`, percent. LEFM typically `< 0.5`.
    pub max_lefm_energy_mismatch_pct: f64,
}

impl Default for DiagnosticThresholds {
    fn default() -> Self {
        Self { max_ring_spread_pct: 1.0, max_lefm_energy_mismatch_pct: 0.5 }
    }
}

/// Derived runtime diagnostics for one station; not serialized (schema unchanged).
///
/// `j_outer_ring_spread_pct` is the existing [`StationResult::ring_spread_pct`]
/// over `summary_ring_range` (default `2..=5`, Ring 1 excluded by construction).
/// `lefm_energy_mismatch_pct` is `100 * energy_consistency_rel_err` when the
/// interaction integral was computed; `None` when it was not requested or is
/// inapplicable (`InteractionOutcome::Inapplicable`, e.g. a
/// `MechanicalOnlyDiagnostic` from a plastic / finite-strain baseline).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainDiagnostics {
    pub outer_ring_range: (usize, usize),
    pub j_outer_ring_spread_pct: Option<f64>,
    pub j_path_independent: Option<bool>,
    pub lefm_energy_mismatch_pct: Option<f64>,
    pub lefm_energy_consistent: Option<bool>,
}

impl StationResult {
    /// Derive [`DomainDiagnostics`] from this station's already-computed
    /// `ring_spread_pct` / `energy_consistency_rel_err` (no recomputation,
    /// no new serialized fields). Pass `FractureStepResult::summary_ring_range`.
    pub fn diagnostics(&self, summary_ring_range: (usize, usize), thresholds: DiagnosticThresholds) -> DomainDiagnostics {
        let j_outer_ring_spread_pct = self.ring_spread_pct;
        let lefm_energy_mismatch_pct = match &self.interaction {
            InteractionOutcome::Computed(int) => int.energy_consistency_rel_err.map(|e| e * 100.0),
            InteractionOutcome::NotRequested | InteractionOutcome::Inapplicable(_) => None,
        };
        DomainDiagnostics {
            outer_ring_range: summary_ring_range,
            j_outer_ring_spread_pct,
            j_path_independent: j_outer_ring_spread_pct.map(|s| s < thresholds.max_ring_spread_pct),
            lefm_energy_mismatch_pct,
            lefm_energy_consistent: lefm_energy_mismatch_pct.map(|m| m < thresholds.max_lefm_energy_mismatch_pct),
        }
    }
}

impl FractureStepResult {
    /// [`DomainDiagnostics`] for every station, in station order.
    pub fn diagnostics(&self, thresholds: DiagnosticThresholds) -> Vec<DomainDiagnostics> {
        self.stations.iter().map(|s| s.diagnostics(self.summary_ring_range, thresholds)).collect()
    }
}

/// Deterministic, versioned fracture output for a single converged load step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractureStepResult {
    pub schema_version: u32,
    pub step_index: usize,
    pub increment: usize,
    pub load_factor: f64,
    pub kinematics_mode: KinematicsMode,
    pub plane_constraint: PlaneConstraint,
    pub summary_ring_range: (usize, usize),
    pub stations: Vec<StationResult>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SmallStrainVolumeJBar;
    use crate::error::{MechanicalOnlyDiagnostic, Result};

    fn station(ring_spread_pct: Option<f64>, interaction: InteractionOutcome) -> Result<StationResult> {
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        Ok(StationResult {
            station_index: 0,
            front_node: 1,
            coords: [0.0, 0.0, 0.0],
            arc_length: 0.0,
            triad,
            kappa: 0.0,
            e33: 0.0,
            rings: Vec::new(),
            j_mean: 1.0,
            k_j: 0.0,
            ring_spread_pct,
            interaction,
        })
    }

    fn computed(rel_err: Option<f64>) -> InteractionOutcome {
        InteractionOutcome::Computed(InteractionStationResult {
            rings: Vec::new(),
            k_i: 0.0,
            k_ii: 0.0,
            k_iii: 0.0,
            t_11: 0.0,
            t_33: 0.0,
            j_from_k: 1.0,
            energy_consistency_rel_err: rel_err,
        })
    }

    #[test]
    fn diagnostics_pass_and_fail_thresholds() -> Result<()> {
        let s = station(Some(0.5), computed(Some(0.002)))?;
        let d = s.diagnostics((2, 5), DiagnosticThresholds::default());
        assert_eq!(d.outer_ring_range, (2, 5));
        assert_eq!(d.j_outer_ring_spread_pct, Some(0.5));
        assert_eq!(d.j_path_independent, Some(true));
        assert_eq!(d.lefm_energy_mismatch_pct, Some(0.2));
        assert_eq!(d.lefm_energy_consistent, Some(true));

        let s = station(Some(2.0), computed(Some(0.02)))?;
        let d = s.diagnostics((2, 5), DiagnosticThresholds::default());
        assert_eq!(d.j_path_independent, Some(false));
        assert_eq!(d.lefm_energy_consistent, Some(false));
        Ok(())
    }

    #[test]
    fn diagnostics_none_when_inapplicable_or_not_requested() -> Result<()> {
        let diag = MechanicalOnlyDiagnostic {
            max_plastic_strain: 0.1,
            max_w_plastic_0: 0.0,
            max_thermal_strain: 0.0,
            max_initial_eigenstrain: 0.0,
            initial_stress_active: false,
            baseline_present: false,
            plasticity_active: true,
            finite_strain_active: false,
            initial_state_j7_j8_active: false,
        };
        for interaction in [InteractionOutcome::Inapplicable(diag), InteractionOutcome::NotRequested, computed(None)] {
            let d = station(None, interaction)?.diagnostics((2, 5), DiagnosticThresholds::default());
            assert_eq!(d.j_outer_ring_spread_pct, None);
            assert_eq!(d.j_path_independent, None);
            assert_eq!(d.lefm_energy_mismatch_pct, None);
            assert_eq!(d.lefm_energy_consistent, None);
        }
        Ok(())
    }

    #[test]
    fn ring1_excluded_from_spread_via_assemble() -> Result<()> {
        // Ring 1 J is a wild outlier; summary range (2,5) must ignore it.
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let bars: Vec<SmallStrainVolumeJBar> =
            [1000.0, 1.0, 1.01, 0.99, 1.0].iter().map(|&j| SmallStrainVolumeJBar { j_mech_bar: j, j_therm_bar: 0.0, j_init_bar: 0.0 }).collect();
        let st = crate::assemble::assemble_station_j(
            0,
            1,
            [0.0, 0.0, 0.0],
            0.0,
            triad,
            0.0,
            0.0,
            &[1, 2, 3, 4, 5],
            &bars,
            &[0.0; 5],
            &[1.0; 5],
            1.0,
            1.0,
            (2, 5),
        );
        let d = st.diagnostics((2, 5), DiagnosticThresholds::default());
        // summary J in {1.0, 1.01, 0.99, 1.0}: spread = 100*0.02/1.0 = 2.0
        let spread = d.j_outer_ring_spread_pct.unwrap_or(f64::NAN);
        assert!((spread - 2.0).abs() < 1e-12);
        assert_eq!(d.j_path_independent, Some(false));
        Ok(())
    }

    #[test]
    fn ring_spread_pct_none_for_single_ring_and_near_zero_j() -> Result<()> {
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        // 1 summary ring: (2, 2) out of rings [1, 2].
        let bars_two: Vec<SmallStrainVolumeJBar> =
            [10.0, 12.0].iter().map(|&j| SmallStrainVolumeJBar { j_mech_bar: j, j_therm_bar: 0.0, j_init_bar: 0.0 }).collect();
        let single =
            crate::assemble::assemble_station_j(0, 1, [0.0; 3], 0.0, triad, 0.0, 0.0, &[1, 2], &bars_two, &[0.0; 2], &[1.0; 2], 1.0, 1.0, (2, 2));
        assert_eq!(single.ring_spread_pct, None);

        // >= 2 summary rings with |j_mean| <= MIN_J_DENOM.
        let tiny = 0.5 * crate::contract::MIN_J_DENOM;
        let bars_zero: Vec<SmallStrainVolumeJBar> =
            [0.0, tiny, -tiny].iter().map(|&j| SmallStrainVolumeJBar { j_mech_bar: j, j_therm_bar: 0.0, j_init_bar: 0.0 }).collect();
        let near_zero =
            crate::assemble::assemble_station_j(0, 1, [0.0; 3], 0.0, triad, 0.0, 0.0, &[1, 2, 3], &bars_zero, &[0.0; 3], &[1.0; 3], 1.0, 1.0, (2, 3));
        assert_eq!(near_zero.ring_spread_pct, None);

        // >= 2 summary rings with normal j_mean.
        let bars_ok: Vec<SmallStrainVolumeJBar> =
            [50.0, 100.0, 104.0].iter().map(|&j| SmallStrainVolumeJBar { j_mech_bar: j, j_therm_bar: 0.0, j_init_bar: 0.0 }).collect();
        let ok =
            crate::assemble::assemble_station_j(0, 1, [0.0; 3], 0.0, triad, 0.0, 0.0, &[1, 2, 3], &bars_ok, &[0.0; 3], &[1.0; 3], 1.0, 1.0, (2, 3));
        let pct = ok.ring_spread_pct.expect("ring_spread_pct for 2 summary rings");
        assert!((pct - (100.0 * 4.0 / 102.0)).abs() < 1e-12);
        Ok(())
    }
}
