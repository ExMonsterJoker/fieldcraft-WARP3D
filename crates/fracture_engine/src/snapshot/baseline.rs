//! Immutable `InitialStateBaseline` for `ResidualFormulation::InitialStateJ7J8`.

use std::collections::BTreeMap;

use fem::snapshot::GaussPointSnapshot;
use serde::{Deserialize, Serialize};

use crate::error::{FractureError, Result};
use crate::snapshot::context::{DomainSubsetCache, FractureContext};

/// Immutable snapshot of background plastic work `w_plastic_0` captured at step `n_is`
/// over `Ring 1..=N+1` elements only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitialStateBaseline {
    captured_increment: usize,
    captured_load_factor: f64,
    element_gp_counts: BTreeMap<u32, usize>,
    w_plastic_0: BTreeMap<u32, Vec<f64>>,
}

impl InitialStateBaseline {
    /// Capture a baseline directly from a `GaussPointSnapshot` over `halo_elements`.
    pub fn capture(ctx: &FractureContext, halo_elements: &[u32], snap: &dyn GaussPointSnapshot) -> Result<Self> {
        let cache = DomainSubsetCache::populate(ctx, halo_elements, snap)?;
        Ok(Self::capture_from_cache(&cache))
    }

    /// Capture a baseline from an already-populated `DomainSubsetCache`.
    pub fn capture_from_cache(cache: &DomainSubsetCache) -> Self {
        let mut element_gp_counts = BTreeMap::new();
        let mut w_plastic_0 = BTreeMap::new();
        for elem_label in cache.element_labels() {
            if let Some(pts) = cache.gauss_points(elem_label) {
                element_gp_counts.insert(elem_label, pts.len());
                w_plastic_0.insert(elem_label, pts.iter().map(|gp| gp.w_plastic_0).collect());
            }
        }
        Self { captured_increment: cache.increment(), captured_load_factor: cache.load_factor(), element_gp_counts, w_plastic_0 }
    }

    /// Validate that `cache` is strictly later than this baseline and matches its element/GP layout.
    pub fn validate_against_cache(&self, cache: &DomainSubsetCache) -> Result<()> {
        if !self.captured_load_factor.is_finite() {
            return Err(FractureError::BaselineMismatch("baseline captured_load_factor is non-finite".to_string()));
        }
        if cache.increment() <= self.captured_increment {
            return Err(FractureError::InvalidBaselineIncrement {
                baseline_increment: self.captured_increment,
                snapshot_increment: cache.increment(),
            });
        }
        for elem_label in cache.element_labels() {
            let Some(&expected_count) = self.element_gp_counts.get(&elem_label) else {
                return Err(FractureError::BaselineMismatch(format!("baseline missing halo element {elem_label}")));
            };
            let actual_count = cache.gauss_points(elem_label).map_or(0, <[fem::snapshot::GaussPointData]>::len);
            if actual_count != expected_count {
                return Err(FractureError::BaselineMismatch(format!(
                    "element {elem_label} GP count mismatch: baseline={expected_count}, snapshot={actual_count}"
                )));
            }
            let Some(wp0_slice) = self.w_plastic_0.get(&elem_label) else {
                return Err(FractureError::BaselineMismatch(format!("baseline missing w_plastic_0 for halo element {elem_label}")));
            };
            if wp0_slice.len() != expected_count {
                return Err(FractureError::BaselineMismatch(format!(
                    "element {elem_label} w_plastic_0 count mismatch: baseline={}, expected={expected_count}",
                    wp0_slice.len()
                )));
            }
            for (gp_idx, &w) in wp0_slice.iter().enumerate() {
                if !w.is_finite() {
                    return Err(FractureError::BaselineMismatch(format!(
                        "baseline has non-finite w_plastic_0 at element {elem_label} Gauss point {gp_idx}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn captured_increment(&self) -> usize {
        self.captured_increment
    }

    pub fn captured_load_factor(&self) -> f64 {
        self.captured_load_factor
    }

    pub fn element_gp_counts(&self) -> &BTreeMap<u32, usize> {
        &self.element_gp_counts
    }

    pub fn w_plastic_0(&self, elem_label: u32) -> Option<&[f64]> {
        self.w_plastic_0.get(&elem_label).map(Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::analytical::AnalyticalSnapshot;
    use crate::snapshot::context::ElementEntry;
    use fem::quadrature::Rule;
    use fem::snapshot::GaussPointData;
    use model::ElementKind;

    fn single_hex8_ctx() -> FractureContext {
        let mut nodes = BTreeMap::new();
        for (idx, xyz) in
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
                .into_iter()
                .enumerate()
        {
            nodes.insert((idx + 1) as u32, xyz);
        }
        let mut elements = BTreeMap::new();
        elements.insert(1, ElementEntry { kind: ElementKind::Hex8, nodes: (1..=8).collect(), rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 });
        FractureContext { nodes, elements, crack_faces: Vec::new(), initial_stress_active: false }
    }

    #[test]
    fn validate_against_cache_rejects_corrupted_baseline() -> Result<()> {
        let ctx = single_hex8_ctx();
        let gp_fn = |xyz: [f64; 3]| GaussPointData {
            xyz_ref: xyz,
            f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sigma: [0.0; 6],
            w_elastic_0: 0.0,
            w_plastic_0: 1.0,
            plastic_strain: 0.0,
            eps_thermal: [0.0; 6],
            eps_initial: [0.0; 6],
        };
        let snap1 = AnalyticalSnapshot::from_fields(&ctx, 1.0, 1, gp_fn, |_| [0.0; 3])?;
        let snap2 = AnalyticalSnapshot::from_fields(&ctx, 2.0, 2, gp_fn, |_| [0.0; 3])?;
        let cache2 = DomainSubsetCache::populate(&ctx, &[1], &snap2)?;
        let valid = InitialStateBaseline::capture(&ctx, &[1], &snap1)?;
        valid.validate_against_cache(&cache2)?;

        let mut bad_lf = valid.clone();
        bad_lf.captured_load_factor = f64::NAN;
        assert!(matches!(bad_lf.validate_against_cache(&cache2), Err(FractureError::BaselineMismatch(_))));

        let mut bad_wp0 = valid.clone();
        if let Some(vals) = bad_wp0.w_plastic_0.get_mut(&1) {
            vals[2] = f64::INFINITY;
        }
        assert!(matches!(bad_wp0.validate_against_cache(&cache2), Err(FractureError::BaselineMismatch(_))));

        let mut missing_wp0 = valid.clone();
        missing_wp0.w_plastic_0.remove(&1);
        assert!(matches!(missing_wp0.validate_against_cache(&cache2), Err(FractureError::BaselineMismatch(_))));

        let mut short_wp0 = valid;
        if let Some(vals) = short_wp0.w_plastic_0.get_mut(&1) {
            vals.pop();
        }
        assert!(matches!(short_wp0.validate_against_cache(&cache2), Err(FractureError::BaselineMismatch(_))));

        Ok(())
    }
}
