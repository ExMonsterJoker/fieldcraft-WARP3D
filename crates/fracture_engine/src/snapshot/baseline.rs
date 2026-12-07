//! Immutable `InitialStateBaseline` for `ResidualFormulation::InitialStateJ7J8`.

use std::collections::BTreeMap;

use fem::snapshot::GaussPointSnapshot;
use serde::{Deserialize, Serialize};

use crate::snapshot::context::{DomainSubsetCache, FractureContext};
use crate::{FractureError, Result};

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
    pub fn capture(
        ctx: &FractureContext,
        halo_elements: &[u32],
        snap: &dyn GaussPointSnapshot,
    ) -> Result<Self> {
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
                w_plastic_0.insert(
                    elem_label,
                    pts.iter().map(|gp| gp.w_plastic_0).collect(),
                );
            }
        }
        Self {
            captured_increment: cache.increment(),
            captured_load_factor: cache.load_factor(),
            element_gp_counts,
            w_plastic_0,
        }
    }

    /// Validate that `cache` is strictly later than this baseline and matches its element/GP layout.
    pub fn validate_against_cache(&self, cache: &DomainSubsetCache) -> Result<()> {
        if cache.increment() <= self.captured_increment {
            return Err(FractureError::InvalidBaselineIncrement {
                baseline_increment: self.captured_increment,
                snapshot_increment: cache.increment(),
            });
        }
        for elem_label in cache.element_labels() {
            let Some(&expected_count) = self.element_gp_counts.get(&elem_label) else {
                return Err(FractureError::BaselineMismatch(format!(
                    "baseline missing halo element {elem_label}"
                )));
            };
            let actual_count = cache.gauss_points(elem_label).map_or(0, <[fem::snapshot::GaussPointData]>::len);
            if actual_count != expected_count {
                return Err(FractureError::BaselineMismatch(format!(
                    "element {elem_label} GP count mismatch: baseline={expected_count}, snapshot={actual_count}"
                )));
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
