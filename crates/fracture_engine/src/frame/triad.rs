//! Local orthonormal crack-front triads `(X_1, X_2, X_3)` and Voigt transforms (`dimrot.f`).

use std::collections::BTreeMap;

use fem::frame::{Axes, cross, dot, sub, to_local, unit};
use fem::rotation::{Mat3, mul, rotate, rotate_strain, tensor, transpose};
use serde::{Deserialize, Serialize};

use crate::frame::front::{CrackFront, FrontOrder};
use crate::snapshot::context::FractureContext;
use crate::{FractureError, Result};

/// Hint disambiguating the crack-advance direction `+X_1` in the crack plane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvanceHint {
    /// Global direction vector roughly aligned with `+X_1`.
    Direction([f64; 3]),
    /// Global point behind the crack front (e.g. crack center); `+X_1` points away from it.
    AwayFromPoint([f64; 3]),
    /// Explicit per-station advance hint vectors.
    PerStation(Vec<[f64; 3]>),
}

impl AdvanceHint {
    /// Resolve the hint vector for `station_idx` at `origin`.
    pub fn resolve_for_station(&self, station_idx: usize, origin: [f64; 3]) -> Result<[f64; 3]> {
        match self {
            Self::Direction(d) => Ok(*d),
            Self::AwayFromPoint(center) => Ok(sub(origin, *center)),
            Self::PerStation(list) => list.get(station_idx).copied().ok_or_else(|| {
                FractureError::InvalidInput(format!(
                    "AdvanceHint::PerStation missing entry for station {station_idx}"
                ))
            }),
        }
    }
}

/// Right-handed local orthonormal triad `(X_1, X_2, X_3)` at a crack-front station.
///
/// - `axes[0]` (`X_1`): crack advance normal in the crack plane
/// - `axes[1]` (`X_2`): crack-plane normal
/// - `axes[2]` (`X_3`): crack-front tangent
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalTriad {
    pub origin: [f64; 3],
    pub axes: Axes,
}

impl LocalTriad {
    /// Construct a right-handed orthonormal triad from crack-plane normal `x2_raw`,
    /// front tangent `t_raw`, and advance hint `hint_vec`.
    pub fn from_normal_and_tangent(
        origin: [f64; 3],
        x2_raw: [f64; 3],
        t_raw: [f64; 3],
        hint_vec: [f64; 3],
    ) -> Result<Self> {
        let x2 = unit(x2_raw).ok_or_else(|| {
            FractureError::InvalidInput("crack_plane_normal must be non-zero".to_string())
        })?;

        let proj = dot(t_raw, x2);
        let t_perp = [
            t_raw[0] - proj * x2[0],
            t_raw[1] - proj * x2[1],
            t_raw[2] - proj * x2[2],
        ];
        let mut x3 = unit(t_perp).ok_or_else(|| {
            FractureError::DegenerateFront(
                "crack-front tangent is parallel to crack_plane_normal".to_string(),
            )
        })?;

        let mut x1 = unit(cross(x2, x3)).ok_or_else(|| {
            FractureError::DegenerateFront("failed to construct orthogonal X_1 axis".to_string())
        })?;

        if dot(x1, hint_vec) < 0.0 {
            x1 = [-x1[0], -x1[1], -x1[2]];
            x3 = [-x3[0], -x3[1], -x3[2]];
        }

        Ok(Self {
            origin,
            axes: [x1, x2, x3],
        })
    }

    /// Transform a global coordinate to local `(X_1, X_2, X_3)` coordinates relative to `origin`.
    pub fn point_to_local(&self, global_xyz: [f64; 3]) -> [f64; 3] {
        to_local(&self.axes, sub(global_xyz, self.origin))
    }

    /// Rotate a global vector (displacement, traction) into local `(X_1, X_2, X_3)` components.
    pub fn vector_to_local(&self, global_vec: [f64; 3]) -> [f64; 3] {
        to_local(&self.axes, global_vec)
    }

    /// Rotate a general (possibly non-symmetric) global `3x3` tensor into local `(X_1, X_2, X_3)` components via `Q * M * Q^T`.
    pub fn mat3_to_local(&self, m_global: &Mat3) -> Mat3 {
        mul(&mul(&self.axes, m_global), &transpose(&self.axes))
    }

    /// Rotate a global canonical Voigt6 stress `(xx, yy, zz, xy, xz, yz)` into a local `3x3` matrix.
    pub fn voigt_stress_to_local_mat3(&self, sigma_global: &[f64; 6]) -> Mat3 {
        self.mat3_to_local(&tensor(sigma_global))
    }

    /// Rotate a global canonical Voigt6 stress into local canonical Voigt6.
    pub fn voigt_stress_to_local(&self, sigma_global: &[f64; 6]) -> [f64; 6] {
        rotate(&self.axes, sigma_global)
    }

    /// Rotate a global canonical Voigt6 engineering strain into local canonical Voigt6.
    pub fn voigt_strain_to_local(&self, eps_global: &[f64; 6]) -> [f64; 6] {
        rotate_strain(&self.axes, eps_global)
    }
}

/// Compute the unit crack-front tangent at `front_idx` (`dimrott` cases 1–5).
pub fn compute_station_tangent(
    front: &CrackFront,
    ctx: &FractureContext,
    front_idx: usize,
    tangent_override: Option<&BTreeMap<usize, [f64; 3]>>,
) -> Result<[f64; 3]> {
    if let Some(overrides) = tangent_override
        && let Some(&t) = overrides.get(&front_idx)
    {
        return unit(t).ok_or_else(|| {
            FractureError::DegenerateFront(format!(
                "tangent_override for station {front_idx} is zero or non-finite"
            ))
        });
    }

    let n = front.front_nodes.len();
    let n_seg = front.segment_count();

    match front.front_order {
        FrontOrder::Linear => {
            let mut tangents = Vec::new();
            if front.closed_loop || front_idx > 0 {
                let prev_seg = if front_idx == 0 { n_seg - 1 } else { front_idx - 1 };
                let idx = front.segment_node_indices(prev_seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
                if let Some(t) = unit(sub(p1, p0)) {
                    tangents.push(t);
                }
            }
            if front.closed_loop || front_idx + 1 < n {
                let next_seg = front_idx % n_seg;
                let idx = front.segment_node_indices(next_seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
                if let Some(t) = unit(sub(p1, p0)) {
                    tangents.push(t);
                }
            }
            average_unit_tangents(&tangents)
        }
        FrontOrder::Quadratic => {
            if front_idx % 2 == 1 {
                // Mid-side node on segment `front_idx / 2` at xi = 0.
                let seg = front_idx / 2;
                let idx = front.segment_node_indices(seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p2 = ctx.node_coords(front.front_nodes[idx[2]])?;
                return unit(sub(p2, p0)).ok_or_else(|| {
                    FractureError::DegenerateFront("degenerate quadratic front segment".to_string())
                });
            }

            let mut tangents = Vec::new();
            if front.closed_loop || front_idx > 0 {
                let prev_seg = if front_idx == 0 {
                    n_seg - 1
                } else {
                    (front_idx / 2) - 1
                };
                let idx = front.segment_node_indices(prev_seg);
                let t = quad_segment_tangent(ctx, front, &idx, 1.0)?;
                tangents.push(t);
            }
            if front.closed_loop || front_idx + 1 < n {
                let next_seg = (front_idx / 2) % n_seg;
                let idx = front.segment_node_indices(next_seg);
                let t = quad_segment_tangent(ctx, front, &idx, -1.0)?;
                tangents.push(t);
            }
            average_unit_tangents(&tangents)
        }
    }
}

fn quad_segment_tangent(
    ctx: &FractureContext,
    front: &CrackFront,
    idx: &[usize],
    xi: f64,
) -> Result<[f64; 3]> {
    let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
    let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
    let p2 = ctx.node_coords(front.front_nodes[idx[2]])?;
    let dsf = [xi - 0.5, -2.0 * xi, xi + 0.5];
    let dx = [0, 1, 2].map(|c| dsf[0] * p0[c] + dsf[1] * p1[c] + dsf[2] * p2[c]);
    unit(dx).ok_or_else(|| {
        FractureError::DegenerateFront("degenerate quadratic front segment tangent".to_string())
    })
}

fn average_unit_tangents(tangents: &[[f64; 3]]) -> Result<[f64; 3]> {
    if tangents.is_empty() {
        return Err(FractureError::DegenerateFront(
            "no valid front segments for tangent".to_string(),
        ));
    }
    let mut sum = [0.0_f64; 3];
    for t in tangents {
        sum[0] += t[0];
        sum[1] += t[1];
        sum[2] += t[2];
    }
    unit(sum).ok_or_else(|| {
        FractureError::DegenerateFront("opposing front tangents cancel to zero".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triad_right_handed_and_voigt_round_trip() -> Result<()> {
        let triad = LocalTriad::from_normal_and_tangent(
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        )?;
        // Hint is -X, so X1 should point along -X, X2 fixed +Y, X3 flipped to -Z
        assert!((triad.axes[0][0] + 1.0).abs() < 1e-14);
        assert!((triad.axes[1][1] - 1.0).abs() < 1e-14);
        assert!((triad.axes[2][2] + 1.0).abs() < 1e-14);
        let det = fem::dense::det3(&triad.axes);
        assert!((det - 1.0).abs() < 1e-14);

        // Distinct shear components (xx, yy, zz, xy, xz, yz)
        let sig = [10.0, 20.0, 30.0, 4.0, -5.0, 6.0];
        let local = triad.voigt_stress_to_local(&sig);
        let mat = triad.voigt_stress_to_local_mat3(&sig);
        assert!((local[0] - mat[0][0]).abs() < 1e-13);
        assert!((local[3] - mat[0][1]).abs() < 1e-13);
        assert!((local[4] - mat[0][2]).abs() < 1e-13);
        assert!((local[5] - mat[1][2]).abs() < 1e-13);
        Ok(())
    }

    #[test]
    fn triad_mat3_to_local_preserves_nonsymmetry() -> Result<()> {
        let triad = LocalTriad::from_normal_and_tangent(
            [0.0, 0.0, 0.0],
            [0.3, 0.9, -0.2],
            [0.5, 0.1, 0.8],
            [0.7, -0.3, 0.2],
        )?;
        let m_global: Mat3 = [
            [10.0, 25.0, -3.0],
            [-7.0, 4.0, 12.0],
            [8.0, -15.0, 6.0],
        ];
        let m_loc = triad.mat3_to_local(&m_global);
        // Non-symmetry preserved
        assert!((m_loc[0][1] - m_loc[1][0]).abs() > 1.0);
        // Transpose commutes with orthogonal similarity
        let m_loc_t = transpose(&m_loc);
        let m_t_loc = triad.mat3_to_local(&transpose(&m_global));
        for i in 0..3 {
            for j in 0..3 {
                assert!((m_loc_t[i][j] - m_t_loc[i][j]).abs() < 1e-14);
            }
        }
        // Vector action equivariance: M_loc (Q v) == Q (M_global v)
        let v = [1.5, -2.0, 0.75];
        let lhs = fem::rotation::apply(&m_loc, &triad.vector_to_local(v));
        let rhs = triad.vector_to_local(fem::rotation::apply(&m_global, &v));
        for i in 0..3 {
            assert!((lhs[i] - rhs[i]).abs() < 1e-13);
        }
        Ok(())
    }
}
