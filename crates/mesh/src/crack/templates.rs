//! Implementations of the four parametric `Hex20` crack-tube templates.

use std::f64::consts::PI;

use super::tube::{
    NodeInterner, TipRegistry, blended_circumferential_outer, blended_outer_ellipse, circumferential_normal_offset, find_hex20_face, graded_1d,
    hex20_from_3x3x3, normal_offset_ellipse, outer_square_point, phi_knot, ring_radii, sector_split, smooth_graded_1d, uniform_ring_radii,
};
use super::{CrackMesh, CrackParams, CrackSets, CrackSummary, MidsidePosition, TipConnectivity, ValidatedLayout, WallSide};
use crate::Result;

const MOUTH_PHI_TOL: f64 = 1e-12; // unit-factors: dimensionless angle tolerance at crack mouth

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
}

/// Evaluates a node on the shared Ring-1 outer / Ring-2 inner interface for
/// `MidsidePosition::QuarterPoint`.
///
/// By the 20-node serendipity deviation identity on a collapsed wedge (`u = 0`),
/// exact `u^3` Bernstein divisibility (`dx/du|_{u=0} = 0`, `dx/dv = O(u^2)`) holds when:
/// - circumferential mid-sides (`iv == 1`) lie on straight 3D chords (`delta_c = 0`), and
/// - outer axial mid-sides (`iw == 1`) copy the collapsed-tip axial sagitta `delta_tip`
///   from the exact analytical front midpoint (`delta_a = delta_tip`).
///
/// Unlike `block.rs` (whose non-conforming mortar-tied outer wall can stop its ring-by-ring
/// `origin_blend` short of `1.0`), `templates.rs` conforms at `r = r_box` to the surrounding
/// structured blocks evaluating `phi_at(2 * j + 1)`. Copying `delta_tip` onto the Ring-1 outer
/// / Ring-2 inner interface keeps Ring 1 exact `u^3` while leaving Rings 2+ outer faces and all
/// background blocks untouched and conforming.
#[inline]
fn quarter_point_ring1_outer(c00: [f64; 3], c20: [f64; 3], c02: [f64; 3], c22: [f64; 3], delta_tip: [f64; 3], iv: usize, iw: usize) -> [f64; 3] {
    match (iv, iw) {
        (0, 0) => c00,
        (2, 0) => c20,
        (0, 2) => c02,
        (2, 2) => c22,
        (1, 0) => lerp3(c00, c20, 0.5),
        (1, 2) => lerp3(c02, c22, 0.5),
        (0, 1) => add3(lerp3(c00, c02, 0.5), delta_tip),
        (2, 1) => add3(lerp3(c20, c22, 0.5), delta_tip),
        _ => lerp3(lerp3(c00, c20, 0.5), lerp3(c02, c22, 0.5), 0.5),
    }
}

/// Abstraction over the three semi-elliptical surface crack templates (`PlateSurface`,
/// `PipeAxial`, `PipeCircumferential`) which share the exact same 3D block topology.
trait SurfaceDomain {
    /// Characteristic length for coordinate interning.
    fn char_len(&self) -> f64;
    /// Maps `(phi, xi)` inside `[-r_box, +r_box]` to the 2D crack-plane representation `(p0, p1)`.
    fn tube_point(&self, phi: f64, xi: f64) -> [f64; 2];
    /// Maps `(phi, xi)` in `[r_box, xi_out]` to the 2D crack-plane representation `(p0, p1)`.
    fn blend_point(&self, phi: f64, xi: f64) -> [f64; 2];
    /// Maps `(u, w)` in the outer `(O1/O2/u_far)` parametric space to `(p0, p1)`.
    fn outer_box_point(&self, u: f64, w: f64) -> [f64; 2];
    /// Maps `(p0, p1)` on the crack plane and `eta_frac in [0, 1]` (within `[0, R_box]`) or
    /// `top_frac in [0, 1]` (within `[R_box, top_end]`) to 3D `[x, y, z]`.
    fn to_3d_tube_eta(&self, p: [f64; 2], eta: f64) -> [f64; 3];
    fn to_3d_top(&self, p: [f64; 2], top_frac: f64) -> [f64; 3];
    /// Interior 3-block quarter-disk (`B0`, `B1`, `B2`) point:
    /// - `interior_b0(i_f, j_f, p_c)`: inner `k_split × k_split` block
    /// - `interior_b1_b0_edge(j_f, p_c)` and `interior_b2_b0_edge(j_f, p_c)`: `B0` outer edges
    fn interior_pc(&self, phi_split: f64) -> [f64; 2];
    fn interior_b0(&self, i_f: f64, j_f: f64, p_c: [f64; 2], phi_split: f64) -> [f64; 2];
    fn interior_b1(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2];
    fn interior_b2(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2];
    /// Outer `(u_out(phi), w_out(phi))` at `xi = xi_out`, plus `(u_box, w_max)` and `u_far_end`.
    fn outer_bounds(&self) -> (f64, f64, f64);
    /// Normalized `[0, 1]` fractions along the `top` extrusion (`n_top + 1` values).
    fn top_frags(&self, n_top: usize, _n_v: usize) -> Vec<f64> {
        graded_1d(0.0, 1.0, n_top, 0.08)
    }
    /// Classifies boundary sets for a node `[x, y, z]`.
    fn is_sym_midplane(&self, xyz: [f64; 3]) -> bool;
    fn is_sym_crack_plane(&self, xyz: [f64; 3]) -> bool;
    fn is_crack_face(&self, xyz: [f64; 3]) -> bool;
    fn is_load_end(&self, xyz: [f64; 3]) -> bool;
    fn is_bore_wall(&self, xyz: [f64; 3]) -> bool;
    fn is_outer_wall(&self, xyz: [f64; 3]) -> bool;
    fn fix_rigid_z_point(&self) -> [f64; 3];
}

struct PlateSurfaceDomain {
    a: f64,
    c: f64,
    t: f64,
    width: f64,
    height: f64,
    r_box: f64,
    xi_out: f64,
    u_box: f64,
    tol: f64,
}

impl SurfaceDomain for PlateSurfaceDomain {
    fn char_len(&self) -> f64 {
        self.a.min(self.t).min(self.width).min(self.height)
    }

    fn tube_point(&self, phi: f64, xi: f64) -> [f64; 2] {
        normal_offset_ellipse(self.a, self.c, phi, xi)
    }

    fn blend_point(&self, phi: f64, xi: f64) -> [f64; 2] {
        blended_outer_ellipse(self.a, self.c, phi, xi, self.r_box, self.xi_out)
    }

    fn outer_box_point(&self, u: f64, w: f64) -> [f64; 2] {
        [u, w]
    }

    fn to_3d_tube_eta(&self, p: [f64; 2], eta: f64) -> [f64; 3] {
        [p[0], eta, p[1]]
    }

    fn to_3d_top(&self, p: [f64; 2], top_frac: f64) -> [f64; 3] {
        [p[0], self.r_box + top_frac * (self.height - self.r_box), p[1]]
    }

    fn interior_pc(&self, phi_split: f64) -> [f64; 2] {
        let p = self.tube_point(phi_split, -self.r_box);
        [0.5 * p[0], 0.5 * p[1]]
    }

    fn interior_b0(&self, i_f: f64, j_f: f64, p_c: [f64; 2], _phi_split: f64) -> [f64; 2] {
        let p_10 = self.tube_point(0.0, -self.r_box);
        let p_01 = self.tube_point(0.5 * PI, -self.r_box);
        let p10 = [0.5 * p_10[0], 0.0];
        let p01 = [0.0, 0.5 * p_01[1]];
        [
            i_f * (1.0 - j_f) * p10[0] + (1.0 - i_f) * j_f * p01[0] + i_f * j_f * p_c[0],
            i_f * (1.0 - j_f) * p10[1] + (1.0 - i_f) * j_f * p01[1] + i_f * j_f * p_c[1],
        ]
    }

    fn interior_b1(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2] {
        let p_10 = self.tube_point(0.0, -self.r_box);
        let p10 = [0.5 * p_10[0], 0.0];
        let p_in = [p10[0] + s_f * (p_c[0] - p10[0]), p10[1] + s_f * (p_c[1] - p10[1])];
        let p_out = self.tube_point(phi_s, -self.r_box);
        [p_in[0] + rad_f * (p_out[0] - p_in[0]), p_in[1] + rad_f * (p_out[1] - p_in[1])]
    }

    fn interior_b2(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2] {
        let p_01 = self.tube_point(0.5 * PI, -self.r_box);
        let p01 = [0.0, 0.5 * p_01[1]];
        let p_in = [p01[0] + s_f * (p_c[0] - p01[0]), p01[1] + s_f * (p_c[1] - p01[1])];
        let p_out = self.tube_point(phi_s, -self.r_box);
        [p_in[0] + rad_f * (p_out[0] - p_in[0]), p_in[1] + rad_f * (p_out[1] - p_in[1])]
    }

    fn outer_bounds(&self) -> (f64, f64, f64) {
        (self.u_box, self.t, self.width)
    }

    fn is_sym_midplane(&self, xyz: [f64; 3]) -> bool {
        xyz[0].abs() <= self.tol
    }

    fn is_sym_crack_plane(&self, xyz: [f64; 3]) -> bool {
        xyz[1].abs() <= self.tol
    }

    fn is_crack_face(&self, xyz: [f64; 3]) -> bool {
        xyz[1].abs() <= self.tol
    }

    fn is_load_end(&self, xyz: [f64; 3]) -> bool {
        (xyz[1] - self.height).abs() <= self.tol
    }

    fn is_bore_wall(&self, _xyz: [f64; 3]) -> bool {
        false
    }

    fn is_outer_wall(&self, _xyz: [f64; 3]) -> bool {
        false
    }

    fn fix_rigid_z_point(&self) -> [f64; 3] {
        [self.width, 0.0, self.t]
    }
}

struct PipeAxialDomain {
    a: f64,
    c: f64,
    t: f64,
    r_i: f64,
    length: f64,
    wall_side: WallSide,
    r_box: f64,
    xi_out: f64,
    u_box: f64,
    tol: f64,
}

impl PipeAxialDomain {
    fn r_of_w(&self, w: f64) -> f64 {
        match self.wall_side {
            WallSide::Id => self.r_i + w,
            WallSide::Od => (self.r_i + self.t) - w,
        }
    }
}

// INVARIANT (Pressurized Pipe Circumferential Mesh & Crack-Tube Transition):
// Keep circumferential element spans <= 10-15 deg around the 180-deg half-pipe
// (16-24 elements) and include 2-3+ graded circumferential transition layers
// outside the crack tube (growth ratio <= 2-3x).
//
// Historical bug (Dec 2026, ExtPipe & IntPipe benchmarks):
// Outside the 0.04-deg crack-tube slice (r7 = 1.03 mm), the 180-deg pipe had
// only 6 circumferential elements (up to 51.8 deg/element) and a 127x jump
// from r7 (1.03 mm) to r8 (131.2 mm). This artificially stiffened cylindrical
// shell bulging (ExtPipe elastic G_eff(90deg) = -5.70% vs Annex 9B.5.10),
// inflated 0deg spread to 22.12%, prevented extending EPFM rings past r7, and
// caused early EPFM stops (ExtPipe 40/65, IntPipe 18/25).
//
// Note for IntPipe: elements at the ID-bore / crack-mouth intersection carry
// pressure on two faces (ID + crack face), which triggers WARP3D's benign
// "has 2 loaded faces" warning; deepest-point (90deg) K_I/K_J is unaffected
// (~0.4% II8 deficit).
fn pipe_circumferential_frags(psi_start: f64, r_box: f64, r_mouth: f64, n_v: usize, n_top: usize) -> Vec<f64> {
    if n_top <= 1 {
        return vec![0.0, 1.0];
    }
    let span_arc = ((PI - psi_start) * r_mouth).max(r_box);
    let tube_step = r_box / (n_v.max(1) as f64);
    let trans_growth = 2.1_f64;
    let max_trans_layers = 6usize.min(n_top.saturating_sub(1));
    let trans_arc_cap = 0.25 * span_arc;

    let mut arcs = Vec::with_capacity(n_top + 1);
    arcs.push(0.0);
    let mut step = (2.0 * tube_step).min(0.05 * span_arc);
    let mut acc = 0.0;
    let mut last_step = step;
    for _ in 0..max_trans_layers {
        let rem_layers = n_top - (arcs.len() - 1);
        if rem_layers <= 1 {
            break;
        }
        let rem_arc = span_arc - acc;
        let rem_avg = rem_arc / (rem_layers as f64);
        if acc + step > trans_arc_cap || step >= 0.65 * rem_avg {
            break;
        }
        acc += step;
        arcs.push(acc);
        last_step = step;
        step *= trans_growth;
    }

    let n_rem = n_top - (arcs.len() - 1);
    let first_rem = (2.0 * last_step).min((span_arc - acc) / (n_rem.max(1) as f64));
    let tail = graded_1d(acc, span_arc, n_rem, first_rem);
    arcs.extend_from_slice(&tail[1..]);

    let mut frags: Vec<f64> = arcs.into_iter().map(|s| (s / span_arc).clamp(0.0, 1.0)).collect();
    if let Some(first) = frags.first_mut() {
        *first = 0.0;
    }
    if let Some(last) = frags.last_mut() {
        *last = 1.0;
    }
    frags
}

impl SurfaceDomain for PipeAxialDomain {
    fn char_len(&self) -> f64 {
        self.a.min(self.t).min(self.r_i).min(self.length)
    }

    fn tube_point(&self, phi: f64, xi: f64) -> [f64; 2] {
        normal_offset_ellipse(self.a, self.c, phi, xi)
    }

    fn blend_point(&self, phi: f64, xi: f64) -> [f64; 2] {
        blended_outer_ellipse(self.a, self.c, phi, xi, self.r_box, self.xi_out)
    }

    fn outer_box_point(&self, u: f64, w: f64) -> [f64; 2] {
        [u, w]
    }

    fn to_3d_tube_eta(&self, p: [f64; 2], eta: f64) -> [f64; 3] {
        let r = self.r_of_w(p[1]);
        let psi = eta / r;
        [p[0], r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn to_3d_top(&self, p: [f64; 2], top_frac: f64) -> [f64; 3] {
        let r = self.r_of_w(p[1]);
        let psi_start = self.r_box / r;
        let psi = psi_start + top_frac * (PI - psi_start);
        [p[0], r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn interior_pc(&self, phi_split: f64) -> [f64; 2] {
        let p = self.tube_point(phi_split, -self.r_box);
        [0.5 * p[0], 0.5 * p[1]]
    }

    fn interior_b0(&self, i_f: f64, j_f: f64, p_c: [f64; 2], _phi_split: f64) -> [f64; 2] {
        let p_10 = self.tube_point(0.0, -self.r_box);
        let p_01 = self.tube_point(0.5 * PI, -self.r_box);
        let p10 = [0.5 * p_10[0], 0.0];
        let p01 = [0.0, 0.5 * p_01[1]];
        [
            i_f * (1.0 - j_f) * p10[0] + (1.0 - i_f) * j_f * p01[0] + i_f * j_f * p_c[0],
            i_f * (1.0 - j_f) * p10[1] + (1.0 - i_f) * j_f * p01[1] + i_f * j_f * p_c[1],
        ]
    }

    fn interior_b1(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2] {
        let p_10 = self.tube_point(0.0, -self.r_box);
        let p10 = [0.5 * p_10[0], 0.0];
        let p_in = [p10[0] + s_f * (p_c[0] - p10[0]), p10[1] + s_f * (p_c[1] - p10[1])];
        let p_out = self.tube_point(phi_s, -self.r_box);
        [p_in[0] + rad_f * (p_out[0] - p_in[0]), p_in[1] + rad_f * (p_out[1] - p_in[1])]
    }

    fn interior_b2(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2] {
        let p_01 = self.tube_point(0.5 * PI, -self.r_box);
        let p01 = [0.0, 0.5 * p_01[1]];
        let p_in = [p01[0] + s_f * (p_c[0] - p01[0]), p01[1] + s_f * (p_c[1] - p01[1])];
        let p_out = self.tube_point(phi_s, -self.r_box);
        [p_in[0] + rad_f * (p_out[0] - p_in[0]), p_in[1] + rad_f * (p_out[1] - p_in[1])]
    }

    fn outer_bounds(&self) -> (f64, f64, f64) {
        (self.u_box, self.t, self.length)
    }

    fn top_frags(&self, n_top: usize, n_v: usize) -> Vec<f64> {
        let r_mouth = self.r_of_w(0.0);
        let psi_start = self.r_box / r_mouth;
        pipe_circumferential_frags(psi_start, self.r_box, r_mouth, n_v, n_top)
    }

    fn is_sym_midplane(&self, xyz: [f64; 3]) -> bool {
        xyz[0].abs() <= self.tol
    }

    fn is_sym_crack_plane(&self, xyz: [f64; 3]) -> bool {
        xyz[1].abs() <= self.tol
    }

    fn is_crack_face(&self, xyz: [f64; 3]) -> bool {
        xyz[1].abs() <= self.tol && xyz[2] > 0.0
    }

    fn is_load_end(&self, xyz: [f64; 3]) -> bool {
        (xyz[0] - self.length).abs() <= self.tol
    }

    fn is_bore_wall(&self, xyz: [f64; 3]) -> bool {
        (libm::hypot(xyz[1], xyz[2]) - self.r_i).abs() <= self.tol
    }

    fn is_outer_wall(&self, xyz: [f64; 3]) -> bool {
        (libm::hypot(xyz[1], xyz[2]) - (self.r_i + self.t)).abs() <= self.tol
    }

    fn fix_rigid_z_point(&self) -> [f64; 3] {
        let r = self.r_of_w(self.t);
        [self.length, 0.0, r]
    }
}

struct PipeCircDomain {
    a: f64,
    t: f64,
    r_i: f64,
    length: f64,
    wall_side: WallSide,
    psi_c: f64,
    r_box: f64,
    xi_out: f64,
    psi_box: f64,
    tol: f64,
}

impl PipeCircDomain {
    fn r_mouth(&self) -> f64 {
        match self.wall_side {
            WallSide::Id => self.r_i,
            WallSide::Od => self.r_i + self.t,
        }
    }

    fn r_of_w(&self, w: f64) -> f64 {
        match self.wall_side {
            WallSide::Id => self.r_i + w,
            WallSide::Od => (self.r_i + self.t) - w,
        }
    }
}

impl SurfaceDomain for PipeCircDomain {
    fn char_len(&self) -> f64 {
        self.a.min(self.t).min(self.r_i).min(self.length)
    }

    fn tube_point(&self, phi: f64, xi: f64) -> [f64; 2] {
        let p = circumferential_normal_offset(self.r_i, self.t, self.a, self.psi_c, self.wall_side, phi, xi);
        if phi.abs() < MOUTH_PHI_TOL {
            let rm = self.r_mouth();
            let len = libm::hypot(p[0], p[1]);
            if len > 0.0 {
                return [p[0] * rm / len, p[1] * rm / len];
            }
        }
        p
    }

    fn blend_point(&self, phi: f64, xi: f64) -> [f64; 2] {
        let p = blended_circumferential_outer(self.r_i, self.t, self.a, self.psi_c, self.wall_side, phi, xi, self.r_box, self.xi_out);
        if phi.abs() < MOUTH_PHI_TOL {
            let rm = self.r_mouth();
            let len = libm::hypot(p[0], p[1]);
            if len > 0.0 {
                return [p[0] * rm / len, p[1] * rm / len];
            }
        }
        p
    }

    fn outer_box_point(&self, psi: f64, w: f64) -> [f64; 2] {
        let r = self.r_of_w(w);
        [r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn to_3d_tube_eta(&self, p: [f64; 2], eta: f64) -> [f64; 3] {
        [eta, p[0], p[1]]
    }

    fn to_3d_top(&self, p: [f64; 2], top_frac: f64) -> [f64; 3] {
        [self.r_box + top_frac * (self.length - self.r_box), p[0], p[1]]
    }

    fn interior_pc(&self, phi_split: f64) -> [f64; 2] {
        let rm = self.r_mouth();
        let p = self.tube_point(phi_split, -self.r_box);
        let psi = 0.5 * libm::atan2(p[0], p[1]);
        let r = 0.5 * (rm + libm::hypot(p[0], p[1]));
        [r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn interior_b0(&self, i_f: f64, j_f: f64, p_c: [f64; 2], _phi_split: f64) -> [f64; 2] {
        let rm = self.r_mouth();
        let p_10 = self.tube_point(0.0, -self.r_box);
        let p_01 = self.tube_point(0.5 * PI, -self.r_box);
        let psi_10 = 0.5 * libm::atan2(p_10[0], p_10[1]);
        let r_01 = 0.5 * (rm + p_01[1]);
        let r_c = libm::hypot(p_c[0], p_c[1]);
        let psi_c = libm::atan2(p_c[0], p_c[1]);

        let r = rm + j_f * (r_01 - rm) + i_f * j_f * (r_c - r_01);
        let psi = i_f * (psi_10 + j_f * (psi_c - psi_10));
        [r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn interior_b1(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2] {
        let rm = self.r_mouth();
        let p_10 = self.tube_point(0.0, -self.r_box);
        let psi_10 = 0.5 * libm::atan2(p_10[0], p_10[1]);
        let r_c = libm::hypot(p_c[0], p_c[1]);
        let psi_c = libm::atan2(p_c[0], p_c[1]);
        let r_in = rm + s_f * (r_c - rm);
        let psi_in = psi_10 + s_f * (psi_c - psi_10);

        let p_out = self.tube_point(phi_s, -self.r_box);
        let r_out = libm::hypot(p_out[0], p_out[1]);
        let psi_out = libm::atan2(p_out[0], p_out[1]);

        let r = r_in + rad_f * (r_out - r_in);
        let psi = psi_in + rad_f * (psi_out - psi_in);
        [r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn interior_b2(&self, rad_f: f64, s_f: f64, phi_s: f64, p_c: [f64; 2]) -> [f64; 2] {
        let rm = self.r_mouth();
        let p_01 = self.tube_point(0.5 * PI, -self.r_box);
        let r_01 = 0.5 * (rm + p_01[1]);
        let r_c = libm::hypot(p_c[0], p_c[1]);
        let psi_c = libm::atan2(p_c[0], p_c[1]);
        let r_in = r_01 + s_f * (r_c - r_01);
        let psi_in = s_f * psi_c;

        let p_out = self.tube_point(phi_s, -self.r_box);
        let r_out = libm::hypot(p_out[0], p_out[1]);
        let psi_out = libm::atan2(p_out[0], p_out[1]);

        let r = r_in + rad_f * (r_out - r_in);
        let psi = psi_in + rad_f * (psi_out - psi_in);
        [r * libm::sin(psi), r * libm::cos(psi)]
    }

    fn outer_bounds(&self) -> (f64, f64, f64) {
        (self.psi_box, self.t, PI)
    }

    fn is_sym_midplane(&self, xyz: [f64; 3]) -> bool {
        xyz[1].abs() <= self.tol
    }

    fn is_sym_crack_plane(&self, xyz: [f64; 3]) -> bool {
        xyz[0].abs() <= self.tol
    }

    fn is_crack_face(&self, xyz: [f64; 3]) -> bool {
        xyz[0].abs() <= self.tol
    }

    fn is_load_end(&self, xyz: [f64; 3]) -> bool {
        (xyz[0] - self.length).abs() <= self.tol
    }

    fn is_bore_wall(&self, xyz: [f64; 3]) -> bool {
        (libm::hypot(xyz[1], xyz[2]) - self.r_i).abs() <= self.tol
    }

    fn is_outer_wall(&self, xyz: [f64; 3]) -> bool {
        (libm::hypot(xyz[1], xyz[2]) - (self.r_i + self.t)).abs() <= self.tol
    }

    fn fix_rigid_z_point(&self) -> [f64; 3] {
        let r = self.r_of_w(self.t);
        [self.length, 0.0, r]
    }
}

struct GridProfile {
    n_rings: usize,
    n_trans: usize,
    n_sectors: usize,
    n_phi: usize,
    n_rad: usize,
    n_blend: usize,
    n_lig: usize,
    n_far: usize,
    n_top: usize,
    ring_radii: Vec<f64>,
    xi_grid: Vec<f64>,
    lig_frags: Vec<f64>,
    u_far_grid: Vec<f64>,
    top_frags: Vec<f64>,
}

impl GridProfile {
    fn legacy<D: SurfaceDomain>(dom: &D, params: &CrackParams, layout: ValidatedLayout) -> Self {
        let (n_v, _) = sector_split(params.n_sectors);
        let (u_box, _, u_far_end) = dom.outer_bounds();
        Self {
            n_rings: params.n_rings,
            n_trans: layout.n_trans,
            n_sectors: params.n_sectors,
            n_phi: params.n_phi,
            n_rad: layout.n_rad,
            n_blend: layout.n_blend,
            n_lig: layout.n_lig,
            n_far: layout.n_far,
            n_top: layout.n_top,
            ring_radii: ring_radii(layout.r_box, params.n_rings, params.ring_grading),
            xi_grid: graded_1d(layout.r_box, layout.xi_out, layout.n_blend, layout.r_box / (n_v as f64)),
            lig_frags: graded_1d(0.0, 1.0, layout.n_lig, 0.15),
            u_far_grid: graded_1d(u_box, u_far_end, layout.n_far, (u_box - layout.c) / (layout.n_lig as f64)),
            top_frags: dom.top_frags(layout.n_top, n_v),
        }
    }

    fn uniform_plate_surface(layout: ValidatedLayout, level: usize) -> Self {
        let k = level;
        let n_rings = 3 * k;
        Self {
            n_rings,
            n_trans: k,
            n_sectors: 4 * k,
            n_phi: 4 * k,
            n_rad: k,
            n_blend: k,
            n_lig: k,
            n_far: k,
            n_top: 2 * k,
            ring_radii: uniform_ring_radii(layout.r_box, n_rings),
            xi_grid: smooth_graded_1d(layout.r_box, layout.xi_out, k, 1.0, 1.0),
            lig_frags: smooth_graded_1d(0.0, 1.0, k, 0.45, 1.6),
            u_far_grid: smooth_graded_1d(layout.u_box, layout.width, k, 0.35, 1.8),
            top_frags: smooth_graded_1d(0.0, 1.0, 2 * k, 0.25, 2.0),
        }
    }
}

/// Shared 3D builder for all three semi-elliptical surface-crack templates.
fn build_surface_domain<D: SurfaceDomain>(
    dom: &D,
    params: &CrackParams,
    layout: ValidatedLayout,
    summary: CrackSummary,
    profile: &GridProfile,
) -> Result<CrackMesh> {
    let mut interner = NodeInterner::new(dom.char_len());
    let mut tip_reg = TipRegistry::new();
    let mut elements: Vec<[u32; 20]> = Vec::with_capacity(summary.estimated_elements);
    let mut sets = CrackSets::default();

    let n_phi = profile.n_phi;
    let k_split = n_phi / 2;
    let n_sectors = profile.n_sectors;
    let (n_v, n_h) = sector_split(n_sectors);
    let n_rings = profile.n_rings;
    let n_trans = profile.n_trans;
    let radii = &profile.ring_radii;
    let mid_frac = params.midside_position.fraction();
    let is_quarter_point = params.midside_position == MidsidePosition::QuarterPoint;

    let phi_at = |slot: usize| -> f64 { phi_knot((slot as f64) / ((2 * n_phi) as f64), params.phi_clustering) };
    let phi_split = phi_at(2 * k_split);

    // Helper: compute a 3D tube point at `(phi_slot, r, theta)`.
    let tube_polar_xyz = |phi_slot: usize, r: f64, theta: f64| -> [f64; 3] {
        let phi = phi_at(phi_slot);
        let xi = r * libm::cos(theta);
        let eta = r * libm::sin(theta);
        let p = dom.tube_point(phi, xi);
        dom.to_3d_tube_eta(p, eta)
    };
    let tube_polar =
        |interner: &mut NodeInterner, phi_slot: usize, r: f64, theta: f64| -> u32 { interner.intern(tube_polar_xyz(phi_slot, r, theta)) };

    // 1. Tube elements (Ring 1..=n_rings + outer square transition layers).
    let mut tube_elem_ids = Vec::with_capacity((n_rings + n_trans) * n_sectors * n_phi);
    let mut crack_face_elems = Vec::new();

    for ring_idx in 0..(n_rings + n_trans) {
        let mut ring_elems = Vec::with_capacity(n_sectors * n_phi);
        for s in 0..n_sectors {
            for j in 0..n_phi {
                let qp_data = if is_quarter_point && ring_idx <= 1 {
                    let theta_0 = ((2 * s) as f64) * PI / ((2 * n_sectors) as f64);
                    let theta_1 = ((2 * s + 2) as f64) * PI / ((2 * n_sectors) as f64);
                    let tip_0 = dom.to_3d_tube_eta(dom.tube_point(phi_at(2 * j), 0.0), 0.0);
                    let tip_m = dom.to_3d_tube_eta(dom.tube_point(phi_at(2 * j + 1), 0.0), 0.0);
                    let tip_1 = dom.to_3d_tube_eta(dom.tube_point(phi_at(2 * j + 2), 0.0), 0.0);
                    let delta_tip = sub3(tip_m, lerp3(tip_0, tip_1, 0.5));
                    let c200 = tube_polar_xyz(2 * j, radii[0], theta_0);
                    let c220 = tube_polar_xyz(2 * j, radii[0], theta_1);
                    let c202 = tube_polar_xyz(2 * j + 2, radii[0], theta_0);
                    let c222 = tube_polar_xyz(2 * j + 2, radii[0], theta_1);
                    Some((tip_0, tip_m, tip_1, delta_tip, c200, c220, c202, c222))
                } else {
                    None
                };
                let mut g = [[[0u32; 3]; 3]; 3];
                for (iu, g_u) in g.iter_mut().enumerate() {
                    for (iv, g_uv) in g_u.iter_mut().enumerate() {
                        let ang_slot = 2 * s + iv;
                        let theta = (ang_slot as f64) * PI / ((2 * n_sectors) as f64);
                        for (iw, slot) in g_uv.iter_mut().enumerate() {
                            if (iu == 1) as u8 + (iv == 1) as u8 + (iw == 1) as u8 > 1 {
                                continue;
                            }
                            let phi_slot = 2 * j + iw;
                            let phi = phi_at(phi_slot);
                            *slot = if let Some((tip_0, tip_m, tip_1, delta_tip, c200, c220, c202, c222)) = qp_data {
                                if ring_idx == 0 {
                                    if iu == 0 {
                                        let tip_xyz = match iw {
                                            0 => tip_0,
                                            1 => tip_m,
                                            _ => tip_1,
                                        };
                                        tip_reg.get_or_insert(&mut interner, phi_slot, ang_slot, tip_xyz)
                                    } else if iu == 1 {
                                        let tip_end = if iw == 0 { tip_0 } else { tip_1 };
                                        let outer = match (iv, iw) {
                                            (0, 0) => c200,
                                            (2, 0) => c220,
                                            (0, 2) => c202,
                                            _ => c222,
                                        };
                                        interner.intern(lerp3(tip_end, outer, mid_frac))
                                    } else {
                                        interner.intern(quarter_point_ring1_outer(c200, c220, c202, c222, delta_tip, iv, iw))
                                    }
                                } else if iu == 0 {
                                    interner.intern(quarter_point_ring1_outer(c200, c220, c202, c222, delta_tip, iv, iw))
                                } else {
                                    let r0 = radii[0];
                                    let r1 = radii[1];
                                    let r = r0 + 0.5 * (iu as f64) * (r1 - r0);
                                    tube_polar(&mut interner, phi_slot, r, theta)
                                }
                            } else if ring_idx == 0 {
                                // Ring 1: collapsed wedge
                                if iu == 0 {
                                    let p = dom.tube_point(phi, 0.0);
                                    tip_reg.get_or_insert(&mut interner, phi_slot, ang_slot, dom.to_3d_tube_eta(p, 0.0))
                                } else if iu == 1 {
                                    tube_polar(&mut interner, phi_slot, mid_frac * radii[0], theta)
                                } else {
                                    tube_polar(&mut interner, phi_slot, radii[0], theta)
                                }
                            } else if ring_idx < n_rings {
                                let r0 = radii[ring_idx - 1];
                                let r1 = radii[ring_idx];
                                let r = r0 + 0.5 * (iu as f64) * (r1 - r0);
                                tube_polar(&mut interner, phi_slot, r, theta)
                            } else {
                                // Outer transition layers from radii[n_rings - 1] to outer_square_point
                                let r0 = radii[n_rings - 1];
                                let p_in = [r0 * libm::cos(theta), r0 * libm::sin(theta)];
                                let p_out = outer_square_point(layout.r_box, n_sectors, 0.5 * (ang_slot as f64));
                                let t_idx = ring_idx - n_rings;
                                let frac = (t_idx as f64 + 0.5 * (iu as f64)) / (n_trans as f64);
                                let xi = p_in[0] + frac * (p_out[0] - p_in[0]);
                                let eta = p_in[1] + frac * (p_out[1] - p_in[1]);
                                let p = dom.tube_point(phi, xi);
                                interner.intern(dom.to_3d_tube_eta(p, eta))
                            };
                        }
                    }
                }
                let conn = hex20_from_3x3x3(g, &interner.points);
                let eid = elements.len() as u32;
                elements.push(conn);
                ring_elems.push(eid);
                tube_elem_ids.push(eid);
                if s == n_sectors - 1 {
                    crack_face_elems.push(eid);
                }
            }
        }
        if ring_idx < n_rings {
            sets.element_sets.insert(format!("crack_ring_{}", ring_idx + 1), ring_elems);
        }
    }
    sets.element_sets.insert("crack_tube".to_string(), tube_elem_ids);

    // Helper to build a structured 3D block from a coordinate closure `(iu, iv, iw) -> [f64; 3]`.
    let mut emit_block = |nu: usize, nv: usize, nw: usize, track_crack_face: bool, coord: &dyn Fn(usize, usize, usize) -> [f64; 3]| {
        for i in 0..nu {
            for j in 0..nv {
                for k in 0..nw {
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for (iu, g_u) in g.iter_mut().enumerate() {
                        for (iv, g_uv) in g_u.iter_mut().enumerate() {
                            for (iw, slot) in g_uv.iter_mut().enumerate() {
                                if (iu == 1) as u8 + (iv == 1) as u8 + (iw == 1) as u8 > 1 {
                                    continue;
                                }
                                *slot = interner.intern(coord(2 * i + iu, 2 * j + iv, 2 * k + iw));
                            }
                        }
                    }
                    let conn = hex20_from_3x3x3(g, &interner.points);
                    let eid = elements.len() as u32;
                    elements.push(conn);
                    if track_crack_face {
                        crack_face_elems.push(eid);
                    }
                }
            }
        }
    };

    let eta_at = |k_eta: usize| -> f64 { layout.r_box * (k_eta as f64) / ((2 * n_v) as f64) };
    let n_rad = profile.n_rad;
    let p_c = dom.interior_pc(phi_split);

    // 2. Interior 3-block quarter-disk (xi <= -r_box, eta in [0, r_box]).
    emit_block(k_split, k_split, n_v, true, &|iu, iv, iw| {
        let i_f = (iu as f64) / ((2 * k_split) as f64);
        let j_f = (iv as f64) / ((2 * k_split) as f64);
        let p = dom.interior_b0(i_f, j_f, p_c, phi_split);
        dom.to_3d_tube_eta(p, eta_at(iw))
    });
    emit_block(n_rad, k_split, n_v, true, &|iu, iv, iw| {
        let rad_f = (iu as f64) / ((2 * n_rad) as f64);
        let s_f = (iv as f64) / ((2 * k_split) as f64);
        let p = dom.interior_b1(rad_f, s_f, phi_at(iv), p_c);
        dom.to_3d_tube_eta(p, eta_at(iw))
    });
    emit_block(n_rad, k_split, n_v, true, &|iu, iv, iw| {
        let rad_f = (iu as f64) / ((2 * n_rad) as f64);
        let s_f = (iv as f64) / ((2 * k_split) as f64);
        let p = dom.interior_b2(rad_f, s_f, phi_at(2 * n_phi - iv), p_c);
        dom.to_3d_tube_eta(p, eta_at(iw))
    });

    // 3. Safe-blend outer shell (xi in [r_box, xi_out], eta in [0, r_box]).
    let xi_grid = &profile.xi_grid;
    let xi_at = |iu: usize| -> f64 {
        let idx = iu / 2;
        if iu.is_multiple_of(2) { xi_grid[idx] } else { 0.5 * (xi_grid[idx] + xi_grid[idx + 1]) }
    };
    emit_block(profile.n_blend, n_phi, n_v, false, &|iu, iv, iw| {
        let p = dom.blend_point(phi_at(iv), xi_at(iu));
        dom.to_3d_tube_eta(p, eta_at(iw))
    });

    // 4. Outer ligament blocks O1 (phi in [0, phi_split] -> u = u_box) and O2 (phi in [phi_split, PI/2] -> w = t).
    let (u_box, w_max, _u_far_end) = dom.outer_bounds();
    let lig_frags = &profile.lig_frags;
    let lig_f = |iu: usize| -> f64 {
        let idx = iu / 2;
        if iu.is_multiple_of(2) { lig_frags[idx] } else { 0.5 * (lig_frags[idx] + lig_frags[idx + 1]) }
    };

    // Parameter along outer box boundary at `xi = xi_out`:
    // For O1 (`s in [0, 1]`): `phi` goes `0..phi_split`, target goes `(u_box, 0) .. (u_box, w_max)`.
    // For O2 (`s in [0, 1]`): `phi` goes `PI/2..phi_split`, target goes `(0, w_max) .. (u_box, w_max)`.
    emit_block(profile.n_lig, k_split, n_v, false, &|iu, iv, iw| {
        let f = lig_f(iu);
        let p0 = dom.blend_point(phi_at(iv), layout.xi_out);
        let t_s = (iv as f64) / ((2 * k_split) as f64);
        let p1 = dom.outer_box_point(u_box, t_s * w_max);
        let p = [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])];
        dom.to_3d_tube_eta(p, eta_at(iw))
    });
    emit_block(profile.n_lig, k_split, n_v, false, &|iu, iv, iw| {
        let f = lig_f(iu);
        let p0 = dom.blend_point(phi_at(2 * n_phi - iv), layout.xi_out);
        let t_s = (iv as f64) / ((2 * k_split) as f64);
        let p1 = dom.outer_box_point(t_s * u_box, w_max);
        let p = [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])];
        dom.to_3d_tube_eta(p, eta_at(iw))
    });

    // 5. Far block u_far (`u in [u_box, u_far_end]`, `w in [0, w_max]`, `eta in [0, r_box]`).
    let u_far_grid = &profile.u_far_grid;
    let u_far_at = |iu: usize| -> f64 {
        let idx = iu / 2;
        if iu.is_multiple_of(2) { u_far_grid[idx] } else { 0.5 * (u_far_grid[idx] + u_far_grid[idx + 1]) }
    };
    emit_block(profile.n_far, k_split, n_v, false, &|iu, iv, iw| {
        let w = w_max * (iv as f64) / ((2 * k_split) as f64);
        let p = dom.outer_box_point(u_far_at(iu), w);
        dom.to_3d_tube_eta(p, eta_at(iw))
    });

    // 6. Top extrusion (`eta` from `r_box` to `height`/`PI`/`length`) over ALL 2D regions!
    let top_frags = &profile.top_frags;
    let top_f = |iw: usize| -> f64 {
        let idx = iw / 2;
        if iw.is_multiple_of(2) { top_frags[idx] } else { 0.5 * (top_frags[idx] + top_frags[idx + 1]) }
    };

    // 6a. Top over Interior (B0, B1, B2)
    emit_block(k_split, k_split, profile.n_top, false, &|iu, iv, iw| {
        let i_f = (iu as f64) / ((2 * k_split) as f64);
        let j_f = (iv as f64) / ((2 * k_split) as f64);
        let p = dom.interior_b0(i_f, j_f, p_c, phi_split);
        dom.to_3d_top(p, top_f(iw))
    });
    emit_block(n_rad, k_split, profile.n_top, false, &|iu, iv, iw| {
        let rad_f = (iu as f64) / ((2 * n_rad) as f64);
        let s_f = (iv as f64) / ((2 * k_split) as f64);
        let p = dom.interior_b1(rad_f, s_f, phi_at(iv), p_c);
        dom.to_3d_top(p, top_f(iw))
    });
    emit_block(n_rad, k_split, profile.n_top, false, &|iu, iv, iw| {
        let rad_f = (iu as f64) / ((2 * n_rad) as f64);
        let s_f = (iv as f64) / ((2 * k_split) as f64);
        let p = dom.interior_b2(rad_f, s_f, phi_at(2 * n_phi - iv), p_c);
        dom.to_3d_top(p, top_f(iw))
    });

    // 6b. Top over Tube Side 2 (`xi` along top edge of square, `n_h` segments, `phi` along `n_phi`)
    emit_block(n_h, n_phi, profile.n_top, false, &|iu, iv, iw| {
        let s_pos = (n_v as f64) + 0.5 * (iu as f64);
        let sq = outer_square_point(layout.r_box, n_sectors, s_pos);
        let p = dom.tube_point(phi_at(iv), sq[0]);
        dom.to_3d_top(p, top_f(iw))
    });

    // 6c. Top over Blend
    emit_block(profile.n_blend, n_phi, profile.n_top, false, &|iu, iv, iw| {
        let p = dom.blend_point(phi_at(iv), xi_at(iu));
        dom.to_3d_top(p, top_f(iw))
    });

    // 6d. Top over O1 & O2
    emit_block(profile.n_lig, k_split, profile.n_top, false, &|iu, iv, iw| {
        let f = lig_f(iu);
        let p0 = dom.blend_point(phi_at(iv), layout.xi_out);
        let t_s = (iv as f64) / ((2 * k_split) as f64);
        let p1 = dom.outer_box_point(u_box, t_s * w_max);
        let p = [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])];
        dom.to_3d_top(p, top_f(iw))
    });
    emit_block(profile.n_lig, k_split, profile.n_top, false, &|iu, iv, iw| {
        let f = lig_f(iu);
        let p0 = dom.blend_point(phi_at(2 * n_phi - iv), layout.xi_out);
        let t_s = (iv as f64) / ((2 * k_split) as f64);
        let p1 = dom.outer_box_point(t_s * u_box, w_max);
        let p = [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])];
        dom.to_3d_top(p, top_f(iw))
    });

    // 6e. Top over u_far
    emit_block(profile.n_far, k_split, profile.n_top, false, &|iu, iv, iw| {
        let w = w_max * (iv as f64) / ((2 * k_split) as f64);
        let p = dom.outer_box_point(u_far_at(iu), w);
        dom.to_3d_top(p, top_f(iw))
    });

    // Canonical node and face sets.
    let points = interner.points;
    let front_nodes = tip_reg.front_nodes();
    let all_tip = tip_reg.all_tip_nodes();
    let tip_set: std::collections::BTreeSet<u32> = all_tip.iter().copied().collect();
    let front_set: std::collections::BTreeSet<u32> = front_nodes.iter().copied().collect();

    let crack_face_elem_set: std::collections::BTreeSet<u32> = crack_face_elems.iter().copied().collect();
    let mut crack_faces = Vec::new();
    let mut crack_face_interior_nodes = std::collections::BTreeSet::new();

    for &eid in &crack_face_elems {
        let conn = &elements[eid as usize];
        if let Some(f1) = find_hex20_face(conn, &points, |xyz| dom.is_crack_face(xyz)) {
            crack_faces.push((eid, f1));
            let face_nodes = fieldcraft_model::ElementKind::Hex20.faces()[(f1 - 1) as usize];
            for &ni in face_nodes {
                let nid = conn[ni];
                if !tip_set.contains(&nid) {
                    crack_face_interior_nodes.insert(nid);
                }
            }
        }
    }

    let mut sym_midplane = Vec::new();
    let mut sym_crack_plane = Vec::new();
    let mut crack_ligament = Vec::new();

    for (nid_usize, &xyz) in points.iter().enumerate() {
        let nid = nid_usize as u32;
        if dom.is_sym_midplane(xyz) {
            sym_midplane.push(nid);
        }
        let is_non_front_tip = tip_set.contains(&nid) && !front_set.contains(&nid);
        if is_non_front_tip {
            continue;
        }
        if dom.is_sym_crack_plane(xyz) && !crack_face_interior_nodes.contains(&nid) {
            sym_crack_plane.push(nid);
            crack_ligament.push(nid);
        }
    }

    let mut load_end = Vec::new();
    let mut bore_wall = Vec::new();
    let mut outer_wall = Vec::new();

    for (eid_usize, conn) in elements.iter().enumerate() {
        let eid = eid_usize as u32;
        if let Some(f1) = find_hex20_face(conn, &points, |xyz| dom.is_load_end(xyz)) {
            load_end.push((eid, f1));
        }
        if let Some(f1) = find_hex20_face(conn, &points, |xyz| dom.is_bore_wall(xyz)) {
            bore_wall.push((eid, f1));
        }
        if let Some(f1) = find_hex20_face(conn, &points, |xyz| dom.is_outer_wall(xyz)) {
            outer_wall.push((eid, f1));
        }
    }

    let fix_pt = dom.fix_rigid_z_point();
    let mut best_fix = 0u32;
    let mut best_d2 = f64::INFINITY;
    for (nid_usize, &xyz) in points.iter().enumerate() {
        let dx = xyz[0] - fix_pt[0];
        let dy = xyz[1] - fix_pt[1];
        let dz = xyz[2] - fix_pt[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_fix = nid_usize as u32;
        }
    }

    let _ = crack_face_elem_set;
    sets.node_sets.insert("crack_front".to_string(), front_nodes);
    sets.node_sets.insert("crack_ligament".to_string(), crack_ligament);
    sets.node_sets.insert("sym_crack_plane".to_string(), sym_crack_plane);
    sets.node_sets.insert("sym_midplane".to_string(), sym_midplane);
    sets.node_sets.insert("fix_rigid_z".to_string(), vec![best_fix]);
    if params.tip_connectivity == TipConnectivity::Tied {
        sets.node_sets.insert("crack_tip_tied".to_string(), all_tip);
    }

    sets.face_sets.insert("crack_face".to_string(), crack_faces);
    sets.face_sets.insert("load_end".to_string(), load_end);
    if !bore_wall.is_empty() {
        sets.face_sets.insert("bore_wall".to_string(), bore_wall);
    }
    if !outer_wall.is_empty() {
        sets.face_sets.insert("outer_wall".to_string(), outer_wall);
    }

    Ok(CrackMesh { points, elements, sets, summary })
}

pub(crate) fn build_plate_surface(params: &CrackParams, layout: ValidatedLayout, summary: CrackSummary) -> Result<CrackMesh> {
    let dom = PlateSurfaceDomain {
        a: layout.a,
        c: layout.c,
        t: layout.t,
        width: layout.width,
        height: layout.height,
        r_box: layout.r_box,
        xi_out: layout.xi_out,
        u_box: layout.u_box,
        tol: 1e-9 * layout.a.min(layout.t), // unit-factors: relative boundary tolerance
    };
    let profile = GridProfile::legacy(&dom, params, layout);
    build_surface_domain(&dom, params, layout, summary, &profile)
}

pub(crate) fn build_plate_surface_uniform(
    params: &CrackParams,
    layout: ValidatedLayout,
    summary: CrackSummary,
    level: usize,
) -> Result<(CrackMesh, Vec<f64>)> {
    let dom = PlateSurfaceDomain {
        a: layout.a,
        c: layout.c,
        t: layout.t,
        width: layout.width,
        height: layout.height,
        r_box: layout.r_box,
        xi_out: layout.xi_out,
        u_box: layout.u_box,
        tol: 1e-9 * layout.a.min(layout.t), // unit-factors: relative boundary tolerance
    };
    let profile = GridProfile::uniform_plate_surface(layout, level);
    let mesh = build_surface_domain(&dom, params, layout, summary, &profile)?;
    Ok((mesh, profile.ring_radii))
}

pub(crate) fn build_pipe_axial(params: &CrackParams, layout: ValidatedLayout, summary: CrackSummary) -> Result<CrackMesh> {
    let dom = PipeAxialDomain {
        a: layout.a,
        c: layout.c,
        t: layout.t,
        r_i: layout.r_i,
        length: layout.length,
        wall_side: params.wall_side,
        r_box: layout.r_box,
        xi_out: layout.xi_out,
        u_box: layout.u_box,
        tol: 1e-9 * layout.a.min(layout.t).min(layout.r_i), // unit-factors: relative boundary tolerance
    };
    let profile = GridProfile::legacy(&dom, params, layout);
    build_surface_domain(&dom, params, layout, summary, &profile)
}

pub(crate) fn build_pipe_circumferential(params: &CrackParams, layout: ValidatedLayout, summary: CrackSummary) -> Result<CrackMesh> {
    let r_mouth = match params.wall_side {
        WallSide::Id => layout.r_i,
        WallSide::Od => layout.r_i + layout.t,
    };
    let dom = PipeCircDomain {
        a: layout.a,
        t: layout.t,
        r_i: layout.r_i,
        length: layout.length,
        wall_side: params.wall_side,
        psi_c: layout.c / r_mouth,
        r_box: layout.r_box,
        xi_out: layout.xi_out,
        psi_box: layout.u_box,
        tol: 1e-9 * layout.a.min(layout.t).min(layout.r_i), // unit-factors: relative boundary tolerance
    };
    let profile = GridProfile::legacy(&dom, params, layout);
    build_surface_domain(&dom, params, layout, summary, &profile)
}

pub(crate) fn build_plate_through(params: &CrackParams, layout: ValidatedLayout, summary: CrackSummary) -> Result<CrackMesh> {
    let tol = 1e-9 * layout.a.min(layout.t).min(layout.width); // unit-factors: relative boundary tolerance
    let mut interner = NodeInterner::new(layout.a.min(layout.t).min(layout.width));
    let mut tip_reg = TipRegistry::new();
    let mut elements: Vec<[u32; 20]> = Vec::with_capacity(summary.estimated_elements);
    let mut sets = CrackSets::default();

    let n_phi = params.n_phi;
    let n_sectors = params.n_sectors;
    let (n_v, n_h) = sector_split(n_sectors);
    let n_rings = params.n_rings;
    let radii = ring_radii(layout.r_box, n_rings, params.ring_grading);
    let mid_frac = params.midside_position.fraction();
    let is_quarter_point = params.midside_position == MidsidePosition::QuarterPoint;

    // Cluster toward free surface z = t/2 (slot 0 -> z = 0, slot 2*n_phi -> z = t/2).
    let z_at = |slot: usize| -> f64 {
        let u = 1.0 - (slot as f64) / ((2 * n_phi) as f64);
        0.5 * layout.t * (1.0 - phi_knot(u, params.phi_clustering) / (0.5 * PI))
    };

    let mut tube_elem_ids = Vec::with_capacity((n_rings + 1) * n_sectors * n_phi);
    let mut crack_face_elems = Vec::new();

    // 1. Tube elements around (a, 0) extruded in z.
    for ring_idx in 0..=n_rings {
        let mut ring_elems = Vec::with_capacity(n_sectors * n_phi);
        for s in 0..n_sectors {
            for j in 0..n_phi {
                let qp_data = if is_quarter_point && ring_idx <= 1 {
                    let theta_0 = ((2 * s) as f64) * PI / ((2 * n_sectors) as f64);
                    let theta_1 = ((2 * s + 2) as f64) * PI / ((2 * n_sectors) as f64);
                    let z0 = z_at(2 * j);
                    let zm = z_at(2 * j + 1);
                    let z1 = z_at(2 * j + 2);
                    let tip_0 = [layout.a, 0.0, z0];
                    let tip_m = [layout.a, 0.0, zm];
                    let tip_1 = [layout.a, 0.0, z1];
                    let delta_tip = sub3(tip_m, lerp3(tip_0, tip_1, 0.5));
                    let r0 = radii[0];
                    let c200 = [layout.a + r0 * libm::cos(theta_0), r0 * libm::sin(theta_0), z0];
                    let c220 = [layout.a + r0 * libm::cos(theta_1), r0 * libm::sin(theta_1), z0];
                    let c202 = [layout.a + r0 * libm::cos(theta_0), r0 * libm::sin(theta_0), z1];
                    let c222 = [layout.a + r0 * libm::cos(theta_1), r0 * libm::sin(theta_1), z1];
                    Some((tip_0, tip_m, tip_1, delta_tip, c200, c220, c202, c222))
                } else {
                    None
                };
                let mut g = [[[0u32; 3]; 3]; 3];
                for (iu, g_u) in g.iter_mut().enumerate() {
                    for (iv, g_uv) in g_u.iter_mut().enumerate() {
                        let ang_slot = 2 * s + iv;
                        let theta = (ang_slot as f64) * PI / ((2 * n_sectors) as f64);
                        for (iw, slot) in g_uv.iter_mut().enumerate() {
                            if (iu == 1) as u8 + (iv == 1) as u8 + (iw == 1) as u8 > 1 {
                                continue;
                            }
                            let phi_slot = 2 * j + iw;
                            let z = z_at(phi_slot);
                            *slot = if let Some((tip_0, tip_m, tip_1, delta_tip, c200, c220, c202, c222)) = qp_data {
                                if ring_idx == 0 {
                                    if iu == 0 {
                                        let tip_xyz = match iw {
                                            0 => tip_0,
                                            1 => tip_m,
                                            _ => tip_1,
                                        };
                                        tip_reg.get_or_insert(&mut interner, phi_slot, ang_slot, tip_xyz)
                                    } else if iu == 1 {
                                        let tip_end = if iw == 0 { tip_0 } else { tip_1 };
                                        let outer = match (iv, iw) {
                                            (0, 0) => c200,
                                            (2, 0) => c220,
                                            (0, 2) => c202,
                                            _ => c222,
                                        };
                                        interner.intern(lerp3(tip_end, outer, mid_frac))
                                    } else {
                                        interner.intern(quarter_point_ring1_outer(c200, c220, c202, c222, delta_tip, iv, iw))
                                    }
                                } else if iu == 0 {
                                    interner.intern(quarter_point_ring1_outer(c200, c220, c202, c222, delta_tip, iv, iw))
                                } else {
                                    let r0 = radii[0];
                                    let r1 = radii[1];
                                    let r = r0 + 0.5 * (iu as f64) * (r1 - r0);
                                    interner.intern([layout.a + r * libm::cos(theta), r * libm::sin(theta), z])
                                }
                            } else if ring_idx == 0 {
                                if iu == 0 {
                                    tip_reg.get_or_insert(&mut interner, phi_slot, ang_slot, [layout.a, 0.0, z])
                                } else {
                                    let r = if iu == 1 { mid_frac * radii[0] } else { radii[0] };
                                    interner.intern([layout.a + r * libm::cos(theta), r * libm::sin(theta), z])
                                }
                            } else if ring_idx < n_rings {
                                let r0 = radii[ring_idx - 1];
                                let r1 = radii[ring_idx];
                                let r = r0 + 0.5 * (iu as f64) * (r1 - r0);
                                interner.intern([layout.a + r * libm::cos(theta), r * libm::sin(theta), z])
                            } else {
                                let r0 = radii[n_rings - 1];
                                let p_in = [r0 * libm::cos(theta), r0 * libm::sin(theta)];
                                let p_out = outer_square_point(layout.r_box, n_sectors, 0.5 * (ang_slot as f64));
                                let frac = 0.5 * (iu as f64);
                                let xi = p_in[0] + frac * (p_out[0] - p_in[0]);
                                let eta = p_in[1] + frac * (p_out[1] - p_in[1]);
                                interner.intern([layout.a + xi, eta, z])
                            };
                        }
                    }
                }
                let conn = hex20_from_3x3x3(g, &interner.points);
                let eid = elements.len() as u32;
                elements.push(conn);
                ring_elems.push(eid);
                tube_elem_ids.push(eid);
                if s == n_sectors - 1 {
                    crack_face_elems.push(eid);
                }
            }
        }
        if ring_idx < n_rings {
            sets.element_sets.insert(format!("crack_ring_{}", ring_idx + 1), ring_elems);
        }
    }
    sets.element_sets.insert("crack_tube".to_string(), tube_elem_ids);

    // 2. 2D background blocks extruded along z: Left [0, a - r_box], Right [a + r_box, width], Top [r_box, height].
    let x_left: Vec<f64> = graded_1d(0.0, layout.a - layout.r_box, layout.n_lig, layout.r_box / (n_v as f64))
        .into_iter()
        .rev()
        .map(|d| (layout.a - layout.r_box) - d)
        .collect();
    let x_right = graded_1d(layout.a + layout.r_box, layout.width, layout.n_far, layout.r_box / (n_v as f64));
    let y_bot: Vec<f64> = (0..=n_v).map(|i| layout.r_box * (i as f64) / (n_v as f64)).collect();
    let y_top = graded_1d(layout.r_box, layout.height, layout.n_top, layout.r_box / (n_v as f64));

    let mut x_all = Vec::new();
    x_all.extend_from_slice(&x_left);
    for i in 1..=n_h {
        let p = outer_square_point(layout.r_box, n_sectors, (n_v + n_h - i) as f64);
        x_all.push(layout.a + p[0]);
    }
    x_all.extend_from_slice(&x_right[1..]);

    let at_grid = |grid: &[f64], slot: usize| -> f64 {
        let idx = slot / 2;
        if slot.is_multiple_of(2) { grid[idx] } else { 0.5 * (grid[idx] + grid[idx + 1]) }
    };

    let mut emit_xy = |x_grid: &[f64], y_grid: &[f64], track_crack_face: bool| {
        let nx = x_grid.len() - 1;
        let ny = y_grid.len() - 1;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..n_phi {
                    let mut g = [[[0u32; 3]; 3]; 3];
                    for (iu, g_u) in g.iter_mut().enumerate() {
                        let x = at_grid(x_grid, 2 * i + iu);
                        for (iv, g_uv) in g_u.iter_mut().enumerate() {
                            let y = at_grid(y_grid, 2 * j + iv);
                            for (iw, slot) in g_uv.iter_mut().enumerate() {
                                if (iu == 1) as u8 + (iv == 1) as u8 + (iw == 1) as u8 > 1 {
                                    continue;
                                }
                                *slot = interner.intern([x, y, z_at(2 * k + iw)]);
                            }
                        }
                    }
                    let conn = hex20_from_3x3x3(g, &interner.points);
                    let eid = elements.len() as u32;
                    elements.push(conn);
                    if track_crack_face && j == 0 {
                        crack_face_elems.push(eid);
                    }
                }
            }
        }
    };

    emit_xy(&x_left, &y_bot, true);
    emit_xy(&x_right, &y_bot, false);
    emit_xy(&x_all, &y_top, false);

    let points = interner.points;
    let front_nodes = tip_reg.front_nodes();
    let all_tip = tip_reg.all_tip_nodes();
    let tip_set: std::collections::BTreeSet<u32> = all_tip.iter().copied().collect();
    let front_set: std::collections::BTreeSet<u32> = front_nodes.iter().copied().collect();

    let mut crack_faces = Vec::new();
    let mut crack_face_interior_nodes = std::collections::BTreeSet::new();
    for &eid in &crack_face_elems {
        let conn = &elements[eid as usize];
        if let Some(f1) = find_hex20_face(conn, &points, |xyz| xyz[1].abs() <= tol) {
            crack_faces.push((eid, f1));
            let face_nodes = fieldcraft_model::ElementKind::Hex20.faces()[(f1 - 1) as usize];
            for &ni in face_nodes {
                let nid = conn[ni];
                if !tip_set.contains(&nid) {
                    crack_face_interior_nodes.insert(nid);
                }
            }
        }
    }

    let mut sym_midplane = Vec::new();
    let mut sym_crack_plane = Vec::new();
    let mut crack_ligament = Vec::new();
    for (nid_usize, &xyz) in points.iter().enumerate() {
        let nid = nid_usize as u32;
        if xyz[2].abs() <= tol {
            sym_midplane.push(nid);
        }
        if tip_set.contains(&nid) && !front_set.contains(&nid) {
            continue;
        }
        if xyz[1].abs() <= tol && !crack_face_interior_nodes.contains(&nid) {
            sym_crack_plane.push(nid);
            crack_ligament.push(nid);
        }
    }

    let mut load_end = Vec::new();
    for (eid_usize, conn) in elements.iter().enumerate() {
        if let Some(f1) = find_hex20_face(conn, &points, |xyz| (xyz[1] - layout.height).abs() <= tol) {
            load_end.push((eid_usize as u32, f1));
        }
    }

    let mut best_fix = 0u32;
    let mut best_d2 = f64::INFINITY;
    for (nid_usize, &xyz) in points.iter().enumerate() {
        let dx = xyz[0] - layout.width;
        let dy = xyz[1];
        let dz = xyz[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_fix = nid_usize as u32;
        }
    }

    sets.node_sets.insert("crack_front".to_string(), front_nodes);
    sets.node_sets.insert("crack_ligament".to_string(), crack_ligament);
    sets.node_sets.insert("sym_crack_plane".to_string(), sym_crack_plane);
    sets.node_sets.insert("sym_midplane".to_string(), sym_midplane);
    sets.node_sets.insert("fix_rigid_z".to_string(), vec![best_fix]);
    if params.tip_connectivity == TipConnectivity::Tied {
        sets.node_sets.insert("crack_tip_tied".to_string(), all_tip);
    }
    sets.face_sets.insert("crack_face".to_string(), crack_faces);
    sets.face_sets.insert("load_end".to_string(), load_end);

    Ok(CrackMesh { points, elements, sets, summary })
}
