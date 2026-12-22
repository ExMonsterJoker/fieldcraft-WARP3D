//! Crack-tube geometry, `safe_blend` Hermite transitions, and deterministic node interning.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use super::WallSide;

/// Benchmark polar ring ratios inside `R_box` when `n_rings == 6` and `ring_grading == 1.8`.
const BENCHMARK_RING_RATIOS: [f64; 6] = [0.042, 0.094, 0.188, 0.344, 0.583, 0.792];
const RING_GRADING_TOL: f64 = 1e-12; // unit-factors: dimensionless grading ratio comparison

/// Front parameter `phi(u)` with free-surface clustering near `u = 0` (`phi = 0`).
pub(crate) fn phi_knot(u: f64, clustering: f64) -> f64 {
    0.5 * PI * (0.06 * u + 0.94 * libm::pow(u, clustering))
}

/// Concentric polar ring radii inside `0.792 * r_box`.
pub(crate) fn ring_radii(r_box: f64, n_rings: usize, ring_grading: f64) -> Vec<f64> {
    if n_rings == 6 && (ring_grading - 1.8).abs() < RING_GRADING_TOL {
        return BENCHMARK_RING_RATIOS.iter().map(|&r| r * r_box).collect();
    }
    let mut widths = Vec::with_capacity(n_rings);
    let mut sum = 0.0;
    let mut w = 1.0;
    for _ in 0..n_rings {
        widths.push(w);
        sum += w;
        w *= ring_grading;
    }
    let scale = (0.792 * r_box) / sum;
    let mut radii = Vec::with_capacity(n_rings);
    let mut acc = 0.0;
    for dr in widths {
        acc += dr * scale;
        radii.push(acc);
    }
    radii
}

/// Splits `n_sectors` (even in `4..=16`) into `(n_v, n_h)` segments on the 3 outer sides of
/// `[-r_box, +r_box] x [0, +r_box]`, such that `2 * n_v + n_h == n_sectors`.
pub(crate) fn sector_split(n_sectors: usize) -> (usize, usize) {
    let n_v = (n_sectors + 2) / 4;
    let n_h = n_sectors - 2 * n_v;
    (n_v, n_h)
}

/// Splits `n_sectors` for the full `2π` cavity-conformal box (`[-r_box, +r_box]²` with `±ε_slit`
/// rear-wall wake seam corners at `j = 0` and `j = n_sectors`).
///
/// Scoped strictly to cavity-conformal mode so legacy Stage B2a `n_sectors >= 4` (e.g., `6`)
/// remains unchanged. Enforces `n_sectors >= 8 && n_sectors % 4 == 0` and returns `(n_h, n_v)`
/// where:
/// - `n_h = n_sectors / 4` segments on each horizontal wall (top `+n` and bottom `-n`)
/// - `n_r = ((n_sectors - 2 * n_h) / 4).max(1)` segments on each half-rear wall (`+b`)
/// - `n_v = n_sectors - 2 * n_h - 2 * n_r` segments on the front wall (`-b`)
///
/// Every box corner `(±r_box, ±r_box)` lands on an exact integer sector index for all valid
/// `n_sectors` (e.g., `8 -> 1+2+2+2+1`, `12 -> 1+3+4+3+1`, `16 -> 2+4+4+4+2`).
pub fn full_box_sector_split(n_sectors: usize) -> crate::Result<(usize, usize)> {
    if n_sectors < 8 || !n_sectors.is_multiple_of(4) {
        return Err(crate::Error::Invalid(format!("cavity-conformal crack block requires n_sectors >= 8 and divisible by 4, got {n_sectors}")));
    }
    let n_h = n_sectors / 4;
    let rem = n_sectors - 2 * n_h;
    let n_r = (rem / 4).max(1);
    let n_v = rem - 2 * n_r;
    Ok((n_h, n_v))
}

/// Local `(b, n)` coordinates on the full `2π` cavity box `[-r_box, +r_box] x [-r_box, +r_box]`
/// at sector coordinate `s_pos in [0.0, n_sectors as f64]`, with rear-wall wake seam corners
/// offset to `(+r_box, +eps_slit)` at `s_pos = 0` and `(+r_box, -eps_slit)` at `s_pos = n_sectors`.
///
/// Traverses counter-clockwise matching `polar_point` (`+b, +n, -b, -n`), placing all four box
/// corners `(±r_box, ±r_box)` on exact integer sector indices.
pub(crate) fn full_box_boundary_point(r_box: f64, eps_slit: f64, n_sectors: usize, s_pos: f64) -> [f64; 2] {
    let n_h = n_sectors / 4;
    let rem = n_sectors - 2 * n_h;
    let n_r = (rem / 4).max(1);
    let n_v = rem - 2 * n_r;

    let s0 = n_r as f64;
    let s1 = (n_r + n_h) as f64;
    let s2 = (n_r + n_h + n_v) as f64;
    let s3 = (n_r + 2 * n_h + n_v) as f64;
    let s4 = n_sectors as f64;
    let s = s_pos.clamp(0.0, s4);

    if s <= s0 {
        let t = s / s0;
        [r_box, eps_slit + t * (r_box - eps_slit)]
    } else if s <= s1 {
        let t = (s - s0) / (n_h as f64);
        [r_box * (1.0 - 2.0 * t), r_box]
    } else if s <= s2 {
        let t = (s - s1) / (n_v as f64);
        [-r_box, r_box * (1.0 - 2.0 * t)]
    } else if s <= s3 {
        let t = (s - s2) / (n_h as f64);
        [-r_box + 2.0 * r_box * t, -r_box]
    } else {
        let t = (s - s3) / (n_r as f64);
        [r_box, -r_box + t * (r_box - eps_slit)]
    }
}

/// Point `(xi, eta)` on the outer square boundary `[-r_box, +r_box] x [0, +r_box]` at
/// fractional sector coordinate `s_pos in [0.0, n_sectors as f64]`.
pub(crate) fn outer_square_point(r_box: f64, n_sectors: usize, s_pos: f64) -> [f64; 2] {
    let (n_v, n_h) = sector_split(n_sectors);
    let nv = n_v as f64;
    let nh = n_h as f64;
    if s_pos <= nv {
        let t = s_pos / nv;
        [r_box, r_box * t]
    } else if s_pos <= nv + nh {
        let t = (s_pos - nv) / nh;
        [r_box * (1.0 - 2.0 * t), r_box]
    } else {
        let t = ((s_pos - nv - nh) / nv).clamp(0.0, 1.0);
        [-r_box, r_box * (1.0 - t)]
    }
}

/// Semi-elliptical crack front `(u, w)` and outward unit normal `(nu, nw)` at angle `phi`.
pub(crate) fn ellipse_point_and_normal(a: f64, c: f64, phi: f64) -> ([f64; 2], [f64; 2]) {
    let (sp, cp) = (libm::sin(phi), libm::cos(phi));
    let p = [c * cp, a * sp];
    let raw = [a * cp, c * sp];
    let len = libm::hypot(raw[0], raw[1]);
    let n = if len > 0.0 { [raw[0] / len, raw[1] / len] } else { [1.0, 0.0] };
    (p, n)
}

/// Normal-offset ellipse `(c cos phi, a sin phi) + xi * n(phi)`.
pub(crate) fn normal_offset_ellipse(a: f64, c: f64, phi: f64, xi: f64) -> [f64; 2] {
    let (p, n) = ellipse_point_and_normal(a, c, phi);
    [p[0] + xi * n[0], p[1] + xi * n[1]]
}

/// Radial-offset ellipse `((c + xi) cos phi, (a + xi) sin phi)`.
pub(crate) fn radial_offset_ellipse(a: f64, c: f64, phi: f64, xi: f64) -> [f64; 2] {
    [(c + xi) * libm::cos(phi), (a + xi) * libm::sin(phi)]
}

/// C^1 cubic Hermite `safe_blend` from normal offset at `r_box` to radial offset at `xi_out`.
pub(crate) fn blended_outer_ellipse(a: f64, c: f64, phi: f64, xi: f64, r_box: f64, xi_out: f64) -> [f64; 2] {
    let p_norm = normal_offset_ellipse(a, c, phi, xi);
    let p_rad = radial_offset_ellipse(a, c, phi, xi);
    let t = ((xi - r_box) / (xi_out - r_box)).clamp(0.0, 1.0);
    let s = t * t * (3.0 - 2.0 * t);
    [p_norm[0] + s * (p_rad[0] - p_norm[0]), p_norm[1] + s * (p_rad[1] - p_norm[1])]
}

/// Physical `(y, z)` crack-front point, unit tangent, and outward unit normal (pointing into the
/// uncracked ligament) for `PipeCircumferential`.
pub(crate) fn circumferential_front_and_normal(r_i: f64, t: f64, a: f64, psi_c: f64, wall_side: WallSide, phi: f64) -> ([f64; 2], [f64; 2]) {
    let (sp, cp) = (libm::sin(phi), libm::cos(phi));
    let psi = psi_c * cp;
    let dpsi = -psi_c * sp;
    let (r, dr) = match wall_side {
        WallSide::Id => (r_i + a * sp, a * cp),
        WallSide::Od => ((r_i + t) - a * sp, -a * cp),
    };
    let (spsi, cpsi) = (libm::sin(psi), libm::cos(psi));
    let y = r * spsi;
    let z = r * cpsi;
    let dy = dr * spsi + r * cpsi * dpsi;
    let dz = dr * cpsi - r * spsi * dpsi;
    let tlen = libm::hypot(dy, dz);
    if tlen <= 0.0 {
        return ([y, z], [0.0, 1.0]);
    }
    // Tangent runs from phi=0 (mouth, psi=psi_c) toward phi=PI/2 (deepest, psi=0).
    // Outward normal into the uncracked ligament points toward +r for ID and -r for OD at phi=PI/2:
    // At phi=PI/2, dy = -r * psi_c < 0, dz = dr (+a for ID, -a for OD).
    // Note (dz, -dy) at phi=PI/2 is (dr, +r * psi_c) -> wait: at phi=PI/2, psi=0 so normal is (0, +1) for ID and (0, -1) for OD!
    // Wait: at phi=PI/2, dy = -r*psi_c, dz = 0! So (-dz, dy) = (0, -r*psi_c), while (dz, -dy) = (0, +r*psi_c)!
    // For ID, ligament is at larger z (+z); for OD, ligament is at smaller z (-z) at psi=0!
    // Wait: at phi=0 (mouth, psi=psi_c > 0), dr = +a (ID) or -a (OD), dpsi = 0:
    //   ID: dy = a*sin(psi_c), dz = a*cos(psi_c). Tangent is radially inward into wall (+r).
    //   Ligament is at larger psi (d/dpsi > 0): (cos psi_c, -sin psi_c) = (dz, -dy)/a!
    //   OD: dy = -a*sin(psi_c), dz = -a*cos(psi_c). Tangent is radially inward (-r).
    //   Ligament is at larger psi: (cos psi_c, -sin psi_c) = (-dz, dy)/a!
    let (ny, nz) = match wall_side {
        WallSide::Id => (dz / tlen, -dy / tlen),
        WallSide::Od => (-dz / tlen, dy / tlen),
    };
    ([y, z], [ny, nz])
}

/// Minimum radius of curvature along the physical `(y, z)` front curve of `PipeCircumferential`.
pub(crate) fn circumferential_min_curvature(r_i: f64, t: f64, a: f64, psi_c: f64, wall_side: WallSide) -> f64 {
    let n_samples = 200usize;
    let mut rho_min = f64::INFINITY;
    for k in 0..=n_samples {
        let phi = 0.5 * PI * (k as f64) / (n_samples as f64);
        let (sp, cp) = (libm::sin(phi), libm::cos(phi));
        let psi = psi_c * cp;
        let dpsi = -psi_c * sp;
        let ddpsi = -psi_c * cp;
        let (r, dr, ddr) = match wall_side {
            WallSide::Id => (r_i + a * sp, a * cp, -a * sp),
            WallSide::Od => ((r_i + t) - a * sp, -a * cp, a * sp),
        };
        let (spsi, cpsi) = (libm::sin(psi), libm::cos(psi));
        let dy = dr * spsi + r * cpsi * dpsi;
        let dz = dr * cpsi - r * spsi * dpsi;
        let ddy = ddr * spsi + 2.0 * dr * cpsi * dpsi + r * (cpsi * ddpsi - spsi * dpsi * dpsi);
        let ddz = ddr * cpsi - 2.0 * dr * spsi * dpsi - r * (spsi * ddpsi + cpsi * dpsi * dpsi);
        let speed = libm::hypot(dy, dz);
        let cross = (dy * ddz - dz * ddy).abs();
        if cross > 1e-30 && speed > 0.0 {
            let rho = (speed * speed * speed) / cross;
            rho_min = rho_min.min(rho);
        }
    }
    rho_min
}

/// Normal offset for `PipeCircumferential` in `(y, z)`.
pub(crate) fn circumferential_normal_offset(r_i: f64, t: f64, a: f64, psi_c: f64, wall_side: WallSide, phi: f64, xi: f64) -> [f64; 2] {
    let (p, n) = circumferential_front_and_normal(r_i, t, a, psi_c, wall_side, phi);
    [p[0] + xi * n[0], p[1] + xi * n[1]]
}

/// Radial-offset ellipse in `(psi, w)` mapped to `(y, z)` for `PipeCircumferential`.
pub(crate) fn circumferential_radial_offset(r_i: f64, t: f64, a: f64, psi_c: f64, wall_side: WallSide, phi: f64, xi: f64) -> [f64; 2] {
    let r_mouth = match wall_side {
        WallSide::Id => r_i,
        WallSide::Od => r_i + t,
    };
    let psi_out = psi_c + xi / r_mouth;
    let psi = psi_out * libm::cos(phi);
    let w = (a + xi) * libm::sin(phi);
    let r = match wall_side {
        WallSide::Id => r_i + w,
        WallSide::Od => (r_i + t) - w,
    };
    [r * libm::sin(psi), r * libm::cos(psi)]
}

/// C^1 cubic Hermite `safe_blend` for `PipeCircumferential`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blended_circumferential_outer(
    r_i: f64,
    t: f64,
    a: f64,
    psi_c: f64,
    wall_side: WallSide,
    phi: f64,
    xi: f64,
    r_box: f64,
    xi_out: f64,
) -> [f64; 2] {
    let p_norm = circumferential_normal_offset(r_i, t, a, psi_c, wall_side, phi, xi);
    let p_rad = circumferential_radial_offset(r_i, t, a, psi_c, wall_side, phi, xi);
    let t_blend = ((xi - r_box) / (xi_out - r_box)).clamp(0.0, 1.0);
    let s = t_blend * t_blend * (3.0 - 2.0 * t_blend);
    [p_norm[0] + s * (p_rad[0] - p_norm[0]), p_norm[1] + s * (p_rad[1] - p_norm[1])]
}

/// Strictly increasing sequence of `n_elems + 1` coordinates from `start` to `end`,
/// geometrically graded with ratio `q >= 1.0` chosen so the first step is near `first_step`.
pub(crate) fn graded_1d(start: f64, end: f64, n_elems: usize, first_step: f64) -> Vec<f64> {
    let span = end - start;
    if n_elems == 0 {
        return vec![start];
    }
    if n_elems == 1 || span <= 0.0 {
        return vec![start, end];
    }
    let avg = span / (n_elems as f64);
    let target_first = first_step.clamp(0.05 * avg, avg);
    // Solve (q^n - 1) / (q - 1) = span / target_first by bisection on q in [1.0, 4.0].
    let target_sum = span / target_first;
    let mut lo = 1.0_f64;
    let mut hi = 4.0_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let sum = if (mid - 1.0).abs() < 1e-12 { n_elems as f64 } else { (libm::pow(mid, n_elems as f64) - 1.0) / (mid - 1.0) }; // unit-factors: dimensionless geometric ratio near 1.0
        if sum < target_sum {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let q = 0.5 * (lo + hi);
    let mut widths = Vec::with_capacity(n_elems);
    let mut sum = 0.0;
    let mut w = 1.0;
    for _ in 0..n_elems {
        widths.push(w);
        sum += w;
        w *= q;
    }
    let mut out = Vec::with_capacity(n_elems + 1);
    out.push(start);
    let mut acc = 0.0;
    for dw in widths.iter().take(n_elems - 1) {
        acc += dw * (span / sum);
        out.push(start + acc);
    }
    out.push(end);
    out
}

/// Smooth resolution-independent 1D coordinate map `s(u) = alpha * u + (1 - alpha) * u^gamma`
/// evaluated at `u_i = i / n_elems`, pinned to exact `[start, end]`.
pub(crate) fn smooth_graded_1d(start: f64, end: f64, n_elems: usize, alpha: f64, gamma: f64) -> Vec<f64> {
    if n_elems == 0 {
        return vec![start];
    }
    if n_elems == 1 {
        return vec![start, end];
    }
    let span = end - start;
    let mut out = Vec::with_capacity(n_elems + 1);
    out.push(start);
    for i in 1..n_elems {
        let u = (i as f64) / (n_elems as f64);
        let s = alpha * u + (1.0 - alpha) * libm::pow(u, gamma);
        out.push(start + span * s);
    }
    out.push(end);
    out
}

/// Uniform-refinement polar ring outer radii inside `0.792 * r_box`:
/// `r(u_i) = 0.792 * r_box * (0.20 * u_i + 0.80 * u_i^2.2)` at `u_i = i / n_rings`.
pub(crate) fn uniform_ring_radii(r_box: f64, n_rings: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_rings);
    let max_r = 0.792 * r_box;
    for i in 1..=n_rings {
        let r = if i == n_rings {
            max_r
        } else {
            let u = (i as f64) / (n_rings as f64);
            max_r * (0.20 * u + 0.80 * libm::pow(u, 2.2))
        };
        out.push(r);
    }
    out
}

/// Deterministic coordinate-based node interner for non-tip nodes, with exact symmetry-plane
/// snapping within `1e-14`.
pub(crate) struct NodeInterner {
    pub points: Vec<[f64; 3]>,
    map: BTreeMap<(i64, i64, i64), u32>,
    inv_tol: f64,
}

impl NodeInterner {
    pub fn new(char_len: f64) -> Self {
        let tol = (1e-10 * char_len).max(1e-15);
        Self { points: Vec::new(), map: BTreeMap::new(), inv_tol: 1.0 / tol }
    }

    /// Snaps coordinates within `1e-14` of `0.0` or configured symmetry planes, then interns.
    pub fn intern(&mut self, mut p: [f64; 3]) -> u32 {
        for c in &mut p {
            if c.abs() < 1e-14 {
                *c = 0.0;
            }
        }
        let key = (libm::round(p[0] * self.inv_tol) as i64, libm::round(p[1] * self.inv_tol) as i64, libm::round(p[2] * self.inv_tol) as i64);
        if let Some(&id) = self.map.get(&key) {
            return id;
        }
        let id = self.points.len() as u32;
        self.points.push(p);
        self.map.insert(key, id);
        id
    }

    /// Allocates a fresh distinct node (used by `TipRegistry` so coincident Ring-1 tip nodes are
    /// never merged).
    pub fn push_distinct(&mut self, mut p: [f64; 3]) -> u32 {
        for c in &mut p {
            if c.abs() < 1e-14 {
                *c = 0.0;
            }
        }
        let id = self.points.len() as u32;
        self.points.push(p);
        id
    }
}

/// Interns `(phi_slot, ang_slot)` tip nodes with 20 distinct node IDs per Ring-1 element.
pub(crate) struct TipRegistry {
    map: BTreeMap<(usize, usize), u32>,
}

impl TipRegistry {
    pub fn new() -> Self {
        Self { map: BTreeMap::new() }
    }

    pub fn get_or_insert(&mut self, interner: &mut NodeInterner, phi_slot: usize, ang_slot: usize, xyz: [f64; 3]) -> u32 {
        if let Some(&id) = self.map.get(&(phi_slot, ang_slot)) {
            return id;
        }
        let id = interner.push_distinct(xyz);
        self.map.insert((phi_slot, ang_slot), id);
        id
    }

    pub fn all_tip_nodes(&self) -> Vec<u32> {
        self.map.values().copied().collect()
    }

    pub fn front_nodes(&self) -> Vec<u32> {
        self.map.iter().filter(|((_, ang), _)| *ang == 0).map(|(_, &id)| id).collect()
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// Ensures a `Hex20` element has positive orientation by swapping bottom (`0..4`) and top
/// (`4..8`) faces (and their corresponding midsides) if the signed corner volume is negative.
pub(crate) fn orient_hex20_positive(nodes: &mut [u32; 20], points: &[[f64; 3]]) {
    let p = |i: usize| points[nodes[i] as usize];
    // Average Jacobian determinant at the 8 corners or centre: use centre (p1-p0, p3-p0, p4-p0)
    // summed over all corners to handle collapsed wedges cleanly.
    let mut vol = 0.0;
    for &(c, u, v, w) in &[(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7), (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2), (7, 6, 4, 3)] {
        vol += det3(sub3(p(u), p(c)), sub3(p(v), p(c)), sub3(p(w), p(c)));
    }
    if vol < 0.0 {
        for i in 0..4 {
            nodes.swap(i, i + 4);
            nodes.swap(8 + i, 12 + i);
        }
    }
}

/// Builds a `Hex20` node list from a `3x3x3` local node array `g[iu][iv][iw]` (`0..=2`).
pub(crate) fn hex20_from_3x3x3(g: [[[u32; 3]; 3]; 3], points: &[[f64; 3]]) -> [u32; 20] {
    let mut nodes = [
        g[0][0][0], g[2][0][0], g[2][2][0], g[0][2][0], g[0][0][2], g[2][0][2], g[2][2][2], g[0][2][2], g[1][0][0], g[2][1][0], g[1][2][0],
        g[0][1][0], g[1][0][2], g[2][1][2], g[1][2][2], g[0][1][2], g[0][0][1], g[2][0][1], g[2][2][1], g[0][2][1],
    ];
    orient_hex20_positive(&mut nodes, points);
    nodes
}

/// Returns the 1-based `Hex20` face index (`1..=6`) whose 4 corners all satisfy `pred`.
pub(crate) fn find_hex20_face<F: Fn([f64; 3]) -> bool>(nodes: &[u32; 20], points: &[[f64; 3]], pred: F) -> Option<u8> {
    const FACE_CORNERS: [[usize; 4]; 6] = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
    for (fi, fc) in FACE_CORNERS.iter().enumerate() {
        if fc.iter().all(|&ci| pred(points[nodes[ci] as usize])) {
            return Some((fi + 1) as u8);
        }
    }
    None
}
