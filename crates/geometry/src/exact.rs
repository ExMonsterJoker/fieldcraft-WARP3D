//! Points on the faces' exact surfaces, for meshers (#1346).
//!
//! A face the kernel classifies (plane, cylinder, cone, sphere, torus) has a closed-form closest
//! point in the meshers ([`crate::FaceSurface`]). Any other face, a spline among them (a STEP
//! `SURFACE_OF_LINEAR_EXTRUSION` of an `ELLIPSE` arrives as one), is answered here by the
//! kernel's closest-point query on the face's exact surface
//! (`solidcraft_kernel::query::FaceSurface::closest_point`, a bounded Newton iteration), so
//! mesh nodes go onto the surface instead of staying on its tessellation, a chord inside it.
//!
//! Point inversion needs a start near the answer: Newton's iteration from a far one may stop at
//! another stationary point of the distance (the far side of a closed face). Each search starts
//! from the nearest of a grid of points of the face's surface, sampled over its parameter box
//! (point inversion with a coarse-grid start: L. Piegl and W. Tiller, *The NURBS Book*, 2nd ed.,
//! Springer 1997, §6.1). The kernel's own batch query, `query::face_surface_points`, starts every
//! search from the middle of the box, which on a closed face lands on its far side for half the
//! points. The query is not held to the face's trims and may not converge: the caller keeps an
//! answer only when it lies near the face's tessellation, and counts the rest. (The kernel's
//! trimmed closest point to a body's members, `solidcraft_kernel::point_closest`, needs no start
//! but converts the body on every call; the mesher asks once per node and mid-edge node.)

use solidcraft_kernel::api::eval::SurfaceEval;
use solidcraft_kernel::query::{FaceSurface, SurfacePoint};
use solidcraft_kernel::{Body, RecordSurface, guard};

/// Coarse grid per side used to probe physical `u` and `v` arc lengths before allocating seeds.
const PROBE_PER_SIDE: usize = 8;

/// Fewest start points sampled along each parameter: fine enough that the nearest one lies on the
/// same side of a closed face as the point asked about (a full turn sampled every 30°).
const MIN_SEEDS_PER_SIDE: usize = 12;

/// Most start points sampled along one parameter direction (covers high-aspect-ratio fillets
/// wrapping large cylinders without unbounded memory).
const MAX_SEEDS_PER_SIDE: usize = 128;

/// Hard cap on the total number of start points (`nu * nv`) per face.
const MAX_SEEDS: usize = 1_536;

/// Up to this many nearest seeds are tried when the first closest-point search fails or lands
/// farther from `p` than the seed itself (beyond rounding slack).
const SEED_RETRIES: usize = 3;

/// Relative rounding slack for accepting a single-seed closest-point hit without retrying.
const SEED_SLACK_REL: f64 = 1e-12;

/// Absolute rounding slack squared (mm²) for accepting a hit right on a seed (`best_seed_d2 == 0`).
const SEED_SLACK_ABS2: f64 = 1e-24;

/// One B-rep face's exact surface, its evaluator (for exact normals from partials), and the points
/// its searches start from.
struct Seeded {
    surface: FaceSurface,
    eval: RecordSurface,
    /// Sample points of the surface and their (u, v).
    seeds: Vec<([f64; 2], [f64; 3])>,
}

/// The exact surfaces of a body's faces, by face index (the tessellation's tags), for the faces
/// the closest-point query answers: `None` for a face it refuses, and for a virtual face that is
/// not one B-rep face (a merge of several, or a face split by a cut).
pub struct ExactFaces {
    faces: Vec<Option<Seeded>>,
    /// The underlying B-rep face for each face tag (split virtual faces share the same entry).
    brep: Vec<Option<usize>>,
}

impl std::fmt::Debug for ExactFaces {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactFaces").field("answered", &self.faces.iter().filter(|s| s.is_some()).count()).field("faces", &self.faces.len()).finish()
    }
}

impl ExactFaces {
    /// The exact surfaces of `body`'s faces, `brep_of[v]` the B-rep face whose surface face `v`
    /// lies on (`None` for one with none to give). A face the kernel refuses, or whose surface
    /// does not evaluate on its grid, is left out (the mesher counts such faces as missing).
    pub(crate) fn new(body: &Body, brep_of: &[Option<usize>]) -> ExactFaces {
        ExactFaces { faces: brep_of.iter().map(|b| b.and_then(|b| seeded(body, b))).collect(), brep: brep_of.to_vec() }
    }

    /// Whether face `face` has an exact surface here.
    pub fn has(&self, face: u32) -> bool {
        self.faces.get(face as usize).is_some_and(Option::is_some)
    }

    /// Whether faces `a` and `b` lie on the same underlying B-rep face (split virtual faces).
    pub fn same_surface(&self, a: u32, b: u32) -> bool {
        matches!(
            (self.brep.get(a as usize).copied().flatten(), self.brep.get(b as usize).copied().flatten()),
            (Some(ba), Some(bb)) if ba == bb
        )
    }

    /// The point of face `face`'s exact surface nearest `p` (millimetres), searched from the
    /// nearest of its sample points (retrying up to [`SEED_RETRIES`] nearest seeds when a search
    /// fails or lands farther from `p` than the seed); `None` for a face with none here, or where
    /// the kernel's search does not converge (or panics: the call is guarded).
    pub fn closest(&self, face: u32, p: [f64; 3]) -> Option<[f64; 3]> {
        self.closest_surface_point(face, p).map(|(_, hit)| hit.point)
    }

    /// The unit normal of face `face`'s exact surface at the point nearest `p` (sign may be
    /// arbitrary), computed from `eval.derivs(uv)`. Returns `None` when the closest-point search
    /// fails, the evaluator declines, or `du × dv` is degenerate or non-finite.
    pub fn normal(&self, face: u32, p: [f64; 3]) -> Option<[f64; 3]> {
        let (s, hit) = self.closest_surface_point(face, p)?;
        if !hit.uv.iter().all(|x| x.is_finite()) {
            return None;
        }
        let (_, du, dv) = guard("face surface normal", || Ok(s.eval.derivs(hit.uv[0], hit.uv[1]))).ok().flatten()?;
        let du_len = (du.x * du.x + du.y * du.y + du.z * du.z).sqrt();
        let dv_len = (dv.x * dv.x + dv.y * dv.y + dv.z * dv.z).sqrt();
        let n = [du.y * dv.z - du.z * dv.y, du.z * dv.x - du.x * dv.z, du.x * dv.y - du.y * dv.x];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if !(du_len > 0.0 && dv_len > 0.0 && len.is_finite() && len > 1e-12 * du_len * dv_len) {
            return None;
        }
        let unit = [n[0] / len, n[1] / len, n[2] / len];
        unit.iter().all(|x| x.is_finite()).then_some(unit)
    }

    /// Shared seeded closest-point search returning both the face entry and its [`SurfacePoint`]
    /// (including `uv` for normal evaluation).
    fn closest_surface_point(&self, face: u32, p: [f64; 3]) -> Option<(&Seeded, SurfacePoint)> {
        let s = self.faces.get(face as usize)?.as_ref()?;
        if !p.iter().all(|x| x.is_finite()) {
            return None;
        }
        let d2 = |q: &[f64; 3]| (0..3).map(|k| (q[k] - p[k]) * (q[k] - p[k])).sum::<f64>();
        // Select up to SEED_RETRIES nearest seeds deterministically (tie-break by seed index).
        let mut nearest: [Option<(usize, f64, [f64; 2])>; SEED_RETRIES] = [None; SEED_RETRIES];
        for (idx, &(uv, q)) in s.seeds.iter().enumerate() {
            let dist2 = d2(&q);
            if !dist2.is_finite() {
                continue;
            }
            let mut candidate = Some((idx, dist2, uv));
            for slot in &mut nearest {
                let replace = match (*slot, candidate) {
                    (None, Some(_)) => true,
                    (Some((si, sd, _)), Some((ci, cd, _))) => cd.total_cmp(&sd).then_with(|| ci.cmp(&si)).is_lt(),
                    _ => false,
                };
                if replace {
                    std::mem::swap(slot, &mut candidate);
                }
            }
        }
        let mut best: Option<(f64, SurfacePoint)> = None;
        for entry in nearest.into_iter().flatten() {
            let (_, seed_d2, start) = entry;
            let Some(found) = guarded("closest point on a face", || s.surface.closest_point(p, start)) else {
                continue;
            };
            if !found.point.iter().all(|x| x.is_finite()) {
                continue;
            }
            let fd2 = d2(&found.point);
            if !fd2.is_finite() {
                continue;
            }
            if best.is_none_or(|(bd2, _)| fd2.total_cmp(&bd2).is_lt()) {
                best = Some((fd2, found));
            }
            if fd2 <= seed_d2 * (1.0 + SEED_SLACK_REL) + SEED_SLACK_ABS2 {
                return best.map(|(_, hit)| (s, hit));
            }
        }
        best.map(|(_, hit)| (s, hit))
    }
}

/// `f`, a kernel query, under the kernel's guard (a panic is an error): its answer, or `None`
/// for a refusal.
fn guarded<T, E: std::fmt::Display>(what: &str, f: impl FnOnce() -> Result<T, E>) -> Option<T> {
    guard(what, || f().map_err(|e| solidcraft_kernel::KernelError::Failed(e.to_string()))).ok()
}

/// B-rep face `face` of `body`'s exact surface with its grid of start points, or `None` where
/// the kernel refuses it or its surface does not evaluate (or panics: every kernel call here
/// is under the guard).
fn seeded(body: &Body, face: usize) -> Option<Seeded> {
    guard("face surface", || Ok(seeded_unguarded(body, face))).ok().flatten()
}

/// Choose `(nu, nv)` proportionally to the probed physical arc lengths `(len_u, len_v)`, keeping
/// at least [`MIN_SEEDS_PER_SIDE`] per direction and staying within [`MAX_SEEDS_PER_SIDE`] and
/// [`MAX_SEEDS`].
fn seed_counts(len_u: f64, len_v: f64) -> (usize, usize) {
    if !(len_u > 0.0 && len_u.is_finite() && len_v > 0.0 && len_v.is_finite()) {
        return (MIN_SEEDS_PER_SIDE, MIN_SEEDS_PER_SIDE);
    }
    let max_by_budget = (MAX_SEEDS / MIN_SEEDS_PER_SIDE).clamp(MIN_SEEDS_PER_SIDE, MAX_SEEDS_PER_SIDE);
    let scaled = |major: f64, minor: f64| -> usize {
        let raw = (MIN_SEEDS_PER_SIDE as f64 * (major / minor)).round();
        if !raw.is_finite() { max_by_budget } else { (raw as usize).clamp(MIN_SEEDS_PER_SIDE, max_by_budget) }
    };
    if len_u >= len_v { (scaled(len_u, len_v), MIN_SEEDS_PER_SIDE) } else { (MIN_SEEDS_PER_SIDE, scaled(len_v, len_u)) }
}

/// [`seeded`]'s work, for the guard.
fn seeded_unguarded(body: &Body, face: usize) -> Option<Seeded> {
    let record = body.record();
    let surface = FaceSurface::of(record, face).ok()?;
    let f = record.faces.get(face)?;
    let eval = solidcraft_kernel::record_surface(f.parameters()).ok()?;
    let [[u0, u1], [v0, v1]] = surface.domain();
    if !([u0, u1, v0, v1].iter().all(|x| x.is_finite()) && u0 <= u1 && v0 <= v1) {
        return None;
    }
    let probe_at = |lo: f64, hi: f64, i: usize| lo + (hi - lo) * (i as f64) / (PROBE_PER_SIDE - 1) as f64;
    let mut probe: Vec<Vec<Option<[f64; 3]>>> = Vec::with_capacity(PROBE_PER_SIDE);
    for i in 0..PROBE_PER_SIDE {
        let mut row = Vec::with_capacity(PROBE_PER_SIDE);
        for j in 0..PROBE_PER_SIDE {
            let uv = [probe_at(u0, u1, i), probe_at(v0, v1, j)];
            let q = eval.point(uv).map(|q| [q.x, q.y, q.z]).filter(|q| q.iter().all(|x| x.is_finite()));
            row.push(q);
        }
        probe.push(row);
    }
    let seg = |a: [f64; 3], b: [f64; 3]| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
    let mut len_u = 0.0_f64;
    for j in 0..PROBE_PER_SIDE {
        let mut s = 0.0_f64;
        for i in 0..PROBE_PER_SIDE - 1 {
            if let (Some(a), Some(b)) =
                (probe.get(i).and_then(|r| r.get(j)).copied().flatten(), probe.get(i + 1).and_then(|r| r.get(j)).copied().flatten())
            {
                s += seg(a, b);
            }
        }
        len_u = len_u.max(s);
    }
    let mut len_v = 0.0_f64;
    for row in &probe {
        let mut s = 0.0_f64;
        for j in 0..PROBE_PER_SIDE - 1 {
            if let (Some(a), Some(b)) = (row.get(j).copied().flatten(), row.get(j + 1).copied().flatten()) {
                s += seg(a, b);
            }
        }
        len_v = len_v.max(s);
    }
    let (nu, nv) = seed_counts(len_u, len_v);
    let at = |lo: f64, hi: f64, i: usize, n: usize| lo + (hi - lo) * (i as f64 + 0.5) / n as f64;
    let mut seeds = Vec::with_capacity(nu.saturating_mul(nv));
    for i in 0..nu {
        for j in 0..nv {
            let uv = [at(u0, u1, i, nu), at(v0, v1, j, nv)];
            if let Some(q) = eval.point(uv) {
                let q = [q.x, q.y, q.z];
                if q.iter().all(|x| x.is_finite()) {
                    seeds.push((uv, q));
                }
            }
        }
    }
    (!seeds.is_empty()).then_some(Seeded { surface, eval, seeds })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_counts_scale_with_arc_length_and_respect_caps() {
        assert_eq!(seed_counts(10.0, 10.0), (MIN_SEEDS_PER_SIDE, MIN_SEEDS_PER_SIDE));
        assert_eq!(seed_counts(0.0, 10.0), (MIN_SEEDS_PER_SIDE, MIN_SEEDS_PER_SIDE));
        assert_eq!(seed_counts(f64::NAN, 10.0), (MIN_SEEDS_PER_SIDE, MIN_SEEDS_PER_SIDE));
        assert_eq!(seed_counts(24.0, 12.0), (24, MIN_SEEDS_PER_SIDE));
        assert_eq!(seed_counts(12.0, 36.0), (MIN_SEEDS_PER_SIDE, 36));
        let (nu, nv) = seed_counts(754.0, 7.85);
        assert_eq!((nu, nv), (MAX_SEEDS_PER_SIDE, MIN_SEEDS_PER_SIDE));
        assert!(nu * nv <= MAX_SEEDS);
        let (nu, nv) = seed_counts(1.0, 1e300);
        assert_eq!((nu, nv), (MIN_SEEDS_PER_SIDE, MAX_SEEDS_PER_SIDE));
        assert!(nu * nv <= MAX_SEEDS);
    }
}
