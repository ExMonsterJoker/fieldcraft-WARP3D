//! Mortar segmentation and integration: the overlap of a secondary (non-mortar) face with a main
//! (mortar) face, and the integration points on it where both faces' shape functions and
//! positions are known.
//!
//! **Segmentation** (M. A. Puso, T. A. Laursen, *A mortar segment-to-segment contact method for
//! large deformation solid mechanics*, CMAME 193:601–629, 2004, §3; A. Popp, M. W. Gee, W. A.
//! Wall, *A finite deformation mortar contact formulation using a primal–dual active set
//! strategy*, IJNME 79:1354–1391, 2009, §3.3). Both faces are projected along the secondary
//! face's unit normal n onto its plane (through its centroid), and the main polygon is clipped by
//! the secondary one (Sutherland–Hodgman; a quadrilateral whose projection is not convex is
//! split into its two triangles first). Each overlap polygon is split into a fan of triangles
//! integrated with the seven-point degree-5 rule (J. Radon 1948; A. H. Stroud, *Approximate
//! Calculation of Multiple Integrals*, Prentice-Hall 1971, T2:5-1), which integrates the products
//! of two shape functions that the tie and the patch test need exactly on triangles and
//! parallelograms (on a general quadrilateral the inverse of its map is not a polynomial, and the
//! rule is accurate to its degree).
//!
//! **Points.** At an integration point y of the plane, each face's coordinates are found by
//! inverting its projected map: the linear one of a triangle, or the bilinear one of a
//! quadrilateral, x(u, v) = a + b u + c v + d u v, whose inverse is the root in [0, 1] of the
//! quadratic (b × d) u² + (b × c − h × d) u − h × c = 0 (h = y − a, × the scalar cross product of
//! the plane). The projection of a bilinear patch onto a plane is the bilinear patch of its
//! projected corners, so the main face's point found this way is the point of the main surface
//! along n through y, warped or not. The [`Sample`] then holds both faces' shape functions, both
//! points in space, the normal and the weight (the plane's area element times the rule's weight).
//!
//! The kernel is written over [`Real`], so the same code gives the values (`f64`), their
//! gradient ([`crate::dual::Dual`]) or their gradient and Hessian ([`crate::dual::Hyper`]) with
//! respect to the corner coordinates, variables `3 i + k` for secondary corner i and
//! `12 + 3 j + k` for main corner j: the exact linearisation of the segmentation, the normal and
//! the projection, which the consistent tangent of mortar contact needs (Popp et al. 2009, §4).
//!
//! **Edges of 2D models** ([`integrate_edges`]): plane strain, plane stress and axisymmetric
//! models touch along element edges, two-node segments in the XY plane. The main edge is
//! projected along the secondary edge's unit normal onto its line, which maps each main point to
//! one parameter of the secondary edge linearly, so the overlap is an interval of that parameter
//! (B. Yang, T. A. Laursen, X. Meng, *Two dimensional mortar contact methods for large
//! deformation frictional sliding*, IJNME 62:1183–1225, 2005, §3). It is integrated with the
//! three-point Gauss–Legendre rule, exact for the degree-3 products Φ_a N_b r that the
//! axisymmetric patch test needs (the edge's out-of-plane measure, the thickness or 2π r at the
//! secondary point, is part of the weight). Points stay three-component with z = 0, so the solver
//! takes edges through the same variables as faces.

use crate::dual::Real;
use fieldcraft_model::Extent;

/// A point in space over a scalar.
pub type Point<T> = [T; 3];

/// A point of the secondary face's plane.
type Flat<T> = [T; 2];

/// Radon's seven-point rule on a triangle, exact for degree 5: barycentric coordinates of the
/// second and third corners and weights summing to one.
fn rule() -> [([f64; 2], f64); 7] {
    let s = 15f64.sqrt();
    let (a, b) = ((6.0 - s) / 21.0, (9.0 + 2.0 * s) / 21.0);
    let (c, d) = ((6.0 + s) / 21.0, (9.0 - 2.0 * s) / 21.0);
    let (wa, wc) = ((155.0 - s) / 1200.0, (155.0 + s) / 1200.0);
    [([1.0 / 3.0, 1.0 / 3.0], 0.225), ([a, a], wa), ([b, a], wa), ([a, b], wa), ([c, c], wc), ([d, c], wc), ([c, d], wc)]
}

/// Five-point Gauss–Legendre abscissae and weights on [−1, 1], exact for degree 9 (Abramowitz
/// and Stegun, *Handbook of Mathematical Functions*, 1964, Table 25.4).
const GAUSS5: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.906_179_845_938_664, 0.236_926_885_056_189),
];

/// Six-point Gauss–Legendre abscissae and weights on [−1, 1], exact for degree 11 (Abramowitz
/// and Stegun, *Handbook of Mathematical Functions*, 1964, Table 25.4).
const GAUSS6: [(f64, f64); 6] = [
    (-0.932_469_514_203_152, 0.171_324_492_379_170_5),
    (-0.661_209_386_466_264_6, 0.360_761_573_048_138_6),
    (-0.238_619_186_083_196_93, 0.467_913_934_572_691_04),
    (0.238_619_186_083_196_93, 0.467_913_934_572_691_04),
    (0.661_209_386_466_264_6, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_5),
];

/// Eight-point Gauss–Legendre abscissae and weights on [−1, 1], exact for degree 15 (Abramowitz
/// and Stegun, *Handbook of Mathematical Functions*, 1964, Table 25.4).
const GAUSS8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_18),
    (-0.796_666_477_413_626_8, 0.222_381_034_453_374_45),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_4),
    (-0.183_434_642_495_649_78, 0.362_683_783_378_362),
    (0.183_434_642_495_649_78, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_4),
    (0.796_666_477_413_626_8, 0.222_381_034_453_374_45),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_18),
];

/// Dunavant's 12-point symmetric degree-6 rule on a triangle (D. A. Dunavant, *High degree
/// efficient symmetrical Gaussian quadrature rules for the triangle*, IJNME 21:1129–1148, 1985,
/// Table I): barycentric coordinates `(r, s)` and weights summing to one.
const fn tri_rule_deg6() -> [([f64; 2], f64); 12] {
    let a1 = 0.249_286_745_170_910_43;
    let b1 = 1.0 - 2.0 * a1;
    let w1 = 0.116_786_275_726_379_37;
    let a2 = 0.063_089_014_491_502_23;
    let b2 = 1.0 - 2.0 * a2;
    let w2 = 0.050_844_906_370_206_82;
    let c1 = 0.053_145_049_844_816_95;
    let c2 = 0.310_352_451_033_784_4;
    let c3 = 1.0 - c1 - c2;
    let w3 = 0.082_851_075_618_373_58;
    [
        ([a1, a1], w1),
        ([b1, a1], w1),
        ([a1, b1], w1),
        ([a2, a2], w2),
        ([b2, a2], w2),
        ([a2, b2], w2),
        ([c1, c2], w3),
        ([c2, c1], w3),
        ([c1, c3], w3),
        ([c3, c1], w3),
        ([c2, c3], w3),
        ([c3, c2], w3),
    ]
}

/// Stroud's 5×5 conical product rule on a triangle, exact for degree 8 (A. H. Stroud,
/// *Approximate Calculation of Multiple Integrals*, Prentice-Hall 1971, §2.7), with positive
/// weights summing to one.
const fn tri_rule_deg8() -> [([f64; 2], f64); 25] {
    let mut out = [([0.0; 2], 0.0); 25];
    let mut i = 0;
    let mut idx = 0;
    while i < GAUSS5.len() {
        let (gu, wu) = GAUSS5[i];
        let u = 0.5 * (gu + 1.0);
        let one_minus_u = 1.0 - u;
        let mut j = 0;
        while j < GAUSS5.len() {
            let (gv, wv) = GAUSS5[j];
            let v = 0.5 * (gv + 1.0);
            out[idx] = ([u, v * one_minus_u], 0.5 * wu * wv * one_minus_u);
            idx += 1;
            j += 1;
        }
        i += 1;
    }
    out
}

/// Stroud's 6×6 conical product rule on a triangle, exact for degree 10 (Stroud 1971, §2.7),
/// with positive weights summing to one.
const fn tri_rule_deg10() -> [([f64; 2], f64); 36] {
    let mut out = [([0.0; 2], 0.0); 36];
    let mut i = 0;
    let mut idx = 0;
    while i < GAUSS6.len() {
        let (gu, wu) = GAUSS6[i];
        let u = 0.5 * (gu + 1.0);
        let one_minus_u = 1.0 - u;
        let mut j = 0;
        while j < GAUSS6.len() {
            let (gv, wv) = GAUSS6[j];
            let v = 0.5 * (gv + 1.0);
            out[idx] = ([u, v * one_minus_u], 0.5 * wu * wv * one_minus_u);
            idx += 1;
            j += 1;
        }
        i += 1;
    }
    out
}

/// Stroud's 8×8 conical product rule on a triangle, exact for degree 14 (Stroud 1971, §2.7),
/// with positive weights summing to one. Used only when physical-space clipping integrates a
/// strongly non-affine quadrilateral whose inverse bilinear map is irrational.
const fn tri_rule_deg14() -> [([f64; 2], f64); 64] {
    let mut out = [([0.0; 2], 0.0); 64];
    let mut i = 0;
    let mut idx = 0;
    while i < GAUSS8.len() {
        let (gu, wu) = GAUSS8[i];
        let u = 0.5 * (gu + 1.0);
        let one_minus_u = 1.0 - u;
        let mut j = 0;
        while j < GAUSS8.len() {
            let (gv, wv) = GAUSS8[j];
            let v = 0.5 * (gv + 1.0);
            out[idx] = ([u, v * one_minus_u], 0.5 * wu * wv * one_minus_u);
            idx += 1;
            j += 1;
        }
        i += 1;
    }
    out
}

const TRI_RULE_DEG6: [([f64; 2], f64); 12] = tri_rule_deg6();
const TRI_RULE_DEG8: [([f64; 2], f64); 25] = tri_rule_deg8();
const TRI_RULE_DEG10: [([f64; 2], f64); 36] = tri_rule_deg10();
const TRI_RULE_DEG14: [([f64; 2], f64); 64] = tri_rule_deg14();

/// One integration point of a segment.
#[derive(Debug, Clone, Copy)]
pub struct Sample<T> {
    /// The rule's weight times the plane's area element (the secondary face's projected area).
    pub weight: T,
    /// The secondary face's shape functions at the point (0 past its corners).
    pub secondary: [T; 4],
    /// The main face's shape functions at the point.
    pub main: [T; 4],
    /// The point on the secondary face, and on the main face along the normal.
    pub xs: Point<T>,
    pub xm: Point<T>,
    /// The secondary face's unit normal (outward from its element).
    pub normal: Point<T>,
}

impl<T: Real> Sample<T> {
    /// The gap along the secondary normal, (x_m − x_s) · n: positive where the faces are apart.
    pub fn gap(&self) -> T {
        dot(sub(self.xm, self.xs), self.normal)
    }
}

pub fn sub<T: Real>(a: Point<T>, b: Point<T>) -> Point<T> {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot<T: Real>(a: Point<T>, b: Point<T>) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross<T: Real>(a: Point<T>, b: Point<T>) -> Point<T> {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn scale<T: Real>(a: Point<T>, s: T) -> Point<T> {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn cross2<T: Real>(a: Flat<T>, b: Flat<T>) -> T {
    a[0] * b[1] - a[1] * b[0]
}

fn sub2<T: Real>(a: Flat<T>, b: Flat<T>) -> Flat<T> {
    [a[0] - b[0], a[1] - b[1]]
}

/// A face's area vector: its outward normal times its area (flat triangle; for a bilinear
/// quadrilateral half the cross product of its diagonals, the area of its projection on the
/// plane normal to it).
pub fn area_vector<T: Real>(x: &[Point<T>]) -> Option<Point<T>> {
    let half = |v: Point<T>| scale(v, T::cst(0.5));
    match x {
        [a, b, c] => Some(half(cross(sub(*b, *a), sub(*c, *a)))),
        [a, b, c, d] => Some(half(cross(sub(*c, *a), sub(*d, *b)))),
        _ => None,
    }
}

/// A projected face as convex counter-clockwise pieces for the clipping: itself when it is
/// convex (no artificial diagonal, whose crossings with the other face's edges would change the
/// overlap's polygons, and the integration's round-off, as the faces move), else its two
/// triangles.
fn pieces<T: Real>(points: &[Flat<T>]) -> Vec<Vec<Flat<T>>> {
    let mut whole = points.to_vec();
    if signed_area(&whole).val() < 0.0 {
        whole.reverse();
    }
    let n = whole.len();
    let convex = (0..n).all(|i| {
        let (a, b, c) = (whole[i], whole[(i + 1) % n], whole[(i + 2) % n]);
        cross2(sub2(b, a), sub2(c, b)).val() > 0.0
    });
    if convex || n == 3 {
        return vec![whole];
    }
    [[0, 1, 2], [0, 2, 3]].iter().map(|t| counter_clockwise(t, points)).collect()
}

fn signed_area<T: Real>(p: &[Flat<T>]) -> T {
    let mut s = T::cst(0.0);
    for (i, a) in p.iter().enumerate() {
        let b = p.get((i + 1) % p.len()).copied().unwrap_or(*a);
        s = s + cross2(*a, b);
    }
    s * 0.5
}

/// The corners `t` of `points`, counter-clockwise.
fn counter_clockwise<T: Real>(t: &[usize; 3], points: &[Flat<T>]) -> Vec<Flat<T>> {
    let mut out: Vec<Flat<T>> = t.iter().filter_map(|i| points.get(*i).copied()).collect();
    if signed_area(&out).val() < 0.0 {
        out.reverse();
    }
    out
}

/// A vertex this close to a clip edge, relative to the edge's length, is on it.
const ON_EDGE: f64 = 1e-8;

/// A quadratic term below this fraction of the linear one is round-off: the equation is linear.
/// A span below it, along an edge of unit length, is no overlap.
const NEGLIGIBLE: f64 = 1e-12; // unit-factors: relative to the linear term, or to the edge's length

/// `subject` clipped by the convex counter-clockwise polygon `clip` (Sutherland–Hodgman), the
/// sides decided on the values. A vertex within [`ON_EDGE`] of a clip edge's line counts as on
/// it (kept, and never cut): the intersection of two nearly coincident edges is ill-conditioned,
/// its position and above all its derivatives swamped by round-off, while the vertex itself is
/// as good a corner of the overlap to that precision. Edges are cut only between a vertex
/// clearly inside and one clearly outside, where the intersection is well conditioned.
fn clip<T: Real>(subject: &[Flat<T>], clip: &[Flat<T>]) -> Vec<Flat<T>> {
    let mut out: Vec<Flat<T>> = subject.to_vec();
    for (i, a) in clip.iter().enumerate() {
        let Some(b) = clip.get((i + 1) % clip.len()).copied() else { break };
        let input = std::mem::take(&mut out);
        let edge = sub2(b, *a);
        let eps = ON_EDGE * (edge[0].val() * edge[0].val() + edge[1].val() * edge[1].val());
        let side = |p: Flat<T>| cross2(edge, sub2(p, *a));
        for (j, p) in input.iter().enumerate() {
            let Some(q) = input.get((j + 1) % input.len()).copied() else { break };
            let (sp, sq) = (side(*p), side(q));
            if sp.val() >= -eps {
                out.push(*p);
            }
            if (sp.val() > eps && sq.val() < -eps) || (sp.val() < -eps && sq.val() > eps) {
                let t = sp / (sp - sq);
                out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        if out.is_empty() {
            break;
        }
    }
    out
}

/// The shape functions of a face (of 3 or 4 projected corners `p`) at plane point `y`: the
/// inverse of its linear or bilinear map. `None` when it has no inverse there.
fn shape_at<T: Real>(p: &[Flat<T>], y: Flat<T>) -> Option<[T; 4]> {
    let zero = T::cst(0.0);
    match p {
        [p0, p1, p2] => {
            let (e1, e2, h) = (sub2(*p1, *p0), sub2(*p2, *p0), sub2(y, *p0));
            let det = cross2(e1, e2);
            if !(det.val().abs() > 0.0) {
                return None;
            }
            let v = cross2(h, e2) / det;
            let w = cross2(e1, h) / det;
            Some([T::cst(1.0) - v - w, v, w, zero])
        }
        [p0, p1, p2, p3] => {
            let b = sub2(*p1, *p0);
            let c = sub2(*p3, *p0);
            let d = [p0[0] - p1[0] + p2[0] - p3[0], p0[1] - p1[1] + p2[1] - p3[1]];
            let h = sub2(y, *p0);
            let k2 = cross2(b, d);
            let k1 = cross2(b, c) - cross2(h, d);
            let k0 = -cross2(h, c);
            let u = if k2.val().abs() <= NEGLIGIBLE * k1.val().abs() {
                if !(k1.val().abs() > 0.0) {
                    return None;
                }
                -k0 / k1
            } else {
                // The roots of k2 u² + k1 u + k0, computed without cancellation; the one in [0, 1]
                // (the nearer when round-off puts both outside).
                let disc = k1 * k1 - k2 * k0 * 4.0;
                let root = if disc.val() > 0.0 { disc.sqrt() } else { T::cst(0.0) };
                let q = if k1.val() >= 0.0 { -(k1 + root) * 0.5 } else { (root - k1) * 0.5 };
                let mut candidates = [None, None];
                if q.val().abs() > 0.0 {
                    candidates[0] = Some(q / k2);
                    candidates[1] = Some(k0 / q);
                } else {
                    candidates[0] = Some(-k1 / (k2 * 2.0));
                }
                let distance = |u: f64| {
                    if u < 0.0 {
                        -u
                    } else if u > 1.0 {
                        u - 1.0
                    } else {
                        0.0
                    }
                };
                candidates.into_iter().flatten().filter(|u| u.val().is_finite()).min_by(|a, b| distance(a.val()).total_cmp(&distance(b.val())))?
            };
            // v from the better conditioned component of h − u b = v (c + d u).
            let m = [c[0] + d[0] * u, c[1] + d[1] * u];
            let k = if m[0].val().abs() >= m[1].val().abs() { 0 } else { 1 };
            if !(m[k].val().abs() > 0.0) {
                return None;
            }
            let v = (h[k] - b[k] * u) / m[k];
            let (s, t) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
            let one = T::cst(1.0);
            Some([(one - s) * (one - t) * 0.25, (one + s) * (one - t) * 0.25, (one + s) * (one + t) * 0.25, (one - s) * (one + t) * 0.25])
        }
        _ => None,
    }
}

fn interpolate<T: Real>(x: &[Point<T>], n: &[T]) -> Point<T> {
    let mut out = [T::cst(0.0); 3];
    for (xi, ni) in x.iter().zip(n) {
        for k in 0..3 {
            out[k] = out[k] + xi[k] * *ni;
        }
    }
    out
}

/// Σ N_i x_i of fixed points `x` with weights over any scalar.
pub fn interpolate_fixed<T: Real>(x: &[[f64; 3]], n: &[T]) -> Point<T> {
    let mut out = [T::cst(0.0); 3];
    for (xi, ni) in x.iter().zip(n) {
        for k in 0..3 {
            out[k] = out[k] + *ni * xi[k];
        }
    }
    out
}

/// Integrate over the overlap of secondary face `secondary` with main face `main` (3 or 4
/// corners each, in their faces' node order): `f` is called at every integration point. `None`
/// when a face has another number of corners or the secondary face has no normal (collapsed);
/// faces that do not overlap give no point.
pub fn integrate<T: Real>(secondary: &[Point<T>], main: &[Point<T>], mut f: impl FnMut(&Sample<T>)) -> Option<()> {
    integrate_with_normal(secondary, main, None, &mut f)
}

fn integrate_with_normal<T: Real>(
    secondary: &[Point<T>],
    main: &[Point<T>],
    proj_normal: Option<Point<T>>,
    mut f: impl FnMut(&Sample<T>),
) -> Option<()> {
    if !matches!(main.len(), 3 | 4) {
        return None;
    }
    let area = area_vector(secondary)?;
    let length = dot(area, area).sqrt();
    if !(length.val() > 0.0 && length.val().is_finite()) {
        return None;
    }
    let flat_normal = scale(area, T::cst(1.0) / length);
    let normal = match proj_normal {
        Some(n) if dot(n, flat_normal).val() > 0.5 => n,
        _ => flat_normal,
    };
    let count = T::cst(secondary.len() as f64);
    let mut center = [T::cst(0.0); 3];
    for x in secondary {
        for k in 0..3 {
            center[k] = center[k] + x[k] / count;
        }
    }
    // A basis of the plane, (e1, e2, n) right-handed, e1 towards the first corner.
    let r = sub(*secondary.first()?, center);
    let r = sub(r, scale(normal, dot(r, normal)));
    let rl = dot(r, r).sqrt();
    if !(rl.val() > 0.0) {
        return None;
    }
    let e1 = scale(r, T::cst(1.0) / rl);
    let e2 = cross(normal, e1);
    let flat = |x: &Point<T>| -> Flat<T> {
        let d = sub(*x, center);
        [dot(d, e1), dot(d, e2)]
    };
    let own: Vec<Flat<T>> = secondary.iter().map(flat).collect();
    let theirs: Vec<Flat<T>> = main.iter().map(flat).collect();
    let rule = rule();
    let (own_pieces, their_pieces) = (pieces(&own), pieces(&theirs));
    for s in &own_pieces {
        for m in &their_pieces {
            let overlap = clip(m, s);
            let Some(o) = overlap.first().copied() else { continue };
            for w in overlap.windows(2).skip(1) {
                let (p, q) = (w[0], w[1]);
                let doubled = cross2(sub2(p, o), sub2(q, o));
                if !(doubled.val() > 0.0) {
                    continue;
                }
                // Non-parallelogram Quad4 sub-facets of curved/skewed Quad8 faces have rational
                // inverse bilinear maps; a 1->4 midpoint split on the curved tie path cuts the
                // clipped-vs-unclipped Radon-7 quadrature discrepancy by ~2^6 (~64x) while leaving
                // contact's `integrate_faces` (`proj_normal = None`) untouched.
                let mid = |a: Flat<T>, b: Flat<T>| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                let tris_buf: [[Flat<T>; 3]; 4];
                let tri_slice: &[[Flat<T>; 3]] = if proj_normal.is_some() && secondary.len() == 4 {
                    let (op, pq, qo) = (mid(o, p), mid(p, q), mid(q, o));
                    tris_buf = [[o, op, qo], [op, p, pq], [qo, pq, q], [op, pq, qo]];
                    &tris_buf
                } else {
                    tris_buf = [[o, p, q]; 4];
                    &tris_buf[..1]
                };
                for &[t0, t1, t2] in tri_slice {
                    let td = cross2(sub2(t1, t0), sub2(t2, t0));
                    if !(td.val() > 0.0) {
                        continue;
                    }
                    for (bary, weight) in rule {
                        let y = [0, 1].map(|k| t0[k] + (t1[k] - t0[k]) * bary[0] + (t2[k] - t0[k]) * bary[1]);
                        let (Some(ns), Some(nm)) = (shape_at(&own, y), shape_at(&theirs, y)) else { continue };
                        // When projected onto a smooth secondary normal plane, divide by cos(angle)
                        // so the area element stays exact for the flat sub-facet.
                        let cos_a = dot(flat_normal, normal);
                        let w_area = if cos_a.val() > 0.5 { td * (0.5 * weight) / cos_a } else { td * (0.5 * weight) };
                        f(&Sample { weight: w_area, secondary: ns, main: nm, xs: interpolate(secondary, &ns), xm: interpolate(main, &nm), normal });
                    }
                }
            }
        }
    }
    Some(())
}

/// Most nodes of a face (quad8).
pub const FACE_NODES: usize = 8;

/// The coefficient α of the multiplier basis of a quadratic secondary face of `count` nodes
/// ([`multiplier`]): 1/4 on a tri6, 3/8 on a quad8, 0 on linear faces.
pub fn alpha(count: usize) -> f64 {
    match count {
        6 => 0.25,
        8 => 0.375,
        _ => 0.0,
    }
}

/// The flat facets a face of `n` nodes (3, 4: itself; tri6: four triangles; quad8: four
/// quadrilaterals round its centre) is segmented by, counter-clockwise like the face: indices
/// into [`facet_points`] (the face's nodes, then a quad8's centre).
pub fn facets(n: usize) -> Option<&'static [&'static [usize]]> {
    match n {
        3 => Some(&[&[0, 1, 2]]),
        4 => Some(&[&[0, 1, 2, 3]]),
        6 => Some(&[&[0, 3, 5], &[3, 1, 4], &[5, 4, 2], &[3, 4, 5]]),
        8 => Some(&[&[0, 4, 8, 7], &[4, 1, 5, 8], &[8, 5, 2, 6], &[7, 8, 6, 3]]),
        _ => None,
    }
}

/// The weights of facet vertex `v` of a face of `n` nodes over the face's nodes: a node itself,
/// or a quad8's centre x(0, 0) = −¼ Σ corners + ½ Σ mid-side nodes.
pub fn vertex_weights(n: usize, v: usize) -> &'static [(usize, f64)] {
    const NODES: [(usize, f64); 8] = [(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)];
    const CENTRE: [(usize, f64); 8] = [(0, -0.25), (1, -0.25), (2, -0.25), (3, -0.25), (4, 0.5), (5, 0.5), (6, 0.5), (7, 0.5)];
    match (n, v) {
        (8, 8) => &CENTRE,
        _ if v < n => NODES.get(v..=v).unwrap_or(&[]),
        _ => &[],
    }
}

/// The vertices `facet` (indices into [`facet_points`]) of one facet.
pub fn facet_vertices<P: Copy>(points: &[P], facet: &[usize]) -> Vec<P> {
    facet.iter().filter_map(|v| points.get(*v).copied()).collect()
}

/// The facets' vertices of a face (`None` unless it has 3, 4, 6 or 8 nodes).
pub fn facet_points<T: Real>(x: &[Point<T>]) -> Option<Vec<Point<T>>> {
    let n = x.len();
    facets(n)?;
    let mut out = x.to_vec();
    if n == 8 {
        let weights: Vec<T> = vertex_weights(8, 8).iter().map(|(_, w)| T::cst(*w)).collect();
        out.push(interpolate(x, &weights));
    }
    Some(out)
}

/// The parent coordinates of facet vertex `v` of a face of `n` nodes: (r, s) of a triangle
/// (N = 1 − r − s, r, s at its corners), (ξ, η) ∈ [−1, 1]² of a quadrilateral.
fn parent(n: usize, v: usize) -> [f64; 2] {
    const TRI: [[f64; 2]; 6] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];
    const QUAD: [[f64; 2]; 9] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]];
    let table: &[[f64; 2]] = if matches!(n, 3 | 6) { &TRI } else { &QUAD };
    table.get(v).copied().unwrap_or([0.0; 2])
}

/// The shape functions of a face of `n` nodes (tri3, quad4, tri6, quad8) at parent coordinates
/// `c` ([`parent`]), 0 past its nodes.
pub fn shape<T: Real>(n: usize, c: [T; 2]) -> [T; FACE_NODES] {
    let zero = T::cst(0.0);
    let one = T::cst(1.0);
    let mut out = [zero; FACE_NODES];
    let [r, s] = c;
    match n {
        3 | 6 => {
            let l = [one - r - s, r, s];
            if n == 3 {
                out[..3].copy_from_slice(&l);
            } else {
                for k in 0..3 {
                    out[k] = l[k] * (l[k] * 2.0 - 1.0);
                    out[3 + k] = l[k] * l[(k + 1) % 3] * 4.0;
                }
            }
        }
        4 | 8 => {
            for k in 0..4 {
                let [a, b] = parent(4, k);
                let (u, v) = (one + r * a, one + s * b);
                out[k] = if n == 4 { u * v * 0.25 } else { u * v * (r * a + s * b - 1.0) * 0.25 };
            }
            if n == 8 {
                for k in 4..8 {
                    let [a, b] = parent(8, k);
                    out[k] = if a == 0.0 { (one - r * r) * (one + s * b) * 0.5 } else { (one + r * a) * (one - s * s) * 0.5 };
                }
            }
        }
        _ => {}
    }
    out
}

/// The multiplier basis Φ of a secondary face from its shape functions `n` (`count` nodes):
/// N itself on a linear face; on a quadratic one Φ_c = N_c + α (N_m + N_m') at a corner c
/// (m, m' its two mid-side nodes) and Φ_m = (1 − 2α) N_m at a mid-side node m (the transformed
/// basis of M. A. Puso, T. A. Laursen, J. Solberg, CMAME 197:555–566, 2008; B. I. Wohlmuth,
/// A. Popp, M. W. Gee, W. A. Wall, *An abstract framework for a priori estimates for contact
/// problems in 3D with quadratic finite elements*, Comput. Mech. 49:735–747, 2012). The standard
/// quadratic functions integrate to 0 at a tri6's corners and to −A/12 at a quad8's and are
/// negative over parts of the face, so a corner's weighted gap could read open where the whole
/// face penetrates. Φ is still a partition of unity spanning the same space (the patch test),
/// and α ([`alpha`]) is the smallest that makes it non-negative everywhere on the face: on a
/// tri6 Φ_c = L_c (2L_c − 1 + 4α (1 − L_c)), which is L_c² at α = 1/4; on a quad8, at the
/// corner (−1, −1), Φ_c = (1 − ξ)(1 − η) ((α/2 − 1/4)(ξ + η) + α − 1/4), whose last factor is
/// non-negative over the face (ξ + η ≤ 2) from α = 3/8. The integrals are then A/6 at every
/// node of a tri6, and A/6 at a quad8's corners and A/12 at its mid-side nodes.
pub fn multiplier<T: Real>(count: usize, n: &[T; FACE_NODES]) -> [T; FACE_NODES] {
    if count <= 4 {
        return *n;
    }
    let (corners, a) = (count / 2, alpha(count));
    let mut out = *n;
    for k in 0..corners {
        let (m, before) = (corners + k, corners + (k + corners - 1) % corners);
        out[k] = n[k] + (n[m] + n[before]) * a;
        out[m] = n[m] * (1.0 - 2.0 * a);
    }
    out
}

/// A face's area vector (as [`area_vector`]), quadratic faces' the sum of their facets'.
pub fn face_area_vector<T: Real>(x: &[Point<T>]) -> Option<Point<T>> {
    if x.len() <= 4 {
        return area_vector(x);
    }
    let points = facet_points(x)?;
    let mut sum = [T::cst(0.0); 3];
    for facet in facets(x.len())? {
        let a = area_vector(&facet_vertices(&points, facet))?;
        sum = [sum[0] + a[0], sum[1] + a[1], sum[2] + a[2]];
    }
    Some(sum)
}

/// A face's nodes in the reverse orientation (corners reversed, mid-side nodes following them).
pub fn reversed<T: Copy>(x: &[T]) -> Vec<T> {
    let n = x.len();
    if n <= 4 {
        return x.iter().rev().copied().collect();
    }
    let c = n / 2;
    // New corner k is old corner c − 1 − k; the mid-side node between new corners k and k + 1
    // is the old one between old corners c − 2 − k and c − 1 − k.
    let corners = (0..c).filter_map(|k| x.get(c - 1 - k).copied());
    let mids = (0..c).filter_map(|k| x.get(c + (2 * c - 2 - k) % c).copied());
    corners.chain(mids).collect()
}

/// An integration point of a face pair of any order: the facet pair's sample with both faces'
/// shape functions (and the secondary face's multiplier basis, [`multiplier`]).
#[derive(Debug, Clone, Copy)]
pub struct FaceSample<T> {
    pub weight: T,
    /// N of the secondary face, its multiplier basis Φ, and N of the main face (0 past their
    /// nodes).
    pub secondary: [T; FACE_NODES],
    pub multiplier: [T; FACE_NODES],
    pub main: [T; FACE_NODES],
    pub xs: Point<T>,
    pub xm: Point<T>,
    pub normal: Point<T>,
}

impl<T: Real> FaceSample<T> {
    /// The gap along the secondary normal, (x_m − x_s) · n.
    pub fn gap(&self) -> T {
        dot(sub(self.xm, self.xs), self.normal)
    }

    /// A linear pair's sample: its shape functions are the faces' own.
    pub fn linear(p: &Sample<T>) -> FaceSample<T> {
        let zero = T::cst(0.0);
        let pad = |n: [T; 4]| std::array::from_fn(|k| n.get(k).copied().unwrap_or(zero));
        let secondary = pad(p.secondary);
        FaceSample { weight: p.weight, secondary, multiplier: secondary, main: pad(p.main), xs: p.xs, xm: p.xm, normal: p.normal }
    }
}

/// The parent coordinates of a sub-facet sample's point from the sub-facet's vertex parent
/// coordinates `parents` and its own linear shape functions `n`.
fn parent_at_coords<T: Real>(parents: &[[f64; 2]], n: &[T; 4]) -> [T; 2] {
    let mut c = [T::cst(0.0); 2];
    for (p, w) in parents.iter().zip(n) {
        c = [c[0] + *w * p[0], c[1] + *w * p[1]];
    }
    c
}

/// Relative edge sagitta above which a quadratic face (`Tri6` or `Quad8`) is treated as curved
/// and subdivided with more chords per edge in [`integrate_faces_curved`]. Flat faces (even with
/// floating-point rounding noise) stay below this threshold and incur no extra sub-facets.
const CURVED_SAGITTA_TOL: f64 = 1e-6; // unit-factors: dimensionless ratio relative to edge length

/// Maximum relative edge sagitta `||x_mid - 0.5 (x_a + x_b)|| / ||x_b - x_a||` across all edges
/// of a quadratic face (`Tri6` or `Quad8`); returns `0.0` for linear faces.
fn max_relative_sagitta<T: Real>(face: &[Point<T>]) -> f64 {
    const TRI6_EDGES: [(usize, usize, usize); 3] = [(0, 1, 3), (1, 2, 4), (2, 0, 5)];
    const QUAD8_EDGES: [(usize, usize, usize); 4] = [(0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)];
    let edges: &[(usize, usize, usize)] = match face.len() {
        6 => &TRI6_EDGES,
        8 => &QUAD8_EDGES,
        _ => return 0.0,
    };
    let mut max_sq = 0.0_f64;
    for &(a, b, m) in edges {
        let (Some(pa), Some(pb), Some(pm)) = (face.get(a), face.get(b), face.get(m)) else { continue };
        let ex = pb[0].val() - pa[0].val();
        let ey = pb[1].val() - pa[1].val();
        let ez = pb[2].val() - pa[2].val();
        let edge_len_sq = ex * ex + ey * ey + ez * ez;
        if !(edge_len_sq > 0.0 && edge_len_sq.is_finite()) {
            continue;
        }
        let sx = pm[0].val() - 0.5 * (pa[0].val() + pb[0].val());
        let sy = pm[1].val() - 0.5 * (pa[1].val() + pb[1].val());
        let sz = pm[2].val() - 0.5 * (pa[2].val() + pb[2].val());
        let sag_sq = sx * sx + sy * sy + sz * sz;
        if sag_sq.is_finite() {
            max_sq = max_sq.max(sag_sq / edge_len_sq);
        }
    }
    max_sq.sqrt()
}

/// Returns `true` when any edge of quadratic face `face` (`Tri6` or `Quad8`) deviates from the
/// straight chord between its corners by more than [`CURVED_SAGITTA_TOL`] times the edge length.
fn is_curved_quadratic<T: Real>(face: &[Point<T>]) -> bool {
    max_relative_sagitta(face) > CURVED_SAGITTA_TOL
}

/// Relative bilinear distortion threshold above which a 4-node quadrilateral is non-affine
/// (tapered, trapezoidal, or warped), requiring exact parametric Jacobian quadrature.
const NON_AFFINE_TOL: f64 = 1e-12; // unit-factors: dimensionless ratio relative to edge lengths

/// Relative bilinear distortion threshold separating mildly non-affine quads (degree 8/10
/// triangle quadrature) from strongly distorted quads (degree 14 quadrature).
const NON_AFFINE_HIGH_TOL: f64 = 1e-2;

/// Relative bilinear distortion ratio `||p0 - p1 + p2 - p3|| / (||p1 - p0|| + ||p3 - p0||)`
/// for a 4-node quadrilateral; returns `0.0` for non-quads or degenerate quads.
fn quad_distortion_ratio<T: Real>(face: &[Point<T>]) -> f64 {
    let [p0, p1, p2, p3] = face else { return 0.0 };
    let b = [p1[0].val() - p0[0].val(), p1[1].val() - p0[1].val(), p1[2].val() - p0[2].val()];
    let c = [p3[0].val() - p0[0].val(), p3[1].val() - p0[1].val(), p3[2].val() - p0[2].val()];
    let d = [
        p0[0].val() - p1[0].val() + p2[0].val() - p3[0].val(),
        p0[1].val() - p1[1].val() + p2[1].val() - p3[1].val(),
        p0[2].val() - p1[2].val() + p2[2].val() - p3[2].val(),
    ];
    let scale = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt() + (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    if !(scale > 0.0 && scale.is_finite()) {
        return 0.0;
    }
    let d_norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if d_norm.is_finite() { d_norm / scale } else { 0.0 }
}

/// Number of chords per edge used to tessellate curved `Tri6`/`Quad8` faces in
/// [`integrate_faces_curved`] (vs. 2 chords per edge on flat faces).
const CURVED_EDGE_SUBDIVISIONS: usize = 4;

/// A flat sub-facet of a face together with the parent coordinates of its vertices.
struct SubFacet<T> {
    verts: Vec<Point<T>>,
    parents: Vec<[f64; 2]>,
}

/// Subdivide any face (`Tri3`, `Quad4`, `Tri6`, `Quad8`) into `div × div` flat sub-facets with
/// their parent coordinates evaluated directly on the face's own map.
fn subfacets_with_div<T: Real>(face: &[Point<T>], div: usize) -> Option<Vec<SubFacet<T>>> {
    let n = face.len();
    let div = div.max(1);
    let mut out = Vec::with_capacity(div * div);
    let eval_pt = |c: [f64; 2]| -> Point<T> {
        let w = shape(n, c.map(T::cst));
        interpolate(face, &w)
    };
    match n {
        3 | 6 => {
            let inv = 1.0 / (div as f64);
            let mut grid_c = Vec::with_capacity((div + 1) * (div + 2) / 2);
            let mut grid_p = Vec::with_capacity((div + 1) * (div + 2) / 2);
            let mut row_start = Vec::with_capacity(div + 1);
            for j in 0..=div {
                row_start.push(grid_c.len());
                for i in 0..=(div - j) {
                    let c = [i as f64 * inv, j as f64 * inv];
                    grid_p.push(eval_pt(c));
                    grid_c.push(c);
                }
            }
            for j in 0..div {
                let r0 = *row_start.get(j)?;
                let r1 = *row_start.get(j + 1)?;
                for i in 0..(div - j) {
                    let (a, b, d) = (r0 + i, r0 + i + 1, r1 + i);
                    out.push(SubFacet {
                        verts: vec![*grid_p.get(a)?, *grid_p.get(b)?, *grid_p.get(d)?],
                        parents: vec![*grid_c.get(a)?, *grid_c.get(b)?, *grid_c.get(d)?],
                    });
                    if i + j + 1 < div {
                        let e = r1 + i + 1;
                        out.push(SubFacet {
                            verts: vec![*grid_p.get(b)?, *grid_p.get(e)?, *grid_p.get(d)?],
                            parents: vec![*grid_c.get(b)?, *grid_c.get(e)?, *grid_c.get(d)?],
                        });
                    }
                }
            }
        }
        4 | 8 => {
            let step = 2.0 / (div as f64);
            let stride = div + 1;
            let mut grid_c = Vec::with_capacity(stride * stride);
            let mut grid_p = Vec::with_capacity(stride * stride);
            for j in 0..=div {
                for i in 0..=div {
                    let c = [-1.0 + i as f64 * step, -1.0 + j as f64 * step];
                    grid_p.push(eval_pt(c));
                    grid_c.push(c);
                }
            }
            for j in 0..div {
                for i in 0..div {
                    let (a, b) = (j * stride + i, j * stride + i + 1);
                    let (d, e) = ((j + 1) * stride + i + 1, (j + 1) * stride + i);
                    out.push(SubFacet {
                        verts: vec![*grid_p.get(a)?, *grid_p.get(b)?, *grid_p.get(d)?, *grid_p.get(e)?],
                        parents: vec![*grid_c.get(a)?, *grid_c.get(b)?, *grid_c.get(d)?, *grid_c.get(e)?],
                    });
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Build the flat sub-facets of a face for [`integrate_faces_curved`]: uses the standard 4-facet
/// split (2 chords per edge) on flat faces and linear faces, and subdivides curved quadratic faces
/// into `CURVED_EDGE_SUBDIVISIONS` chords per edge evaluated directly on the quadratic surface.
fn curved_subfacets<T: Real>(face: &[Point<T>]) -> Option<Vec<SubFacet<T>>> {
    let n = face.len();
    if n <= 4 || !is_curved_quadratic(face) {
        let pts = facet_points(face)?;
        let out =
            facets(n)?.iter().map(|f| SubFacet { verts: facet_vertices(&pts, f), parents: f.iter().map(|&v| parent(n, v)).collect() }).collect();
        return Some(out);
    }
    subfacets_with_div(face, CURVED_EDGE_SUBDIVISIONS)
}

/// Integrate over the overlap of facet `fs` of a secondary face of `ns` nodes (its vertices
/// `xs`) with facet `fm` of a main face of `nm` nodes (`xm`), as [`integrate`] does for flat
/// faces, the samples carrying the parent faces' shape functions at the point (the facets'
/// parent coordinates are linear in theirs: exact on faces with straight edges, mid-side nodes
/// at their middles).
/// Partial derivatives `(∂N/∂r, ∂N/∂s)` of [`shape`] at parent coordinates `c`.
fn dshape<T: Real>(n: usize, c: [T; 2]) -> ([T; FACE_NODES], [T; FACE_NODES]) {
    let zero = T::cst(0.0);
    let one = T::cst(1.0);
    let mut dr = [zero; FACE_NODES];
    let mut ds = [zero; FACE_NODES];
    let [r, s] = c;
    match n {
        3 | 6 => {
            let l = [one - r - s, r, s];
            let dl_r = [T::cst(-1.0), one, zero];
            let dl_s = [T::cst(-1.0), zero, one];
            if n == 3 {
                dr[..3].copy_from_slice(&dl_r);
                ds[..3].copy_from_slice(&dl_s);
            } else {
                for k in 0..3 {
                    let df = l[k] * 4.0 - 1.0;
                    dr[k] = df * dl_r[k];
                    ds[k] = df * dl_s[k];
                    let j = (k + 1) % 3;
                    dr[3 + k] = (dl_r[k] * l[j] + l[k] * dl_r[j]) * 4.0;
                    ds[3 + k] = (dl_s[k] * l[j] + l[k] * dl_s[j]) * 4.0;
                }
            }
        }
        4 | 8 => {
            for k in 0..4 {
                let [a, b] = parent(4, k);
                let (u, v) = (one + r * a, one + s * b);
                if n == 4 {
                    dr[k] = v * (a * 0.25);
                    ds[k] = u * (b * 0.25);
                } else {
                    let w = r * a + s * b - 1.0;
                    dr[k] = v * (w + u) * (a * 0.25);
                    ds[k] = u * (w + v) * (b * 0.25);
                }
            }
            if n == 8 {
                for k in 4..8 {
                    let [a, b] = parent(8, k);
                    if a == 0.0 {
                        dr[k] = (one + s * b) * r * T::cst(-1.0);
                        ds[k] = (one - r * r) * (b * 0.5);
                    } else {
                        dr[k] = (one - s * s) * (a * 0.5);
                        ds[k] = (one + r * a) * s * T::cst(-1.0);
                    }
                }
            }
        }
        _ => {}
    }
    (dr, ds)
}

/// Refines the flat-sub-facet main parent coordinates `cm_init` by projecting `xs(cs)` along the
/// exact quadratic secondary normal `n_s(cs)` onto the curved quadratic main surface
/// (Puso, Laursen & Solberg, CMAME 197:555–566, 2008, §3). On flat faces the initial residual is
/// zero to rounding and the sample is returned unchanged.
fn refine_curved_sample<T: Real>(secondary: &[Point<T>], cs: [T; 2], main: &[Point<T>], cm_init: [T; 2], q: &mut FaceSample<T>) {
    let (ns, nm) = (secondary.len(), main.len());
    let zero = T::cst(0.0);
    let one = T::cst(1.0);
    let mut h_scale = 0.0_f64;
    if let Some(m0) = main.first() {
        for mk in main.iter().skip(1) {
            let dx = mk[0].val() - m0[0].val();
            let dy = mk[1].val() - m0[1].val();
            let dz = mk[2].val() - m0[2].val();
            h_scale = h_scale.max((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    if !(h_scale > 0.0 && h_scale.is_finite()) {
        return;
    }

    // Exact secondary surface normal at `cs`, oriented to match the flat sub-facet normal.
    let normal = if ns > 4 {
        let (ds_r, ds_s) = dshape(ns, cs);
        let tr = interpolate(secondary, &ds_r);
        let ts = interpolate(secondary, &ds_s);
        let cr = cross(tr, ts);
        let len = dot(cr, cr).sqrt();
        if len.val() > 1e-16 * h_scale * h_scale && len.val().is_finite() {
            let n_unit = scale(cr, one / len);
            if dot(n_unit, q.normal).val() < 0.0 { scale(n_unit, T::cst(-1.0)) } else { n_unit }
        } else {
            q.normal
        }
    } else {
        q.normal
    };

    // Orthonormal tangent basis (e1, e2) perpendicular to `normal`.
    let seed = if normal[0].val().abs() < 0.9 { [one, zero, zero] } else { [zero, one, zero] };
    let e1_raw = cross(normal, seed);
    let e1_len = dot(e1_raw, e1_raw).sqrt();
    if !(e1_len.val() > 1e-12 && e1_len.val().is_finite()) {
        return;
    }
    let e1 = scale(e1_raw, one / e1_len);
    let e2 = cross(normal, e1);

    let res = |xm: Point<T>| {
        let d = sub(xm, q.xs);
        [dot(e1, d), dot(e2, d)]
    };
    let r0 = res(q.xm);
    let r0_norm = r0[0].val().hypot(r0[1].val());
    if !r0_norm.is_finite() {
        return;
    }
    if r0_norm <= 1e-12 * h_scale {
        q.normal = normal;
        return;
    }

    let mut cm = cm_init;
    let mut best_norm = r0_norm;
    let mut converged = false;
    for _ in 0..8 {
        let n_m = shape(nm, cm);
        let xm = interpolate(main, &n_m);
        let f = res(xm);
        let f_norm = f[0].val().hypot(f[1].val());
        if !f_norm.is_finite() {
            return;
        }
        if f_norm <= 1e-13 * h_scale {
            best_norm = f_norm;
            converged = true;
            break;
        }
        let (dm_r, dm_s) = dshape(nm, cm);
        let xr = interpolate(main, &dm_r);
        let xs = interpolate(main, &dm_s);
        let j00 = dot(e1, xr);
        let j01 = dot(e1, xs);
        let j10 = dot(e2, xr);
        let j11 = dot(e2, xs);
        let det = j00 * j11 - j01 * j10;
        if !(det.val().abs() > 1e-16 * h_scale * h_scale && det.val().is_finite()) {
            return;
        }
        let dr = (j01 * f[1] - j11 * f[0]) / det;
        let ds = (j10 * f[0] - j00 * f[1]) / det;
        let step = dr.val().hypot(ds.val());
        if !step.is_finite() {
            return;
        }
        cm = [cm[0] + dr, cm[1] + ds];
        best_norm = f_norm;
        if step <= 1e-13 {
            converged = true;
            break;
        }
    }

    let drift = (cm[0].val() - cm_init[0].val()).hypot(cm[1].val() - cm_init[1].val());
    if !converged && !(best_norm < r0_norm) {
        return;
    }
    if !drift.is_finite() || drift > 0.25 {
        return;
    }
    let n_m = shape(nm, cm);
    let xm = interpolate(main, &n_m);
    let rf = res(xm);
    let rf_norm = rf[0].val().hypot(rf[1].val());
    if rf_norm.is_finite() && rf_norm < r0_norm {
        q.main = n_m;
        q.xm = xm;
        q.normal = normal;
    }
}

fn integrate_subfacet_with_parents<T: Real>(
    ns: usize,
    sf_s: &SubFacet<T>,
    nm: usize,
    sf_m: &SubFacet<T>,
    proj_normal: Option<Point<T>>,
    mut f: impl FnMut(&FaceSample<T>, [T; 2], [T; 2]),
) -> Option<()> {
    let zero = T::cst(0.0);
    integrate_with_normal(&sf_s.verts, &sf_m.verts, proj_normal, |p| {
        let mut q = FaceSample::linear(p);
        let cs = if ns > 4 {
            let c = parent_at_coords(&sf_s.parents, &p.secondary);
            q.secondary = shape(ns, c);
            q.multiplier = multiplier(ns, &q.secondary);
            c
        } else {
            [zero, zero]
        };
        let cm = if nm > 4 {
            let c = parent_at_coords(&sf_m.parents, &p.main);
            q.main = shape(nm, c);
            c
        } else {
            [zero, zero]
        };
        f(&q, cs, cm)
    })
}

pub fn integrate_facet<T: Real>(
    (ns, fs): (usize, usize),
    xs: &[Point<T>],
    (nm, fm): (usize, usize),
    xm: &[Point<T>],
    mut f: impl FnMut(&FaceSample<T>),
) -> Option<()> {
    let (facet_s, facet_m) = (facets(ns)?.get(fs)?, facets(nm)?.get(fm)?);
    let sf_s = SubFacet { verts: xs.to_vec(), parents: facet_s.iter().map(|&v| parent(ns, v)).collect() };
    let sf_m = SubFacet { verts: xm.to_vec(), parents: facet_m.iter().map(|&v| parent(nm, v)).collect() };
    integrate_subfacet_with_parents(ns, &sf_s, nm, &sf_m, None, |q, _, _| f(q))
}

/// Exact unit normal of quadratic face `face` at the centroid of sub-facet `sf`.
fn subfacet_smooth_normal<T: Real>(face: &[Point<T>], sf: &SubFacet<T>) -> Option<Point<T>> {
    let n = face.len();
    if n <= 4 || sf.parents.is_empty() {
        return None;
    }
    let inv = T::cst(1.0 / (sf.parents.len() as f64));
    let mut c = [T::cst(0.0); 2];
    for p in &sf.parents {
        c[0] = c[0] + inv * p[0];
        c[1] = c[1] + inv * p[1];
    }
    let (dr, ds) = dshape(n, c);
    let cr = cross(interpolate(face, &dr), interpolate(face, &ds));
    let len = dot(cr, cr).sqrt();
    if !(len.val() > 0.0 && len.val().is_finite()) {
        return None;
    }
    let unit = scale(cr, T::cst(1.0) / len);
    let flat_area = area_vector(&sf.verts)?;
    let oriented = if dot(unit, flat_area).val() < 0.0 { scale(unit, T::cst(-1.0)) } else { unit };
    Some(oriented)
}

/// Integrate over the overlap of two faces of any order (3, 4, 6 or 8 nodes in their faces'
/// node order), facet pair by facet pair ([`integrate_facet`]); linear faces are their own
/// facet, so a linear pair is exactly [`integrate`]. `None` as [`integrate`] for any facet pair
/// whose secondary facet has no normal, or a face of another node count.
///
/// **Quadratic faces** (M. A. Puso, T. A. Laursen, J. Solberg, *A segment-to-segment mortar
/// contact method for quadratic elements and large deformations*, CMAME 197:555–566, 2008): a
/// tri6 face is segmented as its four sub-triangles, a quad8 as four quadrilaterals round its
/// centre, flat facets through the face's nodes. Each facet pair is projected, clipped and
/// integrated as linear faces are, and at each point the parent faces' coordinates follow from
/// the facets' (linear in them), where the quadratic shape functions and the multiplier basis are
/// evaluated, and the points on both faces interpolated from their nodes with them (the gap is
/// that of the quadratic surfaces). On a face with straight edges (mid-side nodes at their
/// middles) the facets are the face exactly; on a curved one the facets carry the segmentation,
/// the normal and the weights.
pub fn integrate_faces<T: Real>(secondary: &[Point<T>], main: &[Point<T>], mut f: impl FnMut(&FaceSample<T>)) -> Option<()> {
    let (ns, nm) = (secondary.len(), main.len());
    if ns <= 4 && nm <= 4 {
        return integrate(secondary, main, |p| f(&FaceSample::linear(p)));
    }
    let (ps, pm) = (facet_points(secondary)?, facet_points(main)?);
    let mains: Vec<Vec<Point<T>>> = facets(nm)?.iter().map(|m| facet_vertices(&pm, m)).collect();
    for (i, s) in facets(ns)?.iter().enumerate() {
        let xs = facet_vertices(&ps, s);
        for (j, xm) in mains.iter().enumerate() {
            integrate_facet((ns, i), &xs, (nm, j), xm, |p| {
                // The points of the quadratic faces themselves (on a facet's plane only where the
                // face is flat).
                let mut q = *p;
                if ns > 4 {
                    q.xs = interpolate(secondary, &p.secondary);
                }
                if nm > 4 {
                    q.xm = interpolate(main, &p.main);
                }
                f(&q)
            })?;
        }
    }
    Some(())
}

/// Exact surface Jacobian magnitude `||∂x/∂r × ∂x/∂s||` and unit normal at parent coordinates
/// `c` of `face` (`Tri3`, `Quad4`, `Tri6`, or `Quad8`). Returns `None` if degenerate or non-finite.
fn surface_jacobian_and_normal<T: Real>(face: &[Point<T>], c: [T; 2]) -> Option<(T, Point<T>)> {
    let n = face.len();
    let (dr, ds) = dshape(n, c);
    let tr = interpolate(face, &dr);
    let ts = interpolate(face, &ds);
    let cr = cross(tr, ts);
    let jac = dot(cr, cr).sqrt();
    if !(jac.val() > 0.0 && jac.val().is_finite()) {
        return None;
    }
    Some((jac, scale(cr, T::cst(1.0) / jac)))
}

/// Integrate directly over the exact parametric reference domain of a single face (`Tri3`,
/// `Quad4`, `Tri6`, or `Quad8`) using its exact surface Jacobian `||∂x/∂r × ∂x/∂s||`, calling
/// `f(weight, shape, multiplier)` at each quadrature point. Returns `None` if the face has an
/// unsupported node count or is degenerate.
///
/// Exact to machine precision for the self-mass and diagonal integrals `M_ab = ∫ Φ_a Φ_b dA` and
/// `D_a = ∫ Φ_a dA` on flat straight-edged, non-affine tapered, and flat curved-edge faces, and
/// accurate to `< 1e-10` on curved 3D quadratic faces (no chordal sub-facet drift).
pub fn integrate_self<T: Real>(face: &[Point<T>], mut f: impl FnMut(T, &[T; FACE_NODES], &[T; FACE_NODES])) -> Option<()> {
    let n = face.len();
    if !matches!(n, 3 | 4 | 6 | 8) {
        return None;
    }
    let area = face_area_vector(face)?;
    let area_len = dot(area, area).sqrt();
    if !(area_len.val() > 0.0 && area_len.val().is_finite()) {
        return None;
    }
    let mut visit = |c_f: [f64; 2], rw: f64| -> Option<()> {
        let c = c_f.map(T::cst);
        let n_val = shape(n, c);
        let phi = multiplier(n, &n_val);
        let (jac, _) = surface_jacobian_and_normal(face, c)?;
        f(jac * rw, &n_val, &phi);
        Some(())
    };
    match n {
        3 => {
            for (c, w) in rule() {
                visit(c, 0.5 * w)?;
            }
        }
        6 => {
            if is_curved_quadratic(face) {
                for (c, w) in TRI_RULE_DEG8 {
                    visit(c, 0.5 * w)?;
                }
            } else {
                for (c, w) in TRI_RULE_DEG6 {
                    visit(c, 0.5 * w)?;
                }
            }
        }
        4 => {
            let g3 = crate::quadrature::gauss_legendre(3);
            for &(eta, we) in g3 {
                for &(xi, wx) in g3 {
                    visit([xi, eta], wx * we)?;
                }
            }
        }
        8 => {
            for &(eta, we) in &GAUSS5 {
                for &(xi, wx) in &GAUSS5 {
                    visit([xi, eta], wx * we)?;
                }
            }
        }
        _ => return None,
    }
    Some(())
}

/// Dimensionless clip tolerance in secondary reference coordinates.
const REF_ON_EDGE: f64 = 1e-11;

/// Dimensionless sagitta threshold above which curved reference-space clipping uses finer main
/// sub-facets (`div_m = 4` linear / `6` quadratic instead of `2` / `4`). Placed at `0.055` (~12%
/// above an `n_phi = 16` arc's `0.04925` relative sagitta) so minor node perturbations do not flip
/// `div_m` discontinuously, while still refining coarser `n_phi <= 12` arcs (`>= 0.0658`) and
/// `>= 6%` shifted mid-sides.
const HIGH_CURVATURE_SAGITTA: f64 = 0.055;

/// Fractional outward margin added to each side of the secondary Bézier control-point convex
/// hull when pre-clipping main sub-facets in tangent space.
const HULL_PAD_FRAC: f64 = 0.05;

/// Maximum allowed perpendicular bow of a projected exterior edge midpoint in secondary reference
/// coordinates before recursive 1D boundary refinement triggers.
const REF_EDGE_BOW_TOL: f64 = 1e-3;

/// Maximum recursion depth for 1D boundary edge refinement in secondary reference coordinates
/// (`2^6 = 64` max segments per pre-clipped edge).
const MAX_REF_EDGE_DEPTH: usize = 6;

/// Hard cap on the number of vertices in a refined reference-space polygon per main sub-facet.
const MAX_REF_POLY_VERTS: usize = 256;

/// Maximum safe extrapolation bound outside the secondary reference domain during projection.
const REF_QUAD_LIMIT: f64 = 3.0;
const REF_TRI_MIN: f64 = -2.0;
const REF_TRI_SUM_MAX: f64 = 3.0;

/// Minimum Jacobian ratio relative to the face center and minimum normal alignment during
/// reference-space projection (guards against folded quadratic maps outside the element).
const MIN_PROJ_JAC_RATIO: f64 = 1e-4;
const MIN_PROJ_NORMAL_DOT: f64 = 0.25;

/// Maximum allowed tangent-orthogonality residual relative to element scale.
const PROJ_ORTHO_TOL: f64 = 1e-8;

/// Sutherland–Hodgman clipping carrying auxiliary `[T; 2]` coordinates (main parent parameters)
/// linearly along cut edges.
fn clip_with_aux<T: Real>(subject: &[(Flat<T>, [T; 2])], clip_poly: &[Flat<T>], on_edge_tol: f64) -> Vec<(Flat<T>, [T; 2])> {
    let mut out = subject.to_vec();
    for (i, a) in clip_poly.iter().enumerate() {
        let Some(b) = clip_poly.get((i + 1) % clip_poly.len()).copied() else { break };
        let input = std::mem::take(&mut out);
        let edge = sub2(b, *a);
        let eps = on_edge_tol * (edge[0].val() * edge[0].val() + edge[1].val() * edge[1].val());
        let side = |p: Flat<T>| cross2(edge, sub2(p, *a));
        for (j, &(p, ap)) in input.iter().enumerate() {
            let Some(&(q, aq)) = input.get((j + 1) % input.len()) else { break };
            let (sp, sq) = (side(p), side(q));
            if sp.val() >= -eps {
                out.push((p, ap));
            }
            if (sp.val() > eps && sq.val() < -eps) || (sp.val() < -eps && sq.val() > eps) {
                let t = sp / (sp - sq);
                let pos = [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
                let aux = [ap[0] + t * (aq[0] - ap[0]), ap[1] + t * (aq[1] - ap[1])];
                out.push((pos, aux));
            }
        }
        if out.is_empty() {
            break;
        }
    }
    out
}

/// Closest-point Gauss–Newton projection of 3D point `xm` onto the parametric surface `secondary`,
/// validated against folding and tangent-orthogonality tolerances.
fn project_onto_surface<T: Real>(
    secondary: &[Point<T>],
    seeds: &[([f64; 2], Point<T>)],
    xm: Point<T>,
    h_scale: f64,
    j_center: f64,
    n_ref: Point<T>,
) -> Option<[T; 2]> {
    let ns = secondary.len();
    let &(best_c, _) = seeds.iter().min_by(|(_, a), (_, b)| {
        let da = (xm[0].val() - a[0].val()).powi(2) + (xm[1].val() - a[1].val()).powi(2) + (xm[2].val() - a[2].val()).powi(2);
        let db = (xm[0].val() - b[0].val()).powi(2) + (xm[1].val() - b[1].val()).powi(2) + (xm[2].val() - b[2].val()).powi(2);
        da.total_cmp(&db)
    })?;
    let mut c = best_c.map(T::cst);
    let h4 = h_scale * h_scale * h_scale * h_scale;
    for _ in 0..16 {
        let n_s = shape(ns, c);
        let xs = interpolate(secondary, &n_s);
        let (dr, ds) = dshape(ns, c);
        let tr = interpolate(secondary, &dr);
        let ts = interpolate(secondary, &ds);
        let r = sub(xm, xs);
        let g00 = dot(tr, tr);
        let g01 = dot(tr, ts);
        let g11 = dot(ts, ts);
        let det = g00 * g11 - g01 * g01;
        if !(det.val().abs() > 1e-16 * h4 && det.val().is_finite()) {
            return None;
        }
        let rhs0 = dot(tr, r);
        let rhs1 = dot(ts, r);
        let mut d0 = (g11 * rhs0 - g01 * rhs1) / det;
        let mut d1 = (g00 * rhs1 - g01 * rhs0) / det;
        let step = d0.val().hypot(d1.val());
        if !step.is_finite() {
            return None;
        }
        if step > 0.5 {
            let s = T::cst(0.5 / step);
            d0 = d0 * s;
            d1 = d1 * s;
        }
        c = [c[0] + d0, c[1] + d1];
        if step <= 1e-13 {
            break;
        }
    }
    let (u, v) = (c[0].val(), c[1].val());
    if !(u.is_finite() && v.is_finite()) {
        return None;
    }
    let in_bounds = match ns {
        3 | 6 => u >= REF_TRI_MIN && v >= REF_TRI_MIN && u + v <= REF_TRI_SUM_MAX,
        4 | 8 => u.abs() <= REF_QUAD_LIMIT && v.abs() <= REF_QUAD_LIMIT,
        _ => false,
    };
    if !in_bounds {
        return None;
    }
    let (jac, n_s) = surface_jacobian_and_normal(secondary, c)?;
    if !(jac.val() > MIN_PROJ_JAC_RATIO * j_center && dot(n_s, n_ref).val() > MIN_PROJ_NORMAL_DOT) {
        return None;
    }
    let n_s_shape = shape(ns, c);
    let xs = interpolate(secondary, &n_s_shape);
    let (dr, ds) = dshape(ns, c);
    let tr = interpolate(secondary, &dr);
    let ts = interpolate(secondary, &ds);
    let r = sub(xm, xs);
    let tr_len = dot(tr, tr).sqrt().val();
    let ts_len = dot(ts, ts).sqrt().val();
    let ortho0 = dot(r, tr).val().abs();
    let ortho1 = dot(r, ts).val().abs();
    if !(ortho0 <= PROJ_ORTHO_TOL * h_scale * tr_len && ortho1 <= PROJ_ORTHO_TOL * h_scale * ts_len) {
        return None;
    }
    Some(c)
}

/// Project `xs` along unit `normal` onto the parametric surface `main`, starting from `cm_init`.
fn project_along_normal<T: Real>(main: &[Point<T>], xs: Point<T>, normal: Point<T>, cm_init: [T; 2], h_scale_m: f64) -> Option<[T; 2]> {
    let nm = main.len();
    let zero = T::cst(0.0);
    let one = T::cst(1.0);
    let seed = if normal[0].val().abs() < 0.9 { [one, zero, zero] } else { [zero, one, zero] };
    let e1_raw = cross(normal, seed);
    let e1_len = dot(e1_raw, e1_raw).sqrt();
    if !(e1_len.val() > NEGLIGIBLE && e1_len.val().is_finite()) {
        return None;
    }
    let e1 = scale(e1_raw, one / e1_len);
    let e2 = cross(normal, e1);
    let res = |xm: Point<T>| {
        let d = sub(xm, xs);
        [dot(e1, d), dot(e2, d)]
    };
    let xm0 = interpolate(main, &shape(nm, cm_init));
    let r0 = res(xm0);
    let r0_norm = r0[0].val().hypot(r0[1].val());
    if !r0_norm.is_finite() {
        return None;
    }
    if r0_norm <= NEGLIGIBLE * h_scale_m {
        return Some(cm_init);
    }
    let mut cm = cm_init;
    for _ in 0..12 {
        let xm = interpolate(main, &shape(nm, cm));
        let f = res(xm);
        let f_norm = f[0].val().hypot(f[1].val());
        if !f_norm.is_finite() {
            return None;
        }
        if f_norm <= 1e-13 * h_scale_m {
            break;
        }
        let (dm_r, dm_s) = dshape(nm, cm);
        let xr = interpolate(main, &dm_r);
        let xt = interpolate(main, &dm_s);
        let j00 = dot(e1, xr);
        let j01 = dot(e1, xt);
        let j10 = dot(e2, xr);
        let j11 = dot(e2, xt);
        let det = j00 * j11 - j01 * j10;
        if !(det.val().abs() > 1e-16 * h_scale_m * h_scale_m && det.val().is_finite()) {
            return None;
        }
        let mut dr = (j01 * f[1] - j11 * f[0]) / det;
        let mut ds = (j10 * f[0] - j00 * f[1]) / det;
        let step = dr.val().hypot(ds.val());
        if !step.is_finite() {
            return None;
        }
        if step > 0.5 {
            let s = T::cst(0.5 / step);
            dr = dr * s;
            ds = ds * s;
        }
        cm = [cm[0] + dr, cm[1] + ds];
        if step <= 1e-13 {
            break;
        }
    }
    let drift = (cm[0].val() - cm_init[0].val()).hypot(cm[1].val() - cm_init[1].val());
    if !drift.is_finite() || drift > 0.5 {
        return None;
    }
    let rf = res(interpolate(main, &shape(nm, cm)));
    let rf_norm = rf[0].val().hypot(rf[1].val());
    if rf_norm.is_finite() && (rf_norm <= NEGLIGIBLE * h_scale_m || rf_norm < r0_norm) { Some(cm) } else { None }
}

/// Tie sub-facet integration using tiered triangle quadrature keyed on maximum quad bilinear
/// distortion ratio (`< 1e-12` → degree 6 affine fast path, `< 1e-2` → degree 8 linear / degree 10
/// quadratic, `>= 1e-2` → degree 14) and the exact surface-to-projected Jacobian ratio
/// `||∂x_s/∂r × ∂x_s/∂s|| · Δ_parent / J_proj_sub`.
fn integrate_tie_subfacet<T: Real>(
    secondary: &[Point<T>],
    sf_s: &SubFacet<T>,
    nm: usize,
    sf_m: &SubFacet<T>,
    proj_normal: Option<Point<T>>,
    mut f: impl FnMut(&FaceSample<T>, [T; 2], [T; 2]),
) -> Option<()> {
    let ns = secondary.len();
    let area = area_vector(&sf_s.verts)?;
    let length = dot(area, area).sqrt();
    if !(length.val() > 0.0 && length.val().is_finite()) {
        return None;
    }
    let flat_normal = scale(area, T::cst(1.0) / length);
    let (normal, cos_a) = match proj_normal {
        Some(n) if dot(n, flat_normal).val() > 0.5 => (n, dot(flat_normal, n)),
        _ => (flat_normal, T::cst(1.0)),
    };
    let count = T::cst(sf_s.verts.len() as f64);
    let mut center = [T::cst(0.0); 3];
    for x in &sf_s.verts {
        for k in 0..3 {
            center[k] = center[k] + x[k] / count;
        }
    }
    let r = sub(*sf_s.verts.first()?, center);
    let r = sub(r, scale(normal, dot(r, normal)));
    let rl = dot(r, r).sqrt();
    if !(rl.val() > 0.0) {
        return None;
    }
    let e1 = scale(r, T::cst(1.0) / rl);
    let e2 = cross(normal, e1);
    let flat = |x: &Point<T>| -> Flat<T> {
        let d = sub(*x, center);
        [dot(d, e1), dot(d, e2)]
    };
    let own: Vec<Flat<T>> = sf_s.verts.iter().map(flat).collect();
    let theirs: Vec<Flat<T>> = sf_m.verts.iter().map(flat).collect();
    let distortion = quad_distortion_ratio(&sf_s.verts).max(quad_distortion_ratio(&sf_m.verts));
    let tri_pts: &[([f64; 2], f64)] = if distortion < NON_AFFINE_TOL {
        &TRI_RULE_DEG6
    } else if distortion < NON_AFFINE_HIGH_TOL {
        if ns <= 4 && nm <= 4 { &TRI_RULE_DEG8 } else { &TRI_RULE_DEG10 }
    } else {
        &TRI_RULE_DEG14
    };

    let delta_parent: Option<f64> = match sf_s.parents.as_slice() {
        [p0, p1, p2] => Some(((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs()),
        [p0, p1, _p2, p3] => Some(((p1[0] - p0[0]) * (p3[1] - p0[1]) - (p1[1] - p0[1]) * (p3[0] - p0[0])).abs()),
        _ => None,
    };
    let area_scale = length.val();
    let zero = T::cst(0.0);
    let one = T::cst(1.0);

    let (own_pieces, their_pieces) = (pieces(&own), pieces(&theirs));
    for s in &own_pieces {
        for m in &their_pieces {
            let overlap = clip(m, s);
            let Some(o) = overlap.first().copied() else { continue };
            for w in overlap.windows(2).skip(1) {
                let (p, q) = (w[0], w[1]);
                let td = cross2(sub2(p, o), sub2(q, o));
                if !(td.val() > 0.0) {
                    continue;
                }
                for &(bary, weight) in tri_pts {
                    let y = [0, 1].map(|k| o[k] + (p[k] - o[k]) * bary[0] + (q[k] - o[k]) * bary[1]);
                    let (Some(ns_sub), Some(nm_sub)) = (shape_at(&own, y), shape_at(&theirs, y)) else { continue };
                    let cs = parent_at_coords(&sf_s.parents, &ns_sub);
                    let cm = if nm > 4 { parent_at_coords(&sf_m.parents, &nm_sub) } else { [zero, zero] };
                    let jac_opt = surface_jacobian_and_normal(secondary, cs).map(|(j, _)| j);
                    let j_proj_sub: Option<T> = match own.as_slice() {
                        [o0, o1, o2] => {
                            let det = cross2(sub2(*o1, *o0), sub2(*o2, *o0));
                            Some(if det.val() < 0.0 { -det } else { det })
                        }
                        [o0, o1, o2, o3] => {
                            let u = ns_sub[1] + ns_sub[2];
                            let v = ns_sub[2] + ns_sub[3];
                            let du = [(one - v) * (o1[0] - o0[0]) + v * (o2[0] - o3[0]), (one - v) * (o1[1] - o0[1]) + v * (o2[1] - o3[1])];
                            let dv = [(one - u) * (o3[0] - o0[0]) + u * (o2[0] - o1[0]), (one - u) * (o3[1] - o0[1]) + u * (o2[1] - o1[1])];
                            let det = cross2(du, dv);
                            Some(if det.val() < 0.0 { -det } else { det })
                        }
                        _ => None,
                    };
                    let w_base = td * (0.5 * weight);
                    let w_area = match (j_proj_sub, delta_parent, jac_opt) {
                        (Some(jp), Some(dp), Some(jq)) if jp.val() > 1e-16 * area_scale && jp.val().is_finite() => w_base * (jq * dp / jp),
                        _ => {
                            if cos_a.val() > 0.5 {
                                w_base / cos_a
                            } else {
                                w_base
                            }
                        }
                    };
                    let (sec_n, mult_n) = if ns > 4 {
                        let sn = shape(ns, cs);
                        let mn = multiplier(ns, &sn);
                        (sn, mn)
                    } else {
                        let pad = std::array::from_fn(|k| ns_sub.get(k).copied().unwrap_or(zero));
                        (pad, pad)
                    };
                    let main_n = if nm > 4 { shape(nm, cm) } else { std::array::from_fn(|k| nm_sub.get(k).copied().unwrap_or(zero)) };
                    let sample = FaceSample {
                        weight: w_area,
                        secondary: sec_n,
                        multiplier: mult_n,
                        main: main_n,
                        xs: interpolate(&sf_s.verts, &ns_sub),
                        xm: interpolate(&sf_m.verts, &nm_sub),
                        normal,
                    };
                    f(&sample, cs, cm);
                }
            }
        }
    }
    Some(())
}

/// Project a face's quadratic Bézier control points (corners, edge controls, and the exact
/// serendipity centre control for `Quad8`) into the secondary tangent plane as `f64` 2D points.
fn bezier_control_points_2d<T: Real>(face: &[Point<T>], flat_sec: &impl Fn(&Point<T>) -> Flat<T>) -> Vec<[f64; 2]> {
    let n = face.len();
    let proj: Vec<[f64; 2]> = face
        .iter()
        .map(|p| {
            let f = flat_sec(p);
            [f[0].val(), f[1].val()]
        })
        .collect();
    let mut out = Vec::with_capacity(if n == 8 { 9 } else { n });
    let corners = match n {
        3 | 6 => 3,
        4 | 8 => 4,
        _ => return proj,
    };
    out.extend(proj.iter().take(corners).copied());
    if n == 6 {
        for &(a, b, m) in &[(0usize, 1usize, 3usize), (1, 2, 4), (2, 0, 5)] {
            if let (Some(&pa), Some(&pb), Some(&pm)) = (proj.get(a), proj.get(b), proj.get(m)) {
                out.push([2.0 * pm[0] - 0.5 * (pa[0] + pb[0]), 2.0 * pm[1] - 0.5 * (pa[1] + pb[1])]);
            }
        }
    } else if n == 8 {
        for &(a, b, m) in &[(0usize, 1usize, 4usize), (1, 2, 5), (2, 3, 6), (3, 0, 7)] {
            if let (Some(&pa), Some(&pb), Some(&pm)) = (proj.get(a), proj.get(b), proj.get(m)) {
                out.push([2.0 * pm[0] - 0.5 * (pa[0] + pb[0]), 2.0 * pm[1] - 0.5 * (pa[1] + pb[1])]);
            }
        }
        // Exact serendipity centre control point: Σ x_mid − 0.75 Σ x_corner.
        let (mut cx, mut cy) = (0.0_f64, 0.0_f64);
        let mut ok = true;
        for k in 0..4 {
            if let (Some(&pc), Some(&pm)) = (proj.get(k), proj.get(4 + k)) {
                cx += pm[0] - 0.75 * pc[0];
                cy += pm[1] - 0.75 * pc[1];
            } else {
                ok = false;
            }
        }
        if ok && cx.is_finite() && cy.is_finite() {
            out.push([cx, cy]);
        }
    }
    out
}

/// Counter-clockwise 2D convex hull via Andrew's monotone chain.
fn convex_hull_2d(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut sorted: Vec<[f64; 2]> = pts.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() <= 2 {
        return sorted;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut lower: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2
            && let (Some(&o), Some(&a)) = (lower.get(lower.len() - 2), lower.last())
            && cross(o, a, p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2
            && let (Some(&o), Some(&a)) = (upper.get(upper.len() - 2), upper.last())
            && cross(o, a, p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Clip a 2D polygon against the closed half-plane on the left of directed line `a -> b`.
fn clip_poly_halfplane_f64(poly: &[[f64; 2]], a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
    let eps = ON_EDGE * (ex * ex + ey * ey);
    let side = |p: [f64; 2]| ex * (p[1] - a[1]) - ey * (p[0] - a[0]);
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let (Some(&p), Some(&q)) = (poly.get(i), poly.get((i + 1) % n)) else { break };
        let (sp, sq) = (side(p), side(q));
        if sp >= -eps {
            out.push(p);
        }
        if (sp > eps && sq < -eps) || (sp < -eps && sq > eps) {
            let t = sp / (sp - sq);
            out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
    }
    out
}

/// Build the AABB and tight CCW pre-clipping polygon obtained by offsetting each edge of the
/// secondary Bézier control-point convex hull outward by [`HULL_PAD_FRAC`] of the hull's width
/// perpendicular to that edge.
fn padded_bezier_cull_poly<T: Real>(ctrl_pts: &[[f64; 2]], h_scale: f64) -> ([f64; 4], Vec<Flat<T>>) {
    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in ctrl_pts {
        umin = umin.min(p[0]);
        umax = umax.max(p[0]);
        vmin = vmin.min(p[1]);
        vmax = vmax.max(p[1]);
    }
    let du = (umax - umin).max(NEGLIGIBLE);
    let dv = (vmax - vmin).max(NEGLIGIBLE);
    let min_pad = 1e-6 * h_scale;
    let pad_u = (HULL_PAD_FRAC * du).max(min_pad);
    let pad_v = (HULL_PAD_FRAC * dv).max(min_pad);
    let bounds = [umin - pad_u, umax + pad_u, vmin - pad_v, vmax + pad_v];
    let rect = [[bounds[0], bounds[2]], [bounds[1], bounds[2]], [bounds[1], bounds[3]], [bounds[0], bounds[3]]];
    let mut poly = rect.to_vec();
    let hull = convex_hull_2d(ctrl_pts);
    if hull.len() >= 3 {
        let hlen = hull.len();
        for i in 0..hlen {
            let (Some(&a), Some(&b)) = (hull.get(i), hull.get((i + 1) % hlen)) else { break };
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let elen = ex.hypot(ey);
            if !(elen > NEGLIGIBLE && elen.is_finite()) {
                continue;
            }
            let (nx, ny) = (ey / elen, -ex / elen);
            let (mut pmin, mut pmax) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in ctrl_pts {
                let d = p[0] * nx + p[1] * ny;
                pmin = pmin.min(d);
                pmax = pmax.max(d);
            }
            let width = (pmax - pmin).max(0.0);
            let off = (HULL_PAD_FRAC * width).max(min_pad);
            let shift = (pmax - (a[0] * nx + a[1] * ny)).max(0.0) + off;
            poly = clip_poly_halfplane_f64(&poly, [a[0] + shift * nx, a[1] + shift * ny], [b[0] + shift * nx, b[1] + shift * ny]);
            if poly.len() < 3 {
                break;
            }
        }
    }
    let cull_poly = if poly.len() >= 3 {
        poly.into_iter().map(|p| [T::cst(p[0]), T::cst(p[1])]).collect()
    } else {
        rect.into_iter().map(|p| [T::cst(p[0]), T::cst(p[1])]).collect()
    };
    (bounds, cull_poly)
}

/// Perpendicular deviation of projected edge midpoint `cm` from chord `ca -> cb` in reference
/// coordinates; also penalizes tangential folding past the chord endpoints.
fn edge_perp_bow<T: Real>(ca: Flat<T>, cb: Flat<T>, cm: Flat<T>) -> f64 {
    let (ax, ay) = (ca[0].val(), ca[1].val());
    let (bx, by) = (cb[0].val(), cb[1].val());
    let (mx, my) = (cm[0].val(), cm[1].val());
    let (dx, dy) = (bx - ax, by - ay);
    let len_sq = dx * dx + dy * dy;
    let len = len_sq.sqrt();
    if !(len > 1e-15 && len.is_finite()) {
        return (mx - ax).hypot(my - ay);
    }
    let perp = (dx * (my - ay) - dy * (mx - ax)).abs() / len;
    let t = ((mx - ax) * dx + (my - ay) * dy) / len_sq;
    if !(0.0..=1.0).contains(&t) { perp.max((mx - 0.5 * (ax + bx)).hypot(my - 0.5 * (ay + by))) } else { perp }
}

/// Returns `true` when every point in `pts` lies strictly outside at least one edge of CCW
/// convex reference polygon `ref_poly`.
fn strictly_outside_ref_poly(pts: &[[f64; 2]], ref_poly: &[[f64; 2]]) -> bool {
    let n = ref_poly.len();
    for i in 0..n {
        let (Some(&a), Some(&b)) = (ref_poly.get(i), ref_poly.get((i + 1) % n)) else { continue };
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        if pts.iter().all(|p| ex * (p[1] - a[1]) - ey * (p[0] - a[0]) < -1e-9) {
            return true;
        }
    }
    false
}

/// Shared read-only context for 1D reference-space boundary edge refinement in Branch C.
struct RefClipCtx<'a, T: Real> {
    secondary: &'a [Point<T>],
    main: &'a [Point<T>],
    seeds: &'a [([f64; 2], Point<T>)],
    h_scale: f64,
    j_center: f64,
    n_ref: Point<T>,
    nm: usize,
}

type RefClipTri<T> = ([Flat<T>; 3], [[T; 2]; 3]);

/// Recursively bisect a single pre-clipped boundary edge in 1D until its projected midpoint bows
/// from the chord by at most [`REF_EDGE_BOW_TOL`] in secondary reference coordinates, appending
/// the start vertex `(c_a, cm_a)` to `out_poly`. Because refinement depends only on the order-
/// symmetric endpoints `(cm_a, cm_b)`, adjacent sub-facets of the same main face (and neighboring
/// main faces whose shared pre-clipped endpoints coincide with identical `div_m` and clipped
/// vertices) generate bit-identical shared boundary polylines with zero T-junctions.
fn refine_ref_edge<T: Real>(
    ctx: &RefClipCtx<'_, T>,
    cm_a: [T; 2],
    c_a: Flat<T>,
    cm_b: [T; 2],
    c_b: Flat<T>,
    depth: usize,
    out_poly: &mut Vec<(Flat<T>, [T; 2])>,
) -> bool {
    if out_poly.len() >= MAX_REF_POLY_VERTS {
        return false;
    }
    let cm_m = [(cm_a[0] + cm_b[0]) * 0.5, (cm_a[1] + cm_b[1]) * 0.5];
    let xm = interpolate(ctx.main, &shape(ctx.nm, cm_m));
    let Some(c_m) = project_onto_surface(ctx.secondary, ctx.seeds, xm, ctx.h_scale, ctx.j_center, ctx.n_ref) else {
        return false;
    };
    if edge_perp_bow(c_a, c_b, c_m) <= REF_EDGE_BOW_TOL {
        out_poly.push((c_a, cm_a));
        return true;
    }
    if depth >= MAX_REF_EDGE_DEPTH {
        return false;
    }
    refine_ref_edge(ctx, cm_a, c_a, cm_m, c_m, depth + 1, out_poly) && refine_ref_edge(ctx, cm_m, c_m, cm_b, c_b, depth + 1, out_poly)
}

/// Triangulate a simple (convex or non-convex) reference-space polygon into strictly disjoint,
/// strictly positive CCW triangles via ear-clipping, preferring maximum `area2 / perimeter²` ear
/// quality. Returns `None` if a non-degenerate polygon cannot be ear-clipped (e.g. self-
/// intersection), triggering atomic physical-space fallback for the face pair.
fn ear_clip_ref_poly<T: Real>(poly: &[(Flat<T>, [T; 2])]) -> Option<Vec<RefClipTri<T>>> {
    let near = |a: Flat<T>, b: Flat<T>| (a[0].val() - b[0].val()).hypot(a[1].val() - b[1].val()) <= 1e-13;
    let mut verts: Vec<(Flat<T>, [T; 2])> = Vec::with_capacity(poly.len());
    for &v in poly {
        if let Some(last) = verts.last()
            && near(last.0, v.0)
        {
            continue;
        }
        verts.push(v);
    }
    while verts.len() >= 2 {
        let (Some(first), Some(last)) = (verts.first(), verts.last()) else { break };
        if near(first.0, last.0) {
            verts.pop();
        } else {
            break;
        }
    }
    if verts.len() < 3 {
        return Some(Vec::new());
    }

    let poly_signed_area2 = |vs: &[(Flat<T>, [T; 2])]| -> f64 {
        let Some(v0) = vs.first() else { return 0.0 };
        let mut sa = 0.0_f64;
        for w in vs.windows(2).skip(1) {
            sa += cross2(sub2(w[0].0, v0.0), sub2(w[1].0, v0.0)).val();
        }
        sa
    };

    let sa = poly_signed_area2(&verts);
    if !sa.is_finite() {
        return None;
    }
    if sa.abs() <= 1e-15 {
        return Some(Vec::new());
    }
    if sa < 0.0 {
        verts.reverse();
    }

    let dist2_sq = |p: Flat<T>, q: Flat<T>| -> f64 {
        let dx = p[0].val() - q[0].val();
        let dy = p[1].val() - q[1].val();
        dx * dx + dy * dy
    };

    let mut tris: Vec<RefClipTri<T>> = Vec::with_capacity(verts.len().saturating_sub(2));
    let mut emitted_area2 = 0.0_f64;
    while verts.len() > 3 {
        let m = verts.len();
        let mut best: Option<(usize, f64, f64, RefClipTri<T>)> = None;
        for i in 0..m {
            let prev = (i + m - 1) % m;
            let next = (i + 1) % m;
            let (Some(&a), Some(&b), Some(&c)) = (verts.get(prev), verts.get(i), verts.get(next)) else {
                return None;
            };
            let area2 = cross2(sub2(b.0, a.0), sub2(c.0, a.0)).val();
            if !(area2 > 1e-15 && area2.is_finite()) {
                continue;
            }
            let block_tol = -1e-12 * area2;
            let mut blocked = false;
            for (j, p) in verts.iter().enumerate() {
                if j == prev || j == i || j == next {
                    continue;
                }
                let c0 = cross2(sub2(b.0, a.0), sub2(p.0, a.0)).val();
                let c1 = cross2(sub2(c.0, b.0), sub2(p.0, b.0)).val();
                let c2 = cross2(sub2(a.0, c.0), sub2(p.0, c.0)).val();
                if c0 >= block_tol && c1 >= block_tol && c2 >= block_tol {
                    blocked = true;
                    break;
                }
            }
            if blocked {
                continue;
            }
            let perim_sq = dist2_sq(a.0, b.0) + dist2_sq(b.0, c.0) + dist2_sq(c.0, a.0);
            if !(perim_sq > 0.0 && perim_sq.is_finite()) {
                continue;
            }
            let quality = area2 / perim_sq;
            let replace = match best {
                None => true,
                Some((_, best_q, _, _)) => quality > best_q,
            };
            if replace {
                best = Some((i, quality, area2, ([a.0, b.0, c.0], [a.1, b.1, c.1])));
            }
        }
        if let Some((best_i, _, best_area2, tri)) = best {
            emitted_area2 += best_area2;
            tris.push(tri);
            verts.remove(best_i);
        } else {
            let rem_sa = poly_signed_area2(&verts);
            if rem_sa.is_finite() && rem_sa.abs() <= 1e-13 {
                break;
            }
            return None;
        }
    }
    if verts.len() == 3 {
        let (Some(&a), Some(&b), Some(&c)) = (verts.first(), verts.get(1), verts.get(2)) else {
            return None;
        };
        let last_a2 = cross2(sub2(b.0, a.0), sub2(c.0, a.0)).val();
        if !last_a2.is_finite() || last_a2 < -1e-15 {
            return None;
        }
        if last_a2 > 1e-15 {
            emitted_area2 += last_a2;
            tris.push(([a.0, b.0, c.0], [a.1, b.1, c.1]));
        }
    }
    if !emitted_area2.is_finite() || (emitted_area2 - sa.abs()).abs() > 1e-9 * sa.abs().max(1.0) {
        return None;
    }
    Some(tris)
}

/// Integrate over the overlap of two faces for mortar ties:
/// - Linear affine pairs (`quad_distortion_ratio < 1e-12`) delegate directly to [`integrate`].
/// - Straight-edged quadratic/mixed and non-affine linear pairs clip on exact straight facets and
///   integrate with distortion-tiered triangle quadrature (`< 1e-12` → degree 6, `< 1e-2` →
///   degree 8 linear / degree 10 quadratic, `>= 1e-2` → degree 14) and the exact
///   surface-to-projected Jacobian ratio.
/// - Curved quadratic pairs pre-clip each main sub-facet against the padded Bézier control-point
///   convex hull of `secondary`, refine every pre-clipped boundary edge in 1D until its projected
///   midpoint bows within [`REF_EDGE_BOW_TOL`], ear-clip the resulting simple polygon into
///   disjoint positive triangles, and clip each ear against the reference domain before emitting
///   samples; if any edge or polygon fails (projection failure, depth/vertex cap, or non-ear-
///   clippable polygon), the entire `(secondary, main)` pair falls back atomically to
///   [`integrate_tie_subfacet`].
pub fn integrate_faces_curved<T: Real>(secondary: &[Point<T>], main: &[Point<T>], f: impl FnMut(&FaceSample<T>)) -> Option<()> {
    integrate_faces_curved_with_mode(secondary, main, f).map(|_| ())
}

/// Like [`integrate_faces_curved`], returning `Some(true)` when Branch C completed in secondary
/// reference space without falling back to physical-space sub-facet clipping.
fn integrate_faces_curved_with_mode<T: Real>(secondary: &[Point<T>], main: &[Point<T>], mut f: impl FnMut(&FaceSample<T>)) -> Option<bool> {
    let (ns, nm) = (secondary.len(), main.len());
    // Branch A: both linear.
    if ns <= 4 && nm <= 4 {
        if quad_distortion_ratio(secondary) < NON_AFFINE_TOL && quad_distortion_ratio(main) < NON_AFFINE_TOL {
            integrate(secondary, main, |p| f(&FaceSample::linear(p)))?;
            return Some(false);
        }
        let sf_s = SubFacet { verts: secondary.to_vec(), parents: (0..ns).map(|v| parent(ns, v)).collect() };
        let sf_m = SubFacet { verts: main.to_vec(), parents: (0..nm).map(|v| parent(nm, v)).collect() };
        integrate_tie_subfacet(secondary, &sf_s, nm, &sf_m, None, |p, _, _| f(p))?;
        return Some(false);
    }

    // Branch B: straight-edged quadratic / mixed pairs (zero curved-boundary error).
    if !is_curved_quadratic(secondary) && !is_curved_quadratic(main) {
        let (ps, pm) = (facet_points(secondary)?, facet_points(main)?);
        let sec_facets: Vec<SubFacet<T>> =
            facets(ns)?.iter().map(|fv| SubFacet { verts: facet_vertices(&ps, fv), parents: fv.iter().map(|&v| parent(ns, v)).collect() }).collect();
        let main_facets: Vec<SubFacet<T>> =
            facets(nm)?.iter().map(|fv| SubFacet { verts: facet_vertices(&pm, fv), parents: fv.iter().map(|&v| parent(nm, v)).collect() }).collect();
        for sf_s in &sec_facets {
            let smooth_n = subfacet_smooth_normal(secondary, sf_s);
            for sf_m in &main_facets {
                integrate_tie_subfacet(secondary, sf_s, nm, sf_m, smooth_n, |p, cs, cm| {
                    let mut q = *p;
                    if ns > 4 {
                        q.xs = interpolate(secondary, &p.secondary);
                    }
                    if nm > 4 {
                        q.xm = interpolate(main, &p.main);
                    }
                    if ns > 4 && nm > 4 {
                        refine_curved_sample(secondary, cs, main, cm, &mut q);
                    }
                    f(&q)
                })?;
            }
        }
        return Some(false);
    }

    // Branch C: curved quadratic pairs — secondary reference-space clipping & exact Jacobian.
    let area = face_area_vector(secondary)?;
    let area_len = dot(area, area).sqrt();
    if !(area_len.val() > 0.0 && area_len.val().is_finite()) {
        return None;
    }
    let n_ref = scale(area, T::cst(1.0) / area_len);
    let inv_ns = T::cst(1.0 / (ns as f64));
    let mut center = [T::cst(0.0); 3];
    for x in secondary {
        for k in 0..3 {
            center[k] = center[k] + x[k] * inv_ns;
        }
    }
    let mut h_scale = 0.0_f64;
    if let Some(s0) = secondary.first() {
        for sk in secondary.iter().skip(1) {
            let d = ((sk[0].val() - s0[0].val()).powi(2) + (sk[1].val() - s0[1].val()).powi(2) + (sk[2].val() - s0[2].val()).powi(2)).sqrt();
            h_scale = h_scale.max(d);
        }
    }
    let mut h_scale_m = 0.0_f64;
    if let Some(m0) = main.first() {
        for mk in main.iter().skip(1) {
            let d = ((mk[0].val() - m0[0].val()).powi(2) + (mk[1].val() - m0[1].val()).powi(2) + (mk[2].val() - m0[2].val()).powi(2)).sqrt();
            h_scale_m = h_scale_m.max(d);
        }
    }
    if !(h_scale > 0.0 && h_scale.is_finite() && h_scale_m > 0.0 && h_scale_m.is_finite()) {
        return None;
    }
    let zero = T::cst(0.0);
    let one = T::cst(1.0);
    // Align e1 with secondary's longest corner edge projected onto the tangent plane so high-aspect
    // curved faces stay tightly bounded and clipped vertices remain inside REF_QUAD_LIMIT.
    let n_corners = match ns {
        3 | 6 => 3,
        4 | 8 => 4,
        _ => ns,
    };
    let mut best_edge: Option<(usize, usize)> = None;
    let mut best_len_sq = 0.0_f64;
    for i in 0..n_corners {
        let j = (i + 1) % n_corners;
        let (Some(&pi), Some(&pj)) = (secondary.get(i), secondary.get(j)) else { continue };
        let d = sub(pj, pi);
        let t = sub(d, scale(n_ref, dot(d, n_ref)));
        let len_sq = dot(t, t).val();
        if len_sq.is_finite() && len_sq > NEGLIGIBLE * NEGLIGIBLE && len_sq > best_len_sq {
            best_len_sq = len_sq;
            best_edge = Some((i, j));
        }
    }
    let e1_raw = if let Some((i, j)) = best_edge
        && let (Some(&pi), Some(&pj)) = (secondary.get(i), secondary.get(j))
    {
        let d = sub(pj, pi);
        sub(d, scale(n_ref, dot(d, n_ref)))
    } else {
        let seed_vec = if n_ref[0].val().abs() < 0.9 { [one, zero, zero] } else { [zero, one, zero] };
        cross(n_ref, seed_vec)
    };
    let e1_len = dot(e1_raw, e1_raw).sqrt();
    if !(e1_len.val() > NEGLIGIBLE && e1_len.val().is_finite()) {
        return None;
    }
    let e1 = scale(e1_raw, one / e1_len);
    let e2 = cross(n_ref, e1);
    let flat_sec = |x: &Point<T>| -> Flat<T> {
        let d = sub(*x, center);
        [dot(d, e1), dot(d, e2)]
    };

    let ctrl_pts = bezier_control_points_2d(secondary, &flat_sec);
    let ([p_umin, p_umax, p_vmin, p_vmax], cull_poly) = padded_bezier_cull_poly(&ctrl_pts, h_scale);

    let ref_quad: [Flat<T>; 4] = [[T::cst(-1.0), T::cst(-1.0)], [one, T::cst(-1.0)], [one, one], [T::cst(-1.0), one]];
    let ref_tri: [Flat<T>; 3] = [[zero, zero], [one, zero], [zero, one]];
    let ref_poly: &[Flat<T>] = if matches!(ns, 3 | 6) { &ref_tri } else { &ref_quad };
    let ref_quad_f64: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let ref_tri_f64: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let ref_poly_f64: &[[f64; 2]] = if matches!(ns, 3 | 6) { &ref_tri_f64 } else { &ref_quad_f64 };
    let ref_centroid: [T; 2] = if matches!(ns, 3 | 6) { [T::cst(1.0 / 3.0), T::cst(1.0 / 3.0)] } else { [zero, zero] };
    let (j_center_t, _) = surface_jacobian_and_normal(secondary, ref_centroid)?;
    let j_center = j_center_t.val();

    // Seed coordinates for `project_onto_surface` (all face nodes, plus quad8 centre).
    let seed_pts = facet_points(secondary)?;
    let seeds: Vec<([f64; 2], Point<T>)> = seed_pts.into_iter().enumerate().map(|(idx, pt)| (parent(ns, idx), pt)).collect();

    let max_rel_sag = max_relative_sagitta(secondary).max(max_relative_sagitta(main));
    let div_m = if nm <= 4 {
        if max_rel_sag > HIGH_CURVATURE_SAGITTA { 4 } else { 2 }
    } else if max_rel_sag > HIGH_CURVATURE_SAGITTA {
        6
    } else {
        4
    };
    let main_facets = subfacets_with_div(main, div_m)?;

    let tri_pts: &[([f64; 2], f64)] = match ns {
        8 => &TRI_RULE_DEG10,
        6 => &TRI_RULE_DEG8,
        _ => &TRI_RULE_DEG6,
    };

    let ctx = RefClipCtx { secondary, main, seeds: &seeds, h_scale, j_center, n_ref, nm };

    // Phase 1: collect all clipped reference-space triangles across all main sub-facets.
    let mut collected_tris: Vec<RefClipTri<T>> = Vec::new();
    let mut all_ok = true;
    'collect: for sf_m in &main_facets {
        let mut m_2d: Vec<(Flat<T>, [T; 2])> = Vec::with_capacity(sf_m.verts.len());
        let (mut m_umin, mut m_umax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut m_vmin, mut m_vmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for (v, par) in sf_m.verts.iter().zip(&sf_m.parents) {
            let p2 = flat_sec(v);
            m_umin = m_umin.min(p2[0].val());
            m_umax = m_umax.max(p2[0].val());
            m_vmin = m_vmin.min(p2[1].val());
            m_vmax = m_vmax.max(p2[1].val());
            m_2d.push((p2, par.map(T::cst)));
        }
        if m_umax < p_umin || m_umin > p_umax || m_vmax < p_vmin || m_vmin > p_vmax {
            continue;
        }
        let pos_only: Vec<Flat<T>> = m_2d.iter().map(|&(p, _)| p).collect();
        if signed_area(&pos_only).val() < 0.0 {
            m_2d.reverse();
        }
        let pre_clipped = clip_with_aux(&m_2d, &cull_poly, ON_EDGE);
        let pc_len = pre_clipped.len();
        if pc_len < 3 {
            continue;
        }
        let mut pc_cs: Vec<Flat<T>> = Vec::with_capacity(pc_len);
        for &(_, cm) in &pre_clipped {
            let xm = interpolate(main, &shape(nm, cm));
            let Some(c) = project_onto_surface(secondary, &seeds, xm, h_scale, j_center, n_ref) else {
                all_ok = false;
                break 'collect;
            };
            pc_cs.push(c);
        }
        let mut mapped_poly: Vec<(Flat<T>, [T; 2])> = Vec::with_capacity(pc_len * 2);
        for k in 0..pc_len {
            let kn = (k + 1) % pc_len;
            let (Some(&(_, cm_a)), Some(&c_a), Some(&(_, cm_b)), Some(&c_b)) = (pre_clipped.get(k), pc_cs.get(k), pre_clipped.get(kn), pc_cs.get(kn))
            else {
                all_ok = false;
                break 'collect;
            };
            if !refine_ref_edge(&ctx, cm_a, c_a, cm_b, c_b, 0, &mut mapped_poly) {
                all_ok = false;
                break 'collect;
            }
        }
        let mapped_pts: Vec<[f64; 2]> = mapped_poly.iter().map(|&(c, _)| [c[0].val(), c[1].val()]).collect();
        if strictly_outside_ref_poly(&mapped_pts, ref_poly_f64) {
            continue;
        }
        let Some(ear_tris) = ear_clip_ref_poly(&mapped_poly) else {
            all_ok = false;
            break 'collect;
        };
        for ([c0, c1, c2], [cm0, cm1, cm2]) in ear_tris {
            let ov = clip_with_aux(&[(c0, cm0), (c1, cm1), (c2, cm2)], ref_poly, REF_ON_EDGE);
            let Some(&(o_cs, o_cm)) = ov.first() else {
                continue;
            };
            if ov.len() < 3 {
                continue;
            }
            for w in ov.windows(2).skip(1) {
                let (&(p_cs, p_cm), &(q_cs, q_cm)) = (&w[0], &w[1]);
                if cross2(sub2(p_cs, o_cs), sub2(q_cs, o_cs)).val() > 1e-15 {
                    collected_tris.push(([o_cs, p_cs, q_cs], [o_cm, p_cm, q_cm]));
                }
            }
        }
    }

    // Phase 2: emit all reference-space samples, OR fall back atomically for the entire face pair.
    if all_ok {
        for (tri_cs, tri_cm) in &collected_tris {
            let [o_cs, p_cs, q_cs] = *tri_cs;
            let [o_cm, p_cm, q_cm] = *tri_cm;
            let td = cross2(sub2(p_cs, o_cs), sub2(q_cs, o_cs));
            if !(td.val() > 1e-15) {
                continue;
            }
            for &(bary, weight) in tri_pts {
                let b1 = bary[0];
                let b2 = bary[1];
                let b0 = 1.0 - b1 - b2;
                let cs = [o_cs[0] * b0 + p_cs[0] * b1 + q_cs[0] * b2, o_cs[1] * b0 + p_cs[1] * b1 + q_cs[1] * b2];
                let cm0 = [o_cm[0] * b0 + p_cm[0] * b1 + q_cm[0] * b2, o_cm[1] * b0 + p_cm[1] * b1 + q_cm[1] * b2];
                let Some((jac, mut normal)) = surface_jacobian_and_normal(secondary, cs) else {
                    continue;
                };
                if dot(normal, n_ref).val() < 0.0 {
                    normal = scale(normal, T::cst(-1.0));
                }
                let n_s_shape = shape(ns, cs);
                let phi = multiplier(ns, &n_s_shape);
                let xs = interpolate(secondary, &n_s_shape);
                let cm = project_along_normal(main, xs, normal, cm0, h_scale_m).unwrap_or(cm0);
                let n_m_shape = shape(nm, cm);
                let xm = interpolate(main, &n_m_shape);
                let sample_w = td * (0.5 * weight) * jac;
                f(&FaceSample { weight: sample_w, secondary: n_s_shape, multiplier: phi, main: n_m_shape, xs, xm, normal });
            }
        }
        return Some(true);
    }

    let sec_facets = curved_subfacets(secondary)?;
    for sf_m in &main_facets {
        for sf_s in &sec_facets {
            let smooth_n = subfacet_smooth_normal(secondary, sf_s);
            integrate_tie_subfacet(secondary, sf_s, nm, sf_m, smooth_n, |p, cs, cm| {
                let mut q = *p;
                if ns > 4 {
                    q.xs = interpolate(secondary, &p.secondary);
                }
                if nm > 4 {
                    q.xm = interpolate(main, &p.main);
                }
                if ns > 4 && nm > 4 {
                    refine_curved_sample(secondary, cs, main, cm, &mut q);
                }
                f(&q)
            })?;
        }
    }
    Some(false)
}

/// The out-of-plane measure of a 2D model at a point: the thickness, or 2π x.
fn measure<T: Real>(extent: Extent, x: T) -> T {
    match extent {
        Extent::Thickness(t) => T::cst(t),
        Extent::Revolved => x * (2.0 * std::f64::consts::PI),
    }
}

/// The unit tangent of a two-point edge in the XY plane and its length.
fn edge_frame<T: Real>(x: &[Point<T>]) -> Option<(Flat<T>, T)> {
    let [a, b] = x else { return None };
    let t = [b[0] - a[0], b[1] - a[1]];
    let length = (t[0] * t[0] + t[1] * t[1]).sqrt();
    if !(length.val() > 0.0 && length.val().is_finite()) {
        return None;
    }
    let inv = T::cst(1.0) / length;
    Some(([t[0] * inv, t[1] * inv], length))
}

/// An edge's area vector in a 2D model (two corners in the XY plane): its unit normal
/// (t_y, −t_x), outward when the edge runs counter-clockwise round its element, times its
/// length and its out-of-plane measure at its midpoint (∫ 2π r ds exactly for a straight edge).
pub fn edge_area_vector<T: Real>(x: &[Point<T>], extent: Extent) -> Option<Point<T>> {
    let (t, length) = edge_frame(x)?;
    let [a, b] = x else { return None };
    let size = length * measure(extent, (a[0] + b[0]) * 0.5);
    Some([t[1] * size, -(t[0] * size), T::cst(0.0)])
}

/// Integrate over the overlap of secondary edge `secondary` with main edge `main` of a 2D model
/// (two corners each, z ignored), as [`integrate`] does for faces: the samples' shape functions
/// are those of the edges' two corners (the last two are zero), the normal is the secondary
/// edge's (t_y, −t_x, 0) and the weight carries the out-of-plane measure `extent` at the
/// secondary point. `None` when an edge does not have two corners or the secondary one has no
/// length; edges that do not overlap, or a main edge along the normal, give no point.
pub fn integrate_edges<T: Real>(secondary: &[Point<T>], main: &[Point<T>], extent: Extent, mut f: impl FnMut(&Sample<T>)) -> Option<()> {
    let (t, length) = edge_frame(secondary)?;
    let ([s0, s1], [m0, m1]) = (secondary, main) else { return None };
    let inv = T::cst(1.0) / length;
    let along = |p: &Point<T>| ((p[0] - s0[0]) * t[0] + (p[1] - s0[1]) * t[1]) * inv;
    let (a, b) = (along(m0), along(m1));
    let span = b - a;
    if !(span.val().abs() > NEGLIGIBLE) || !span.val().is_finite() {
        return Some(());
    }
    let zero = T::cst(0.0);
    let one = T::cst(1.0);
    let (low, high) = if a.val() <= b.val() { (a, b) } else { (b, a) };
    let lo = if low.val() > 0.0 { low } else { zero };
    let hi = if high.val() < 1.0 { high } else { one };
    let width = hi - lo;
    if !(width.val() > 0.0) {
        return Some(());
    }
    let normal = [t[1], -t[0], zero];
    let size = width * length;
    // Three-point Gauss–Legendre mapped from [−1, 1] onto the overlap.
    for &(g, w) in crate::quadrature::gauss_legendre(3) {
        let xi = lo + width * (0.5 * (1.0 + g));
        let eta = (xi - a) / span;
        let xs = [s0[0] + (s1[0] - s0[0]) * xi, s0[1] + (s1[1] - s0[1]) * xi, zero];
        let xm = [m0[0] + (m1[0] - m0[0]) * eta, m0[1] + (m1[1] - m0[1]) * eta, zero];
        f(&Sample {
            weight: size * measure(extent, xs[0]) * (0.5 * w),
            secondary: [one - xi, xi, zero, zero],
            main: [one - eta, eta, zero, zero],
            xs,
            xm,
            normal,
        });
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::{Dual, Hyper, VARS};

    fn square(x0: f64, y0: f64, side: f64, z: f64, up: bool) -> Vec<[f64; 3]> {
        let c = [[x0, y0, z], [x0 + side, y0, z], [x0 + side, y0 + side, z], [x0, y0 + side, z]];
        if up { c.to_vec() } else { vec![c[0], c[3], c[2], c[1]] }
    }

    /// ∫ N_a over the overlap and ∫ N_a g, per secondary corner.
    fn integrals(s: &[[f64; 3]], m: &[[f64; 3]]) -> ([f64; 4], [f64; 4], f64) {
        let (mut d, mut g, mut area) = ([0.0; 4], [0.0; 4], 0.0);
        integrate(s, m, |p| {
            area += p.weight;
            for a in 0..4 {
                d[a] += p.weight * p.secondary[a];
                g[a] += p.weight * p.secondary[a] * p.gap();
            }
        })
        .unwrap();
        (d, g, area)
    }

    #[test]
    fn a_covered_face_integrates_its_shape_functions_and_gap() {
        // Secondary face up (normal +z), main face facing it 0.1 above.
        let s = square(0.0, 0.0, 1.0, 0.0, true);
        let m = square(-0.5, -0.5, 2.0, 0.1, false);
        let (d, g, area) = integrals(&s, &m);
        assert!((area - 1.0).abs() < 1e-14);
        for a in 0..4 {
            assert!((d[a] - 0.25).abs() < 1e-14 && (g[a] - 0.025).abs() < 1e-14, "{d:?} {g:?}");
        }
        // Half covered: the overlap is the strip x > 0.5.
        let (d, _, area) = integrals(&s, &square(0.5, -0.5, 2.0, 0.1, false));
        assert!((area - 0.5).abs() < 1e-14);
        assert!((d[0] - 0.0625).abs() < 1e-14 && (d[1] - 0.1875).abs() < 1e-14, "{d:?}");
        // Apart: nothing.
        let (_, _, area) = integrals(&s, &square(3.0, 0.0, 1.0, 0.1, false));
        assert_eq!(area, 0.0);
    }

    /// The sums over a 3 × 3 grid of main faces (triangles in one corner) under secondary face
    /// `s`, against a tensor-product Gauss rule on the face itself.
    fn covered(s: &[[f64; 3]; 4]) -> ([f64; 4], [f64; 4], f64, f64) {
        let mut d = [0.0; 4];
        let mut area = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let quad = square(-0.3 + 0.6 * i as f64, -0.3 + 0.6 * j as f64, 0.6, 0.2, false);
                let faces: Vec<Vec<[f64; 3]>> =
                    if i == 0 && j == 0 { vec![vec![quad[0], quad[1], quad[2]], vec![quad[0], quad[2], quad[3]]] } else { vec![quad] };
                for f in faces {
                    let (da, _, a) = integrals(s, &f);
                    area += a;
                    for k in 0..4 {
                        d[k] += da[k];
                    }
                }
            }
        }
        let mut reference = [0.0; 4];
        let mut exact = 0.0;
        let g = [-(0.6f64).sqrt(), 0.0, 0.6f64.sqrt()];
        let w = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
        for (a, wa) in g.iter().zip(w) {
            for (b, wb) in g.iter().zip(w) {
                let n = [(1.0 - a) * (1.0 - b), (1.0 + a) * (1.0 - b), (1.0 + a) * (1.0 + b), (1.0 - a) * (1.0 + b)].map(|v| v / 4.0);
                let dxa: [f64; 3] =
                    std::array::from_fn(|k| 0.25 * (-(1.0 - b) * s[0][k] + (1.0 - b) * s[1][k] + (1.0 + b) * s[2][k] - (1.0 + b) * s[3][k]));
                let dxb: [f64; 3] =
                    std::array::from_fn(|k| 0.25 * (-(1.0 - a) * s[0][k] - (1.0 + a) * s[1][k] + (1.0 + a) * s[2][k] + (1.0 - a) * s[3][k]));
                let j = crate::frame::norm(crate::frame::cross(dxa, dxb));
                exact += wa * wb * j;
                for k in 0..4 {
                    reference[k] += wa * wb * j * n[k];
                }
            }
        }
        (d, reference, area, exact)
    }

    #[test]
    fn non_matching_main_faces_add_up_to_the_covered_integrals() {
        // A parallelogram: its shape functions are polynomials of the plane, integrated exactly.
        let (d, reference, area, exact) = covered(&[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [1.1, 1.1, 0.0], [0.1, 0.9, 0.0]]);
        assert!((area - exact).abs() < 1e-13, "{area} {exact}");
        for k in 0..4 {
            assert!((d[k] - reference[k]).abs() < 1e-13, "{d:?} {reference:?}");
        }
        // A general quadrilateral: its inverse map is not polynomial; the rule is accurate to
        // its degree.
        let (d, reference, area, exact) = covered(&[[0.0, 0.0, 0.0], [1.1, 0.1, 0.0], [1.0, 0.9, 0.0], [0.05, 1.2, 0.0]]);
        assert!((area - exact).abs() < 1e-13, "{area} {exact}");
        for k in 0..4 {
            assert!((d[k] - reference[k]).abs() < 1e-5 * reference[k], "{d:?} {reference:?}");
        }
    }

    /// ∫ N_a g over a warped, tilted pair, as a function of all 24 coordinates.
    fn weighted_gap<T: Real>(x: &[T; VARS], a: usize) -> T {
        let s: Vec<Point<T>> = (0..4).map(|i| [x[3 * i], x[3 * i + 1], x[3 * i + 2]]).collect();
        let m: Vec<Point<T>> = (0..4).map(|j| [x[12 + 3 * j], x[13 + 3 * j], x[14 + 3 * j]]).collect();
        let mut g = T::cst(0.0);
        integrate(&s, &m, |p| g = g + p.weight * p.secondary[a] * p.gap()).unwrap();
        g
    }

    #[test]
    fn the_automatic_derivatives_are_those_of_the_integral() {
        let base: [f64; VARS] = [
            0.0, 0.0, 0.0, 1.0, 0.05, 0.02, 1.1, 0.9, -0.03, -0.05, 1.0, 0.01, // secondary
            -0.2, -0.3, 0.12, -0.25, 1.15, 0.08, 1.2, 1.1, 0.1, 0.9, -0.2, 0.15, // main, facing down
        ];
        let a = 2;
        let duals: [Dual; VARS] = std::array::from_fn(|k| Dual::var(base[k], k));
        let hypers: [Hyper; VARS] = std::array::from_fn(|k| Hyper::var(base[k], k));
        let d = weighted_gap(&duals, a);
        let e = weighted_gap(&hypers, a);
        let v = weighted_gap(&base, a);
        assert!((d.v - v).abs() < 1e-14 && (e.v - v).abs() < 1e-14);
        let h = 1e-6;
        let shifted = |k: usize, by: f64| {
            let mut x = base;
            x[k] += by;
            x
        };
        for k in 0..VARS {
            let fd = (weighted_gap(&shifted(k, h), a) - weighted_gap(&shifted(k, -h), a)) / (2.0 * h);
            assert!((d.g[k] - fd).abs() < 1e-7 && (e.g[k] - d.g[k]).abs() < 1e-13, "gradient {k}: {} {fd}", d.g[k]);
            // The Hessian's row k against differences of the gradient.
            let (plus, minus) = (shifted(k, h), shifted(k, -h));
            let gp = weighted_gap(&std::array::from_fn::<Dual, VARS, _>(|i| Dual::var(plus[i], i)), a);
            let gm = weighted_gap(&std::array::from_fn::<Dual, VARS, _>(|i| Dual::var(minus[i], i)), a);
            for j in 0..VARS {
                let fd = (gp.g[j] - gm.g[j]) / (2.0 * h);
                assert!((e.hessian(k, j) - fd).abs() < 1e-6, "hessian ({k}, {j}): {} {fd}", e.hessian(k, j));
            }
        }
        // A rigid translation changes nothing: the gradient sums to zero per direction.
        for c in 0..3 {
            let sum: f64 = (0..8).map(|n| d.g[3 * n + c]).sum();
            assert!(sum.abs() < 1e-13, "{sum}");
        }
    }

    #[test]
    fn edges_integrate_their_overlap_and_measure() {
        // Secondary edge along +x at y = 0 (normal −y), main edge 0.1 below, half overlapping.
        let s = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let m = [[2.5, -0.1, 0.0], [1.5, -0.1, 0.0]];
        for (extent, at) in [(Extent::Thickness(3.0), (3.0, 0.0)), (Extent::Revolved, (0.0, 2.0 * std::f64::consts::PI))] {
            let at = |x: f64| at.0 + at.1 * x;
            let (mut d, mut g, mut area) = ([0.0; 2], 0.0, 0.0);
            integrate_edges(&s, &m, extent, |p| {
                area += p.weight;
                g += p.weight * p.gap();
                for a in 0..2 {
                    d[a] += p.weight * p.secondary[a];
                }
                assert!((p.xm[1] + 0.1).abs() < 1e-15 && (p.xm[0] - p.xs[0]).abs() < 1e-15);
            })
            .unwrap();
            // ∫_{1.5}^{2} m(x) dx and ∫ (x − 1) m(x) dx (the second corner's share).
            let simpson = |f: &dyn Fn(f64) -> f64| (f(1.5) + 4.0 * f(1.75) + f(2.0)) * 0.5 / 6.0;
            assert!((area - simpson(&|x| at(x))).abs() < 1e-12, "{area}");
            assert!((d[1] - simpson(&|x| (x - 1.0) * at(x))).abs() < 1e-12);
            assert!((g - 0.1 * area).abs() < 1e-12);
        }
        // The area vector points along −y with the edge's measure.
        let v = edge_area_vector(&s, Extent::Revolved).unwrap();
        assert!(v[0].abs() < 1e-15 && (v[1] + 2.0 * std::f64::consts::PI * 1.5).abs() < 1e-12);
        // Apart, perpendicular or degenerate: nothing.
        let mut count = 0;
        integrate_edges(&s, &[[3.0, -0.1, 0.0], [4.0, -0.1, 0.0]], Extent::Revolved, |_| count += 1).unwrap();
        integrate_edges(&s, &[[1.5, -0.1, 0.0], [1.5, -1.0, 0.0]], Extent::Revolved, |_| count += 1).unwrap();
        assert_eq!(count, 0);
        assert!(integrate_edges(&[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], &m, Extent::Revolved, |_| {}).is_none());
    }

    #[test]
    fn edge_derivatives_are_those_of_the_integral() {
        let base: [f64; VARS] = std::array::from_fn(|k| match k {
            0 => 1.0,
            1 => 0.02,
            3 => 2.1,
            4 => -0.05,
            12 => 2.4,
            13 => -0.12,
            15 => 1.3,
            16 => -0.08,
            _ => 0.0,
        });
        let gap = |x: &[Hyper; VARS]| {
            let s = [[x[0], x[1], x[2]], [x[3], x[4], x[5]]];
            let m = [[x[12], x[13], x[14]], [x[15], x[16], x[17]]];
            let mut g = Hyper::cst(0.0);
            integrate_edges(&s, &m, Extent::Revolved, |p| g = g + p.weight * p.secondary[1] * p.gap()).unwrap();
            g
        };
        let value = |x: [f64; VARS]| gap(&std::array::from_fn(|k| Hyper::cst(x[k]))).v;
        let e = gap(&std::array::from_fn(|k| Hyper::var(base[k], k)));
        let h = 1e-6;
        for k in [0, 1, 3, 4, 12, 13, 15, 16] {
            let (mut p, mut m) = (base, base);
            p[k] += h;
            m[k] -= h;
            let fd = (value(p) - value(m)) / (2.0 * h);
            assert!((e.g[k] - fd).abs() < 1e-7, "gradient {k}: {} {fd}", e.g[k]);
            for j in [0, 1, 3, 4, 12, 13, 15, 16] {
                let (mut pp, mut pm, mut mp, mut mm) = (p, p, m, m);
                pp[j] += h;
                pm[j] -= h;
                mp[j] += h;
                mm[j] -= h;
                let fd = (value(pp) - value(pm) - value(mp) + value(mm)) / (4.0 * h * h);
                assert!((e.hessian(k, j) - fd).abs() < 2e-3, "hessian ({k}, {j}): {} {fd}", e.hessian(k, j));
            }
        }
    }

    /// A tri6 and a quad8 face up (normal +z) at z = 0 with straight edges, their corners
    /// `corners`.
    fn quadratic_face(corners: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let n = corners.len();
        let mids = (0..n).map(|k| std::array::from_fn(|i| 0.5 * (corners[k][i] + corners[(k + 1) % n][i])));
        corners.iter().copied().chain(mids).collect()
    }

    #[test]
    fn the_multiplier_basis_is_a_partition_of_unity_with_positive_weights() {
        for (n, at) in [(6, [0.2, 0.3]), (8, [0.3, -0.6]), (3, [0.1, 0.7]), (4, [0.5, 0.25])] {
            let s = shape(n, at);
            let phi = multiplier(n, &s);
            assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-15 && (phi.iter().sum::<f64>() - 1.0).abs() < 1e-15, "{n}: {s:?} {phi:?}");
        }
        // Non-negative everywhere (to round-off).
        for i in 0..=40 {
            for j in 0..=40 {
                let (u, v) = (i as f64 / 40.0, j as f64 / 40.0);
                let tri = (u + v <= 1.0).then(|| multiplier(6, &shape(6, [u, v])));
                let quad = Some(multiplier(8, &shape(8, [2.0 * u - 1.0, 2.0 * v - 1.0])));
                for phi in tri.iter().chain(&quad) {
                    assert!(phi.iter().all(|p| *p >= -1e-15), "{u} {v}: {phi:?}");
                }
            }
        }
        // ∫ N and ∫ Φ over a tri6 of area 1/2 and a quad8 of area 4 (straight edges).
        let tri = quadratic_face(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let quad = quadratic_face(&[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]);
        for (face, corner_n, mid_n, corner_phi, mid_phi) in
            [(&tri, 0.0, 1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0), (&quad, -1.0 / 12.0, 1.0 / 3.0, 1.0 / 6.0, 1.0 / 12.0)]
        {
            let area = crate::frame::norm(face_area_vector(face).unwrap());
            let (mut n, mut phi) = ([0.0; FACE_NODES], [0.0; FACE_NODES]);
            integrate_faces(face, &reversed(face), |p| {
                for a in 0..FACE_NODES {
                    n[a] += p.weight * p.secondary[a];
                    phi[a] += p.weight * p.multiplier[a];
                }
            })
            .unwrap();
            let c = face.len() / 2;
            for a in 0..face.len() {
                let (en, ep) = if a < c { (corner_n, corner_phi) } else { (mid_n, mid_phi) };
                assert!((n[a] - en * area).abs() < 1e-14 && (phi[a] - ep * area).abs() < 1e-14, "{a}: {n:?} {phi:?}");
            }
        }
    }

    #[test]
    fn reversing_a_quadratic_face_keeps_its_mid_side_nodes_between_their_corners() {
        assert_eq!(reversed(&[0, 1, 2, 3, 4, 5]), vec![2, 1, 0, 4, 3, 5]);
        assert_eq!(reversed(&[0, 1, 2, 3, 4, 5, 6, 7]), vec![3, 2, 1, 0, 6, 5, 4, 7]);
        assert_eq!(reversed(&[0, 1, 2, 3]), vec![3, 2, 1, 0]);
    }

    /// The consistent nodal weights ∫ N_i n dA of a quadratic face, summed over non-matching main
    /// faces of either order that cover it, against the model's face integration; and the main
    /// faces' own weights summed over the secondary face.
    #[test]
    fn quadratic_faces_integrate_their_shape_functions_over_non_matching_faces() {
        let tri = quadratic_face(&[[0.1, 0.0, 0.0], [1.0, 0.2, 0.0], [0.3, 0.9, 0.0]]);
        let quad = quadratic_face(&[[0.0, 0.0, 0.0], [1.1, 0.1, 0.0], [1.2, 1.0, 0.0], [0.1, 0.9, 0.0]]);
        // Main faces at z = 0.1 facing down: a 3 × 3 grid of quad8, of tri6 or of quad4 faces.
        for secondary in [&tri, &quad] {
            let reference = fieldcraft_model::nodal::face_normal_weights(secondary).unwrap();
            for kind in [8, 6, 4] {
                let mut mains = Vec::new();
                for i in 0..3 {
                    for j in 0..3 {
                        let q = square(-0.3 + 0.6 * i as f64, -0.3 + 0.6 * j as f64, 0.6, 0.1, false);
                        match kind {
                            8 => mains.push(quadratic_face(&q)),
                            6 => {
                                mains.push(quadratic_face(&[q[0], q[1], q[2]]));
                                mains.push(quadratic_face(&[q[0], q[2], q[3]]));
                            }
                            _ => mains.push(q),
                        }
                    }
                }
                let mut found = vec![0.0; secondary.len()];
                let mut gap = 0.0;
                let mut main_total = 0.0;
                for m in &mains {
                    let mut own = [0.0; FACE_NODES];
                    integrate_faces(secondary, m, |p| {
                        gap += p.weight * p.gap();
                        main_total += p.weight * p.main.iter().sum::<f64>();
                        for a in 0..FACE_NODES {
                            own[a] += p.weight * p.secondary[a];
                        }
                    })
                    .unwrap();
                    found.iter_mut().zip(own).for_each(|(f, o)| *f += o);
                }
                let area = crate::frame::norm(face_area_vector(secondary).unwrap());
                for (a, (f, r)) in found.iter().zip(&reference).enumerate() {
                    assert!((f - r[2]).abs() < 1e-13, "{kind}/{}: node {a}: {f} vs {}", secondary.len(), r[2]);
                }
                assert!((gap - 0.1 * area).abs() < 1e-13 && (main_total - area).abs() < 1e-13, "{gap} {main_total} {area}");
            }
        }
    }

    #[test]
    fn degenerate_faces_give_nothing() {
        let s = square(0.0, 0.0, 1.0, 0.0, true);
        let collapsed = [[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(integrate(&collapsed, &s, |_| {}).is_none());
        assert!(integrate(&s, &s[..2], |_| {}).is_none());
        let mut count = 0;
        integrate(&s, &[[f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], |_| count += 1);
        assert_eq!(count, 0);
    }

    #[test]
    fn refine_curved_sample_non_finite_residual_preserves_normal() {
        let sec = quadratic_face(&square(0.0, 0.0, 1.0, 0.0, true));
        let main = quadratic_face(&square(0.0, 0.0, 1.0, 0.0, false));
        let sentinel = [0.25, -0.5, 0.75];
        let mut q = FaceSample {
            xs: [f64::NAN, 0.5, 0.0],
            xm: [0.5, 0.5, 0.0],
            normal: sentinel,
            weight: 1.0,
            secondary: [0.0; FACE_NODES],
            main: [0.0; FACE_NODES],
            multiplier: [0.0; FACE_NODES],
        };
        refine_curved_sample(&sec, [0.0, 0.0], &main, [0.0, 0.0], &mut q);
        assert_eq!(q.normal, sentinel, "non-finite residual must return without mutating q.normal");
    }

    /// Curved-cylinder quadratic patch test (`R = 3.0 mm`): a `Quad8` patch on a cylinder of
    /// radius `3.0e-3 m` integrated against a matching `Tri6` split using `integrate_faces_curved`
    /// reproduces the patch area and constant main-field integral to well under 0.1%.
    #[test]
    fn curved_cylinder_quad8_vs_tri6_patch_test() {
        let r = 3.0e-3_f64;
        let z0 = 0.0_f64;
        let z1 = 2.0e-3_f64;
        let d_theta = 0.35_f64; // ~20 deg curved patch
        let pt = |theta: f64, z: f64| [r * theta.cos(), r * theta.sin(), z];

        let t0 = 0.0;
        let t1 = d_theta;
        let tm = 0.5 * (t0 + t1);
        let zm = 0.5 * (z0 + z1);

        // Quad8 secondary face on cylinder (CCW when viewed from outside -> outward normal).
        let quad8 = [pt(t0, z0), pt(t1, z0), pt(t1, z1), pt(t0, z1), pt(tm, z0), pt(t1, zm), pt(tm, z1), pt(t0, zm)];
        // Two Tri6 main faces covering the same cylindrical patch with opposite orientation
        // (inward normal so secondary and main oppose each other).
        let tri6_a = [pt(t0, z0), pt(t1, z1), pt(t1, z0), pt(tm, zm), pt(t1, zm), pt(tm, z0)];
        let tri6_b = [pt(t0, z0), pt(t0, z1), pt(t1, z1), pt(t0, zm), pt(tm, z1), pt(tm, zm)];

        let exact_area = r * d_theta * (z1 - z0);
        let mut integrated_area = 0.0_f64;
        let mut main_sum = 0.0_f64;
        let mut sec_sum = 0.0_f64;
        let mut max_abs_gap = 0.0_f64;
        let mut samples = 0usize;

        for m in [&tri6_a, &tri6_b] {
            integrate_faces_curved(&quad8, m, |p| {
                samples += 1;
                integrated_area += p.weight;
                sec_sum += p.weight * p.secondary.iter().sum::<f64>();
                main_sum += p.weight * p.main.iter().sum::<f64>();
                max_abs_gap = max_abs_gap.max(p.gap().abs());
            })
            .expect("curved integration must succeed");
        }

        assert!(samples > 0);
        let area_rel_err = ((integrated_area - exact_area) / exact_area).abs();
        let sec_rel_err = ((sec_sum - integrated_area) / integrated_area).abs();
        let main_rel_err = ((main_sum - integrated_area) / integrated_area).abs();
        let gap_rel_err = max_abs_gap / r;
        assert!(area_rel_err < 1e-3, "curved area rel err {area_rel_err:.3e} >= 0.1%");
        assert!(sec_rel_err < 1e-12, "secondary partition of unity err {sec_rel_err:.3e}");
        assert!(main_rel_err < 1e-12, "main partition of unity err {main_rel_err:.3e}");
        assert!(gap_rel_err < 1e-3, "curved normal gap / R = {gap_rel_err:.3e} >= 0.1%");
    }

    #[test]
    fn quadrature_rules_integrate_monomials_to_exact_degree() {
        let fact = |n: u32| (1..=n).map(f64::from).product::<f64>();
        for (label, rule_pts, deg) in [("GAUSS5", &GAUSS5[..], 9), ("GAUSS6", &GAUSS6[..], 11), ("GAUSS8", &GAUSS8[..], 15)] {
            for k in 0..=deg {
                let got: f64 = rule_pts.iter().map(|&(x, w)| w * x.powi(k)).sum();
                let exact = if k % 2 == 1 { 0.0 } else { 2.0 / f64::from(k + 1) };
                assert!((got - exact).abs() < 1e-14, "{label} x^{k}: {got} vs {exact}");
            }
        }
        for (label, pts, deg) in [
            ("tri_deg6", &TRI_RULE_DEG6[..], 6u32),
            ("tri_deg8", &TRI_RULE_DEG8[..], 8),
            ("tri_deg10", &TRI_RULE_DEG10[..], 10),
            ("tri_deg14", &TRI_RULE_DEG14[..], 14),
        ] {
            let w_sum: f64 = pts.iter().map(|&(_, w)| w).sum();
            assert!((w_sum - 1.0).abs() < 1e-14, "{label} weight sum={w_sum}");
            assert!(pts.iter().all(|&(_, w)| w > 0.0), "{label} must have strictly positive weights");
            for a in 0..=deg {
                for b in 0..=(deg - a) {
                    let got: f64 = pts.iter().map(|&(c, w)| w * c[0].powi(a as i32) * c[1].powi(b as i32)).sum();
                    let exact = 2.0 * fact(a) * fact(b) / fact(a + b + 2);
                    assert!((got - exact).abs() < 1e-14, "{label} r^{a} s^{b}: {got} vs {exact}");
                }
            }
        }
    }

    #[test]
    fn integrate_self_matches_face_normal_weights_on_curved_and_tapered_faces() {
        // 1. Straight-edged non-affine tapered Quad8.
        let tapered = quadratic_face(&[[0.0, 0.0, 0.0], [0.33, 0.0, 0.0], [0.37, 2.95, 0.0], [0.04, 2.65, 0.0]]);
        // 2. Flat curved-edge circular-cap Quad8 (Issue #43: r in [10, 14] mm at y = 4 mm).
        let (r_in, r_out, y_cap) = (10.0e-3_f64, 14.0e-3_f64, 4.0e-3_f64);
        let dth = std::f64::consts::TAU / 16.0;
        let pt_cap = |r: f64, th: f64| [r * th.cos(), y_cap, r * th.sin()];
        let cap_quad8 = vec![
            pt_cap(r_in, 0.0),
            pt_cap(r_out, 0.0),
            pt_cap(r_out, dth),
            pt_cap(r_in, dth),
            pt_cap(0.5 * (r_in + r_out), 0.0),
            pt_cap(r_out, 0.5 * dth),
            pt_cap(0.5 * (r_in + r_out), dth),
            pt_cap(r_in, 0.5 * dth),
        ];
        // 3. Flat curved-edge Tri6 on the same circular rim.
        let cap_tri6 = vec![
            pt_cap(r_in, 0.0),
            pt_cap(r_out, 0.0),
            pt_cap(r_out, dth),
            pt_cap(0.5 * (r_in + r_out), 0.0),
            pt_cap(r_out, 0.5 * dth),
            pt_cap(0.5 * (r_in + r_out), 0.5 * dth),
        ];
        // 4. Curved 3D cylinder Quad8 & Tri6 (r = 14 mm).
        let pt_wall = |th: f64, y: f64| [r_out * th.cos(), y, r_out * th.sin()];
        let wall_quad8 = vec![
            pt_wall(0.0, 0.0),
            pt_wall(dth, 0.0),
            pt_wall(dth, 4.0e-3),
            pt_wall(0.0, 4.0e-3),
            pt_wall(0.5 * dth, 0.0),
            pt_wall(dth, 2.0e-3),
            pt_wall(0.5 * dth, 4.0e-3),
            pt_wall(0.0, 2.0e-3),
        ];
        let wall_tri6 = vec![
            pt_wall(0.0, 0.0),
            pt_wall(dth, 0.0),
            pt_wall(dth, 4.0e-3),
            pt_wall(0.5 * dth, 0.0),
            pt_wall(dth, 2.0e-3),
            pt_wall(0.5 * dth, 2.0e-3),
        ];
        for (label, face) in
            [("tapered_q8", &tapered), ("cap_q8", &cap_quad8), ("cap_t6", &cap_tri6), ("wall_q8", &wall_quad8), ("wall_t6", &wall_tri6)]
        {
            let ref_w = fieldcraft_model::nodal::face_normal_weights(face).unwrap();
            let mut got = vec![0.0_f64; face.len()];
            let mut area_self = 0.0_f64;
            integrate_self(face, |w, s, _phi| {
                area_self += w;
                for (g, &sa) in got.iter_mut().zip(s.iter().take(face.len())) {
                    *g += w * sa;
                }
            })
            .unwrap();
            for (a, (&g, rw)) in got.iter().zip(&ref_w).enumerate() {
                // Flat faces have constant normal so |∫ N_a n dA| == |∫ N_a dA| with matching sign.
                if label.starts_with("tapered") || label.starts_with("cap") {
                    let ref_signed = {
                        let a_vec = face_area_vector(face).unwrap();
                        let len = crate::frame::norm(a_vec);
                        (rw[0] * a_vec[0] + rw[1] * a_vec[1] + rw[2] * a_vec[2]) / len
                    };
                    let err = (g - ref_signed).abs() / area_self.max(1e-30);
                    assert!(err < 1e-13, "{label} node {a}: {g:.15e} vs {ref_signed:.15e} (rel {err:.3e})");
                }
            }
            if label.starts_with("wall") {
                // Curved wall: compare against high-order parametric reference quadrature
                // (`GAUSS8×GAUSS8` for `Quad8`, `TRI_RULE_DEG14` for `Tri6`).
                let mut ref_got = vec![0.0_f64; face.len()];
                let mut area_ref = 0.0_f64;
                if face.len() == 8 {
                    for &(eta, we) in &GAUSS8 {
                        for &(xi, wx) in &GAUSS8 {
                            let (jac, _) = surface_jacobian_and_normal(face, [xi, eta]).unwrap();
                            let n_val = shape(8, [xi, eta]);
                            let w = wx * we * jac;
                            area_ref += w;
                            for (rg, &na) in ref_got.iter_mut().zip(n_val.iter().take(8)) {
                                *rg += w * na;
                            }
                        }
                    }
                } else {
                    for &(c, rw) in &TRI_RULE_DEG14 {
                        let (jac, _) = surface_jacobian_and_normal(face, c).unwrap();
                        let n_val = shape(6, c);
                        let w = 0.5 * rw * jac;
                        area_ref += w;
                        for (rg, &na) in ref_got.iter_mut().zip(n_val.iter().take(6)) {
                            *rg += w * na;
                        }
                    }
                }
                let sum_n: f64 = got.iter().sum();
                assert!((sum_n - area_self).abs() / area_self < 1e-14, "{label}: {sum_n} vs {area_self}");
                let area_err = (area_self - area_ref).abs() / area_ref;
                assert!(area_err < 1e-10, "{label}: area {area_self:.15e} vs {area_ref:.15e} (rel {area_err:.3e})");
                for (a, (&g, &rg)) in got.iter().zip(&ref_got).enumerate() {
                    let err = (g - rg).abs() / area_ref;
                    assert!(err < 1e-10, "{label} node {a}: {g:.15e} vs {rg:.15e} (rel {err:.3e})");
                }
            }
        }
    }

    #[test]
    fn curved_edge_cap_quad8_cov_and_virtual_work_issue43() {
        let (r_in, r_out, y_cap) = (10.0e-3_f64, 14.0e-3_f64, 4.0e-3_f64);
        let pt = |r: f64, th: f64| [r * th.cos(), y_cap, r * th.sin()];
        let cap_face = |th0: f64, th1: f64, flip: bool| -> Vec<[f64; 3]> {
            let tm = 0.5 * (th0 + th1);
            let rm = 0.5 * (r_in + r_out);
            let c = vec![pt(r_in, th0), pt(r_out, th0), pt(r_out, th1), pt(r_in, th1), pt(rm, th0), pt(r_out, tm), pt(rm, th1), pt(r_in, tm)];
            if flip { reversed(&c) } else { c }
        };
        let solve_dual = |face: &[[f64; 3]]| -> ([[f64; 8]; 8], [f64; 8], f64) {
            let mut m = [[0.0_f64; 8]; 8];
            let mut d = [0.0_f64; 8];
            let mut area = 0.0_f64;
            integrate_self(face, |w, _s, phi| {
                area += w;
                for a in 0..8 {
                    d[a] += w * phi[a];
                    for b in 0..8 {
                        m[a][b] += w * phi[a] * phi[b];
                    }
                }
            })
            .unwrap();
            let mut a_mat = [[0.0_f64; 8]; 8];
            for r in 0..8 {
                let mut aug = m;
                let mut rhs = [0.0_f64; 8];
                rhs[r] = d[r];
                for c in 0..8 {
                    let p = (c..8).max_by(|&i, &j| aug[i][c].abs().total_cmp(&aug[j][c].abs())).unwrap();
                    aug.swap(c, p);
                    rhs.swap(c, p);
                    for rr in 0..8 {
                        if rr != c {
                            let f = aug[rr][c] / aug[c][c];
                            for k in c..8 {
                                aug[rr][k] -= f * aug[c][k];
                            }
                            rhs[rr] -= f * rhs[c];
                        }
                    }
                }
                for c in 0..8 {
                    a_mat[r][c] = rhs[c] / aug[c][c];
                }
            }
            (a_mat, d, area)
        };

        for (label, n_sec, n_main, th_off, cov_tol, lin_tol, vw_tot_tol) in [
            ("16v16_shifted", 16usize, 16usize, std::f64::consts::TAU / 32.0, 1e-4, 1e-6, 0.05_f64),
            ("20v16_mismatch", 20usize, 16usize, 0.1, 2e-3, 1e-5, 1.0_f64),
        ] {
            let dth_s = std::f64::consts::TAU / (n_sec as f64);
            let dth_m = std::f64::consts::TAU / (n_main as f64);
            let sec = cap_face(th_off, th_off + dth_s, false);
            let mains: Vec<Vec<[f64; 3]>> = (0..n_main)
                .filter(|&k| (k + 1) as f64 * dth_m > th_off - 0.01 && (k as f64) * dth_m < th_off + dth_s + 0.01)
                .map(|k| cap_face(k as f64 * dth_m, (k + 1) as f64 * dth_m, true))
                .collect();
            let (a_mat, d_self, area_self) = solve_dual(&sec);
            // Cross-check D_self against exact 5×5 GL reference integral.
            let mut d_pf = [0.0_f64; 8];
            for &(eta, we) in &GAUSS5 {
                for &(xi, wx) in &GAUSS5 {
                    let (jac, _) = surface_jacobian_and_normal(&sec, [xi, eta]).unwrap();
                    let phi = multiplier(8, &shape(8, [xi, eta]));
                    for a in 0..8 {
                        d_pf[a] += wx * we * jac * phi[a];
                    }
                }
            }
            let d_rel = (0..8).map(|a| (d_self[a] - d_pf[a]).abs() / d_pf[a]).fold(0.0_f64, f64::max);
            assert!(d_rel < 1e-13, "{label}: D_self vs D_pf rel err = {d_rel:.3e}");

            let mut main_ids: std::collections::BTreeMap<(i64, i64, i64), usize> = std::collections::BTreeMap::new();
            let mut m_mat: Vec<[f64; 8]> = Vec::new();
            let mut d_m: Vec<f64> = Vec::new();
            let mut tot = [0.0_f64; 8];
            let mut lin = [[0.0_f64; 3]; 8];
            let mut area_ov = 0.0_f64;
            for m in &mains {
                let ids: Vec<usize> = m
                    .iter()
                    .map(|p| {
                        let key = ((p[0] * 1.0e9).round() as i64, (p[1] * 1.0e9).round() as i64, (p[2] * 1.0e9).round() as i64);
                        if let Some(&id) = main_ids.get(&key) {
                            id
                        } else {
                            let id = m_mat.len();
                            main_ids.insert(key, id);
                            m_mat.push([0.0; 8]);
                            d_m.push(0.0);
                            id
                        }
                    })
                    .collect();
                let used_ref = integrate_faces_curved_with_mode(&sec, m, |p| {
                    area_ov += p.weight;
                    for (j, &mid) in ids.iter().enumerate() {
                        d_m[mid] += p.weight * p.main[j];
                    }
                    for a in 0..8 {
                        let psi: f64 = (0..8).map(|b| a_mat[a][b] * p.multiplier[b]).sum();
                        tot[a] += p.weight * psi;
                        for (j, &mid) in ids.iter().enumerate() {
                            m_mat[mid][a] += p.weight * psi * p.main[j];
                        }
                        for k in 0..3 {
                            lin[a][k] += p.weight * psi * p.xm[k];
                        }
                    }
                })
                .unwrap();
                assert!(used_ref, "{label}: expected Branch C reference-space clipping without fallback");
            }
            let p_load = 100.0e6_f64;
            let max_dm_n = d_m.iter().map(|&v| (p_load * v).abs()).fold(0.0_f64, f64::max);
            assert!(max_dm_n > 100.0, "{label}: vacuous cap nodal force max|p*d_m| = {max_dm_n:.3e} N");
            let mut vw_err_d = 0.0_f64;
            let mut vw_err_tot = 0.0_f64;
            for (mid, row) in m_mat.iter().enumerate() {
                let mut f_d = 0.0_f64;
                let mut f_tot = 0.0_f64;
                for a in 0..8 {
                    f_d += (row[a] / d_self[a]) * d_self[a];
                    f_tot += (row[a] / tot[a]) * d_self[a];
                }
                vw_err_d = vw_err_d.max((p_load * (f_d - d_m[mid])).abs());
                vw_err_tot = vw_err_tot.max((p_load * (f_tot - d_m[mid])).abs());
            }
            let max_cov_err = (0..8).map(|a| (tot[a] / d_self[a] - 1.0).abs()).fold(0.0_f64, f64::max);
            let mut x_hat = sec.clone();
            for k in 0..4 {
                let (c1, c2) = (k, (k + 1) % 4);
                for d in 0..3 {
                    x_hat[4 + k][d] = (sec[4 + k][d] - 0.375 * (sec[c1][d] + sec[c2][d])) / 0.25;
                }
            }
            let mut max_lin_err = 0.0_f64;
            for a in 0..8 {
                for d in 0..3 {
                    max_lin_err = max_lin_err.max((lin[a][d] / tot[a] - x_hat[a][d]).abs());
                }
            }
            eprintln!(
                "[{label}] area_rel={:.3e} max_cov_err={max_cov_err:.3e} max_lin_err={max_lin_err:.3e} max_dm={max_dm_n:.2} N vw_D={vw_err_d:.3e} N vw_tot={vw_err_tot:.3e} N",
                (area_ov / area_self - 1.0).abs()
            );
            assert!((area_ov / area_self - 1.0).abs() < 2e-4, "{label}: area_ov/area_self = {:.8}", area_ov / area_self);
            assert!(max_cov_err < cov_tol, "{label}: max|cov-1| = {max_cov_err:.3e} >= {cov_tol:.3e}");
            assert!(max_lin_err < lin_tol, "{label}: max_lin_err = {max_lin_err:.3e} >= {lin_tol:.3e}");
            assert!(vw_err_d < 1.0e-10, "{label}: virtual_work(D_a) = {vw_err_d:.3e} N >= 1e-10 N");
            assert!(vw_err_tot < vw_tot_tol, "{label}: virtual_work(total_a) = {vw_err_tot:.3e} N >= {vw_tot_tol:.3e} N");
        }
    }

    #[test]
    fn non_affine_quad_distortion_tiers_and_accuracy() {
        // Test all three distortion tiers (< 1e-12, 1e-12..1e-2, >= 1e-2) on Quad4 and Quad8.
        let cases = [
            ("affine", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], 0.0_f64, 1.0e-12),
            ("mild", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.01, 1.0, 0.0], [0.0, 1.0, 0.0]], 1.0e-12, 1.0e-2),
            ("strong", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.25, 1.0, 0.0], [0.0, 1.0, 0.0]], 1.0e-2, f64::INFINITY),
        ];
        for (tier, corners, lo, hi) in cases {
            let ratio = quad_distortion_ratio(&corners);
            assert!(ratio >= lo && ratio < hi, "{tier}: distortion ratio {ratio:.3e} not in [{lo:.3e}, {hi:.3e})");
            let q4_sec = corners.to_vec();
            let q4_main = reversed(&corners);
            let mut area_self_4 = 0.0_f64;
            let mut d_self_4 = [0.0_f64; 4];
            integrate_self(&q4_sec, |w, _s, phi| {
                area_self_4 += w;
                for a in 0..4 {
                    d_self_4[a] += w * phi[a];
                }
            })
            .unwrap();
            let mut area_ov_4 = 0.0_f64;
            let mut d_ov_4 = [0.0_f64; 4];
            let mut lin_4 = [[0.0_f64; 3]; 4];
            integrate_faces_curved(&q4_sec, &q4_main, |p| {
                area_ov_4 += p.weight;
                for a in 0..4 {
                    d_ov_4[a] += p.weight * p.multiplier[a];
                    for k in 0..3 {
                        lin_4[a][k] += p.weight * p.multiplier[a] * p.xm[k];
                    }
                }
            })
            .unwrap();
            assert!((area_ov_4 / area_self_4 - 1.0).abs() < 1e-11, "quad4 {tier}: area rel err");
            let d_err_4 = (0..4).map(|a| (d_ov_4[a] / d_self_4[a] - 1.0).abs()).fold(0.0_f64, f64::max);
            assert!(d_err_4 < 1e-11, "quad4 {tier}: D rel err {d_err_4:.3e}");
            let mut lin_self_4 = [[0.0_f64; 3]; 4];
            let mut area_check_4 = 0.0_f64;
            for &(eta, we) in crate::quadrature::gauss_legendre(3) {
                for &(xi, wx) in crate::quadrature::gauss_legendre(3) {
                    let (jac, _) = surface_jacobian_and_normal(&q4_sec, [xi, eta]).unwrap();
                    let n_val = shape(4, [xi, eta]);
                    let x = interpolate(&q4_sec, &n_val);
                    let phi = multiplier(4, &n_val);
                    area_check_4 += wx * we * jac;
                    for a in 0..4 {
                        for k in 0..3 {
                            lin_self_4[a][k] += wx * we * jac * phi[a] * x[k];
                        }
                    }
                }
            }
            assert!((area_self_4 / area_check_4 - 1.0).abs() < 1e-13);
            let mut lin_err_4 = 0.0_f64;
            for a in 0..4 {
                for k in 0..3 {
                    lin_err_4 = lin_err_4.max((lin_4[a][k] - lin_self_4[a][k]).abs() / area_self_4);
                }
            }
            assert!(lin_err_4 < 1e-11, "quad4 {tier}: lin err {lin_err_4:.3e}");

            // Straight-edged Quad8 pair.
            let q8_sec = quadratic_face(&corners);
            let q8_main = reversed(&q8_sec);
            let mut area_self_8 = 0.0_f64;
            let mut d_self_8 = [0.0_f64; 8];
            integrate_self(&q8_sec, |w, _s, phi| {
                area_self_8 += w;
                for a in 0..8 {
                    d_self_8[a] += w * phi[a];
                }
            })
            .unwrap();
            let mut area_ov_8 = 0.0_f64;
            let mut d_ov_8 = [0.0_f64; 8];
            let mut lin_8 = [[0.0_f64; 3]; 8];
            integrate_faces_curved(&q8_sec, &q8_main, |p| {
                area_ov_8 += p.weight;
                for a in 0..8 {
                    d_ov_8[a] += p.weight * p.multiplier[a];
                    for k in 0..3 {
                        lin_8[a][k] += p.weight * p.multiplier[a] * p.xm[k];
                    }
                }
            })
            .unwrap();
            assert!((area_ov_8 / area_self_8 - 1.0).abs() < 1e-11, "quad8 {tier}: area rel err");
            let d_err_8 = (0..8).map(|a| (d_ov_8[a] / d_self_8[a] - 1.0).abs()).fold(0.0_f64, f64::max);
            assert!(d_err_8 < 1e-11, "quad8 {tier}: D rel err {d_err_8:.3e}");
            let mut lin_self_8 = [[0.0_f64; 3]; 8];
            for &(eta, we) in &GAUSS5 {
                for &(xi, wx) in &GAUSS5 {
                    let (jac, _) = surface_jacobian_and_normal(&q8_sec, [xi, eta]).unwrap();
                    let n_val = shape(8, [xi, eta]);
                    let x = interpolate(&q8_sec, &n_val);
                    let phi = multiplier(8, &n_val);
                    for a in 0..8 {
                        for k in 0..3 {
                            lin_self_8[a][k] += wx * we * jac * phi[a] * x[k];
                        }
                    }
                }
            }
            let mut lin_err_8 = 0.0_f64;
            for a in 0..8 {
                for k in 0..3 {
                    lin_err_8 = lin_err_8.max((lin_8[a][k] - lin_self_8[a][k]).abs() / area_self_8);
                }
            }
            assert!(lin_err_8 < 1e-11, "quad8 {tier}: lin err {lin_err_8:.3e}");
        }
    }

    #[test]
    fn high_aspect_ratio_rotated_curved_face_stays_inside_ref_quad_limit() {
        // 15:1 aspect-ratio curved cylindrical Quad8 rotated 45° in 3D so world axes are diagonal
        // to the long edge; covered by a 4× larger coarse curved main face.
        let r = 14.0e-3_f64;
        let c45 = std::f64::consts::FRAC_1_SQRT_2;
        let s45 = std::f64::consts::FRAC_1_SQRT_2;
        let rot = |p: [f64; 3]| -> [f64; 3] {
            let x1 = c45 * p[0] - s45 * p[1];
            let y1 = s45 * p[0] + c45 * p[1];
            let z1 = p[2];
            [x1, c45 * y1 - s45 * z1, s45 * y1 + c45 * z1]
        };
        let pt = |th: f64, y: f64| rot([r * th.cos(), y, r * th.sin()]);
        let patch = |t0: f64, t1: f64, y0: f64, y1: f64, flip: bool| -> Vec<[f64; 3]> {
            let tm = 0.5 * (t0 + t1);
            let ym = 0.5 * (y0 + y1);
            let c = vec![pt(t0, y0), pt(t1, y0), pt(t1, y1), pt(t0, y1), pt(tm, y0), pt(t1, ym), pt(tm, y1), pt(t0, ym)];
            if flip { reversed(&c) } else { c }
        };
        // Circumferential arc ≈ 14 mm * 0.02 = 0.28 mm; axial length = 4.2 mm (AR = 15:1).
        let sec = patch(0.01, 0.03, 0.0, 4.2e-3, false);
        let main = patch(-0.08, 0.12, -2.0e-3, 6.2e-3, true);
        let mut area_self = 0.0_f64;
        let mut d_self = [0.0_f64; 8];
        integrate_self(&sec, |w, _s, phi| {
            area_self += w;
            for a in 0..8 {
                d_self[a] += w * phi[a];
            }
        })
        .unwrap();
        let mut area_ov = 0.0_f64;
        let mut d_ov = [0.0_f64; 8];
        let used_ref = integrate_faces_curved_with_mode(&sec, &main, |p| {
            assert!(p.weight.is_finite() && p.weight >= 0.0);
            area_ov += p.weight;
            for a in 0..8 {
                d_ov[a] += p.weight * p.multiplier[a];
            }
        })
        .unwrap();
        assert!(used_ref, "rotated AR=15: expected Branch C reference-space clipping without fallback");
        let area_rel = (area_ov / area_self - 1.0).abs();
        let d_rel = (0..8).map(|a| (d_ov[a] / d_self[a] - 1.0).abs()).fold(0.0_f64, f64::max);
        assert!(area_rel < 1e-4, "rotated AR=15 area_ov/area_self rel err = {area_rel:.3e}");
        assert!(d_rel < 1e-4, "rotated AR=15 D rel err = {d_rel:.3e}");
    }

    #[test]
    fn coarse_main_covering_small_curved_secondary_patch() {
        // 12× larger curved cylindrical main face covering a small curved secondary face.
        let r = 14.0e-3_f64;
        let pt = |th: f64, y: f64| [r * th.cos(), y, r * th.sin()];
        let patch = |t0: f64, t1: f64, y0: f64, y1: f64, flip: bool| -> Vec<[f64; 3]> {
            let tm = 0.5 * (t0 + t1);
            let ym = 0.5 * (y0 + y1);
            let c = vec![pt(t0, y0), pt(t1, y0), pt(t1, y1), pt(t0, y1), pt(tm, y0), pt(t1, ym), pt(tm, y1), pt(t0, ym)];
            if flip { reversed(&c) } else { c }
        };
        let sec = patch(0.02, 0.05, 1.0e-3, 1.4e-3, false);
        let main = patch(-0.15, 0.21, -1.0e-3, 3.8e-3, true);
        let mut area_self = 0.0_f64;
        let mut d_self = [0.0_f64; 8];
        integrate_self(&sec, |w, _s, phi| {
            area_self += w;
            for a in 0..8 {
                d_self[a] += w * phi[a];
            }
        })
        .unwrap();
        let mut area_ov = 0.0_f64;
        let mut d_ov = [0.0_f64; 8];
        let used_ref = integrate_faces_curved_with_mode(&sec, &main, |p| {
            assert!(p.weight.is_finite() && p.weight >= 0.0);
            area_ov += p.weight;
            for a in 0..8 {
                d_ov[a] += p.weight * p.multiplier[a];
            }
        })
        .unwrap();
        assert!(used_ref, "coarse main: expected Branch C reference-space clipping without fallback");
        let area_rel = (area_ov / area_self - 1.0).abs();
        let d_rel = (0..8).map(|a| (d_ov[a] / d_self[a] - 1.0).abs()).fold(0.0_f64, f64::max);
        assert!(area_rel < 1e-4, "coarse main area_ov/area_self rel err = {area_rel:.3e}");
        assert!(d_rel < 1e-4, "coarse main D rel err = {d_rel:.3e}");
    }

    #[test]
    fn tapered_curved_edge_quad8_covered_by_coarse_tri6_issue58() {
        // Exact flat 1.86:1 tapered Quad8 face from `b1_2_penny_inclined_30_coarse_fast` (`iv_e = 3`,
        // rotated 30° about Y): inner edge 1.512 mm on [-d_sq, d_sq]^2, outer circular arc 2.810 mm
        // on r_in = 7.2 mm (max_relative_sagitta ≈ 0.04925 > CURVED_SAGITTA_TOL), covered by 7×
        // coarser Tri6 main faces.
        let a = 0.010_f64;
        let r_box = 0.28 * a;
        let r_in = a - r_box;
        let d_sq = 0.42 * r_in;
        let h_blk = 1.70 * a;
        let n_phi = 16usize;
        let n_q = n_phi / 4;
        let beta = 30.0_f64.to_radians();
        let (sb, cb) = beta.sin_cos();
        let rot_y = |p: [f64; 3]| [cb * p[0] + sb * p[2], p[1], -sb * p[0] + cb * p[2]];
        let sq_ring = |iv: usize| -> [f64; 2] {
            let u = (iv as f64) / (2.0 * n_q as f64);
            if u <= 1.0 {
                [d_sq, -d_sq + 2.0 * d_sq * u]
            } else if u <= 2.0 {
                [d_sq - 2.0 * d_sq * (u - 1.0), d_sq]
            } else if u <= 3.0 {
                [-d_sq, d_sq - 2.0 * d_sq * (u - 2.0)]
            } else {
                [-d_sq + 2.0 * d_sq * (u - 3.0), -d_sq]
            }
        };
        let ring_pt = |iu: usize, iv: usize| -> [f64; 3] {
            let ivm = iv % (2 * n_phi);
            let phi = std::f64::consts::TAU * (ivm as f64) / (2.0 * n_phi as f64) - 0.25 * std::f64::consts::PI;
            let s0 = sq_ring(ivm);
            let c1 = [r_in * phi.cos(), r_in * phi.sin()];
            let t = (iu as f64) / 2.0;
            rot_y([s0[0] * (1.0 - t) + c1[0] * t, s0[1] * (1.0 - t) + c1[1] * t, h_blk])
        };
        let sec = vec![ring_pt(0, 6), ring_pt(2, 6), ring_pt(2, 8), ring_pt(0, 8), ring_pt(1, 6), ring_pt(2, 7), ring_pt(1, 8), ring_pt(0, 7)];
        let sag = max_relative_sagitta(&sec);
        assert!(sag > 0.045 && sag < 0.055, "expected sagitta ≈ 0.04925, got {sag:.5}");
        let dist = |p: [f64; 3], q: [f64; 3]| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
        let taper = dist(sec[1], sec[2]) / dist(sec[3], sec[0]);
        assert!(taper > 1.8 && taper < 1.95, "expected taper ≈ 1.86, got {taper:.3}");

        // Build exact dual matrix A = D M^-1 and D_self via integrate_self.
        let mut m_self = [[0.0_f64; 8]; 8];
        let mut d_self = [0.0_f64; 8];
        let mut area_self = 0.0_f64;
        integrate_self(&sec, |w, _s, phi| {
            area_self += w;
            for i in 0..8 {
                d_self[i] += w * phi[i];
                for j in 0..8 {
                    m_self[i][j] += w * phi[i] * phi[j];
                }
            }
        })
        .unwrap();
        let mut a_mat = [[0.0_f64; 8]; 8];
        for r in 0..8 {
            let mut aug = m_self;
            let mut rhs = [0.0_f64; 8];
            rhs[r] = d_self[r];
            for c in 0..8 {
                let p = (c..8).max_by(|&i, &j| aug[i][c].abs().total_cmp(&aug[j][c].abs())).unwrap();
                aug.swap(c, p);
                rhs.swap(c, p);
                for rr in 0..8 {
                    if rr != c {
                        let fac = aug[rr][c] / aug[c][c];
                        for k in c..8 {
                            aug[rr][k] -= fac * aug[c][k];
                        }
                        rhs[rr] -= fac * rhs[c];
                    }
                }
            }
            for c in 0..8 {
                a_mat[r][c] = rhs[c] / aug[c][c];
            }
        }

        let make_tri6 = |c0: [f64; 2], c1: [f64; 2], c2: [f64; 2]| -> Vec<[f64; 3]> {
            let lift = |p: [f64; 2]| rot_y([p[0], p[1], h_blk]);
            let mid = |p: [f64; 2], q: [f64; 2]| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
            vec![lift(c0), lift(c1), lift(c2), lift(mid(c0, c1)), lift(mid(c1, c2)), lift(mid(c2, c0))]
        };
        let cases = [
            ("single_covering", vec![make_tri6([-0.008, -0.008], [-0.008, 0.020], [0.020, -0.008])]),
            (
                "oblique_shared_edge",
                vec![make_tri6([-0.002, -0.001], [0.009, 0.011], [0.011, 0.0005]), make_tri6([-0.002, -0.001], [-0.003, 0.0095], [0.009, 0.011])],
            ),
            (
                "interior_vertex_fan",
                vec![
                    make_tri6([0.0045, 0.0031], [-0.006, -0.006], [0.016, -0.006]),
                    make_tri6([0.0045, 0.0031], [0.016, -0.006], [0.016, 0.016]),
                    make_tri6([0.0045, 0.0031], [0.016, 0.016], [-0.006, 0.016]),
                    make_tri6([0.0045, 0.0031], [-0.006, 0.016], [-0.006, -0.006]),
                ],
            ),
        ];

        for (label, mains) in cases {
            let mut area_ov = 0.0_f64;
            let mut d_ov = [0.0_f64; 8];
            let mut tot = [0.0_f64; 8];
            for main in &mains {
                let used_ref = integrate_faces_curved_with_mode(&sec, main, |p| {
                    assert!(p.weight.is_finite() && p.weight >= 0.0);
                    area_ov += p.weight;
                    for i in 0..8 {
                        d_ov[i] += p.weight * p.multiplier[i];
                        let psi: f64 = (0..8).map(|b| a_mat[i][b] * p.multiplier[b]).sum();
                        tot[i] += p.weight * psi;
                    }
                })
                .unwrap();
                assert!(used_ref, "{label}: expected Branch C reference-space clipping without fallback");
            }
            let area_rel = (area_ov / area_self - 1.0).abs();
            let d_rel = (0..8).map(|i| (d_ov[i] / d_self[i] - 1.0).abs()).fold(0.0_f64, f64::max);
            let min_cov = (0..8).map(|i| tot[i] / d_self[i]).fold(f64::INFINITY, f64::min);
            let max_cov = (0..8).map(|i| tot[i] / d_self[i]).fold(f64::NEG_INFINITY, f64::max);
            eprintln!("[issue58 {label}] area_rel={area_rel:.3e} d_rel={d_rel:.3e} cov=[{min_cov:.6}, {max_cov:.6}]");
            assert!(area_rel < 1e-6, "{label}: area_ov/area_self rel err = {area_rel:.3e}");
            assert!(d_rel < 1e-5, "{label}: D_ov/D_self rel err = {d_rel:.3e}");
            for i in 0..8 {
                assert!(tot[i] > 0.0, "{label}: node {i} dual total <= 0: {}", tot[i]);
                let cov_err = (tot[i] / d_self[i] - 1.0).abs();
                assert!(cov_err < 1e-4, "{label}: node {i} cov err = {cov_err:.3e}");
            }
        }
    }

    #[test]
    fn ear_clip_ref_poly_rejects_bowtie_self_intersection() {
        let mut poly: Vec<(Flat<f64>, [f64; 2])> =
            [[0.0, 0.0], [3.0, 0.0], [0.5, 2.0], [2.5, 1.5]].into_iter().map(|p| (p, p)).collect();
        assert!(ear_clip_ref_poly(&poly).is_none(), "CCW bowtie must be rejected");
        poly.reverse();
        assert!(ear_clip_ref_poly(&poly).is_none(), "CW bowtie must be rejected");
    }

    #[test]
    fn ear_clip_ref_poly_non_convex_with_collinear_vertices() {
        let mut poly: Vec<(Flat<f64>, [f64; 2])> =
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.5, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0], [0.0, 1.0]]
                .into_iter()
                .map(|p| (p, p))
                .collect();
        for label in ["CCW", "CW"] {
            let tris = ear_clip_ref_poly(&poly).unwrap_or_else(|| panic!("{label}: L-shape with collinear vertices must triangulate"));
            assert!(!tris.is_empty(), "{label}: expected non-empty triangulation");
            let mut sum_area2 = 0.0_f64;
            for ([c0, c1, c2], _) in &tris {
                let area2 = cross2(sub2(*c1, *c0), sub2(*c2, *c0));
                assert!(area2 > 1e-15, "{label}: expected strictly positive triangle area2, got {area2:.3e}");
                sum_area2 += area2;
            }
            assert!((0.5 * sum_area2 - 3.0).abs() < 1e-12, "{label}: area mismatch: {:.15} vs 3.0", 0.5 * sum_area2);
            poly.reverse();
        }
    }
}
