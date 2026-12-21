//! The Jacobian determinant of a solid element as an exact polynomial, its certified sign and
//! the element's exact volume.
//!
//! The geometry map of every solid element FieldCraft knows is a polynomial on its reference
//! domain, so its Jacobian determinant is one too: constant for tet4, cubic for tet10, degree
//! (2, 2) on triangle × segment for wedge6, degree (2, 2, 2) for hex8 and (5, 5, 5) for hex20. It
//! is built here in Bernstein form ([`super::bernstein`]) and its sign is settled by bounds and
//! subdivision, the method of Johnen, Remacle and Geuzaine (J. Comput. Phys. 233, 2013).
//!
//! Positive corner Jacobians do not make a trilinear hexahedron valid: its determinant has
//! degree 2 in each variable and can be negative inside while positive at all eight corners
//! (Marschner, Palmer, Zhang, Solomon, *Hexahedral mesh repair via sum-of-squares relaxation*,
//! CGF 39(5), 2020; Knupp, *Achieving finite element mesh quality via optimization of the
//! Jacobian matrix norm and associated quantities*, IJNME 48, 2000). Sampling at Gauss points is
//! no proof either. The check here is a proof: `Valid` means `det J > 0` on the whole element.
//!
//! Node orders (corners first, then mid-side nodes):
//! - tet4/tet10: mid-side nodes 5–10 on edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4; positive when node 4
//!   lies on the side of face 1-2-3 that its right-hand normal points to.
//! - wedge6: triangle 1-2-3, then 4-5-6 above it; positive when 4-5-6 lies on the side of 1-2-3's
//!   right-hand normal.
//! - pyramid5: base 1-2-3-4, then the apex 5 on the side of its right-hand normal. Its map is
//!   rational in the pyramid's coordinates (ξ, η, ζ), but its Jacobian determinant is not: with
//!   the base's bilinear map `B(s, t)` on the unit square (ξ = (2s − 1)(1 − ζ), likewise η),
//!   the columns are `∂x/∂ξ = ½ B_s`, `∂x/∂η = ½ B_t` and `∂x/∂ζ = x₅ − B + (s − ½) B_s +
//!   (t − ½) B_t`, all bilinear in (s, t) and constant along each line to the apex, so the
//!   determinant is a polynomial of degree (3, 3) on the square and the element's volume is
//!   4/3 of its integral there.
//! - pyramid13: the quadratic collapsed map uses the same 13-node rational basis as the
//!   FEM element. Dividing its two tangential derivatives by the collapse factor gives
//!   polynomial physical Jacobian columns on the cube; certify their determinant there.
//!   The volume integrates that determinant with weight 4(1−ζ)².
//! - hex8/hex20: face 1-2-3-4, then 5-6-7-8 above it; mid-side nodes 9–12 on the edges of 1-2-3-4,
//!   13–16 on those of 5-6-7-8, 17–20 on edges 1-5, 2-6, 3-7, 4-8.

use fieldcraft_model::ElementKind;

use super::bernstein::{Bernstein, Factor};
use crate::{Error, Result};

/// Reference coordinates of the hex corners on the unit cube, in node order.
pub(crate) const HEX_CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
/// Hex edges in the order of hex20's mid-side nodes.
pub(crate) const HEX_EDGES: [(usize, usize); 12] = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)];
/// Tet edges in the order of tet10's mid-side nodes.
pub const TET_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// A Jacobian determinant is positive when it exceeds this fraction of its largest magnitude.
/// Anything smaller is degenerate to rounding and counts as invalid.
pub const RELATIVE_TOLERANCE: f64 = 1e-12; // unit-factors: relative to the largest magnitude
/// Subdivision caps for the certificate: depth of one piece and pieces per element.
pub const MAX_DEPTH: u32 = 30;
pub const MAX_PIECES: usize = 4096;

/// Whether an element's Jacobian determinant is positive everywhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Validity {
    /// Proven positive on the whole element.
    Valid,
    /// Zero or negative somewhere (degenerate or inverted): a point where it is was found.
    Invalid,
    /// The subdivision caps were reached without a proof either way. Treat as invalid.
    Undetermined,
}

/// The certified Jacobian check of one solid element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacobianCheck {
    pub validity: Validity,
    /// A lower bound of `min det J` divided by an upper bound of `max |det J|`, in `[-1, 1]`;
    /// 1 for an affine element (straight-sided tet, parallelepiped). For a valid element it comes
    /// from the subdivision that proved it, so it is conservative.
    pub ratio: f64,
    /// The exact signed volume (`∫ det J` over the reference domain).
    pub volume: f64,
    /// For collapsed `Hex20` crack-tip wedges, the leading-zero multiplicity `k ∈ {0, 1, 2, 3}` of
    /// `det J` along the collapsed radial axis (`Some(3)` for straight-chord quarter-point wedges).
    pub collapsed_wedge_multiplicity: Option<u8>,
}

/// Orientation of a collapsed `Hex20` wedge face in reference `[0, 1]^3` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CollapsedWedgeAxis {
    /// Reference axis (`0`, `1`, or `2`) perpendicular to the collapsed face.
    pub axis: usize,
    /// `false` when the collapsed face sits at `u = 0`, `true` when it sits at `u = 1`.
    pub at_hi: bool,
}

/// The geometry map's Jacobian of one element: its columns (each three coordinate polynomials)
/// and its determinant.
pub(crate) struct Jacobian {
    pub columns: [[Bernstein; 3]; 3],
    pub det: Bernstein,
}

fn domain(kind: ElementKind) -> Result<(Vec<Factor>, [(usize, usize); 3])> {
    let seg = |deg| Factor { dim: 1, deg };
    Ok(match kind {
        ElementKind::Tet4 => (vec![Factor { dim: 3, deg: 1 }], [(0, 1), (0, 2), (0, 3)]),
        ElementKind::Tet10 => (vec![Factor { dim: 3, deg: 2 }], [(0, 1), (0, 2), (0, 3)]),
        ElementKind::Wedge6 => (vec![Factor { dim: 2, deg: 1 }, seg(1)], [(0, 1), (0, 2), (1, 1)]),
        ElementKind::Hex8 => (vec![seg(1); 3], [(0, 1), (1, 1), (2, 1)]),
        ElementKind::Hex20 => (vec![seg(2); 3], [(0, 1), (1, 1), (2, 1)]),
        other => return Err(Error::Invalid(format!("{} is not a solid element", other.name()))),
    })
}

/// Free components of a simplex vertex `v` scaled by `deg` (vertex 0 is all zeros).
fn simplex_vertex(v: usize, deg: usize) -> [usize; 3] {
    let mut m = [0; 3];
    if v > 0
        && let Some(x) = m.get_mut(v - 1)
    {
        *x = deg;
    }
    m
}

fn mid(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}

/// The quadratic Bernstein control point between two end points for a curve through `m` at the
/// parameter midpoint: `2m − (a + b)/2`.
fn quadratic_control(a: [f64; 3], m: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [2.0 * m[0] - 0.5 * (a[0] + b[0]), 2.0 * m[1] - 0.5 * (a[1] + b[1]), 2.0 * m[2] - 0.5 * (a[2] + b[2])]
}

/// Hexahedron corner `k` ([`HEX_CORNERS`]) in the reference cube `[-1, 1]³`.
pub(crate) fn hex_corner(k: usize) -> [f64; 3] {
    HEX_CORNERS.get(k).map_or([0.0; 3], |c| c.map(|v| 2.0 * v as f64 - 1.0))
}

/// The 20-node serendipity hexahedron's shape functions at reference point `x ∈ [-1, 1]³`.
fn serendipity(x: [f64; 3], xyz: &[[f64; 3]]) -> [f64; 3] {
    let mut out = [0.0; 3];
    let mut add = |n: f64, p: Option<&[f64; 3]>| {
        if let Some(p) = p {
            for (o, c) in out.iter_mut().zip(p) {
                *o += n * c;
            }
        }
    };
    let corner = hex_corner;
    for k in 0..8 {
        let c = corner(k);
        let n = 0.125 * (1.0 + x[0] * c[0]) * (1.0 + x[1] * c[1]) * (1.0 + x[2] * c[2]) * (x[0] * c[0] + x[1] * c[1] + x[2] * c[2] - 2.0);
        add(n, xyz.get(k));
    }
    for (e, &(a, b)) in HEX_EDGES.iter().enumerate() {
        let r = mid(corner(a), corner(b));
        let mut n = 0.25;
        for (xi, ri) in x.iter().zip(r) {
            n *= if ri == 0.0 { 1.0 - xi * xi } else { 1.0 + xi * ri };
        }
        add(n, xyz.get(8 + e));
    }
    out
}

/// The geometry map in Bernstein form: one polynomial per coordinate.
fn geometry(kind: ElementKind, xyz: &[[f64; 3]]) -> Result<[Bernstein; 3]> {
    let (factors, _) = domain(kind)?;
    let zero = Bernstein::zero(&factors)?;
    let mut g = [zero.clone(), zero.clone(), zero];
    let mut put = |m: [usize; 3], p: [f64; 3]| {
        for (poly, c) in g.iter_mut().zip(p) {
            poly.set(m, c);
        }
    };
    let node = |i: usize| xyz.get(i).copied().ok_or_else(|| Error::Invalid(format!("{} needs {} nodes", kind.name(), kind.node_count())));
    match kind {
        ElementKind::Tet4 => {
            for v in 0..4 {
                put(simplex_vertex(v, 1), node(v)?);
            }
        }
        ElementKind::Tet10 => {
            for v in 0..4 {
                put(simplex_vertex(v, 2), node(v)?);
            }
            for (e, &(a, b)) in TET_EDGES.iter().enumerate() {
                let (ma, mb) = (simplex_vertex(a, 1), simplex_vertex(b, 1));
                put([ma[0] + mb[0], ma[1] + mb[1], ma[2] + mb[2]], quadratic_control(node(a)?, node(4 + e)?, node(b)?));
            }
        }
        ElementKind::Wedge6 => {
            for (i, base) in [[0, 0], [1, 0], [0, 1]].into_iter().enumerate() {
                put([base[0], base[1], 0], node(i)?);
                put([base[0], base[1], 1], node(i + 3)?);
            }
        }
        ElementKind::Hex8 => {
            for (i, c) in HEX_CORNERS.iter().enumerate() {
                put(*c, node(i)?);
            }
        }
        ElementKind::Hex20 => {
            if xyz.len() < 20 {
                return Err(Error::Invalid("hex20 needs 20 nodes".into()));
            }
            // The serendipity map lies in the triquadratic space, so interpolating it at the 27
            // triquadratic nodes reproduces it; then convert each axis from Lagrange to Bernstein.
            let mut v = [[[[0.0; 3]; 3]; 3]; 3];
            for (a, plane) in v.iter_mut().enumerate() {
                for (b, row) in plane.iter_mut().enumerate() {
                    for (c, p) in row.iter_mut().enumerate() {
                        *p = serendipity([a as f64 - 1.0, b as f64 - 1.0, c as f64 - 1.0], xyz);
                    }
                }
            }
            // One full pass per axis (the conversion is a tensor product).
            for axis in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        let at = |k: usize| match axis {
                            0 => (k, i, j),
                            1 => (i, k, j),
                            _ => (i, j, k),
                        };
                        let r = [0, 1, 2].map(|k| {
                            let (a, b, c) = at(k);
                            v[a][b][c]
                        });
                        let (a, b, c) = at(1);
                        v[a][b][c] = quadratic_control(r[0], r[1], r[2]);
                    }
                }
            }
            for (a, plane) in v.iter().enumerate() {
                for (b, row) in plane.iter().enumerate() {
                    for (c, p) in row.iter().enumerate() {
                        put([a, b, c], *p);
                    }
                }
            }
        }
        other => return Err(Error::Invalid(format!("{} is not a solid element", other.name()))),
    }
    Ok(g)
}

/// The pyramid's Jacobian columns (see the module docs) as bilinear polynomials on the unit
/// square of its base.
fn pyramid_columns(xyz: &[[f64; 3]]) -> Result<[[Bernstein; 3]; 3]> {
    let node = |i: usize| xyz.get(i).copied().ok_or_else(|| Error::Invalid("pyramid5 needs 5 nodes".into()));
    let [p0, p1, p2, p3, apex] = [node(0)?, node(1)?, node(2)?, node(3)?, node(4)?];
    let square = [Factor { dim: 1, deg: 1 }, Factor { dim: 1, deg: 1 }];
    let zero = Bernstein::zero(&square)?;
    let mut columns = [[zero.clone(), zero.clone(), zero.clone()], [zero.clone(), zero.clone(), zero.clone()], [zero.clone(), zero.clone(), zero]];
    // A bilinear polynomial's coefficients are its values at the square's corners.
    for (s, t) in [(0usize, 0usize), (1, 0), (1, 1), (0, 1)] {
        let (sf, tf) = (s as f64, t as f64);
        let base = |k: usize| p0[k] * (1.0 - sf) * (1.0 - tf) + p1[k] * sf * (1.0 - tf) + p2[k] * sf * tf + p3[k] * (1.0 - sf) * tf;
        let b_s = |k: usize| (p1[k] - p0[k]) * (1.0 - tf) + (p2[k] - p3[k]) * tf;
        let b_t = |k: usize| (p3[k] - p0[k]) * (1.0 - sf) + (p2[k] - p1[k]) * sf;
        for (k, top) in apex.iter().enumerate() {
            let values = [0.5 * b_s(k), 0.5 * b_t(k), top - base(k) + (sf - 0.5) * b_s(k) + (tf - 0.5) * b_t(k)];
            for (column, v) in columns.iter_mut().zip(values) {
                if let Some(c) = column.get_mut(k) {
                    c.set([s, t, 0], v);
                }
            }
        }
    }
    Ok(columns)
}

/// The pyramid13 map in collapsed coordinates: a bilinear base and apex, corrected
/// by the base-edge and side-edge deviations. Its normalized physical Jacobian
/// columns are tensor polynomials of degree (2, 2, 1) in the unit cube.
fn pyramid13_columns(xyz: &[[f64; 3]]) -> Result<[[Bernstein; 3]; 3]> {
    if xyz.len() < 13 {
        return Err(Error::Invalid("pyramid13 needs 13 nodes".into()));
    }
    let mut values = [[[[[0.0; 3]; 3]; 2]; 3]; 3];
    let signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
    for (a, plane) in values.iter_mut().enumerate() {
        for (b, line) in plane.iter_mut().enumerate() {
            for (c, point) in line.iter_mut().enumerate() {
                let (u, v, t) = (a as f64 - 1.0, b as f64 - 1.0, c as f64);
                let w = 1.0 - t;
                let mut base = [0.0; 3];
                let mut du = [0.0; 3];
                let mut dv = [0.0; 3];
                let mut dt = [0.0; 3];
                for (i, (su, sv)) in signs.iter().copied().enumerate() {
                    let l = 0.25 * (1.0 + su * u) * (1.0 + sv * v);
                    let lu = 0.25 * su * (1.0 + sv * v);
                    let lv = 0.25 * sv * (1.0 + su * u);
                    for k in 0..3 {
                        let delta = xyz[9 + i][k] - 0.5 * (xyz[i][k] + xyz[4][k]);
                        base[k] += l * xyz[i][k];
                        du[k] += lu * (xyz[i][k] + 4.0 * t * delta);
                        dv[k] += lv * (xyz[i][k] + 4.0 * t * delta);
                        dt[k] += 4.0 * (1.0 - 2.0 * t) * l * delta;
                    }
                }
                let shape = [
                    (0.5 * (1.0 - u * u) * (1.0 - v), -u * (1.0 - v), -0.5 * (1.0 - u * u)),
                    (0.5 * (1.0 + u) * (1.0 - v * v), 0.5 * (1.0 - v * v), -(1.0 + u) * v),
                    (0.5 * (1.0 - u * u) * (1.0 + v), -u * (1.0 + v), 0.5 * (1.0 - u * u)),
                    (0.5 * (1.0 - u) * (1.0 - v * v), -0.5 * (1.0 - v * v), -(1.0 - u) * v),
                ];
                for (i, (x, y)) in edges.iter().copied().enumerate() {
                    let (f, fu, fv) = shape[i];
                    for k in 0..3 {
                        let delta = xyz[5 + i][k] - 0.5 * (xyz[x][k] + xyz[y][k]);
                        du[k] += w * fu * delta;
                        dv[k] += w * fv * delta;
                        dt[k] -= 2.0 * w * f * delta;
                    }
                }
                for k in 0..3 {
                    let z = xyz[4][k] - base[k] + dt[k] + u * du[k] + v * dv[k];
                    point[0][k] = du[k];
                    point[1][k] = dv[k];
                    point[2][k] = z;
                }
            }
        }
    }
    let factors = [Factor { dim: 1, deg: 2 }, Factor { dim: 1, deg: 2 }, Factor { dim: 1, deg: 1 }];
    let mut out = std::array::from_fn(|_| std::array::from_fn(|_| Bernstein::zero(&factors)));
    for (column, component) in out.iter_mut().enumerate() {
        for axis in 0..2 {
            for i in 0..3 {
                for j in 0..2 {
                    let indices = |n| if axis == 0 { (n, i, j) } else { (i, n, j) };
                    let (a, b, c) = indices(0);
                    let lo = values[a][b][c][column];
                    let (a, b, c) = indices(1);
                    let mid = values[a][b][c][column];
                    let (a, b, c) = indices(2);
                    let hi = values[a][b][c][column];
                    let (a, b, c) = indices(1);
                    values[a][b][c][column] = quadratic_control(lo, mid, hi);
                }
            }
        }
        for (k, poly) in component.iter_mut().enumerate() {
            let poly = poly.as_mut().map_err(|e| Error::Invalid(e.to_string()))?;
            for (a, plane) in values.iter().enumerate() {
                for (b, line) in plane.iter().enumerate() {
                    for (c, point) in line.iter().enumerate() {
                        poly.set([a, b, c], point[column][k]);
                    }
                }
            }
        }
    }
    let [[a, b, c], [d, e, f], [g, h, i]] = out;
    Ok([[a?, b?, c?], [d?, e?, f?], [g?, h?, i?]])
}

/// The Jacobian of a solid element whose node coordinates are already checked.
pub(crate) fn jacobian(kind: ElementKind, xyz: &[[f64; 3]]) -> Result<Jacobian> {
    let columns = if kind == ElementKind::Pyramid13 {
        pyramid13_columns(xyz)?
    } else if kind == ElementKind::Pyramid5 {
        pyramid_columns(xyz)?
    } else {
        let (_, dirs) = domain(kind)?;
        let g = geometry(kind, xyz)?;
        let column =
            |(f, k): (usize, usize)| -> Result<[Bernstein; 3]> { Ok([g[0].derivative(f, k)?, g[1].derivative(f, k)?, g[2].derivative(f, k)?]) };
        [column(dirs[0])?, column(dirs[1])?, column(dirs[2])?]
    };
    let [a, b, c] = &columns;
    // det [a b c] = a · (b × c)
    let cross = |i: usize, j: usize| -> Result<Bernstein> { b[i].mul(&c[j])?.axpy(-1.0, &b[j].mul(&c[i])?) };
    let det = a[0].mul(&cross(1, 2)?)?.axpy(1.0, &a[1].mul(&cross(2, 0)?)?)?.axpy(1.0, &a[2].mul(&cross(0, 1)?)?)?;
    Ok(Jacobian { columns, det })
}

/// A piece of the reference domain during certification: the determinant on it and its vertices
/// in reference coordinates, per factor.
struct Piece {
    det: Bernstein,
    /// The determinant's smallest coefficient on this piece.
    min: f64,
    verts: Vec<Vec<[f64; 3]>>,
    depth: u32,
}

impl Piece {
    fn new(det: Bernstein, verts: Vec<Vec<[f64; 3]>>, depth: u32) -> Self {
        let min = det.bounds().0;
        Piece { det, min, verts, depth }
    }

    /// The longest edge over all factors (first on ties, so the choice is deterministic).
    fn longest_edge(&self) -> (usize, usize, usize) {
        let mut best = (0, 0, 1);
        let mut len = -1.0;
        for (f, vs) in self.verts.iter().enumerate() {
            for (i, a) in vs.iter().enumerate() {
                for (j, b) in vs.iter().enumerate().skip(i + 1) {
                    let l = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
                    if l > len {
                        len = l;
                        best = (f, i, j);
                    }
                }
            }
        }
        best
    }

    fn split(&self) -> Result<(Piece, Piece)> {
        let (f, i, j) = self.longest_edge();
        let (a, b) = self.det.bisect(f, i, j)?;
        let vs = self.verts.get(f).ok_or_else(|| Error::Failed("certificate: lost a factor".into()))?;
        let (pi, pj) = match (vs.get(i), vs.get(j)) {
            (Some(p), Some(q)) => (*p, *q),
            _ => return Err(Error::Failed("certificate: lost a vertex".into())),
        };
        let m = mid(pi, pj);
        let child = |det: Bernstein, replace: usize| {
            let mut verts = self.verts.clone();
            if let Some(v) = verts.get_mut(f).and_then(|vs| vs.get_mut(replace)) {
                *v = m;
            }
            Piece::new(det, verts, self.depth + 1)
        };
        Ok((child(a, j), child(b, i)))
    }
}

/// An upper bound of `|∂x/∂ξ_a|` over the whole element for one Jacobian column (a vector
/// polynomial in Bernstein form): the longest control vector, since the polynomial stays in the
/// convex hull of its control points.
fn column_norm_bound(column: &[Bernstein; 3]) -> f64 {
    let [x, y, z] = column.each_ref().map(Bernstein::coefficients);
    x.iter().zip(&y).zip(&z).map(|((a, b), c)| (a * a + b * b + c * c).sqrt()).fold(0.0, f64::max)
}

/// The determinant's floor for [`certify`] that proves FieldCraft's validity criterion
/// ([`fieldcraft_model::admissible_jacobian`]) on the whole element: with `N` the product of the
/// columns' norm bounds, `det J(ξ) > 2 · MIN_NORMALIZED_JACOBIAN · N` everywhere gives
/// `det J(ξ) / Π|J_a(ξ)| > MIN_NORMALIZED_JACOBIAN` at every point, so the solvers, which check
/// the same criterion at their integration points, accept every element the gate accepts. The
/// factor 2 covers the rounding of the solvers' own Jacobian evaluation.
pub(crate) fn admissible_floor(columns: &[[Bernstein; 3]; 3]) -> f64 {
    let n: f64 = columns.iter().map(column_norm_bound).product();
    2.0 * fieldcraft_model::MIN_NORMALIZED_JACOBIAN * n
}

/// Decide whether a Jacobian determinant exceeds `floor` (and [`RELATIVE_TOLERANCE`] of its
/// largest magnitude) on the whole reference domain.
pub(crate) fn certify(det: Bernstein, floor: f64) -> Result<JacobianCheck> {
    let (lo, hi) = det.bounds();
    let volume = det.integral();
    let scale = lo.abs().max(hi.abs());
    if !scale.is_finite() || !volume.is_finite() || !floor.is_finite() {
        return Err(Error::Invalid("the element's Jacobian is not a finite number".into()));
    }
    let tol = (RELATIVE_TOLERANCE * scale).max(floor);
    let ratio_of = |v: f64| if scale > 0.0 { v / scale } else { 0.0 };
    let verts = det.factors().iter().map(|f| (0..=f.dim).map(|k| simplex_vertex(k, 1).map(|x| x as f64)).collect()).collect();
    let mut stack = vec![Piece::new(det, verts, 0)];
    let mut lower = f64::INFINITY;
    let mut undetermined = false;
    let mut pieces = 0;
    while let Some(piece) = stack.pop() {
        pieces += 1;
        if pieces > MAX_PIECES {
            undetermined = true;
            break;
        }
        if piece.det.vertex_values().iter().any(|v| !(*v > tol)) {
            return Ok(JacobianCheck { validity: Validity::Invalid, ratio: ratio_of(lo), volume, collapsed_wedge_multiplicity: None });
        }
        if piece.min > tol {
            lower = lower.min(piece.min);
            continue;
        }
        if piece.depth >= MAX_DEPTH {
            undetermined = true;
            continue;
        }
        let (a, b) = piece.split()?;
        // Look at the more doubtful piece first: a negative value is found sooner.
        let (first, second) = if a.min <= b.min { (a, b) } else { (b, a) };
        stack.push(second);
        stack.push(first);
    }
    if undetermined {
        return Ok(JacobianCheck { validity: Validity::Undetermined, ratio: ratio_of(lo), volume, collapsed_wedge_multiplicity: None });
    }
    Ok(JacobianCheck { validity: Validity::Valid, ratio: ratio_of(lower), volume, collapsed_wedge_multiplicity: None })
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Relative tolerance for identifying zero leading Bernstein `u`-slices on collapsed `Hex20` wedges.
pub const COLLAPSED_WEDGE_SLICE_TOL: f64 = 1e-10; // unit-factors: relative to max |det J| Bernstein coefficient

/// Detects whether `xyz` (20 nodes in `Hex20` order) is a collapsed crack-tip wedge and returns
/// the collapsed face's reference axis and side in `[0, 1]^3`.
pub(crate) fn collapsed_hex20_wedge_axis(xyz: &[[f64; 3]]) -> Option<CollapsedWedgeAxis> {
    if xyz.len() != 20 {
        return None;
    }
    let l_edge = HEX_EDGES.iter().map(|&(a, b)| dist3(xyz[a], xyz[b])).fold(0.0_f64, f64::max);
    if !l_edge.is_finite() || l_edge <= 0.0 {
        return None;
    }
    let tol = 1e-12 * l_edge; // unit-factors: relative tolerance on collapsed wedge edge lengths
    let faces = ElementKind::Hex20.faces();
    // Matches ElementKind::Hex20.faces() ordering against HEX_CORNERS.
    const FACE_AXES: [(usize, usize, CollapsedWedgeAxis); 6] = [
        (0, 1, CollapsedWedgeAxis { axis: 2, at_hi: false }),
        (1, 0, CollapsedWedgeAxis { axis: 2, at_hi: true }),
        (2, 4, CollapsedWedgeAxis { axis: 1, at_hi: false }),
        (4, 2, CollapsedWedgeAxis { axis: 1, at_hi: true }),
        (3, 5, CollapsedWedgeAxis { axis: 0, at_hi: true }),
        (5, 3, CollapsedWedgeAxis { axis: 0, at_hi: false }),
    ];
    for &(fi, oi, axis) in &FACE_AXES {
        let f = faces[fi];
        let o = faces[oi];
        let [c0, c1, c2, c3, m01, m12, m23, m30] = [xyz[f[0]], xyz[f[1]], xyz[f[2]], xyz[f[3]], xyz[f[4]], xyz[f[5]], xyz[f[6]], xyz[f[7]]];
        let pairing_a = dist3(c0, c1) <= tol
            && dist3(c0, m01) <= tol
            && dist3(c2, c3) <= tol
            && dist3(c2, m23) <= tol
            && dist3(m12, m30) <= tol
            && dist3(c0, c2) > tol;
        let pairing_b = dist3(c1, c2) <= tol
            && dist3(c1, m12) <= tol
            && dist3(c3, c0) <= tol
            && dist3(c3, m30) <= tol
            && dist3(m01, m23) <= tol
            && dist3(c1, c3) > tol;
        if !(pairing_a || pairing_b) {
            continue;
        }
        let [o0, o1, o2, o3] = [xyz[o[0]], xyz[o[1]], xyz[o[2]], xyz[o[3]]];
        if dist3(o0, o1) <= tol || dist3(o1, o2) <= tol || dist3(o2, o3) <= tol || dist3(o3, o0) <= tol {
            continue;
        }
        let d02 = [o2[0] - o0[0], o2[1] - o0[1], o2[2] - o0[2]];
        let d13 = [o3[0] - o1[0], o3[1] - o1[1], o3[2] - o1[2]];
        let cross = [d02[1] * d13[2] - d02[2] * d13[1], d02[2] * d13[0] - d02[0] * d13[2], d02[0] * d13[1] - d02[1] * d13[0]];
        let area = 0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        if area > tol * tol {
            return Some(axis);
        }
    }
    None
}

/// Returns `true` if `xyz` (20 nodes in `Hex20` order) is a collapsed crack-tip wedge: on any
/// one quad face, two opposite edges collapse to points forming a non-degenerate crack-front
/// segment while the opposite quad face is non-degenerate.
pub fn is_collapsed_hex20_wedge(xyz: &[[f64; 3]]) -> bool {
    collapsed_hex20_wedge_axis(xyz).is_some()
}

/// Jacobian matrix `J[a] = ∂x/∂ξ_a` of a 20-node serendipity hexahedron at `xi ∈ [-1, 1]^3`.
pub(crate) fn hex20_jacobian_at(xi: [f64; 3], xyz: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut j = [[0.0; 3]; 3];
    for (k, p) in xyz.iter().take(8).enumerate() {
        let c = hex_corner(k);
        let t = [1.0 + xi[0] * c[0], 1.0 + xi[1] * c[1], 1.0 + xi[2] * c[2]];
        let s = xi[0] * c[0] + xi[1] * c[1] + xi[2] * c[2] - 2.0;
        let d0 = 0.125 * c[0] * t[1] * t[2] * (s + t[0]);
        let d1 = 0.125 * c[1] * t[0] * t[2] * (s + t[1]);
        let d2 = 0.125 * c[2] * t[0] * t[1] * (s + t[2]);
        for (row, d) in j.iter_mut().zip([d0, d1, d2]) {
            row[0] += d * p[0];
            row[1] += d * p[1];
            row[2] += d * p[2];
        }
    }
    for (e, &(a, b)) in HEX_EDGES.iter().enumerate() {
        let Some(p) = xyz.get(8 + e) else {
            continue;
        };
        let r = mid(hex_corner(a), hex_corner(b));
        let f = [0, 1, 2].map(|i| if r[i] == 0.0 { 1.0 - xi[i] * xi[i] } else { 1.0 + xi[i] * r[i] });
        let df = [0, 1, 2].map(|i| if r[i] == 0.0 { -2.0 * xi[i] } else { r[i] });
        let d0 = 0.25 * df[0] * f[1] * f[2];
        let d1 = 0.25 * f[0] * df[1] * f[2];
        let d2 = 0.25 * f[0] * f[1] * df[2];
        for (row, d) in j.iter_mut().zip([d0, d1, d2]) {
            row[0] += d * p[0];
            row[1] += d * p[1];
            row[2] += d * p[2];
        }
    }
    j
}

/// Certifies a collapsed `Hex20` crack-tip wedge by forming the full Bernstein Jacobian
/// determinant polynomial, factoring out leading zero slices `u^k` (or `(1 - u)^k`) along the
/// collapsed radial axis (`k ∈ {1, 2, 3}` within `1e-10 * max_abs_coeff`), and running
/// [`certify`] on the reduced quotient `q(u, v, w)` over `[0, 1]^3`.
///
/// Also returns the minimum normalized Jacobian across the interior 2×2×2 and 3×3×3 quadrature
/// points for the `ScaledJacobian` reporting metric.
pub(crate) fn check_collapsed_hex20_wedge_with_axis(xyz: &[[f64; 3]], axis: CollapsedWedgeAxis) -> Result<(JacobianCheck, f64)> {
    let Jacobian { det, .. } = jacobian(ElementKind::Hex20, xyz)?;
    let volume = det.integral();
    if !volume.is_finite() {
        return Err(Error::Invalid("the collapsed hex20 wedge's Jacobian is not a finite number".into()));
    }
    let (k, quotient) = det.factor_boundary_zeros(axis.axis, axis.at_hi, 3, COLLAPSED_WEDGE_SLICE_TOL)?;
    let min_norm_j = collapsed_hex20_min_norm_j(xyz)?;
    if k == 0 {
        return Ok((JacobianCheck { validity: Validity::Invalid, ratio: 0.0, volume, collapsed_wedge_multiplicity: Some(0) }, min_norm_j));
    }
    let mut check = certify(quotient, 0.0)?;
    check.volume = volume;
    check.collapsed_wedge_multiplicity = Some(k as u8);
    Ok((check, min_norm_j))
}

/// Validates a collapsed `Hex20` wedge via multiplicity-aware factorized Bernstein certification.
/// When `require_quarter_point_multiplicity` is `true`, multiplicity `k < 3` is marked invalid.
pub fn certify_collapsed_hex20_wedge(xyz: &[[f64; 3]], require_quarter_point_multiplicity: bool) -> Result<JacobianCheck> {
    let axis = collapsed_hex20_wedge_axis(xyz).ok_or_else(|| Error::Invalid("element is not a collapsed hex20 wedge".into()))?;
    let (mut check, _) = check_collapsed_hex20_wedge_with_axis(xyz, axis)?;
    if require_quarter_point_multiplicity && check.collapsed_wedge_multiplicity.unwrap_or(0) < 3 {
        check.validity = Validity::Invalid;
    }
    Ok(check)
}

fn collapsed_hex20_min_norm_j(xyz: &[[f64; 3]]) -> Result<f64> {
    let g2 = 1.0 / 3.0_f64.sqrt();
    let pts2 = [-g2, g2];
    let g3 = (3.0_f64 / 5.0).sqrt();
    let pts3 = [-g3, 0.0, g3];
    let mut min_norm_j = f64::INFINITY;
    for &xi0 in &pts2 {
        for &xi1 in &pts2 {
            for &xi2 in &pts2 {
                let j = hex20_jacobian_at([xi0, xi1, xi2], xyz);
                min_norm_j = min_norm_j.min(fieldcraft_model::normalized_jacobian(&j));
            }
        }
    }
    for &xi0 in &pts3 {
        for &xi1 in &pts3 {
            for &xi2 in &pts3 {
                let j = hex20_jacobian_at([xi0, xi1, xi2], xyz);
                min_norm_j = min_norm_j.min(fieldcraft_model::normalized_jacobian(&j));
            }
        }
    }
    if !min_norm_j.is_finite() {
        return Err(Error::Invalid("the collapsed hex20 wedge's Jacobian is not a finite number".into()));
    }
    Ok(min_norm_j)
}

/// Validates a collapsed `Hex20` crack-tip wedge via factorized Bernstein certification.
#[allow(dead_code)]
pub(crate) fn check_collapsed_hex20_wedge(xyz: &[[f64; 3]]) -> Result<(JacobianCheck, f64)> {
    let axis = collapsed_hex20_wedge_axis(xyz).ok_or_else(|| Error::Invalid("element is not a collapsed hex20 wedge".into()))?;
    check_collapsed_hex20_wedge_with_axis(xyz, axis)
}
