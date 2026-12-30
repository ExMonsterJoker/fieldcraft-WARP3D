//! Hex8 trilinear & Hex20 serendipity least-squares halo extrapolation (`di1dsf.f`).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use fem::dense::{Cholesky, Matrix, inverse3};
use fem::quadrature::Rule;
use fem::shape::{hex8, hex20};
use model::ElementKind;

use crate::error::{FractureError, Result};
use crate::frame::triad::LocalTriad;
use crate::snapshot::context::{DomainSubsetCache, FractureContext};

static HEX8_EXTRAP: OnceLock<[[f64; 8]; 8]> = OnceLock::new();
static HEX20_LS_EXTRAP: OnceLock<[[f64; 27]; 20]> = OnceLock::new();

/// Exact `8 x 8` inverse extrapolation matrix for `Hex8` (`Rule::Hex(2)`).
pub fn hex8_extrap_matrix() -> &'static [[f64; 8]; 8] {
    HEX8_EXTRAP.get_or_init(build_hex8_extrap_matrix)
}

/// Static `20 x 27` serendipity least-squares extrapolation matrix `(A^T A)^{-1} A^T`
/// for `Hex20` (`Rule::Hex(3)`).
pub fn hex20_ls_extrap_matrix() -> &'static [[f64; 27]; 20] {
    HEX20_LS_EXTRAP.get_or_init(build_hex20_ls_extrap_matrix)
}

fn build_hex8_extrap_matrix() -> [[f64; 8]; 8] {
    let pts = Rule::Hex(2).points();
    let mut a = [[0.0_f64; 8]; 8];
    let mut inv = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        inv[i][i] = 1.0;
        let s = hex8(pts[i].xi);
        a[i].copy_from_slice(&s.n[..8]);
    }

    for k in 0..8 {
        let mut pivot = k;
        let mut max_val = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > max_val {
                max_val = row[k].abs();
                pivot = i;
            }
        }
        if pivot != k {
            a.swap(k, pivot);
            inv.swap(k, pivot);
        }
        let diag = a[k][k];
        if diag.abs() > 1e-20 {
            for j in 0..8 {
                a[k][j] /= diag;
                inv[k][j] /= diag;
            }
            for i in 0..8 {
                if i == k {
                    continue;
                }
                let factor = a[i][k];
                for j in 0..8 {
                    a[i][j] -= factor * a[k][j];
                    inv[i][j] -= factor * inv[k][j];
                }
            }
        }
    }
    inv
}

fn build_hex20_ls_extrap_matrix() -> [[f64; 27]; 20] {
    let pts = Rule::Hex(3).points();
    let mut a = [[0.0_f64; 20]; 27];
    for (g, pt) in pts.iter().enumerate() {
        let s = hex20(pt.xi);
        a[g].copy_from_slice(&s.n[..20]);
    }

    let mut ata = Matrix::zeros(20);
    for i in 0..20 {
        for j in 0..20 {
            let mut sum = 0.0_f64;
            for row in &a {
                sum += row[i] * row[j];
            }
            ata.data[i * 20 + j] = sum;
        }
    }

    let mut out = [[0.0_f64; 27]; 20];
    if let Ok(chol) = Cholesky::new(&ata) {
        for (g, row) in a.iter().enumerate() {
            let mut rhs = row.to_vec();
            chol.solve(&mut rhs);
            for n in 0..20 {
                out[n][g] = rhs[n];
            }
        }
    }
    out
}

/// Extrapolate a scalar Gauss-point field to nodes and uniformly average over `halo_elements`.
pub fn extrapolate_scalar_halo(
    ctx: &FractureContext,
    halo_elements: &[u32],
    gp_scalar: impl Fn(u32, usize) -> Result<f64>,
) -> Result<BTreeMap<u32, f64>> {
    let mut accum: BTreeMap<u32, (f64, u32)> = BTreeMap::new();

    for &elem_label in halo_elements {
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("halo missing element {elem_label}")))?;
        let n_gp = entry.expected_gp_count()?;
        let mut vals = Vec::with_capacity(n_gp);
        for g in 0..n_gp {
            vals.push(gp_scalar(elem_label, g)?);
        }
        let nodal = extrapolate_scalar_element(entry.kind, entry.rule, &vals)?;
        for (&node_label, val) in entry.nodes.iter().zip(nodal) {
            let slot = accum.entry(node_label).or_insert((0.0, 0));
            slot.0 += val;
            slot.1 = slot.1.saturating_add(1);
        }
    }

    Ok(accum.into_iter().map(|(n, (sum, cnt))| (n, sum / f64::from(cnt))).collect())
}

/// Extrapolate a canonical Voigt6 Gauss-point field to nodes and uniformly average over `halo_elements`.
pub fn extrapolate_voigt6_halo(
    ctx: &FractureContext,
    halo_elements: &[u32],
    gp_tensor: impl Fn(u32, usize) -> Result<[f64; 6]>,
) -> Result<BTreeMap<u32, [f64; 6]>> {
    let mut accum: BTreeMap<u32, ([f64; 6], u32)> = BTreeMap::new();

    for &elem_label in halo_elements {
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("halo missing element {elem_label}")))?;
        let n_gp = entry.expected_gp_count()?;
        let mut vals = Vec::with_capacity(n_gp);
        for g in 0..n_gp {
            vals.push(gp_tensor(elem_label, g)?);
        }
        let mut nodal = vec![[0.0_f64; 6]; entry.nodes.len()];
        for comp in 0..6 {
            let comp_gp: Vec<f64> = vals.iter().map(|v| v[comp]).collect();
            let comp_nodal = extrapolate_scalar_element(entry.kind, entry.rule, &comp_gp)?;
            for (n_idx, val) in comp_nodal.into_iter().enumerate() {
                nodal[n_idx][comp] = val;
            }
        }
        for (&node_label, val) in entry.nodes.iter().zip(nodal) {
            let slot = accum.entry(node_label).or_insert(([0.0; 6], 0));
            for (dst, src) in slot.0.iter_mut().zip(val.iter()) {
                *dst += *src;
            }
            slot.1 = slot.1.saturating_add(1);
        }
    }

    Ok(accum
        .into_iter()
        .map(|(n, (mut sum, cnt))| {
            let inv = 1.0 / f64::from(cnt);
            for s in &mut sum {
                *s *= inv;
            }
            (n, sum)
        })
        .collect())
}

fn extrapolate_scalar_element(kind: ElementKind, rule: Rule, gp_vals: &[f64]) -> Result<Vec<f64>> {
    match (kind, rule) {
        (ElementKind::Hex8, Rule::Hex(2)) => {
            let m = hex8_extrap_matrix();
            let mut out = vec![0.0_f64; 8];
            for i in 0..8 {
                let mut s = 0.0_f64;
                for g in 0..8 {
                    s += m[i][g] * gp_vals[g];
                }
                out[i] = s;
            }
            Ok(out)
        }
        (ElementKind::Hex20, Rule::Hex(3)) => {
            let m = hex20_ls_extrap_matrix();
            let mut out = vec![0.0_f64; 20];
            for i in 0..20 {
                let mut s = 0.0_f64;
                for g in 0..27 {
                    s += m[i][g] * gp_vals[g];
                }
                out[i] = s;
            }
            Ok(out)
        }
        (ElementKind::Hex20, Rule::Hex(2)) => {
            let m = hex8_extrap_matrix();
            let mut out = vec![0.0_f64; 20];
            for i in 0..8 {
                let mut s = 0.0_f64;
                for g in 0..8 {
                    s += m[i][g] * gp_vals[g];
                }
                out[i] = s;
            }
            for edge in ElementKind::Hex20.edges() {
                if let [a, b, mid] = **edge {
                    out[mid] = 0.5 * (out[a] + out[b]);
                }
            }
            Ok(out)
        }
        _ => Err(FractureError::InvalidInput(format!("unsupported element/rule {kind:?}/{rule:?} in extrapolation"))),
    }
}

/// Evaluate `∂f/∂X_1` at each Gauss point of `elem_label` in `triad`'s local frame.
pub fn eval_element_scalar_dx1(ctx: &FractureContext, elem_label: u32, triad: &LocalTriad, nodal_vals: &BTreeMap<u32, f64>) -> Result<Vec<f64>> {
    let entry = ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("missing element {elem_label}")))?;
    let mut xyz_local = Vec::with_capacity(entry.nodes.len());
    let mut vals = Vec::with_capacity(entry.nodes.len());
    for &n in &entry.nodes {
        xyz_local.push(triad.point_to_local(ctx.node_coords(n)?));
        vals.push(nodal_vals.get(&n).copied().ok_or_else(|| FractureError::InvalidInput(format!("missing nodal value for node {n}")))?);
    }

    let pts = entry.rule.points();
    let mut out = Vec::with_capacity(pts.len());
    for pt in pts {
        let shape = match entry.kind {
            ElementKind::Hex8 => hex8(pt.xi),
            ElementKind::Hex20 => hex20(pt.xi),
            other => {
                return Err(FractureError::InvalidInput(format!("unsupported element kind {other:?}")));
            }
        };
        let mut jac = [[0.0_f64; 3]; 3];
        for (a, &dn) in shape.derivatives().iter().enumerate() {
            for k in 0..3 {
                for m in 0..3 {
                    jac[k][m] += xyz_local[a][k] * dn[m];
                }
            }
        }
        let Some((jac_inv, det_j)) = inverse3(&jac) else {
            return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!("singular Jacobian in element {elem_label}"))));
        };
        if !det_j.is_finite() || det_j <= 0.0 || jac_inv.iter().flatten().any(|v| !v.is_finite()) {
            return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!(
                "non-positive or non-finite det(J)={det_j:.3e} in element {elem_label}"
            ))));
        }
        let mut df_dx1 = 0.0_f64;
        for (a, &dn) in shape.derivatives().iter().enumerate() {
            let dn_dx1 = dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0];
            df_dx1 += dn_dx1 * vals[a];
        }
        out.push(df_dx1);
    }
    Ok(out)
}

/// Evaluate `∂f/∂X_1` for a canonical Voigt6 nodal field at each Gauss point of `elem_label`.
pub fn eval_element_voigt6_dx1(
    ctx: &FractureContext,
    elem_label: u32,
    triad: &LocalTriad,
    nodal_vals: &BTreeMap<u32, [f64; 6]>,
) -> Result<Vec<[f64; 6]>> {
    let entry = ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("missing element {elem_label}")))?;
    let mut out = vec![[0.0_f64; 6]; entry.expected_gp_count()?];
    for comp in 0..6 {
        let mut scalar_map = BTreeMap::new();
        for &n in &entry.nodes {
            let v = nodal_vals.get(&n).ok_or_else(|| FractureError::InvalidInput(format!("missing nodal Voigt6 for node {n}")))?;
            scalar_map.insert(n, v[comp]);
        }
        let df = eval_element_scalar_dx1(ctx, elem_label, triad, &scalar_map)?;
        for (g, val) in df.into_iter().enumerate() {
            out[g][comp] = val;
        }
    }
    Ok(out)
}

/// Convert Cauchy stress `sigma` in canonical Voigt6 `(xx, yy, zz, xy, xz, yz)` order
/// into isotropic small-strain engineering elastic strain `(xx, yy, zz, xy, xz, yz)`.
pub fn isotropic_elastic_strain_voigt6(sigma: [f64; 6], young: f64, poisson: f64) -> [f64; 6] {
    let inv_e = 1.0 / young;
    let shear_coeff = 2.0 * (1.0 + poisson) * inv_e;
    [
        (sigma[0] - poisson * (sigma[1] + sigma[2])) * inv_e,
        (sigma[1] - poisson * (sigma[0] + sigma[2])) * inv_e,
        (sigma[2] - poisson * (sigma[0] + sigma[1])) * inv_e,
        shear_coeff * sigma[3],
        shear_coeff * sigma[4],
        shear_coeff * sigma[5],
    ]
}

/// Extrapolate small-strain total engineering strain `ε = sym(∇u)` in canonical
/// Voigt6 `(xx, yy, zz, xy, xz, yz)` order to nodes and uniformly average over `halo_elements`.
pub fn extrapolate_small_strain_halo(ctx: &FractureContext, cache: &DomainSubsetCache, halo_elements: &[u32]) -> Result<BTreeMap<u32, [f64; 6]>> {
    extrapolate_small_strain_halo_mapped(ctx, cache, halo_elements, |_, _, eps_tot| Ok(eps_tot))
}

/// Recover and extrapolate the effective incompatible initial eigenstrain
/// `ε^{init,eff} = ε^{tot} - ε^{th} - C^{-1} σ` in canonical engineering Voigt6
/// `(xx, yy, zz, xy, xz, yz)` order for small-strain, linear-elastic models with
/// Step-0 `InitialFields::stress`.
pub fn extrapolate_effective_initial_eigenstrain_halo(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    halo_elements: &[u32],
    young: f64,
    poisson: f64,
) -> Result<BTreeMap<u32, [f64; 6]>> {
    extrapolate_small_strain_halo_mapped(ctx, cache, halo_elements, |elem_label, g, eps_tot| {
        let gp = cache
            .gauss_points(elem_label)
            .and_then(|pts| pts.get(g))
            .ok_or_else(|| FractureError::InvalidInput(format!("cache missing Gauss point {g} for element {elem_label}")))?;
        let eps_el = isotropic_elastic_strain_voigt6(gp.sigma, young, poisson);
        Ok([0, 1, 2, 3, 4, 5].map(|c| eps_tot[c] - gp.eps_thermal[c] - eps_el[c]))
    })
}

fn extrapolate_small_strain_halo_mapped(
    ctx: &FractureContext,
    cache: &DomainSubsetCache,
    halo_elements: &[u32],
    mut map_gp: impl FnMut(u32, usize, [f64; 6]) -> Result<[f64; 6]>,
) -> Result<BTreeMap<u32, [f64; 6]>> {
    let mut accum: BTreeMap<u32, ([f64; 6], u32)> = BTreeMap::new();

    for &elem_label in halo_elements {
        let entry = ctx.elements.get(&elem_label).ok_or_else(|| FractureError::InvalidInput(format!("halo missing element {elem_label}")))?;
        let n_nodes = entry.nodes.len();
        let mut xyz = Vec::with_capacity(n_nodes);
        let mut u = Vec::with_capacity(n_nodes);
        for &n in &entry.nodes {
            xyz.push(ctx.node_coords(n)?);
            u.push(cache.displacement(n).ok_or_else(|| FractureError::InvalidInput(format!("cache missing displacement for node {n}")))?);
        }

        let pts = entry.rule.points();
        let mut gp_strains = Vec::with_capacity(pts.len());
        for (g, pt) in pts.iter().enumerate() {
            let shape = match entry.kind {
                ElementKind::Hex8 => hex8(pt.xi),
                ElementKind::Hex20 => hex20(pt.xi),
                other => {
                    return Err(FractureError::InvalidInput(format!("unsupported element kind {other:?}")));
                }
            };
            let mut jac = [[0.0_f64; 3]; 3];
            for (a, &dn) in shape.derivatives().iter().enumerate() {
                for k in 0..3 {
                    for m in 0..3 {
                        jac[k][m] += (xyz[a][k] - xyz[0][k]) * dn[m];
                    }
                }
            }
            let Some((jac_inv, det_j)) = inverse3(&jac) else {
                return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!("singular Jacobian in element {elem_label}"))));
            };
            if !det_j.is_finite() || det_j <= 0.0 || jac_inv.iter().flatten().any(|v| !v.is_finite()) {
                return Err(FractureError::SnapshotError(fem::Error::Degenerate(format!(
                    "non-positive or non-finite det(J)={det_j:.3e} in element {elem_label}"
                ))));
            }

            let mut grad_u = [[0.0_f64; 3]; 3];
            for (a, &dn) in shape.derivatives().iter().enumerate() {
                let dn_dx = [
                    dn[0] * jac_inv[0][0] + dn[1] * jac_inv[1][0] + dn[2] * jac_inv[2][0],
                    dn[0] * jac_inv[0][1] + dn[1] * jac_inv[1][1] + dn[2] * jac_inv[2][1],
                    dn[0] * jac_inv[0][2] + dn[1] * jac_inv[1][2] + dn[2] * jac_inv[2][2],
                ];
                for i in 0..3 {
                    for k in 0..3 {
                        grad_u[i][k] += (u[a][i] - u[0][i]) * dn_dx[k];
                    }
                }
            }
            let eps_tot =
                [grad_u[0][0], grad_u[1][1], grad_u[2][2], grad_u[0][1] + grad_u[1][0], grad_u[0][2] + grad_u[2][0], grad_u[1][2] + grad_u[2][1]];
            gp_strains.push(map_gp(elem_label, g, eps_tot)?);
        }

        let mut nodal = vec![[0.0_f64; 6]; n_nodes];
        for comp in 0..6 {
            let comp_gp: Vec<f64> = gp_strains.iter().map(|v| v[comp]).collect();
            let comp_nodal = extrapolate_scalar_element(entry.kind, entry.rule, &comp_gp)?;
            for (n_idx, val) in comp_nodal.into_iter().enumerate() {
                nodal[n_idx][comp] = val;
            }
        }
        for (&node_label, val) in entry.nodes.iter().zip(nodal) {
            let slot = accum.entry(node_label).or_insert(([0.0; 6], 0));
            for (dst, src) in slot.0.iter_mut().zip(val.iter()) {
                *dst += *src;
            }
            slot.1 = slot.1.saturating_add(1);
        }
    }

    Ok(accum
        .into_iter()
        .map(|(n, (mut sum, cnt))| {
            let inv = 1.0 / f64::from(cnt);
            for s in &mut sum {
                *s *= inv;
            }
            (n, sum)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex8_and_hex20_extrapolation_matrices_invert_shape_evals() {
        let m8 = hex8_extrap_matrix();
        let pts8 = Rule::Hex(2).points();
        for (i, row) in m8.iter().enumerate() {
            for j in 0..8 {
                let mut s = 0.0_f64;
                for (g, pt) in pts8.iter().enumerate() {
                    s += row[g] * hex8(pt.xi).n[j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((s - expected).abs() < 1e-13);
            }
        }

        let m20 = hex20_ls_extrap_matrix();
        let pts27 = Rule::Hex(3).points();
        for (i, row) in m20.iter().enumerate() {
            for j in 0..20 {
                let mut s = 0.0_f64;
                for (g, pt) in pts27.iter().enumerate() {
                    s += row[g] * hex20(pt.xi).n[j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((s - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn extrap_rejects_nan_jacobian() -> Result<()> {
        use crate::snapshot::analytical::AnalyticalSnapshot;
        use crate::snapshot::context::ElementEntry;
        use fem::snapshot::GaussPointData;

        let mut ctx = FractureContext::default();
        for (idx, xyz) in [
            [f64::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
        .into_iter()
        .enumerate()
        {
            ctx.nodes.insert((idx + 1) as u32, xyz);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex8, nodes: (1..=8).collect(), rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 });
        let triad = LocalTriad::from_normal_and_tangent([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;
        let nodal: BTreeMap<u32, f64> = (1..=8).map(|n| (n, 1.0)).collect();
        assert!(matches!(eval_element_scalar_dx1(&ctx, 1, &triad, &nodal), Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));

        let mut snap = AnalyticalSnapshot::new(1.0, 1);
        snap.insert_element(
            1,
            vec![
                GaussPointData {
                    xyz_ref: [0.0; 3],
                    f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    sigma: [0.0; 6],
                    w_elastic_0: 0.0,
                    w_plastic_0: 0.0,
                    plastic_strain: 0.0,
                    eps_thermal: [0.0; 6],
                    eps_initial: [0.0; 6],
                };
                8
            ],
        );
        for n in 1..=8 {
            snap.insert_node_displacement(n, [0.0; 3]);
        }
        let cache = DomainSubsetCache::populate(&ctx, &[1], &snap)?;
        assert!(matches!(extrapolate_small_strain_halo(&ctx, &cache, &[1]), Err(FractureError::SnapshotError(fem::Error::Degenerate(_)))));
        Ok(())
    }

    #[test]
    fn extrap_small_strain_invariant_under_large_rigid_translation() -> Result<()> {
        use crate::snapshot::analytical::AnalyticalSnapshot;
        use crate::snapshot::context::ElementEntry;
        use fem::snapshot::GaussPointData;

        let coords =
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        let dummy_gp = vec![
            GaussPointData {
                xyz_ref: [0.0; 3],
                f: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sigma: [0.0; 6],
                w_elastic_0: 0.0,
                w_plastic_0: 0.0,
                plastic_strain: 0.0,
                eps_thermal: [0.0; 6],
                eps_initial: [0.0; 6],
            };
            8
        ];
        let mut ctx = FractureContext::default();
        for (idx, xyz) in coords.into_iter().enumerate() {
            ctx.nodes.insert((idx + 1) as u32, xyz);
        }
        ctx.elements
            .insert(1, ElementEntry { kind: ElementKind::Hex8, nodes: (1..=8).collect(), rule: Rule::Hex(2), young: 200_000.0, poisson: 0.3 });

        // 1. Pure rigid-body translation at extreme magnitude produces exact zero strain.
        let mut snap_zero = AnalyticalSnapshot::new(1.0, 1);
        let u_huge = [1.0e12_f64, -2.5e12_f64, 5.0e11_f64];
        for idx in 0..8 {
            snap_zero.insert_node_displacement((idx + 1) as u32, u_huge);
        }
        snap_zero.insert_element(1, dummy_gp.clone());
        let cache_zero = DomainSubsetCache::populate(&ctx, &[1], &snap_zero)?;
        let nodal_zero = extrapolate_small_strain_halo(&ctx, &cache_zero, &[1])?;
        assert_eq!(nodal_zero.len(), 8);
        for (&node_id, eps) in &nodal_zero {
            for (c, &got) in eps.iter().enumerate() {
                assert_eq!(got, 0.0, "node {node_id} comp {c}: got={got:.16e}, expected=0.0");
            }
        }

        // 2. Linear strain + rigid-body translation u0 recovers expected_eps within 1e-13.
        let u0 = [1.0e2_f64, -5.0e1_f64, 2.5e1_f64];
        let expected_eps = [1.0e-4, 2.0e-4, 3.0e-4, 4.0e-4, 5.0e-4, 6.0e-4];
        let mut snap = AnalyticalSnapshot::new(1.0, 1);
        for (idx, [x, y, z]) in coords.into_iter().enumerate() {
            let u_lin = [1.0e-4 * x + 2.0e-4 * y + 2.5e-4 * z, 2.0e-4 * x + 2.0e-4 * y + 3.0e-4 * z, 2.5e-4 * x + 3.0e-4 * y + 3.0e-4 * z];
            snap.insert_node_displacement((idx + 1) as u32, [u_lin[0] + u0[0], u_lin[1] + u0[1], u_lin[2] + u0[2]]);
        }
        snap.insert_element(1, dummy_gp);

        let cache = DomainSubsetCache::populate(&ctx, &[1], &snap)?;
        let nodal = extrapolate_small_strain_halo(&ctx, &cache, &[1])?;
        assert_eq!(nodal.len(), 8);
        for (&node_id, eps) in &nodal {
            for (c, (&got, &exp)) in eps.iter().zip(expected_eps.iter()).enumerate() {
                assert!((got - exp).abs() < 1.0e-13, "node {node_id} comp {c}: got={got:.16e}, expected={exp:.16e}");
            }
        }
        Ok(())
    }
}
