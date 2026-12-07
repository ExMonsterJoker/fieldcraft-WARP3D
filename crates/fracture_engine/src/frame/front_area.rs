//! 1D virtual crack-front advance area `A_q = ∫ q(s) ds` (`difrar.f`).

use crate::frame::front::{CrackFront, FrontOrder};
use crate::snapshot::context::FractureContext;
use crate::{FractureError, Result};

/// Integrate the virtual crack-front advance area `A_q = ∫ q(s) ds` along `front`.
pub fn compute_front_q_area(
    ctx: &FractureContext,
    front: &CrackFront,
    front_q_values: &[f64],
) -> Result<f64> {
    if front_q_values.len() != front.front_nodes.len() {
        return Err(FractureError::InvalidInput(format!(
            "front_q_values length {} does not match front_nodes length {}",
            front_q_values.len(),
            front.front_nodes.len()
        )));
    }

    let n_seg = front.segment_count();
    let mut a_q = 0.0_f64;

    match front.front_order {
        FrontOrder::Linear => {
            for seg in 0..n_seg {
                let idx = front.segment_node_indices(seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
                let dl = fem::frame::norm(fem::frame::sub(p1, p0));
                a_q += dl * 0.5 * (front_q_values[idx[0]] + front_q_values[idx[1]]);
            }
        }
        FrontOrder::Quadratic => {
            let g3 = fem::quadrature::gauss_legendre(3);
            for seg in 0..n_seg {
                let idx = front.segment_node_indices(seg);
                let p0 = ctx.node_coords(front.front_nodes[idx[0]])?;
                let p1 = ctx.node_coords(front.front_nodes[idx[1]])?;
                let p2 = ctx.node_coords(front.front_nodes[idx[2]])?;
                let q0 = front_q_values[idx[0]];
                let q1 = front_q_values[idx[1]];
                let q2 = front_q_values[idx[2]];
                for &(xi, w) in g3 {
                    let xi2 = xi * xi;
                    let sf = [0.5 * (xi2 - xi), 1.0 - xi2, 0.5 * (xi2 + xi)];
                    let dsf = [xi - 0.5, -2.0 * xi, xi + 0.5];
                    let dx = [0, 1, 2].map(|c| dsf[0] * p0[c] + dsf[1] * p1[c] + dsf[2] * p2[c]);
                    let dl = fem::frame::norm(dx);
                    let q_val = sf[0] * q0 + sf[1] * q1 + sf[2] * q2;
                    a_q += q_val * dl * w;
                }
            }
        }
    }

    if !a_q.is_finite() || a_q <= 0.0 {
        return Err(FractureError::DegenerateFront(format!(
            "computed front_q_area A_q = {a_q:.3e} must be positive"
        )));
    }
    Ok(a_q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::front::{DEFAULT_BOX_TOL_RELAT, SymmetryPlane};
    use crate::snapshot::context::ElementEntry;
    use fem::quadrature::Rule;
    use model::ElementKind;

    #[test]
    fn type4_and_partition_of_unity_aq_conservation() -> Result<()> {
        let mut ctx = FractureContext::default();
        for (i, z) in [0.0, 0.5, 1.0, 1.5, 2.0].into_iter().enumerate() {
            ctx.nodes.insert((i + 1) as u32, [0.0, 0.0, z]);
        }
        ctx.elements.insert(
            1,
            ElementEntry {
                kind: ElementKind::Hex8,
                nodes: vec![1, 2, 3, 4, 5, 1, 2, 3],
                rule: Rule::Hex(2),
                young: 200_000.0,
                poisson: 0.3,
            },
        );
        let front = CrackFront::build(
            &ctx,
            vec![1, 2, 3, 4, 5],
            false,
            FrontOrder::Quadratic,
            [0.0, 1.0, 0.0],
            SymmetryPlane::None,
            DEFAULT_BOX_TOL_RELAT,
        )?;
        let aq_t4 = compute_front_q_area(&ctx, &front, &[1.0; 5])?;
        let aq_1 = compute_front_q_area(&ctx, &front, &[1.0, 0.5, 0.0, 0.0, 0.0])?;
        let aq_2 = compute_front_q_area(&ctx, &front, &[0.0, 0.5, 1.0, 0.5, 0.0])?;
        let aq_3 = compute_front_q_area(&ctx, &front, &[0.0, 0.0, 0.0, 0.5, 1.0])?;
        assert!((aq_t4 - 2.0).abs() < 1e-13);
        assert!((aq_t4 - (aq_1 + aq_2 + aq_3)).abs() < 1e-13);
        Ok(())
    }
}
