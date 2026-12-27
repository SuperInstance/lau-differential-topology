//! Euler characteristic: Poincaré–Hopf index sums, closed forms for
//! standard surfaces, cell counts, Morse counts, and a Gauss–Bonnet check.

use crate::agent_dynamics::numerical_jacobian;
use crate::vector_field::VectorField;
use nalgebra::{DMatrix, DVector};

/// Index of a **non-degenerate** isolated zero: `sign det J` (exact zero
/// test). For a degenerate zero (`det J = 0`) the true index can be any
/// integer; this returns 0, which is then wrong in general. Non-square →
/// 0.
pub fn index_of_zero(jacobian: &DMatrix<f64>) -> i32 {
    if jacobian.nrows() != jacobian.ncols() {
        return 0;
    }
    let det = jacobian.determinant();
    if det > 0.0 {
        1
    } else if det < 0.0 {
        -1
    } else {
        0
    }
}

/// `Σ index_of_zero(J_p)` over the Jacobians at the zeros (Poincaré–Hopf:
/// equals `χ(M)` when the list is every zero of a field on a closed `M`,
/// each non-degenerate). The empty list gives 0.
pub fn euler_characteristic_poincare_hopf(jacobians_at_zeros: &[DMatrix<f64>]) -> i32 {
    jacobians_at_zeros.iter().map(index_of_zero).sum()
}

/// `χ(Sⁿ) = 1 + (−1)ⁿ`: 2 for even `n` (including `S⁰`), 0 for odd.
pub fn euler_characteristic_sphere(n: usize) -> i32 {
    if n & 1 == 0 {
        2
    } else {
        0
    }
}

/// `χ(T²) = 0`.
pub fn euler_characteristic_torus() -> i32 {
    0
}

/// `χ(RP²) = 1`.
pub fn euler_characteristic_projective_plane() -> i32 {
    1
}

/// `χ(Klein bottle) = 0`.
pub fn euler_characteristic_klein_bottle() -> i32 {
    0
}

/// `χ = 2 − 2g` for the closed orientable surface of genus `g`.
///
/// # Panics
/// On `i32` overflow (debug builds) for `g > 2³⁰`.
pub fn euler_characteristic_surface_genus(g: usize) -> i32 {
    2 - 2 * (g as i32)
}

/// `V − E + F`.
pub fn euler_characteristic_from_triangulation(
    num_vertices: usize,
    num_edges: usize,
    num_faces: usize,
) -> i32 {
    num_vertices as i32 - num_edges as i32 + num_faces as i32
}

/// `Σ_k (−1)ᵏ n_k` for a CW complex with `cell_counts[k]` k-cells.
pub fn euler_characteristic_cw(cell_counts: &[usize]) -> i32 {
    alternating_sum(cell_counts)
}

fn alternating_sum(counts: &[usize]) -> i32 {
    counts
        .iter()
        .enumerate()
        .map(|(k, &count)| {
            if k % 2 == 0 {
                count as i32
            } else {
                -(count as i32)
            }
        })
        .sum()
}

/// Returns its argument. (For a closed oriented manifold `∫ e(TM) = χ(M)`,
/// so the integral of the Euler class is determined by `χ`; nothing is
/// integrated here.)
pub fn euler_class_integral(euler_characteristic: i32) -> i32 {
    euler_characteristic
}

/// Poincaré–Hopf on `S²` computed from a real field.
///
/// Field: the gradient of the height `h = z` on the unit sphere, written in
/// the orthographic chart over each pole, `(x, y) ↦ (x, y, ±√(1 − x² −
/// y²))`, where `h = ±√(1 − r²)` and the chart gradient is
/// `∓(x, y)/√(1 − r²)`. Its only zeros are the two poles. Each pole's
/// Jacobian is computed by finite differences ([`numerical_jacobian`],
/// `h = 1e-6`), its index by [`index_of_zero`], and the sum compared with
/// [`euler_characteristic_sphere`]`(2) = 2`. (Earlier releases returned
/// `1 + 1 == 2` without evaluating any field.)
pub fn verify_poincare_hopf_sphere() -> bool {
    let chart_gradient = |sign: f64| {
        VectorField::new("grad_height_chart", 2, move |p: &DVector<f64>| {
            let w = (1.0 - p.dot(p)).max(1e-12).sqrt();
            p * (-sign / w)
        })
    };
    let origin = DVector::zeros(2);
    let jacobians: Vec<DMatrix<f64>> = [1.0, -1.0]
        .iter()
        .map(|&s| numerical_jacobian(&chart_gradient(s), &origin, 1e-6))
        .collect();
    euler_characteristic_poincare_hopf(&jacobians) == euler_characteristic_sphere(2)
}

/// Poincaré–Hopf on `T²`: the constant field `∂/∂θ₁` on the flat torus has
/// no zeros, so the index sum is the empty sum 0, which equals
/// `χ(T²) = 0`.
pub fn verify_poincare_hopf_torus() -> bool {
    euler_characteristic_poincare_hopf(&[]) == euler_characteristic_torus()
}

/// `|total_curvature − 2πχ| < tolerance` — Gauss–Bonnet `∫K dA = 2πχ`
/// checked on numbers the caller supplies.
pub fn verify_gauss_bonnet(
    total_curvature: f64,
    euler_characteristic: i32,
    tolerance: f64,
) -> bool {
    (total_curvature - 2.0 * std::f64::consts::PI * euler_characteristic as f64).abs() < tolerance
}

/// Morse: `χ = Σ_k (−1)ᵏ m_k`, `m_k` = number of critical points of index
/// `k` of a Morse function.
pub fn euler_characteristic_morse(critical_point_counts: &[usize]) -> i32 {
    alternating_sum(critical_point_counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_index_positive() {
        let jac = DMatrix::identity(2, 2);
        assert_eq!(index_of_zero(&jac), 1);
    }

    #[test]
    fn test_index_negative() {
        let jac = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, 1.0]);
        assert_eq!(index_of_zero(&jac), -1);
    }

    #[test]
    fn test_euler_characteristic_sphere() {
        assert_eq!(euler_characteristic_sphere(0), 2); // S⁰ = {±1}
        assert_eq!(euler_characteristic_sphere(1), 0); // S¹
        assert_eq!(euler_characteristic_sphere(2), 2); // S²
        assert_eq!(euler_characteristic_sphere(3), 0); // S³
        assert_eq!(euler_characteristic_sphere(4), 2); // S⁴
    }

    #[test]
    fn test_euler_characteristic_torus() {
        assert_eq!(euler_characteristic_torus(), 0);
    }

    #[test]
    fn test_euler_characteristic_genus() {
        assert_eq!(euler_characteristic_surface_genus(0), 2); // sphere
        assert_eq!(euler_characteristic_surface_genus(1), 0); // torus
        assert_eq!(euler_characteristic_surface_genus(2), -2); // double torus
    }

    #[test]
    fn test_euler_from_triangulation_tetrahedron() {
        // Tetrahedron: 4 vertices, 6 edges, 4 faces → χ = 2 (homeomorphic to S²)
        let chi = euler_characteristic_from_triangulation(4, 6, 4);
        assert_eq!(chi, 2);
    }

    #[test]
    fn test_euler_from_triangulation_cube() {
        // Cube surface: 8 vertices, 12 edges, 6 faces → χ = 2 (homeomorphic to S²)
        let chi = euler_characteristic_from_triangulation(8, 12, 6);
        assert_eq!(chi, 2);
    }

    #[test]
    fn test_poincare_hopf_sphere() {
        assert!(verify_poincare_hopf_sphere());
    }

    #[test]
    fn test_poincare_hopf_torus() {
        assert!(verify_poincare_hopf_torus());
    }

    #[test]
    fn test_gauss_bonnet_sphere() {
        // For S² with radius 1: K = 1, ∫ K dA = 4π
        assert!(verify_gauss_bonnet(4.0 * std::f64::consts::PI, 2, 1e-10));
    }

    #[test]
    fn test_gauss_bonnet_torus() {
        // For T²: ∫ K dA = 0
        assert!(verify_gauss_bonnet(0.0, 0, 1e-10));
    }

    #[test]
    fn test_euler_cw() {
        // S² as CW: 1 vertex, 0 edges, 1 face → χ = 2? No...
        // Standard: 0-cell, 0-cell, 2-cell: 1+0+1? Not quite.
        // Better: 1 vertex, 1 edge, 2 faces for a triangulation-like CW
        // Actually for S² CW: 1 vertex (0-cell), 1 edge (1-cell), 2 faces (2-cells) → 1-1+2=2
        assert_eq!(euler_characteristic_cw(&[1, 1, 2]), 2);
    }

    #[test]
    fn test_euler_morse_sphere() {
        // Height function on S²: 1 minimum (index 0), 1 maximum (index 2)
        // χ = 1 - 0 + 1 = 2
        assert_eq!(euler_characteristic_morse(&[1, 0, 1]), 2);
    }

    #[test]
    fn test_euler_morse_torus() {
        // Height function on T² standing upright: 1 min, 2 saddles, 1 max
        // χ = 1 - 2 + 1 = 0
        assert_eq!(euler_characteristic_morse(&[1, 2, 1]), 0);
    }

    #[test]
    fn test_euler_class_integral() {
        assert_eq!(euler_class_integral(2), 2);
        assert_eq!(euler_class_integral(0), 0);
    }

    #[test]
    fn test_projective_plane() {
        assert_eq!(euler_characteristic_projective_plane(), 1);
    }

    #[test]
    fn test_klein_bottle() {
        assert_eq!(euler_characteristic_klein_bottle(), 0);
    }
}
