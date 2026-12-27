//! Transversality as a rank test on tangent-space bases, dimension
//! counting, a gradient-descent intersection search, and signed
//! intersection counts.

use nalgebra::{DMatrix, DVector};

/// `true` iff the columns of `tangent_space_1` and `tangent_space_2`
/// together span `R^ambient_dim`, i.e. `T_pN₁ + T_pN₂ = T_pM`, with
/// numerical rank counted as singular values `> tolerance`.
///
/// Only the span condition is tested; that `p` lies on both submanifolds is
/// the caller's responsibility.
///
/// # Panics
/// If either basis has fewer than `ambient_dim` rows.
pub fn is_transverse_intersection(
    ambient_dim: usize,
    tangent_space_1: &DMatrix<f64>,
    tangent_space_2: &DMatrix<f64>,
    tolerance: f64,
) -> bool {
    let combined = hstack(ambient_dim, tangent_space_1, tangent_space_2);
    matrix_rank(&combined, tolerance) == ambient_dim
}

fn hstack(rows: usize, a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    let (ca, cb) = (a.ncols(), b.ncols());
    DMatrix::from_fn(rows, ca + cb, |r, c| {
        if c < ca {
            a[(r, c)]
        } else {
            b[(r, c - ca)]
        }
    })
}

/// Numerical rank: number of singular values `> tolerance`.
fn matrix_rank(m: &DMatrix<f64>, tolerance: f64) -> usize {
    if m.nrows() == 0 || m.ncols() == 0 {
        return 0;
    }
    m.clone()
        .svd(false, false)
        .singular_values
        .iter()
        .filter(|s| **s > tolerance)
        .count()
}

/// `dim N₁ + dim N₂ − dim M`, the dimension of a transverse intersection.
/// Negative means a transverse intersection must be empty.
pub fn transverse_intersection_dimension(dim_n1: usize, dim_n2: usize, dim_m: usize) -> i32 {
    (dim_n1 as i32 + dim_n2 as i32) - dim_m as i32
}

/// `true` iff `Im(df_x) + T_{f(x)}S = T_{f(x)}N` (rank test as in
/// [`is_transverse_intersection`]); `df` is `dim_N × dim_M`, `tangent_s`
/// is `dim_N × dim_S`.
///
/// # Panics
/// If either matrix has fewer than `dim_n` rows.
pub fn is_map_transverse_to_submanifold(
    df: &DMatrix<f64>,
    tangent_s: &DMatrix<f64>,
    dim_n: usize,
    tolerance: f64,
) -> bool {
    let combined = hstack(dim_n, df, tangent_s);
    matrix_rank(&combined, tolerance) == dim_n
}

/// Search for `(x, y)` with `f1(x) = f2(y)` from each initial guess.
///
/// Method: **fixed-step gradient descent** (step 0.1) on `‖f1(x) − f2(y)‖`
/// with central-difference gradients (`ε = 1e-5`) — not Newton's method,
/// as earlier documentation said. A guess contributes a result only if
/// `‖f1(x) − f2(y)‖ < tolerance` within `max_iter` steps; non-converging
/// guesses are dropped silently, duplicates are not merged.
pub fn find_intersections(
    f1: &dyn Fn(&DVector<f64>) -> DVector<f64>,
    f2: &dyn Fn(&DVector<f64>) -> DVector<f64>,
    initial_guesses: &[(DVector<f64>, DVector<f64>)],
    tolerance: f64,
    max_iter: usize,
) -> Vec<(DVector<f64>, DVector<f64>)> {
    let mut results = Vec::new();
    let eps = 1e-5;
    let step = 0.1;

    for (x0, y0) in initial_guesses {
        let mut x = x0.clone();
        let mut y = y0.clone();

        for _ in 0..max_iter {
            let diff = f1(&x) - f2(&y);
            if diff.norm() < tolerance {
                results.push((x.clone(), y.clone()));
                break;
            }
            let fy = f2(&y);
            let fx = f1(&x);
            let grad_x = DVector::from_fn(x.len(), |i, _| {
                let mut xp = x.clone();
                xp[i] += eps;
                let mut xm = x.clone();
                xm[i] -= eps;
                ((f1(&xp) - &fy).norm() - (f1(&xm) - &fy).norm()) / (2.0 * eps)
            });
            let grad_y = DVector::from_fn(y.len(), |i, _| {
                let mut yp = y.clone();
                yp[i] += eps;
                let mut ym = y.clone();
                ym[i] -= eps;
                ((&fx - f2(&yp)).norm() - (&fx - f2(&ym)).norm()) / (2.0 * eps)
            });
            x -= &grad_x * step;
            y -= &grad_y * step;
        }
    }

    results
}

/// Signed count `Σ sign` of oriented intersection points.
pub fn intersection_number(intersections: &[IntersectionPoint]) -> i32 {
    intersections.iter().map(|pt| pt.sign).sum()
}

/// An intersection point with its orientation sign.
#[derive(Clone, Debug)]
pub struct IntersectionPoint {
    /// Location.
    pub point: DVector<f64>,
    /// `+1`, `−1` (or 0 if degenerate, see [`orientation_sign`]).
    pub sign: i32,
}

/// Orientation sign of a combined tangent basis relative to a reference
/// ambient basis: `sign(det(combined_basis)) · sign(det(ambient_orientation))`.
///
/// Returns 0 when either matrix is non-square or singular (exact zero
/// determinant), or the two sizes differ. Earlier releases ignored
/// `ambient_orientation`, returned `+1` for non-square input and `−1` for a
/// singular basis.
pub fn orientation_sign(combined_basis: &DMatrix<f64>, ambient_orientation: &DMatrix<f64>) -> i32 {
    let sq = |m: &DMatrix<f64>| m.nrows() == m.ncols();
    if !sq(combined_basis)
        || !sq(ambient_orientation)
        || combined_basis.nrows() != ambient_orientation.nrows()
    {
        return 0;
    }
    let sgn = |d: f64| {
        if d > 0.0 {
            1
        } else if d < 0.0 {
            -1
        } else {
            0
        }
    };
    sgn(combined_basis.determinant()) * sgn(ambient_orientation.determinant())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transverse_intersection_lines_in_r2() {
        // Two lines through origin in R²: y=x and y=-x
        // Tangent spaces: (1,1) and (1,-1)
        let ts1 = DMatrix::from_row_slice(2, 1, &[1.0, 1.0]);
        let ts2 = DMatrix::from_row_slice(2, 1, &[1.0, -1.0]);
        assert!(is_transverse_intersection(2, &ts1, &ts2, 1e-10));
    }

    #[test]
    fn test_non_transverse_parallel_lines() {
        // Two parallel lines in R²: y=0 and y=1, both with tangent (1,0)
        let ts1 = DMatrix::from_row_slice(2, 1, &[1.0, 0.0]);
        let ts2 = DMatrix::from_row_slice(2, 1, &[1.0, 0.0]);
        assert!(!is_transverse_intersection(2, &ts1, &ts2, 1e-10));
    }

    #[test]
    fn test_transverse_intersection_line_plane_in_r3() {
        // A line and a plane in R³
        let line = DMatrix::from_row_slice(3, 1, &[0.0, 0.0, 1.0]);
        let plane = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert!(is_transverse_intersection(3, &line, &plane, 1e-10));
    }

    #[test]
    fn test_transverse_intersection_dimension() {
        // Two 2-surfaces in R³: dim = 2 + 2 - 3 = 1 (curve)
        assert_eq!(transverse_intersection_dimension(2, 2, 3), 1);
        // Two curves in R²: dim = 1 + 1 - 2 = 0 (points)
        assert_eq!(transverse_intersection_dimension(1, 1, 2), 0);
        // Two curves in R³: dim = 1 + 1 - 3 = -1 (generically no intersection)
        assert_eq!(transverse_intersection_dimension(1, 1, 3), -1);
    }

    #[test]
    fn test_map_transverse_to_submanifold() {
        // f: R² -> R³, df = I₃ₓ₂ (embedding)
        // S = plane in R³ with tangent space e₁, e₃
        let df = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let tangent_s = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(is_map_transverse_to_submanifold(&df, &tangent_s, 3, 1e-10));
    }

    #[test]
    fn test_intersection_number() {
        let pts = vec![
            IntersectionPoint {
                point: DVector::from_vec(vec![0.0, 0.0]),
                sign: 1,
            },
            IntersectionPoint {
                point: DVector::from_vec(vec![1.0, 0.0]),
                sign: -1,
            },
            IntersectionPoint {
                point: DVector::from_vec(vec![2.0, 0.0]),
                sign: 1,
            },
        ];
        assert_eq!(intersection_number(&pts), 1);
    }

    #[test]
    fn test_orientation_sign() {
        let basis = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let ambient = DMatrix::identity(2, 2);
        assert_eq!(orientation_sign(&basis, &ambient), 1);

        let flipped = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        assert_eq!(orientation_sign(&flipped, &ambient), -1);
    }
}
