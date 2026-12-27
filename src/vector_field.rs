//! Vector fields on `Rⁿ` (or a chart): evaluation, a grid scan for zeros,
//! linear classification of equilibria, RK4 integral curves, and
//! finite-difference divergence and curl.

use crate::tangent::TangentVector;
use nalgebra::{DMatrix, DVector};

/// Boxed field closure `x ↦ V(x)` used by [`VectorField`].
pub type FieldFn = Box<dyn Fn(&DVector<f64>) -> DVector<f64>>;

/// A vector field `V: Rⁿ → Rⁿ` given as a closure.
pub struct VectorField {
    /// `n`. The closure is expected to return vectors of this length; this
    /// is not checked.
    pub dimension: usize,
    /// The field.
    pub f: FieldFn,
    /// Label.
    pub name: String,
}

impl VectorField {
    /// Wrap a closure as an `n`-dimensional field.
    pub fn new(
        name: &str,
        dimension: usize,
        f: impl Fn(&DVector<f64>) -> DVector<f64> + 'static,
    ) -> Self {
        Self {
            dimension,
            f: Box::new(f),
            name: name.to_string(),
        }
    }

    /// `V(p)` as a tangent vector at `p`.
    ///
    /// # Panics
    /// If the closure returns a vector of length `≠ p.len()`.
    pub fn evaluate(&self, p: &DVector<f64>) -> TangentVector {
        TangentVector::new(p.clone(), (self.f)(p))
    }

    /// Heuristic zero scan, not a root finder.
    ///
    /// Evaluates `V` at the `resolution^n` cell midpoints of the box
    /// `bounds` (plus the origin, if it lies inside the closed box) and
    /// keeps points with `|V| < 0.1`, dropping any within distance `0.2` of
    /// one already kept. Points are not refined. It misses zeros where `|V|`
    /// exceeds 0.1 at every nearby midpoint and reports near-zeros that are
    /// not zeros. Cost: `resolution^n` evaluations and memory.
    ///
    /// # Panics
    /// If `bounds.len() != self.dimension`.
    pub fn find_equilibria_grid(
        &self,
        bounds: &[(f64, f64)],
        resolution: usize,
    ) -> Vec<DVector<f64>> {
        assert_eq!(bounds.len(), self.dimension);
        let threshold = 0.1;

        let mut grid_points = vec![DVector::zeros(self.dimension)];
        for (dim, &(lo, hi)) in bounds.iter().enumerate() {
            let step = (hi - lo) / resolution as f64;
            let mut new_points = Vec::new();
            for pt in &grid_points {
                for i in 0..resolution {
                    let mut new_pt = pt.clone();
                    new_pt[dim] = lo + step * (i as f64 + 0.5);
                    new_points.push(new_pt);
                }
            }
            grid_points = new_points;
        }

        // The origin is checked as well, but only when it is inside the box
        // (earlier releases added it unconditionally).
        let origin_inside = bounds
            .iter()
            .all(|&(lo, hi)| lo.min(hi) <= 0.0 && 0.0 <= lo.max(hi));
        if origin_inside {
            grid_points.push(DVector::zeros(self.dimension));
        }

        let mut found: Vec<DVector<f64>> = Vec::new();
        for pt in grid_points {
            let val = (self.f)(&pt);
            if val.norm() < threshold {
                let is_dup = found.iter().any(|f| (f - &pt).norm() < 0.2);
                if !is_dup {
                    found.push(pt);
                }
            }
        }
        found
    }
}

/// Linear (Hartman–Grobman style) classification of an equilibrium.
#[derive(Debug, Clone, PartialEq)]
pub enum EquilibriumType {
    /// Every eigenvalue has real part `< −1e-10` (sink: node or spiral).
    Stable,
    /// Every eigenvalue has real part `> 1e-10` (source: node or spiral).
    Unstable,
    /// At least one eigenvalue with real part `< −1e-10` and one `> 1e-10`.
    Saddle,
    /// Every eigenvalue purely imaginary and nonzero (`|Re| ≤ 1e-10`,
    /// `|Im| > 1e-10`). A *linear* centre; the nonlinear flow may still
    /// spiral.
    Center,
    /// Anything else: a zero eigenvalue with no opposite-sign pair,
    /// a non-square or non-finite Jacobian.
    Degenerate,
}

/// Classify an equilibrium from the Jacobian `J = DV(p)` using the real
/// parts of its **complex** eigenvalues (Schur decomposition).
///
/// Earlier releases called `symmetric_eigen`, which reads only the lower
/// triangle and is wrong for non-symmetric `J`: the rotation `(−y, x)` was
/// reported as a saddle and the stable spiral `[[−1,−2],[2,−1]]` as a
/// saddle. Never panics; non-square or non-finite input is `Degenerate`.
/// O(n³).
pub fn classify_equilibrium(jacobian: &DMatrix<f64>) -> EquilibriumType {
    let n = jacobian.nrows();
    if n != jacobian.ncols() || n == 0 || jacobian.iter().any(|x| !x.is_finite()) {
        return EquilibriumType::Degenerate;
    }
    let tol = 1e-10;
    let eig = jacobian.complex_eigenvalues();

    let has_negative = eig.iter().any(|z| z.re < -tol);
    let has_positive = eig.iter().any(|z| z.re > tol);
    let all_negative = eig.iter().all(|z| z.re < -tol);
    let all_positive = eig.iter().all(|z| z.re > tol);

    if all_negative {
        EquilibriumType::Stable
    } else if all_positive {
        EquilibriumType::Unstable
    } else if has_negative && has_positive {
        EquilibriumType::Saddle
    } else if eig.iter().all(|z| z.re.abs() <= tol && z.im.abs() > tol) {
        EquilibriumType::Center
    } else {
        EquilibriumType::Degenerate
    }
}

/// Classical fixed-step RK4 from `start`; returns `steps + 1` points
/// (start included). Global error O(dt⁴) for smooth `V`. Negative `dt`
/// integrates backward.
pub fn integral_curve(
    vf: &VectorField,
    start: &DVector<f64>,
    dt: f64,
    steps: usize,
) -> Vec<DVector<f64>> {
    let mut curve = Vec::with_capacity(steps + 1);
    let mut current = start.clone();
    curve.push(current.clone());

    for _ in 0..steps {
        let k1 = (vf.f)(&current);
        let p2 = &current + &k1 * (dt / 2.0);
        let k2 = (vf.f)(&p2);
        let p3 = &current + &k2 * (dt / 2.0);
        let k3 = (vf.f)(&p3);
        let p4 = &current + &k3 * dt;
        let k4 = (vf.f)(&p4);
        current = &current + (&k1 + &k2 * 2.0 + &k3 * 2.0 + &k4) * (dt / 6.0);
        curve.push(current.clone());
    }
    curve
}

/// `div V(p) = Σ ∂V_i/∂x_i` by central differences with step `h`
/// (error O(h²); round-off grows as `h → 0`, `h ≈ 1e-5` is typical).
pub fn divergence(vf: &VectorField, p: &DVector<f64>, h: f64) -> f64 {
    let mut div = 0.0;
    for i in 0..vf.dimension {
        let mut p_plus = p.clone();
        let mut p_minus = p.clone();
        p_plus[i] += h;
        p_minus[i] -= h;
        let f_plus = (vf.f)(&p_plus);
        let f_minus = (vf.f)(&p_minus);
        div += (f_plus[i] - f_minus[i]) / (2.0 * h);
    }
    div
}

/// Scalar curl `∂V₂/∂x − ∂V₁/∂y` of a planar field by central differences.
///
/// # Panics
/// If `vf.dimension != 2`.
pub fn curl_2d(vf: &VectorField, p: &DVector<f64>, h: f64) -> f64 {
    assert_eq!(vf.dimension, 2);
    let mut px = p.clone();
    let mut py = p.clone();
    px[0] += h;
    py[1] += h;
    let mut mx = p.clone();
    let mut my = p.clone();
    mx[0] -= h;
    my[1] -= h;

    let dv2_dx = ((vf.f)(&px)[1] - (vf.f)(&mx)[1]) / (2.0 * h);
    let dv1_dy = ((vf.f)(&py)[0] - (vf.f)(&my)[0]) / (2.0 * h);
    dv2_dx - dv1_dy
}

/// The constant field `V(x) = value` on `Rⁿ`.
pub fn constant_vector_field(n: usize, value: DVector<f64>) -> VectorField {
    VectorField::new(&format!("constant_{}d", n), n, move |_: &DVector<f64>| {
        value.clone()
    })
}

/// The radial field `V(x) = x` (source at the origin, divergence `n`).
pub fn radial_vector_field(n: usize) -> VectorField {
    VectorField::new(&format!("radial_{}d", n), n, |p: &DVector<f64>| p.clone())
}

/// The rotation field `V(x, y) = (−y, x)` (linear centre, curl 2).
pub fn rotational_vector_field() -> VectorField {
    VectorField::new("rotational_2d", 2, |p: &DVector<f64>| {
        DVector::from_vec(vec![-p[1], p[0]])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_vector_field() {
        let vf = constant_vector_field(2, DVector::from_vec(vec![1.0, 0.0]));
        let p = DVector::from_vec(vec![5.0, 3.0]);
        let tv = vf.evaluate(&p);
        assert!((tv.components[0] - 1.0).abs() < 1e-10);
        assert!((tv.components[1] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_radial_equilibrium() {
        let vf = radial_vector_field(2);
        let eqs = vf.find_equilibria_grid(&[(-1.0, 1.0), (-1.0, 1.0)], 20);
        assert!(
            !eqs.is_empty(),
            "Origin should be an equilibrium of radial field"
        );
        // The origin should be near (0,0)
        let closest = eqs
            .iter()
            .min_by(|a, b| a.norm().partial_cmp(&b.norm()).unwrap())
            .unwrap();
        assert!(
            closest.norm() < 0.2,
            "Equilibrium near origin: {:?}",
            closest
        );
    }

    #[test]
    fn test_classify_stable() {
        // Stable: all negative eigenvalues
        let jac = nalgebra::DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -2.0]);
        assert_eq!(classify_equilibrium(&jac), EquilibriumType::Stable);
    }

    #[test]
    fn test_classify_unstable() {
        let jac = nalgebra::DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]);
        assert_eq!(classify_equilibrium(&jac), EquilibriumType::Unstable);
    }

    #[test]
    fn test_classify_saddle() {
        let jac = nalgebra::DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, -1.0]);
        assert_eq!(classify_equilibrium(&jac), EquilibriumType::Saddle);
    }

    #[test]
    fn test_integral_curve_constant() {
        let vf = constant_vector_field(2, DVector::from_vec(vec![1.0, 0.0]));
        let start = DVector::from_vec(vec![0.0, 0.0]);
        let curve = integral_curve(&vf, &start, 0.1, 10);
        assert!((curve[10][0] - 1.0).abs() < 1e-6);
        assert!((curve[10][1]).abs() < 1e-6);
    }

    #[test]
    fn test_divergence_radial() {
        let vf = radial_vector_field(2);
        let p = DVector::from_vec(vec![1.0, 1.0]);
        let div = divergence(&vf, &p, 1e-5);
        assert!((div - 2.0).abs() < 1e-3, "div(x,y) = 2, got {}", div);
    }

    #[test]
    fn test_curl_rotational() {
        let vf = rotational_vector_field();
        let p = DVector::from_vec(vec![1.0, 0.0]);
        let c = curl_2d(&vf, &p, 1e-5);
        assert!((c - 2.0).abs() < 1e-3, "curl(-y,x) = 2, got {}", c);
    }
}
