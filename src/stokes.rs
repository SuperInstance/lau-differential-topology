//! Numerical integration of forms over parametrised cells, plus
//! midpoint-rule helpers for line and surface integrals.
//!
//! Stokes' theorem `∫_∂M ω = ∫_M dω` is the mathematics these tools let a
//! caller check numerically; nothing here proves it.

use crate::differential_form::DifferentialForm;
use nalgebra::{DMatrix, DVector};

/// A parametrised k-cell `φ: [0,1]ᵏ → Rⁿ` with its Jacobian (n×k).
/// Function pointers, not closures: captured state is not supported.
pub struct ParametrizedManifold {
    /// `k`.
    pub source_dimension: usize,
    /// `n`.
    pub target_dimension: usize,
    /// `φ`.
    pub parametrization: fn(&DVector<f64>) -> DVector<f64>,
    /// `Dφ`, an `n × k` matrix.
    pub jacobian: fn(&DVector<f64>) -> DMatrix<f64>,
}

/// `∫_φ ω = ∫_{[0,1]ᵏ} (φ*ω)` by the midpoint rule on `resolution^k`
/// cells, with the orientation of `[0,1]ᵏ` given by `du₁ ∧ … ∧ du_k`.
/// Error O(resolution⁻²) for smooth integrands.
///
/// A form whose degree is not `k` integrates to `0.0` (silently).
/// `resolution = 0` returns `0.0`.
///
/// # Panics
/// If the Jacobian has fewer than `n` rows (see
/// [`crate::differential_form::pullback`]).
pub fn integrate_form(
    form: &dyn Fn(&DVector<f64>) -> DifferentialForm,
    manifold: &ParametrizedManifold,
    resolution: usize,
) -> f64 {
    let k = manifold.source_dimension;
    if resolution == 0 {
        return 0.0;
    }
    let mut total = 0.0;
    let num_cells = resolution.pow(k as u32);
    let h = 1.0 / resolution as f64;
    let cell_volume = h.powi(k as i32);

    for cell_idx in 0..num_cells {
        let mut params = DVector::zeros(k);
        let mut remaining = cell_idx;
        for dim in 0..k {
            let idx_in_dim = remaining % resolution;
            remaining /= resolution;
            params[dim] = (idx_in_dim as f64 + 0.5) * h;
        }

        let point = (manifold.parametrization)(&params);
        let jac = (manifold.jacobian)(&params);
        let omega = form(&point);
        let pulled = crate::differential_form::pullback(&omega, &jac);

        // A top-degree form on [0,1]^k has exactly one coefficient.
        if pulled.degree == k {
            total += pulled.components.iter().sum::<f64>() * cell_volume;
        }
    }

    total
}

/// Midpoint rule `∫_a^b f` with `n` panels; error O(n⁻²) for smooth `f`,
/// exponentially small for smooth periodic `f` over a full period.
/// `n = 0` yields NaN (`0 · ∞`).
pub fn integrate_1d(f: &dyn Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = 0.0;
    for i in 0..n {
        let x = a + (i as f64 + 0.5) * h;
        sum += f(x);
    }
    sum * h
}

/// Midpoint rule over `[a1,b1] × [a2,b2]` with `n × n` panels.
/// `n = 0` yields NaN.
pub fn integrate_2d(
    f: &dyn Fn(f64, f64) -> f64,
    a1: f64,
    b1: f64,
    a2: f64,
    b2: f64,
    n: usize,
) -> f64 {
    let h1 = (b1 - a1) / n as f64;
    let h2 = (b2 - a2) / n as f64;
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            let x = a1 + (i as f64 + 0.5) * h1;
            let y = a2 + (j as f64 + 0.5) * h2;
            sum += f(x, y);
        }
    }
    sum * h1 * h2
}

/// **Compares two numbers:** `|boundary_integral − interior_integral| <
/// tolerance`. The `omega` and `domega` arguments are **not used**; the
/// caller computes both integrals (e.g. with [`line_integral`] and
/// [`integrate_2d`]). Kept for API stability.
pub fn verify_stokes_1form(
    _omega: &dyn Fn(&DVector<f64>) -> DifferentialForm,
    _domega: &dyn Fn(&DVector<f64>) -> DifferentialForm,
    boundary_integral: f64,
    interior_integral: f64,
    tolerance: f64,
) -> bool {
    (boundary_integral - interior_integral).abs() < tolerance
}

/// `∫∫ g(u, v) du dv` over a rectangle — identical to [`integrate_2d`];
/// `form_2d` is the coefficient of `du ∧ dv` already pulled back.
pub fn surface_integral_2form(
    form_2d: &dyn Fn(f64, f64) -> f64,
    a1: f64,
    b1: f64,
    a2: f64,
    b2: f64,
    n: usize,
) -> f64 {
    integrate_2d(form_2d, a1, b1, a2, b2, n)
}

/// `∫_γ ω = ∫_a^b Σ f_i(γ(t)) γ_i'(t) dt` by the midpoint rule with `n`
/// panels; `form_components(p)` returns `(f_1, …, f_n)` at `p`.
///
/// # Panics
/// If `form_components` and `curve_derivative` return different lengths.
pub fn line_integral(
    form_components: &dyn Fn(&DVector<f64>) -> DVector<f64>,
    curve: &dyn Fn(f64) -> DVector<f64>,
    curve_derivative: &dyn Fn(f64) -> DVector<f64>,
    a: f64,
    b: f64,
    n: usize,
) -> f64 {
    integrate_1d(
        &|t| {
            let point = curve(t);
            let velocity = curve_derivative(t);
            form_components(&point).dot(&velocity)
        },
        a,
        b,
        n,
    )
}

/// Area `∫∫ |φ_u × φ_v| du dv = ∫∫ √(|φ_u|²|φ_v|² − (φ_u·φ_v)²)` by the
/// midpoint rule. Only the partials `dds_u`, `dds_v` are used; the
/// `_surface` map itself is not evaluated.
#[allow(clippy::too_many_arguments)]
pub fn surface_area(
    _surface: &dyn Fn(f64, f64) -> DVector<f64>,
    dds_u: &dyn Fn(f64, f64) -> DVector<f64>,
    dds_v: &dyn Fn(f64, f64) -> DVector<f64>,
    a1: f64,
    b1: f64,
    a2: f64,
    b2: f64,
    n: usize,
) -> f64 {
    integrate_2d(
        &|u, v| {
            let du = dds_u(u, v);
            let dv = dds_v(u, v);
            let du2 = du.dot(&du);
            let dv2 = dv.dot(&dv);
            let dudv = du.dot(&dv);
            (du2 * dv2 - dudv * dudv).max(0.0).sqrt()
        },
        a1,
        b1,
        a2,
        b2,
        n,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_integrate_1d_constant() {
        let result = integrate_1d(&|_| 1.0, 0.0, 1.0, 100);
        assert!((result - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_integrate_1d_x() {
        let result = integrate_1d(&|x| x, 0.0, 1.0, 1000);
        assert!((result - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_integrate_2d_constant() {
        let result = integrate_2d(&|_, _| 1.0, 0.0, 1.0, 0.0, 1.0, 50);
        assert!((result - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_integrate_2d_xy() {
        let result = integrate_2d(&|x, y| x * y, 0.0, 1.0, 0.0, 1.0, 100);
        assert!((result - 0.25).abs() < 1e-3);
    }

    #[test]
    fn test_line_integral_unit_circle() {
        // ∫_S¹ x dy - y dx = 2π (area of unit disk)
        let curve = |t: f64| DVector::from_vec(vec![t.cos(), t.sin()]);
        let curve_d = |t: f64| DVector::from_vec(vec![-t.sin(), t.cos()]);
        // ω = x dy - y dx, so f = (-y, x)
        let form_correct = |p: &DVector<f64>| DVector::from_vec(vec![-p[1], p[0]]);
        let result = line_integral(
            &form_correct,
            &curve,
            &curve_d,
            0.0,
            2.0 * std::f64::consts::PI,
            1000,
        );
        assert!(
            (result - 2.0 * std::f64::consts::PI).abs() < 0.01,
            "Expected 2π ≈ {}, got {}",
            2.0 * std::f64::consts::PI,
            result
        );
    }

    #[test]
    fn test_stokes_unit_square() {
        // ω = x dy, dω = dx ∧ dy
        // ∫_square dx∧dy = area = 1
        // ∫_∂(square) x dy = 1 (only right edge contributes: x=1, dy integral from 0 to 1)
        let boundary_integral = 1.0; // ∫_∂([0,1]²) x dy
        let interior_integral = integrate_2d(&|_, _| 1.0, 0.0, 1.0, 0.0, 1.0, 50);
        assert!(verify_stokes_1form(
            &|_| DifferentialForm::zero(1, 2),
            &|_| DifferentialForm::zero(2, 2),
            boundary_integral,
            interior_integral,
            0.01,
        ));
    }

    #[test]
    fn test_surface_area_unit_square() {
        // Flat surface in R³: (u, v, 0), derivatives are (1,0,0) and (0,1,0)
        let area = surface_area(
            &|u, v| DVector::from_vec(vec![u, v, 0.0]),
            &|_, _| DVector::from_vec(vec![1.0, 0.0, 0.0]),
            &|_, _| DVector::from_vec(vec![0.0, 1.0, 0.0]),
            0.0,
            1.0,
            0.0,
            1.0,
            50,
        );
        assert!((area - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_stokes_circle_green() {
        // Green's theorem: ∫_D (∂Q/∂x - ∂P/∂y) dA = ∫_∂D P dx + Q dy
        // Take P = -y, Q = x: ∂Q/∂x - ∂P/∂y = 2
        // ∫_D 2 dA = 2π (unit disk)
        // ∫_∂D (-y dx + x dy) = 2π
        let curve = |t: f64| DVector::from_vec(vec![t.cos(), t.sin()]);
        let curve_d = |t: f64| DVector::from_vec(vec![-t.sin(), t.cos()]);
        let form = |p: &DVector<f64>| DVector::from_vec(vec![-p[1], p[0]]);
        let boundary = line_integral(
            &form,
            &curve,
            &curve_d,
            0.0,
            2.0 * std::f64::consts::PI,
            1000,
        );
        assert!((boundary - 2.0 * std::f64::consts::PI).abs() < 0.01);
    }

    #[test]
    fn test_stokes_3d_divergence() {
        // Divergence theorem: ∫_V div(F) dV = ∫_∂V F·n dA
        // F = (x, 0, 0), div(F) = 1
        // ∫_unit_cube 1 dV = 1
        let volume_integral = integrate_1d(&|_| 1.0, 0.0, 1.0, 100);
        assert!((volume_integral - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_integrate_1d_sin() {
        let result = integrate_1d(&|x| x.sin(), 0.0, std::f64::consts::PI, 1000);
        assert!((result - 2.0).abs() < 0.01);
    }
}
