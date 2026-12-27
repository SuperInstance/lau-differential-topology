//! Invariants stated in the README, plus regression pins for corrected errors.

use lau_differential_topology::*;
use nalgebra::{DMatrix, DVector};

fn binom(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    (0..k).fold(1, |acc, i| acc * (n - i) / (i + 1))
}

fn basis(k: usize, n: usize, idx: usize) -> DifferentialForm {
    let mut c = vec![0.0; binom(n, k)];
    c[idx] = 1.0;
    DifferentialForm::from_components(k, n, c)
}

fn v(xs: &[f64]) -> DVector<f64> {
    DVector::from_vec(xs.to_vec())
}

fn m(r: usize, c: usize, xs: &[f64]) -> DMatrix<f64> {
    DMatrix::from_row_slice(r, c, xs)
}

// ---------- vector_field::classify_equilibrium ----------

/// Regression: `symmetric_eigen` on a non-symmetric Jacobian classified the
/// rotation (−y, x) as a saddle.
#[test]
fn rotation_is_center() {
    assert_eq!(
        classify_equilibrium(&m(2, 2, &[0.0, -1.0, 1.0, 0.0])),
        EquilibriumType::Center
    );
}

/// Regression: stable spiral with non-symmetric Jacobian was a "saddle".
#[test]
fn stable_and_unstable_spirals() {
    assert_eq!(
        classify_equilibrium(&m(2, 2, &[-1.0, -2.0, 2.0, -1.0])),
        EquilibriumType::Stable
    );
    assert_eq!(
        classify_equilibrium(&m(2, 2, &[1.0, -2.0, 2.0, 1.0])),
        EquilibriumType::Unstable
    );
}

/// Regression: the zero matrix (all eigenvalues 0) was called a centre.
#[test]
fn zero_and_nilpotent_are_degenerate() {
    assert_eq!(
        classify_equilibrium(&DMatrix::zeros(2, 2)),
        EquilibriumType::Degenerate
    );
    assert_eq!(
        classify_equilibrium(&m(2, 2, &[0.0, 1.0, 0.0, 0.0])),
        EquilibriumType::Degenerate
    );
    assert_eq!(
        classify_equilibrium(&m(2, 3, &[0.0; 6])),
        EquilibriumType::Degenerate
    );
    assert_eq!(
        classify_equilibrium(&m(1, 1, &[f64::NAN])),
        EquilibriumType::Degenerate
    );
}

#[test]
fn rotational_flow_is_oscillatory() {
    let vf = rotational_vector_field();
    let a = analyze_flow(&vf, &[(-1.0, 1.0), (-1.0, 1.0)], 20, 0.01, 10, 4);
    assert_eq!(classify_dynamics(&a), DynamicsType::Oscillatory);
}

/// Regression: the grid scan added the origin even when it lay outside the
/// search box.
#[test]
fn equilibria_scan_respects_bounds() {
    let vf = radial_vector_field(2);
    assert!(vf
        .find_equilibria_grid(&[(1.0, 2.0), (1.0, 2.0)], 10)
        .is_empty());
    assert!(!vf
        .find_equilibria_grid(&[(-1.0, 1.0), (-1.0, 1.0)], 10)
        .is_empty());
}

// ---------- differential_form ----------

/// Regression: an extra (−1)^{k(n−k)} made ⋆dx = −dy on R².
#[test]
fn hodge_on_r2() {
    let sdx = hodge_star(&basis(1, 2, 0));
    let sdy = hodge_star(&basis(1, 2, 1));
    assert_eq!(sdx.components, vec![0.0, 1.0]);
    assert_eq!(sdy.components, vec![-1.0, 0.0]);
}

/// α ∧ ⋆α = |α|² vol and ⋆⋆ = (−1)^{k(n−k)}, exhaustively for every basis
/// k-form, 0 ≤ k ≤ n ≤ 5 (63 basis forms).
#[test]
fn hodge_defining_property_exhaustive() {
    let mut cases = 0;
    for n in 0..=5 {
        for k in 0..=n {
            for idx in 0..binom(n, k) {
                let e = basis(k, n, idx);
                let s = hodge_star(&e);
                let w = wedge(&e, &s);
                assert_eq!(w.components, vec![1.0], "n={n} k={k} idx={idx}");
                let ss = hodge_star(&s);
                let sign = if (k * (n - k)) % 2 == 0 { 1.0 } else { -1.0 };
                assert_eq!(ss.components, e.scale(sign).components);
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 63);
}

/// α ∧ β = (−1)^{kl} β ∧ α for all basis forms on R⁴.
#[test]
fn wedge_graded_commutative_r4() {
    let n = 4;
    for k in 0..=n {
        for l in 0..=n - k {
            for i in 0..binom(n, k) {
                for j in 0..binom(n, l) {
                    let (a, b) = (basis(k, n, i), basis(l, n, j));
                    let sign = if (k * l) % 2 == 0 { 1.0 } else { -1.0 };
                    assert_eq!(
                        wedge(&a, &b).components,
                        wedge(&b, &a).scale(sign).components
                    );
                }
            }
        }
    }
}

/// d∘d = 0 on 0-forms: the Jacobian of a gradient is symmetric.
#[test]
fn d_of_gradient_is_zero() {
    // f = x²y + yz³ ; Hessian at (1,2,3)
    let hess = m(3, 3, &[4.0, 2.0, 0.0, 2.0, 0.0, 27.0, 0.0, 27.0, 36.0]);
    assert!(d_1form(&hess).components.iter().all(|c| *c == 0.0));
}

/// Pullback of the volume form by a linear map multiplies by det.
#[test]
fn pullback_volume_is_det() {
    let a = m(3, 3, &[2.0, 1.0, 0.0, 0.0, 3.0, 1.0, 1.0, 0.0, 1.0]);
    let pb = pullback(&volume_form(3), &a);
    assert!((pb.components[0] - a.determinant()).abs() < 1e-12);
    assert!((a.determinant() - 7.0).abs() < 1e-12);
}

#[test]
#[allow(deprecated)]
fn exterior_derivative_is_honestly_zero() {
    let w = exterior_derivative(&basis(1, 3, 0), 1e-5);
    assert_eq!(w.degree, 2);
    assert!(w.components.iter().all(|c| *c == 0.0));
}

#[test]
fn symplectic_form_interleaved() {
    // R⁴ 2-forms: [01,02,03,12,13,23]; ω = dx0∧dx1 + dx2∧dx3.
    assert_eq!(
        symplectic_form(2).components,
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    );
}

// ---------- smooth_manifold ----------

/// Regression: S¹ stereographic transition was [1]; the inversion x ↦ 1/x
/// has derivative −1/x².
#[test]
fn circle_stereographic_transition() {
    let s1 = n_sphere_manifold(1);
    let j = s1.atlas.transition_jacobian(0, 1, &v(&[2.0])).unwrap();
    assert_eq!(j[(0, 0)], -0.25);
}

/// Regression: Sⁿ for n ≥ 4 used the identity. Inversion is an involution,
/// so J(x)·J(x/|x|²) = I for every n.
#[test]
fn stereographic_involution_all_dimensions() {
    for n in 1..=6 {
        let x = DVector::from_fn(n, |i, _| 0.3 + i as f64 * 0.7);
        let y = &x / x.dot(&x);
        let s = n_sphere_manifold(n);
        let a = s.atlas.transition_jacobian(0, 1, &x).unwrap();
        let b = s.atlas.transition_jacobian(1, 0, &y).unwrap();
        let prod = a * b;
        assert!((prod - DMatrix::identity(n, n)).norm() < 1e-12, "n={n}");
    }
}

/// The inverse fallback reads `p` in the target chart.
#[test]
fn transition_inverse_fallback() {
    let mut atlas = Atlas::new(2);
    atlas.add_chart("a");
    atlas.add_chart("b");
    atlas.add_transition(1, 0, |_| DMatrix::from_diagonal(&v(&[2.0, 4.0])));
    let j = atlas.transition_jacobian(0, 1, &v(&[0.0, 0.0])).unwrap();
    assert_eq!(j, DMatrix::from_diagonal(&v(&[0.5, 0.25])));
    assert!(atlas.transition_jacobian(0, 5, &v(&[0.0, 0.0])).is_none());
}

// ---------- tangent ----------

/// Regression: `push_forward` panicked for any non-square Jacobian.
#[test]
fn pushforward_between_dimensions() {
    let d = Differential::new(m(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]));
    let tv = TangentVector::new(v(&[0.0, 0.0]), v(&[1.0, 2.0]));
    assert!(d.try_push_forward(&tv).is_none());
    let out = d.push_forward_at(&tv, v(&[0.0, 0.0, 0.0]));
    assert_eq!(out.components, v(&[1.0, 2.0, 3.0]));
}

// ---------- transversality ----------

/// Regression: `orientation_sign` ignored the reference orientation and
/// returned +1 for non-square / −1 for singular input.
#[test]
fn orientation_sign_uses_reference() {
    let id = DMatrix::identity(2, 2);
    let flip = m(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    assert_eq!(orientation_sign(&id, &id), 1);
    assert_eq!(orientation_sign(&id, &flip), -1);
    assert_eq!(orientation_sign(&flip, &flip), 1);
    assert_eq!(orientation_sign(&m(2, 1, &[1.0, 0.0]), &id), 0);
    assert_eq!(orientation_sign(&DMatrix::zeros(2, 2), &id), 0);
}

// ---------- degree / euler ----------

#[test]
fn winding_numbers() {
    let c = |t: f64| v(&[t.cos(), t.sin()]);
    let dc = |t: f64| v(&[-t.sin(), t.cos()]);
    let w_in = winding_number(&c, &dc, &v(&[0.2, -0.1]), 256);
    let w_out = winding_number(&c, &dc, &v(&[3.0, 0.0]), 256);
    assert!((w_in - 1.0).abs() < 1e-9);
    assert!(w_out.abs() < 1e-9);
}

#[test]
#[allow(deprecated)]
fn hopf_invariant_is_a_constant() {
    let f = |p: &DVector<f64>| p.clone();
    assert_eq!(hopf_invariant(&f, &[], &[]), 1);
}

#[test]
fn poincare_hopf_sphere_from_field() {
    assert!(verify_poincare_hopf_sphere());
    assert!(verify_poincare_hopf_torus());
    // Each pole of the height gradient is a sink/source with index +1.
    assert_eq!(index_of_zero(&(-DMatrix::<f64>::identity(2, 2))), 1);
}

#[test]
fn euler_characteristics_agree() {
    // Tetrahedron, cube, octahedron: all χ = 2 = χ(S²).
    for (vv, e, f) in [(4, 6, 4), (8, 12, 6), (6, 12, 8)] {
        assert_eq!(euler_characteristic_from_triangulation(vv, e, f), 2);
    }
    for g in 0..10 {
        let chi = euler_characteristic_surface_genus(g);
        assert_eq!(euler_characteristic_morse(&[1, 2 * g, 1]), chi);
    }
    assert_eq!(antipodal_degree(2), -1);
    assert_eq!(antipodal_degree(3), 1);
}

// ---------- agent_dynamics ----------

/// Regression: `poincare_return` accepted a crossing in either direction,
/// so a unit-circle orbit started on the section y = 0 "returned" at
/// (−1, 0) after half a period.
#[test]
fn poincare_return_is_a_full_period() {
    let vf = rotational_vector_field();
    let r = poincare_return(
        &vf,
        &v(&[1.0, 0.0]),
        &v(&[0.0, 1.0]),
        &v(&[0.0, 0.0]),
        0.01,
        1000,
    )
    .expect("returns within t = 10 > 2π");
    assert!((r[0] - 1.0).abs() < 1e-4, "{r}"); // chord interpolation error ~ dt²/8
    assert!(r[1].abs() < 1e-12);
}

/// The step-length growth rate returns λ for ẋ = λx sampled exactly.
#[test]
fn growth_rate_on_linear_flow() {
    let dt = 0.01;
    let lambda = -0.7;
    let traj: Vec<DVector<f64>> = (0..200)
        .map(|i| v(&[(lambda * i as f64 * dt).exp()]))
        .collect();
    assert!((lyapunov_exponent(&traj, dt) - lambda).abs() < 1e-9);
}
