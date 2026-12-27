# lau-differential-topology

Differential topology in chart coordinates on `Rⁿ`: atlases given by
transition Jacobians, tangent vectors and pushforwards, vector fields
with RK4 flows and linear equilibrium classification, constant-coefficient
differential forms (wedge, pullback, Hodge star), midpoint-rule
integration for Stokes/Green checks, transversality rank tests, Brouwer
degree and winding numbers, and Euler characteristics. Numerical,
`f64`, built on `nalgebra`.

```toml
[dependencies]
lau-differential-topology = "0.1.1"
```

## Why it exists

Which global invariants — degree, winding number, Euler characteristic,
the two sides of Stokes' theorem — can be computed from local
differential data a program can hold (Jacobians, field values, form
coefficients)? This crate gives the local objects as plain `nalgebra`
values and evaluates the classical formulas on them.

What it deliberately is not:

- **Not symbolic.** No expression trees, no automatic differentiation.
  Derivatives are either supplied by the caller (Jacobian closures, form
  coefficients) or taken by finite differences.
- **Not a manifold library with point maps.** An `Atlas` stores
  transition *Jacobians* only; points are never mapped between charts.
- **Not a mesh / simplicial-complex library.** Euler characteristics
  from cell counts are arithmetic on counts the caller provides.
- **Not a certified prover.** Every `verify_*` function compares numbers
  with a tolerance; several only compare numbers the caller computed (see
  API guide). A `true` is evidence, not proof.

## Theory

### Conventions

- Coordinates are 0-based: `x₀, …, x_{n−1}`.
- Jacobians: `J[(i, j)] = ∂f_i/∂x_j` (row = output, column = input).
- A k-form on `Rⁿ` is a `Vec<f64>` of `C(n, k)` coefficients on
  `dx_I = dx_{i₁}∧…∧dx_{i_k}`, `i₁ < … < i_k`, multi-indices in
  **lexicographic** order. For `n = 3, k = 2`: `[dx₀∧dx₁, dx₀∧dx₂, dx₁∧dx₂]`.
  Coefficients are constants: a `DifferentialForm` is the exterior
  algebra at one point.
- Orientation of `Rⁿ`: `dx₀∧…∧dx_{n−1}`; of `[0,1]ᵏ`: `du₁∧…∧du_k`.
- `symplectic_form(n)` uses **interleaved** coordinates
  `(x₁, y₁, x₂, y₂, …)`: `ω = Σ dx_{2i} ∧ dx_{2i+1}`.

### Statements implemented, and how they are checked

1. **Wedge** `dx_I ∧ dx_J = sgn(σ) dx_{I∪J}` (σ sorts `(I, J)`; 0 if
   `I ∩ J ≠ ∅`). *Graded commutativity* `α∧β = (−1)^{kl} β∧α`: tested
   exhaustively over every pair of basis forms on `R⁴`.
2. **Hodge star** `⋆dx_I = sgn(I, Iᶜ) dx_{Iᶜ}`, characterised by
   `α ∧ ⋆α = |α|² vol`; hence `⋆⋆ = (−1)^{k(n−k)}`. On `R²`:
   `⋆dx = dy`, `⋆dy = −dx`; on `R³`: `⋆dx = dy∧dz`. Both identities
   tested exhaustively on all 63 basis k-forms with `0 ≤ k ≤ n ≤ 5`.
3. **Pullback** `(F*ω)_J = Σ_I ω_I det J[I, J]`. For `ω = vol` and
   square `J`, `F*vol = det J · vol` (tested, `det = 7`).
4. **d on 0- and 1-forms** from caller-supplied derivatives:
   `df = Σ ∂_i f dx_i`; `d(Σ f_i dx_i) = Σ_{i<j}(∂_i f_j − ∂_j f_i)
   dx_i∧dx_j`. `d∘d = 0` appears as: the Hessian is symmetric, so
   `d_1form(Hessian) = 0` (tested).
5. **Stereographic transition** on `Sⁿ`: inversion `x ↦ x/|x|²`, Jacobian
   `(|x|²δ_ab − 2x_a x_b)/|x|⁴`, exact for every `n ≥ 1`. Inversion is an
   involution, so `J(x)·J(x/|x|²) = I` (tested `n = 1..6`).
6. **Linear classification** of an equilibrium from the complex
   eigenvalues of `J` (Schur): all `Re < −1e-10` stable; all `> 1e-10`
   unstable; both signs saddle; all purely imaginary nonzero centre;
   otherwise degenerate. Hartman–Grobman makes the first three
   conclusions valid for the nonlinear flow near a hyperbolic
   equilibrium; "centre" is a statement about the linearisation only.
7. **Brouwer degree** `deg f = Σ_{p∈f⁻¹(q)} sign det Df(p)` over
   preimages the caller supplies. **Winding number**
   `(1/2π)∮(Δx dy − Δy dx)/r²` by a periodic Riemann sum on `[0, 2π)`;
   for a smooth closed curve the error decays exponentially in the
   sample count.
8. **Poincaré–Hopf** `χ(M) = Σ index_p(V)` with `index = sign det DV(p)`
   at non-degenerate zeros. `verify_poincare_hopf_sphere` evaluates the
   gradient of the height function in orthographic charts over both
   poles, finite-differences its Jacobians, and sums the indices
   (`1 + 1 = 2 = χ(S²)`).
9. **Euler characteristic** `V − E + F`, `Σ(−1)ᵏ n_k` (cells), `Σ(−1)ᵏ
   m_k` (Morse critical points), `2 − 2g`, `1 + (−1)ⁿ` for `Sⁿ`.
10. **Stokes / Green** `∫_∂M ω = ∫_M dω` — computed side by side with
    `line_integral` and `integrate_2d`/`integrate_form`; the midpoint
    rule is O(h²) in general and spectrally accurate on smooth periodic
    integrands over a full period.

## Worked example

Green's theorem for `ω = −y dx + x dy` on the unit disk:
`dω = 2 dx∧dy`, so both sides equal `2·π = 2π`. The boundary side with
a 64-point midpoint rule is `6.283185307179586`, equal to `2π` in `f64`
(periodic integrand). The rotation field `(−y, x)` has Jacobian
`[[0, −1], [1, 0]]` with eigenvalues `±i`: a centre. Its Poincaré return
to `y = 0` from `(1, 0)` with `dt = 0.01` lands at `x = 0.999989147`
(chord interpolation error ≈ `dt²/8`). Numbers from
`cargo run --example measure` (single-threaded, deterministic arithmetic; measured on an x86-64 Linux (WSL2) host, 2026-12-27).

```rust
use lau_differential_topology::*;
use nalgebra::{DMatrix, DVector};

let tau = 2.0 * std::f64::consts::PI;

// Boundary side of Green's theorem.
let boundary = line_integral(
    &|p: &DVector<f64>| DVector::from_vec(vec![-p[1], p[0]]),
    &|t| DVector::from_vec(vec![t.cos(), t.sin()]),
    &|t| DVector::from_vec(vec![-t.sin(), t.cos()]),
    0.0, tau, 64,
);
assert!((boundary - tau).abs() < 1e-12);

// Interior side: dω from the Jacobian of (f₀, f₁) = (−y, x).
let d_omega = d_1form(&DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]));
assert_eq!(d_omega.components, vec![2.0]);          // 2 dx∧dy
// ∫_disk 2 dA = 2π
assert!(verify_stokes_1form(&|_| DifferentialForm::zero(1, 2),
                            &|_| DifferentialForm::zero(2, 2),
                            boundary, d_omega.components[0] * std::f64::consts::PI, 1e-9));

// Classify the rotation's equilibrium.
let vf = rotational_vector_field();
let j = numerical_jacobian(&vf, &DVector::zeros(2), 1e-6);
assert_eq!(classify_equilibrium(&j), EquilibriumType::Center);

// One full period back to the section y = 0.
let r = poincare_return(&vf, &DVector::from_vec(vec![1.0, 0.0]),
                        &DVector::from_vec(vec![0.0, 1.0]), &DVector::zeros(2),
                        0.01, 1000).unwrap();
assert!((r[0] - 1.0).abs() < 1e-4);

// Hodge star on R²: ⋆dx = dy, ⋆dy = −dx.
let dx = DifferentialForm::from_components(1, 2, vec![1.0, 0.0]);
assert_eq!(hodge_star(&dx).components, vec![0.0, 1.0]);

// Degree 2 of z ↦ z² at the regular value 1: preimages ±1, det Df = 4 > 0 at both.
let sq = |p: &DVector<f64>| DVector::from_vec(vec![p[0]*p[0] - p[1]*p[1], 2.0*p[0]*p[1]]);
let dsq = |p: &DVector<f64>| DMatrix::from_row_slice(2, 2,
    &[2.0*p[0], -2.0*p[1], 2.0*p[1], 2.0*p[0]]);
let pre = [DVector::from_vec(vec![1.0, 0.0]), DVector::from_vec(vec![-1.0, 0.0])];
assert_eq!(brouwer_degree(&sq, &dsq, &DVector::from_vec(vec![1.0, 0.0]), &pre), 2);

// Poincaré–Hopf and friends.
assert!(verify_poincare_hopf_sphere());
assert_eq!(euler_characteristic_from_triangulation(4, 6, 4), 2); // tetrahedron
assert_eq!(euler_characteristic_morse(&[1, 2, 1]), 0);            // upright torus

// Exact stereographic transition on S¹: x ↦ 1/x has derivative −1/x².
let s1 = n_sphere_manifold(1);
let jt = s1.atlas.transition_jacobian(0, 1, &DVector::from_vec(vec![2.0])).unwrap();
assert_eq!(jt[(0, 0)], -0.25);
```

## API guide

All items are re-exported at the crate root. "Panics" lists every
`assert!`/index panic path; functions not listed never panic on finite
input (caller closures aside).

**`smooth_manifold`** — `Chart { dimension, name }`;
`TransitionMap { from_chart, to_chart, jacobian_fn: JacobianFn }` (not
`Clone`); `Atlas::{new(n), add_chart(&str) -> usize,
add_transition(i, j, impl Fn(&DVector<f64>) -> DMatrix<f64>),
transition_jacobian(i, j, &p) -> Option<DMatrix<f64>>}` — `None` if no
transition either way or the reverse Jacobian is singular; the inverse
fallback reads `p` in chart `j`. `SmoothManifold::{new, dimension}`.
Builders: `circle_manifold()`, `sphere_manifold_2d()`,
`torus_manifold()`, `n_sphere_manifold(n)`, `euclidean_manifold(n)`,
and `stereographic_transition_jacobian(&p)` (zero matrix at the origin).

**`tangent`** — `TangentVector::new` (panics on length mismatch),
`add` (panics if base points differ), `scale`, `inner_product`, `norm`;
`TangentSpace::{new, with_metric, inner_product, zero}` (metric not
validated); `TangentBundle::{new, element (panics on wrong length),
projection, fiber}`; `CotangentVector::{new, apply}`;
`Differential::{new, push_forward_at(&v, f(p)), try_push_forward(&v) ->
Option<_>, push_forward(&v)}` — `push_forward` keeps `v`'s base point
and panics unless the Jacobian is square; `try_push_forward` returns
`None` instead.

**`vector_field`** — `VectorField::{new(name, n, closure),
evaluate, find_equilibria_grid(&bounds, resolution)}` (panics if
`bounds.len() ≠ n`; heuristic, see limitations);
`classify_equilibrium(&J) -> EquilibriumType` (never panics; non-square
or non-finite → `Degenerate`); `integral_curve(&vf, &x0, dt, steps)`
(RK4, `steps + 1` points); `divergence`, `curl_2d` (panics unless
`n = 2`); `constant_vector_field`, `radial_vector_field`,
`rotational_vector_field`.

**`differential_form`** — `DifferentialForm::{zero, from_components
(panics unless len = C(n,k)), at_point, evaluate(&[v]) (panics unless
k vectors), apply_to_vector (panics unless k = 1), add (panics on
degree/dimension mismatch), scale}`; `wedge` (panics on dimension
mismatch; `k+l > n` → empty zero form); `d_from_gradient`, `d_1form`;
`pullback(&ω, &J)` (panics if `J.nrows() < n`); `hodge_star` (panics if
`k > n`); `volume_form(n)`, `symplectic_form(n)`.
`exterior_derivative` is **deprecated**: it always returns the zero form.

**`stokes`** — `ParametrizedManifold` (fn pointers),
`integrate_form(&ω, &φ, res)` (degree ≠ k → 0.0; res = 0 → 0.0);
`integrate_1d`, `integrate_2d` (`n = 0` → NaN), `line_integral`,
`surface_integral_2form` (= `integrate_2d`), `surface_area` (uses only
the partials). `verify_stokes_1form(ω, dω, a, b, tol)` returns
`|a − b| < tol`; **its form arguments are unused**.

**`transversality`** — `is_transverse_intersection(n, &T₁, &T₂, tol)`,
`is_map_transverse_to_submanifold(&df, &T_S, n, tol)` (rank via SVD;
panic if a basis has `< n` rows); `transverse_intersection_dimension`;
`find_intersections` (fixed-step gradient descent, not Newton);
`intersection_number(&[IntersectionPoint])`;
`orientation_sign(&B, &A)` = `sign det B · sign det A`, 0 if non-square,
size mismatch, or singular.

**`degree`** — `brouwer_degree`, `degree_numerical` (panic if `Df` not
square); `winding_number` (curve on `[0, 2π]`); `local_degree` (dead zone
`|det| ≤ 1e-10` → 0); `antipodal_degree(n) = (−1)^{n+1}`,
`identity_degree`, `reflection_degree`, `verify_homotopy_invariance(a, b)
= (a == b)`. `hopf_invariant` is **deprecated**: it always returns 1.

**`euler`** — `index_of_zero` (exact `det = 0` → 0),
`euler_characteristic_{poincare_hopf, sphere, torus,
projective_plane, klein_bottle, surface_genus, from_triangulation, cw,
morse}`, `euler_class_integral` (identity on its argument),
`verify_poincare_hopf_{sphere, torus}`, `verify_gauss_bonnet(∫K, χ, tol)`.

**`agent_dynamics`** — `Agent::{new, step (Euler), step_rk4,
distance_to}`; `AgentSystem::{new, add_agent, step, step_rk4,
find_clusters(threshold)}` (single-linkage, O(n²)); `analyze_flow`
(panics if `bounds.len() ≠ n`) → `FlowAnalysis`; `classify_dynamics` →
`DynamicsType` (`GradientLike` is never returned);
`numerical_jacobian` (forward differences); `poincare_return` (first
negative→positive crossing, `Option`); `lyapunov_exponent` (step-length
growth rate — see limitations).

## Honest limitations

- Forms have constant coefficients; integration and `d` of
  position-dependent forms go through caller closures and derivatives.
- `find_equilibria_grid` is a heuristic: it keeps grid midpoints with
  `|V| < 0.1` (deduplicated at distance 0.2), never refines them, may
  miss zeros or report near-zeros, and costs `resolution^n` evaluations.
- `index_of_zero` and `brouwer_degree` assume non-degenerate points;
  degenerate ones contribute 0, which is wrong in general.
- `lyapunov_exponent` is **not** a Lyapunov-exponent estimator: it is
  the mean log growth rate of consecutive step lengths along one
  trajectory, which equals `λ` for `ẋ = λx` but not in general.
- `classify_dynamics` is a label from equilibrium types only; it never
  looks at trajectories.
- `verify_stokes_1form`, `verify_gauss_bonnet`,
  `verify_homotopy_invariance`, `euler_class_integral` operate on numbers
  the caller already computed.
- Many operations `assert!` (panic) on dimension mismatch rather than
  returning `Result`; the API guide lists them.

Errors corrected in 0.1.1 (each pinned in
`tests/textbook_invariants.rs`): `classify_equilibrium` used a
symmetric eigensolver on non-symmetric Jacobians (rotation → "saddle",
stable spiral → "saddle", zero matrix → "centre"); `hodge_star` carried
an extra `(−1)^{k(n−k)}` (`⋆dx = −dy` on `R²`); `n_sphere_manifold` used
`[1]` for `S¹` (true `−1/x²`) and the identity for `n ≥ 4`;
`TransitionMap::clone` always panicked (impl removed);
`Differential::push_forward` panicked for every non-square Jacobian
(added `push_forward_at`, `try_push_forward`); `find_equilibria_grid`
tested the origin even outside the bounds; `orientation_sign` ignored
its reference orientation; `poincare_return` accepted a crossing in
either direction (half-period "returns"); `verify_poincare_hopf_sphere`
evaluated no field (now computes indices from a real one);
`exterior_derivative` and `hopf_invariant` were presented as
computations (now deprecated with honest docs); `find_intersections` was
documented as Newton's method (it is gradient descent);
`lyapunov_exponent` was documented as a Lyapunov estimate. The earlier
README's pseudo-code examples (`/* Jacobian */`) were replaced by the
compiled example above.

## Not this? Look next

- Need symplectic capacities, Lagrangians, moment maps? Use
  [lau-symplectic-topology](https://github.com/SuperInstance/lau-symplectic-topology)
  — this crate only provides the constant form `symplectic_form(n)`.
  Note the coordinate conventions differ: here `(x₁, y₁, x₂, y₂, …)`
  interleaved; there `(x₁…xₙ, y₁…yₙ)` block form (`SymplecticForm::standard`).
- Need Morse functions and critical-point analysis beyond the count
  `Σ(−1)ᵏmₖ`? Use
  [lau-morse-theory](https://github.com/SuperInstance/lau-morse-theory).
- Need cohomology / harmonic forms (`Δ = dδ + δd`) rather than the
  pointwise Hodge star? Use
  [lau-hodge-theory](https://github.com/SuperInstance/lau-hodge-theory).
- Need general ODE solving (adaptive steps, stiff solvers)? Use a
  dedicated ODE crate; `integral_curve` is fixed-step RK4 only.

## Goes with

Recipe: define a field as a closure `Fn(&DVector<f64>) -> DVector<f64>`
→ `VectorField::find_equilibria_grid` (`Vec<DVector<f64>>`) →
`numerical_jacobian` (`DMatrix<f64>`) → `classify_equilibrium` and
`index_of_zero` → `euler_characteristic_poincare_hopf` (`i32`), compared
with a cell count from `euler_characteristic_from_triangulation`. For
Hamiltonian flows, build the field from `symplectic_form` here or from
[lau-symplectic-topology](https://github.com/SuperInstance/lau-symplectic-topology)
(convert the coordinate ordering at the handoff). Critical-point counts
`[m₀, m₁, …]: &[usize]` from
[lau-morse-theory](https://github.com/SuperInstance/lau-morse-theory)
feed `euler_characteristic_morse`.

## Help improve / expand

- **Checked operations.** Add `try_wedge`, `try_pullback`,
  `try_hodge_star` returning `Option<DifferentialForm>` instead of
  panicking; pin each `None` case in `tests/textbook_invariants.rs`.
- **A real exterior derivative.** Add `fn d_numeric(form: &dyn
  Fn(&DVector<f64>) -> DifferentialForm, p: &DVector<f64>, h: f64) ->
  DifferentialForm` by central differences; done when `d_numeric∘d_numeric
  ≈ 0` (|·| < 1e-6) on three test forms on `R³`.
- **Root refinement.** After `find_equilibria_grid`, run Newton with
  `numerical_jacobian`; pin that the radial field's zero is found to
  `< 1e-10`.
- **Benettin Lyapunov estimator.** New function integrating the
  variational equation with renormalisation; pin `λ = 1` for
  `ẋ = x` and `λ₁ ≈ 0.906` for Lorenz (σ=10, ρ=28, β=8/3) within 0.05.

## References

- Milnor, J. W. (1965). *Topology from the Differentiable Viewpoint*.
  University Press of Virginia. (Degree, Poincaré–Hopf.)
- Guillemin, V. & Pollack, A. (1974). *Differential Topology*.
  Prentice-Hall. (Transversality, intersection numbers.)
- Spivak, M. (1965). *Calculus on Manifolds*. Benjamin. (Forms, Stokes.)
- Lee, J. M. (2013). *Introduction to Smooth Manifolds*, 2nd ed.
  Springer GTM 218. (Atlases, Hodge star conventions.)
- Hirsch, M. W., Smale, S. & Devaney, R. L. (2013). *Differential
  Equations, Dynamical Systems, and an Introduction to Chaos*, 3rd ed.
  Academic Press. (Linear classification, Hartman–Grobman.)

MIT licensed. Dependencies: `nalgebra` 0.33, `serde`.
