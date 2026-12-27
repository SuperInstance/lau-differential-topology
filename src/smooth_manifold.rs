//! Smooth manifolds as atlases: charts plus transition-map Jacobians.
//!
//! A chart here is only a label and a dimension; a transition is stored as
//! the Jacobian of `φ_j ∘ φ_i⁻¹` as a closure of the chart-`i` coordinates.
//! The point maps themselves are not stored.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A coordinate chart: a label and the dimension of its codomain `Rⁿ`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chart {
    /// Dimension of the chart codomain `Rⁿ`.
    pub dimension: usize,
    /// Human-readable label.
    pub name: String,
}

impl Chart {
    /// A chart of the given dimension and label.
    pub fn new(dimension: usize, name: &str) -> Self {
        Self {
            dimension,
            name: name.to_string(),
        }
    }
}

/// Boxed Jacobian closure `x ↦ J(x)` used by [`TransitionMap`].
pub type JacobianFn = Box<dyn Fn(&DVector<f64>) -> DMatrix<f64>>;

/// The Jacobian of a transition map `φ_j ∘ φ_i⁻¹` (chart `from_chart = i`
/// to chart `to_chart = j`), as a function of chart-`i` coordinates.
///
/// Not `Clone`: the boxed closure cannot be cloned. (Earlier releases had a
/// `Clone` impl that always panicked; it was removed.)
pub struct TransitionMap {
    /// Source chart index `i`.
    pub from_chart: usize,
    /// Target chart index `j`.
    pub to_chart: usize,
    /// `x ↦ D(φ_j ∘ φ_i⁻¹)(x)` for `x` in chart-`i` coordinates.
    pub jacobian_fn: JacobianFn,
}

/// A collection of charts and transition Jacobians.
///
/// Compatibility (smoothness and invertibility of transitions) is **not**
/// checked; the atlas stores what the caller supplies.
pub struct Atlas {
    /// Charts, indexed by insertion order.
    pub charts: Vec<Chart>,
    /// Registered transitions, searched in insertion order.
    pub transitions: Vec<TransitionMap>,
    /// Manifold dimension; every chart added by [`Atlas::add_chart`] gets it.
    pub dimension: usize,
}

impl Atlas {
    /// An empty atlas for an `n`-manifold.
    pub fn new(dimension: usize) -> Self {
        Self {
            charts: Vec::new(),
            transitions: Vec::new(),
            dimension,
        }
    }

    /// Append a chart of the atlas dimension; returns its index.
    pub fn add_chart(&mut self, name: &str) -> usize {
        let idx = self.charts.len();
        self.charts.push(Chart::new(self.dimension, name));
        idx
    }

    /// Register the Jacobian of the transition from chart `i` to chart `j`.
    /// Indices are not validated against `charts`.
    pub fn add_transition(
        &mut self,
        i: usize,
        j: usize,
        jacobian: impl Fn(&DVector<f64>) -> DMatrix<f64> + 'static,
    ) {
        self.transitions.push(TransitionMap {
            from_chart: i,
            to_chart: j,
            jacobian_fn: Box::new(jacobian),
        });
    }

    /// Jacobian of the transition from chart `i` to chart `j` at `p`.
    ///
    /// If an `i → j` transition is registered, returns its Jacobian at `p`
    /// (chart-`i` coordinates). Otherwise, if a `j → i` transition is
    /// registered, returns the inverse of **its** Jacobian at `p` — which is
    /// the `i → j` Jacobian at the point whose chart-`j` coordinates are
    /// `p`, i.e. `p` is then read in chart `j`. Returns `None` if neither is
    /// registered or the reverse Jacobian is singular. Never panics, unless
    /// the stored closure does.
    pub fn transition_jacobian(
        &self,
        i: usize,
        j: usize,
        p: &DVector<f64>,
    ) -> Option<DMatrix<f64>> {
        if let Some(t) = self
            .transitions
            .iter()
            .find(|t| t.from_chart == i && t.to_chart == j)
        {
            return Some((t.jacobian_fn)(p));
        }
        self.transitions
            .iter()
            .filter(|t| t.from_chart == j && t.to_chart == i)
            .find_map(|t| (t.jacobian_fn)(p).try_inverse())
    }
}

/// A named manifold given by an [`Atlas`].
pub struct SmoothManifold {
    /// The atlas.
    pub atlas: Atlas,
    /// Label, e.g. `"S^2"`.
    pub name: String,
}

impl SmoothManifold {
    /// A manifold with an empty atlas of the given dimension.
    pub fn new(name: &str, dimension: usize) -> Self {
        Self {
            atlas: Atlas::new(dimension),
            name: name.to_string(),
        }
    }

    /// The atlas dimension.
    pub fn dimension(&self) -> usize {
        self.atlas.dimension
    }
}

/// Jacobian of the inversion `x ↦ x / |x|²` on `Rⁿ \ {0}`:
/// `J_ab = (|x|² δ_ab − 2 x_a x_b) / |x|⁴`. This is the transition between
/// the north and south stereographic charts of `Sⁿ` (in both directions,
/// since inversion is an involution). Returns the zero matrix at `|x|⁴ <
/// 1e-30`, where the transition is undefined (the origin is not in the
/// chart overlap).
pub fn stereographic_transition_jacobian(p: &DVector<f64>) -> DMatrix<f64> {
    let n = p.len();
    let r2 = p.dot(p);
    let r4 = r2 * r2;
    if r4 < 1e-30 {
        return DMatrix::zeros(n, n);
    }
    DMatrix::from_fn(n, n, |a, b| {
        let delta = if a == b { r2 } else { 0.0 };
        (delta - 2.0 * p[a] * p[b]) / r4
    })
}

/// `S¹` with two angle charts; the transition is `θ ↦ θ` or `θ ↦ θ − 2π`
/// on the two overlap components, so its Jacobian is `[1]`.
pub fn circle_manifold() -> SmoothManifold {
    let mut m = SmoothManifold::new("S^1", 1);
    let c0 = m.atlas.add_chart("theta_0");
    let c1 = m.atlas.add_chart("theta_1");
    m.atlas
        .add_transition(c0, c1, |_: &DVector<f64>| DMatrix::identity(1, 1));
    m.atlas
        .add_transition(c1, c0, |_: &DVector<f64>| DMatrix::identity(1, 1));
    m
}

/// `S²` with north and south stereographic charts; both transitions use
/// [`stereographic_transition_jacobian`].
pub fn sphere_manifold_2d() -> SmoothManifold {
    n_sphere_manifold(2)
}

/// The flat torus `T²` with two angle charts; transition Jacobian `I₂`.
pub fn torus_manifold() -> SmoothManifold {
    let mut m = SmoothManifold::new("T^2", 2);
    let c0 = m.atlas.add_chart("angle_0");
    let c1 = m.atlas.add_chart("angle_1");
    m.atlas
        .add_transition(c0, c1, |_: &DVector<f64>| DMatrix::identity(2, 2));
    m.atlas
        .add_transition(c1, c0, |_: &DVector<f64>| DMatrix::identity(2, 2));
    m
}

/// `Sⁿ` with north and south stereographic charts (indices 0 and 1) and
/// the exact inversion Jacobian [`stereographic_transition_jacobian`] in
/// both directions, for every `n ≥ 1`. (Earlier releases used `[1]` for
/// `n = 1` — the true value is `−1/x²` — and the identity for `n ≥ 4`.)
/// `n = 0` yields 0×0 Jacobians.
pub fn n_sphere_manifold(n: usize) -> SmoothManifold {
    let mut m = SmoothManifold::new(&format!("S^{}", n), n);
    let c0 = m.atlas.add_chart("stereographic_north");
    let c1 = m.atlas.add_chart("stereographic_south");
    m.atlas
        .add_transition(c0, c1, stereographic_transition_jacobian);
    m.atlas
        .add_transition(c1, c0, stereographic_transition_jacobian);
    m
}

/// `Rⁿ` with a single identity chart and no transitions.
pub fn euclidean_manifold(n: usize) -> SmoothManifold {
    let mut m = SmoothManifold::new(&format!("R^{}", n), n);
    m.atlas.add_chart("identity");
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;

    #[test]
    fn test_circle_manifold() {
        let m = circle_manifold();
        assert_eq!(m.dimension(), 1);
        assert_eq!(m.atlas.charts.len(), 2);
    }

    #[test]
    fn test_sphere_2d_manifold() {
        let m = sphere_manifold_2d();
        assert_eq!(m.dimension(), 2);
        assert_eq!(m.atlas.charts.len(), 2);
    }

    #[test]
    fn test_torus_manifold() {
        let m = torus_manifold();
        assert_eq!(m.dimension(), 2);
    }

    #[test]
    fn test_stereographic_transition() {
        let m = sphere_manifold_2d();
        let p = DVector::from_vec(vec![1.0, 0.0]);
        let jac = m.atlas.transition_jacobian(0, 1, &p).unwrap();
        // At (1,0): r²=1, transition Jacobian diag((1-2)/1, 1/1) = diag(-1, 1)
        assert!((jac[(0, 0)] + 1.0).abs() < 1e-10);
        assert!((jac[(1, 1)] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_euclidean_manifold() {
        let m = euclidean_manifold(3);
        assert_eq!(m.dimension(), 3);
        assert_eq!(m.atlas.charts.len(), 1);
    }

    #[test]
    fn test_n_sphere_3() {
        let m = n_sphere_manifold(3);
        assert_eq!(m.dimension(), 3);
        assert_eq!(m.atlas.charts.len(), 2);
    }
}
