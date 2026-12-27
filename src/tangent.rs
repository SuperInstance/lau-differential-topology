//! Tangent vectors, tangent spaces, the tangent bundle, covectors and the
//! pushforward, all in chart coordinates.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A tangent vector: a base point and components in the same chart.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TangentVector {
    /// The base point (chart coordinates).
    pub base_point: DVector<f64>,
    /// Components in the coordinate basis `∂/∂x_i` at the base point.
    pub components: DVector<f64>,
}

impl TangentVector {
    /// Pair a base point with components.
    ///
    /// # Panics
    /// If `base_point.len() != components.len()`.
    pub fn new(base_point: DVector<f64>, components: DVector<f64>) -> Self {
        assert_eq!(base_point.len(), components.len());
        Self {
            base_point,
            components,
        }
    }

    /// Number of components.
    pub fn dimension(&self) -> usize {
        self.components.len()
    }

    /// Sum of two vectors at the same base point.
    ///
    /// # Panics
    /// If the base points differ (exact `==`) or dimensions differ.
    pub fn add(&self, other: &TangentVector) -> TangentVector {
        assert_eq!(self.base_point, other.base_point);
        TangentVector::new(
            self.base_point.clone(),
            &self.components + &other.components,
        )
    }

    /// Scalar multiple.
    pub fn scale(&self, scalar: f64) -> TangentVector {
        TangentVector::new(self.base_point.clone(), &self.components * scalar)
    }

    /// Euclidean inner product of components (base points not compared).
    ///
    /// # Panics
    /// If dimensions differ.
    pub fn inner_product(&self, other: &TangentVector) -> f64 {
        self.components.dot(&other.components)
    }

    /// Euclidean norm of the components.
    pub fn norm(&self) -> f64 {
        self.components.norm()
    }
}

/// The tangent space at a point, with an optional metric `g`.
#[derive(Clone, Debug)]
pub struct TangentSpace {
    /// Base point.
    pub base_point: DVector<f64>,
    /// Dimension (= `base_point.len()`).
    pub dimension: usize,
    /// Optional metric matrix `g`; symmetry and positive-definiteness are
    /// **not** checked.
    pub metric: Option<DMatrix<f64>>,
}

impl TangentSpace {
    /// Tangent space at `base_point` with the Euclidean metric.
    pub fn new(base_point: DVector<f64>) -> Self {
        let dim = base_point.len();
        Self {
            base_point,
            dimension: dim,
            metric: None,
        }
    }

    /// Attach a metric matrix.
    pub fn with_metric(mut self, metric: DMatrix<f64>) -> Self {
        self.metric = Some(metric);
        self
    }

    /// `(g v) · w`, or `v · w` without a metric.
    ///
    /// # Panics
    /// On dimension mismatch between `g`, `v`, `w`.
    pub fn inner_product(&self, v: &TangentVector, w: &TangentVector) -> f64 {
        match &self.metric {
            Some(g) => {
                let gv = g * &v.components;
                gv.dot(&w.components)
            }
            None => v.components.dot(&w.components),
        }
    }

    /// The zero vector at the base point.
    pub fn zero(&self) -> TangentVector {
        TangentVector::new(self.base_point.clone(), DVector::zeros(self.dimension))
    }
}

/// The tangent bundle `TM` of an `n`-manifold, as bookkeeping: elements are
/// [`TangentVector`]s, total dimension `2n`.
#[derive(Clone, Debug)]
pub struct TangentBundle {
    /// `n`.
    pub base_dimension: usize,
    /// `2n`.
    pub total_dimension: usize,
}

impl TangentBundle {
    /// Bundle over an `n`-manifold.
    pub fn new(base_dimension: usize) -> Self {
        Self {
            base_dimension,
            total_dimension: 2 * base_dimension,
        }
    }

    /// The element `(point, vector)`.
    ///
    /// # Panics
    /// If either length differs from `base_dimension`.
    pub fn element(&self, point: DVector<f64>, vector: DVector<f64>) -> TangentVector {
        assert_eq!(point.len(), self.base_dimension);
        assert_eq!(vector.len(), self.base_dimension);
        TangentVector::new(point, vector)
    }

    /// Bundle projection `π(p, v) = p`.
    pub fn projection(&self, tv: &TangentVector) -> DVector<f64> {
        tv.base_point.clone()
    }

    /// The fibre `π⁻¹(p) = T_pM`.
    pub fn fiber(&self, point: DVector<f64>) -> TangentSpace {
        TangentSpace::new(point)
    }
}

/// A covector (cotangent vector) in the dual coordinate basis `dx_i`.
#[derive(Clone, Debug)]
pub struct CotangentVector {
    /// Base point.
    pub base_point: DVector<f64>,
    /// Components `α_i`.
    pub components: DVector<f64>,
}

impl CotangentVector {
    /// Pair a base point with components (lengths not checked).
    pub fn new(base_point: DVector<f64>, components: DVector<f64>) -> Self {
        Self {
            base_point,
            components,
        }
    }

    /// `α(v) = Σ α_i v_i`.
    ///
    /// # Panics
    /// If dimensions differ.
    pub fn apply(&self, v: &TangentVector) -> f64 {
        self.components.dot(&v.components)
    }
}

/// The differential `df_p` of a smooth map, given by its Jacobian
/// (`target_dim × source_dim`).
pub struct Differential {
    /// Jacobian `∂f_i/∂x_j` (row `i`, column `j`).
    pub jacobian: DMatrix<f64>,
    /// `ncols`.
    pub source_dim: usize,
    /// `nrows`.
    pub target_dim: usize,
}

impl Differential {
    /// Wrap a Jacobian.
    pub fn new(jacobian: DMatrix<f64>) -> Self {
        let source_dim = jacobian.ncols();
        let target_dim = jacobian.nrows();
        Self {
            jacobian,
            source_dim,
            target_dim,
        }
    }

    /// `df_p(v)` based at `image_point = f(p)` (the map itself is not
    /// stored, so the caller supplies `f(p)`).
    ///
    /// # Panics
    /// If `v` has `≠ source_dim` components or `image_point.len() ≠
    /// target_dim`.
    pub fn push_forward_at(&self, v: &TangentVector, image_point: DVector<f64>) -> TangentVector {
        TangentVector::new(image_point, &self.jacobian * &v.components)
    }

    /// `df_p(v)`, **keeping `v`'s base point** (not `f(p)`). Meaningful only
    /// when the caller tracks base points separately.
    ///
    /// Returns `None` when `source_dim ≠ target_dim` (the copied base point
    /// would have the wrong length — earlier releases panicked here) or when
    /// `v` has `≠ source_dim` components. Use [`Self::push_forward_at`] for
    /// maps between different dimensions.
    pub fn try_push_forward(&self, v: &TangentVector) -> Option<TangentVector> {
        if self.source_dim != self.target_dim || v.components.len() != self.source_dim {
            return None;
        }
        Some(TangentVector::new(
            v.base_point.clone(),
            &self.jacobian * &v.components,
        ))
    }

    /// Panicking form of [`Self::try_push_forward`].
    ///
    /// # Panics
    /// If the Jacobian is not square or `v` has the wrong dimension.
    pub fn push_forward(&self, v: &TangentVector) -> TangentVector {
        let new_components = &self.jacobian * &v.components;
        TangentVector::new(v.base_point.clone(), new_components)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tangent_vector_add() {
        let p = DVector::from_vec(vec![1.0, 0.0]);
        let v = TangentVector::new(p.clone(), DVector::from_vec(vec![1.0, 0.0]));
        let w = TangentVector::new(p.clone(), DVector::from_vec(vec![0.0, 1.0]));
        let sum = v.add(&w);
        assert!((sum.components[0] - 1.0).abs() < 1e-10);
        assert!((sum.components[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_tangent_vector_norm() {
        let v = TangentVector::new(
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![3.0, 4.0]),
        );
        assert!((v.norm() - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_tangent_space_with_metric() {
        let p = DVector::from_vec(vec![0.0, 0.0]);
        let ts =
            TangentSpace::new(p).with_metric(DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]));
        let v = TangentVector::new(
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
        );
        let w = TangentVector::new(
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 0.0]),
        );
        assert!((ts.inner_product(&v, &w) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_tangent_bundle() {
        let tb = TangentBundle::new(2);
        assert_eq!(tb.total_dimension, 4);
        let elem = tb.element(
            DVector::from_vec(vec![1.0, 2.0]),
            DVector::from_vec(vec![3.0, 4.0]),
        );
        let base = tb.projection(&elem);
        assert!((base[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_differential_pushforward() {
        let jac = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let d = Differential::new(jac);
        let v = TangentVector::new(
            DVector::from_vec(vec![0.0, 0.0]),
            DVector::from_vec(vec![1.0, 2.0]),
        );
        let pushed = d.push_forward(&v);
        assert!((pushed.components[0] - 1.0).abs() < 1e-10);
        assert!((pushed.components[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_cotangent_vector() {
        let cov = CotangentVector::new(DVector::from_vec(vec![0.0]), DVector::from_vec(vec![3.0]));
        let v = TangentVector::new(DVector::from_vec(vec![0.0]), DVector::from_vec(vec![5.0]));
        assert!((cov.apply(&v) - 15.0).abs() < 1e-10);
    }
}
