//! Agents moved by a vector field, flow summaries, a Poincaré section
//! crossing finder, and a step-length growth rate.
//!
//! This is an applied layer over [`crate::vector_field`]; its labels
//! ([`DynamicsType`]) are heuristics, not theorems.

use crate::vector_field::{classify_equilibrium, integral_curve, EquilibriumType, VectorField};
use nalgebra::{DMatrix, DVector};

/// A point agent in `Rⁿ` with the last velocity it used.
#[derive(Clone, Debug)]
pub struct Agent {
    /// Identifier (its index in an [`AgentSystem`]).
    pub id: usize,
    /// Position.
    pub position: DVector<f64>,
    /// After [`Agent::step`]: the field value used for the step. After
    /// [`Agent::step_rk4`]: the field value at the new position.
    pub velocity: DVector<f64>,
}

impl Agent {
    /// Agent at `position` with zero velocity.
    pub fn new(id: usize, position: DVector<f64>) -> Self {
        let dim = position.len();
        Self {
            id,
            position,
            velocity: DVector::zeros(dim),
        }
    }

    /// Forward Euler step `x ← x + dt·V(x)` (error O(dt) per unit time).
    pub fn step(&mut self, vf: &VectorField, dt: f64) {
        self.velocity = (vf.f)(&self.position);
        self.position += &self.velocity * dt;
    }

    /// One classical RK4 step (same scheme as
    /// [`crate::vector_field::integral_curve`]).
    pub fn step_rk4(&mut self, vf: &VectorField, dt: f64) {
        let f = &vf.f;
        let k1 = f(&self.position);
        let p2 = &self.position + &k1 * (dt / 2.0);
        let k2 = f(&p2);
        let p3 = &self.position + &k2 * (dt / 2.0);
        let k3 = f(&p3);
        let p4 = &self.position + &k3 * dt;
        let k4 = f(&p4);
        let delta = (&k1 + &k2 * 2.0 + &k3 * 2.0 + &k4) * (dt / 6.0);
        self.position += &delta;
        self.velocity = f(&self.position);
    }

    /// Euclidean distance between positions.
    pub fn distance_to(&self, other: &Agent) -> f64 {
        (&self.position - &other.position).norm()
    }
}

/// Agents sharing one vector field; agents do not interact.
pub struct AgentSystem {
    /// Agents, indexed by id.
    pub agents: Vec<Agent>,
    /// The driving field.
    pub vector_field: VectorField,
    /// `vector_field.dimension`.
    pub dimension: usize,
}

impl AgentSystem {
    /// Empty system driven by `vector_field`.
    pub fn new(vector_field: VectorField) -> Self {
        let dim = vector_field.dimension;
        Self {
            agents: Vec::new(),
            vector_field,
            dimension: dim,
        }
    }

    /// Add an agent; returns its id.
    pub fn add_agent(&mut self, position: DVector<f64>) -> usize {
        let id = self.agents.len();
        self.agents.push(Agent::new(id, position));
        id
    }

    /// Euler-step every agent.
    pub fn step(&mut self, dt: f64) {
        for agent in &mut self.agents {
            agent.step(&self.vector_field, dt);
        }
    }

    /// RK4-step every agent.
    pub fn step_rk4(&mut self, dt: f64) {
        for agent in &mut self.agents {
            agent.step_rk4(&self.vector_field, dt);
        }
    }

    /// Connected components of the graph "distance `< threshold`"
    /// (single-linkage clusters), as lists of agent ids. O(n²).
    pub fn find_clusters(&self, threshold: f64) -> Vec<Vec<usize>> {
        let n = self.agents.len();
        let mut visited = vec![false; n];
        let mut clusters = Vec::new();

        for i in 0..n {
            if visited[i] {
                continue;
            }
            let mut cluster = Vec::new();
            let mut stack = vec![i];
            while let Some(j) = stack.pop() {
                if visited[j] {
                    continue;
                }
                visited[j] = true;
                cluster.push(j);
                for (k, seen) in visited.iter().enumerate() {
                    if !seen && self.agents[j].distance_to(&self.agents[k]) < threshold {
                        stack.push(k);
                    }
                }
            }
            clusters.push(cluster);
        }
        clusters
    }
}

/// Output of [`analyze_flow`].
pub struct FlowAnalysis {
    /// Points from [`VectorField::find_equilibria_grid`].
    pub equilibria: Vec<DVector<f64>>,
    /// [`classify_equilibrium`] of the forward-difference Jacobian at each.
    pub classifications: Vec<EquilibriumType>,
    /// RK4 trajectories from up to `num_trajectories` grid starts.
    pub trajectories: Vec<Vec<DVector<f64>>>,
}

/// Grid-scan equilibria, classify each, and integrate sample trajectories.
///
/// Starts are the first `num_trajectories` points (in index order) of a
/// `⌈num_trajectories^{1/n}⌉ⁿ` midpoint grid over `bounds` — not spread
/// evenly when that grid is larger than `num_trajectories`.
///
/// # Panics
/// If `bounds.len() != vf.dimension`.
pub fn analyze_flow(
    vf: &VectorField,
    bounds: &[(f64, f64)],
    grid_resolution: usize,
    trajectory_dt: f64,
    trajectory_steps: usize,
    num_trajectories: usize,
) -> FlowAnalysis {
    let equilibria = vf.find_equilibria_grid(bounds, grid_resolution);

    let h = 1e-5;
    let classifications = equilibria
        .iter()
        .map(|eq| classify_equilibrium(&numerical_jacobian(vf, eq, h)))
        .collect();

    let mut trajectories = Vec::new();
    let dim = vf.dimension;
    let samples_per_dim = (num_trajectories as f64).powf(1.0 / dim as f64).ceil() as usize;
    let actual_num = samples_per_dim.pow(dim as u32);

    for idx in 0..actual_num.min(num_trajectories) {
        let mut start = DVector::zeros(dim);
        let mut remaining = idx;
        for (d, &(lo, hi)) in bounds.iter().enumerate().take(dim) {
            let i = remaining % samples_per_dim;
            remaining /= samples_per_dim;
            start[d] = lo + (i as f64 + 0.5) * (hi - lo) / samples_per_dim as f64;
        }
        trajectories.push(integral_curve(vf, &start, trajectory_dt, trajectory_steps));
    }

    FlowAnalysis {
        equilibria,
        classifications,
        trajectories,
    }
}

/// Forward-difference Jacobian `J[(j, i)] ≈ (V_j(p + h e_i) − V_j(p))/h`
/// (error O(h)).
pub fn numerical_jacobian(vf: &VectorField, point: &DVector<f64>, h: f64) -> DMatrix<f64> {
    let n = vf.dimension;
    let f0 = (vf.f)(point);
    let mut jac = DMatrix::zeros(n, n);
    for i in 0..n {
        let mut p_plus = point.clone();
        p_plus[i] += h;
        let f_plus = (vf.f)(&p_plus);
        for j in 0..n {
            jac[(j, i)] = (f_plus[j] - f0[j]) / h;
        }
    }
    jac
}

/// Heuristic flow label from equilibrium classifications (see
/// [`classify_dynamics`] for the exact rules).
#[derive(Debug, Clone, PartialEq)]
pub enum DynamicsType {
    /// Only `Stable` equilibria (possibly with `Center`/`Degenerate`).
    Convergent,
    /// No equilibria found, or `Unstable` without `Stable`.
    Divergent,
    /// Only `Center` equilibria.
    Oscillatory,
    /// Any other combination.
    Mixed,
    /// Reserved: [`classify_dynamics`] never returns it.
    GradientLike,
}

/// Rules, in order: no equilibria → `Divergent`; only centres →
/// `Oscillatory`; stable without unstable or saddle → `Convergent`;
/// unstable without stable → `Divergent`; else `Mixed`. Trajectories are
/// not inspected.
pub fn classify_dynamics(analysis: &FlowAnalysis) -> DynamicsType {
    if analysis.equilibria.is_empty() {
        return DynamicsType::Divergent;
    }
    let has = |t: EquilibriumType| analysis.classifications.contains(&t);
    let has_stable = has(EquilibriumType::Stable);
    let has_unstable = has(EquilibriumType::Unstable);
    let has_saddle = has(EquilibriumType::Saddle);
    let has_center = has(EquilibriumType::Center);

    if has_center && !has_stable && !has_unstable && !has_saddle {
        return DynamicsType::Oscillatory;
    }
    if has_stable && !has_unstable && !has_saddle {
        return DynamicsType::Convergent;
    }
    if has_unstable && !has_stable {
        return DynamicsType::Divergent;
    }
    DynamicsType::Mixed
}

/// First return to the hyperplane section `{x : (x − c)·n = 0}`.
///
/// Integrates with RK4 from `start` and returns the first point (linearly
/// interpolated between steps) where the signed distance `(x − c)·n`
/// crosses from **negative to positive** — the same direction each time,
/// so a periodic orbit started on or just past the section returns after
/// one full period. `None` if no such crossing occurs within `max_steps`.
///
/// Earlier releases accepted a crossing in either direction, so for a
/// circle orbit started on the section they returned the opposite side of
/// the circle after half a period.
pub fn poincare_return(
    vf: &VectorField,
    start: &DVector<f64>,
    section_normal: &DVector<f64>,
    section_point: &DVector<f64>,
    dt: f64,
    max_steps: usize,
) -> Option<DVector<f64>> {
    let curve = integral_curve(vf, start, dt, max_steps);
    let dist = |x: &DVector<f64>| (x - section_point).dot(section_normal);

    for w in curve.windows(2) {
        let (d0, d1) = (dist(&w[0]), dist(&w[1]));
        if d0 < 0.0 && d1 > 0.0 {
            let t = -d0 / (d1 - d0);
            return Some(&w[0] * (1.0 - t) + &w[1] * t);
        }
    }
    None
}

/// Mean log growth rate of consecutive step lengths along one trajectory:
/// `(1/(m·dt)) Σ ln(|x_{i} − x_{i−1}| / |x_{i−1} − x_{i−2}|)` over the `m`
/// terms with a nonzero previous step.
///
/// **This is not a Lyapunov-exponent estimator** in the Benettin/Wolf
/// sense (no tangent dynamics, no separation of nearby trajectories). It
/// equals the growth rate of the speed `|ẋ|`, which coincides with the
/// largest Lyapunov exponent only in special cases such as a 1-D linear
/// flow `ẋ = λx` (where it returns `λ`). Fewer than 3 points → 0.0.
pub fn lyapunov_exponent(trajectory: &[DVector<f64>], dt: f64) -> f64 {
    if trajectory.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut count = 0;
    for w in trajectory.windows(3) {
        let d0 = (&w[1] - &w[0]).norm();
        let d1 = (&w[2] - &w[1]).norm();
        if d0 > 1e-12 {
            sum += (d1 / d0).ln();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f64 * dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_step() {
        let vf = VectorField::new("constant", 2, |_: &DVector<f64>| {
            DVector::from_vec(vec![1.0, 0.0])
        });
        let mut agent = Agent::new(0, DVector::from_vec(vec![0.0, 0.0]));
        agent.step(&vf, 0.1);
        assert!((agent.position[0] - 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_agent_system() {
        let vf = VectorField::new("constant", 2, |_: &DVector<f64>| {
            DVector::from_vec(vec![1.0, 0.0])
        });
        let mut system = AgentSystem::new(vf);
        system.add_agent(DVector::from_vec(vec![0.0, 0.0]));
        system.add_agent(DVector::from_vec(vec![0.0, 1.0]));
        system.step(0.1);
        assert!((system.agents[0].position[0] - 0.1).abs() < 1e-10);
        assert!((system.agents[1].position[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_agent_clusters() {
        let vf = VectorField::new("zero", 2, |_: &DVector<f64>| DVector::zeros(2));
        let mut system = AgentSystem::new(vf);
        system.add_agent(DVector::from_vec(vec![0.0, 0.0]));
        system.add_agent(DVector::from_vec(vec![0.1, 0.0]));
        system.add_agent(DVector::from_vec(vec![5.0, 5.0]));
        let clusters = system.find_clusters(1.0);
        assert_eq!(clusters.len(), 2);
    }

    #[test]
    fn test_analyze_flow_radial() {
        let vf = VectorField::new("radial", 2, |p: &DVector<f64>| p.clone());
        let analysis = analyze_flow(&vf, &[(-1.0, 1.0), (-1.0, 1.0)], 20, 0.01, 10, 4);
        assert!(!analysis.equilibria.is_empty());
    }

    #[test]
    fn test_classify_dynamics_oscillatory() {
        let vf = crate::vector_field::rotational_vector_field();
        let analysis = analyze_flow(&vf, &[(-1.0, 1.0), (-1.0, 1.0)], 20, 0.01, 10, 4);
        let dynamics = classify_dynamics(&analysis);
        // Rotational field has center equilibrium
        assert!(dynamics == DynamicsType::Oscillatory || dynamics == DynamicsType::Mixed);
    }

    #[test]
    fn test_numerical_jacobian() {
        let vf = VectorField::new("linear", 2, |p: &DVector<f64>| {
            DVector::from_vec(vec![p[0], -p[1]])
        });
        let p = DVector::from_vec(vec![0.0, 0.0]);
        let jac = numerical_jacobian(&vf, &p, 1e-5);
        assert!((jac[(0, 0)] - 1.0).abs() < 1e-3);
        assert!((jac[(1, 1)] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_agent_rk4() {
        let vf = VectorField::new("constant", 2, |_: &DVector<f64>| {
            DVector::from_vec(vec![1.0, 0.0])
        });
        let mut agent = Agent::new(0, DVector::from_vec(vec![0.0, 0.0]));
        agent.step_rk4(&vf, 0.1);
        assert!((agent.position[0] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_lyapunov_exponent() {
        let trajectory: Vec<DVector<f64>> = (0..100)
            .map(|i| {
                let t = i as f64 * 0.01;
                DVector::from_vec(vec![t.exp(), 0.0])
            })
            .collect();
        let le = lyapunov_exponent(&trajectory, 0.01);
        // Should be positive (exponential growth)
        assert!(le > 0.0, "Lyapunov exponent should be positive, got {}", le);
    }

    #[test]
    fn test_agent_distance() {
        let a1 = Agent::new(0, DVector::from_vec(vec![0.0, 0.0]));
        let a2 = Agent::new(1, DVector::from_vec(vec![3.0, 4.0]));
        assert!((a1.distance_to(&a2) - 5.0).abs() < 1e-10);
    }
}
