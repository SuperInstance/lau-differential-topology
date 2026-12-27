//! Prints the numbers quoted in the README worked example.
use lau_differential_topology::*;
use nalgebra::DVector;

fn main() {
    let vf = rotational_vector_field();
    let r = poincare_return(
        &vf,
        &DVector::from_vec(vec![1.0, 0.0]),
        &DVector::from_vec(vec![0.0, 1.0]),
        &DVector::zeros(2),
        0.01,
        1000,
    )
    .unwrap();
    println!("poincare return = ({:.9}, {:.3e})", r[0], r[1]);
    let tau = 2.0 * std::f64::consts::PI;
    let li = line_integral(
        &|p: &DVector<f64>| DVector::from_vec(vec![-p[1], p[0]]),
        &|t| DVector::from_vec(vec![t.cos(), t.sin()]),
        &|t| DVector::from_vec(vec![-t.sin(), t.cos()]),
        0.0,
        tau,
        64,
    );
    println!("green line integral n=64: {:.15} err {:.3e}", li, li - tau);
    let wn = winding_number(
        &|t| DVector::from_vec(vec![(2.0 * t).cos(), (2.0 * t).sin()]),
        &|t| DVector::from_vec(vec![-2.0 * (2.0 * t).sin(), 2.0 * (2.0 * t).cos()]),
        &DVector::zeros(2),
        64,
    );
    println!("winding double loop n=64: {:.15}", wn);
    let a = integrate_2d(&|x, y| x * y, 0.0, 1.0, 0.0, 1.0, 10);
    println!("int xy n=10: {:.15}", a);
}
