//! The solver must reach the exact optimum on small instances whose optimum is computed
//! by exhaustive enumeration.
mod common;
use common::*;
use vrp_laitier::ils::{solve, Method, Params, Status};
use vrp_laitier::solution::Objective;

fn check(n: usize, seed: u64, spec: &Spec) -> (Option<f64>, Status, Option<f64>) {
    let inst = random_instance(n, seed, spec);
    let opt = brute_force(&inst);
    let p = Params { method: Method::Ils, obj: Objective::Cost, seed, max_iters: Some(300), ..Default::default() };
    let r = solve(&inst, &p);
    (opt, r.status, r.best.map(|b| b.total()))
}

#[test]
fn reaches_optimum_heterogeneous_fleet() {
    let spec = Spec { caps: vec![(10, 0.0, 1.0), (15, 0.0, 1.3), (25, 0.0, 1.8)], max_duration: None, service: 0.0 };
    let mut solved = 0;
    for seed in 1..=20 {
        let (opt, st, got) = check(7, seed, &spec);
        match opt {
            Some(o) => {
                assert_eq!(st, Status::Feasible, "seed {seed}: optimum exists but no plan found");
                let g = got.unwrap();
                assert!((g - o).abs() < 1e-6, "seed {seed}: solver {g} vs optimum {o}");
                solved += 1;
            }
            None => assert_ne!(st, Status::Feasible, "seed {seed}: infeasible but solver claims a plan"),
        }
    }
    assert!(solved >= 10, "too few feasible test instances ({solved})");
}

#[test]
fn reaches_optimum_with_fixed_costs_and_duration() {
    let spec = Spec { caps: vec![(12, 50.0, 1.0), (12, 50.0, 1.0), (20, 80.0, 1.2)], max_duration: Some(220.0), service: 5.0 };
    for seed in 21..=40 {
        let (opt, st, got) = check(6, seed, &spec);
        match opt {
            Some(o) => {
                assert_eq!(st, Status::Feasible, "seed {seed}");
                assert!((got.unwrap() - o).abs() < 1e-6, "seed {seed}: {} vs {o}", got.unwrap());
            }
            None => assert_ne!(st, Status::Feasible, "seed {seed}"),
        }
    }
}

#[test]
fn same_seed_same_result() {
    let spec = Spec { caps: vec![(60, 0.0, 1.0), (80, 0.0, 1.5), (100, 0.0, 2.0)], max_duration: None, service: 0.0 };
    let inst = random_instance(25, 5, &spec);
    let p = Params { seed: 42, max_iters: Some(200), ..Default::default() };
    let a = solve(&inst, &p).best.unwrap();
    let b = solve(&inst, &p).best.unwrap();
    assert_eq!(a.routes, b.routes);
}

#[test]
fn ils_a_reaches_optimum() {
    let spec = Spec { caps: vec![(10, 0.0, 1.0), (15, 0.0, 1.3), (25, 0.0, 1.8)], max_duration: None, service: 0.0 };
    for seed in 41..=60 {
        let inst = random_instance(7, seed, &spec);
        let opt = brute_force(&inst);
        let p = Params { method: Method::IlsA, obj: Objective::Cost, seed, max_iters: Some(1000), ..Default::default() };
        let r = solve(&inst, &p);
        match opt {
            Some(o) => assert!((r.best.unwrap().total() - o).abs() < 1e-6, "seed {seed}"),
            None => assert_ne!(r.status, Status::Feasible, "seed {seed}"),
        }
    }
}

#[test]
fn granular_ils_a_reaches_optimum() {
    let spec = Spec { caps: vec![(10, 0.0, 1.0), (15, 0.0, 1.3), (25, 0.0, 1.8)], max_duration: None, service: 0.0 };
    for seed in 61..=80 {
        let inst = random_instance(7, seed, &spec);
        let opt = brute_force(&inst);
        let p = Params { method: Method::IlsA, seed, max_iters: Some(1000), granular: 3, ..Default::default() };
        let r = solve(&inst, &p);
        match opt {
            Some(o) => assert!((r.best.unwrap().total() - o).abs() < 1e-6, "seed {seed}"),
            None => assert_ne!(r.status, Status::Feasible, "seed {seed}"),
        }
    }
}

