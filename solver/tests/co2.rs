//! CO2 model: hand-computed values, validator/solver agreement, exact optima for the
//! CO2 and weighted objectives on small instances.
mod common;
use common::*;
use vrp_laitier::ils::{solve, Method, Params, Status};
use vrp_laitier::plan::{Plan, PlanRoute};
use vrp_laitier::solution::Objective;
use vrp_laitier::validate::validate;

#[test]
fn validator_co2_matches_hand_computation() {
    let spec = Spec { caps: vec![(100, 10.0, 2.0)], max_duration: None, service: 3.0 };
    let i = random_instance(2, 5, &spec);
    let plan = Plan {
        routes: vec![PlanRoute { vehicle_id: "V1".into(), stops: vec!["1".into(), "2".into()] }],
        ..Default::default()
    };
    let r = validate(&i, &plan, Objective::Co2);
    assert!(r.feasible, "{:?}", r.errors);
    let d = i.d(0, 1) + i.d(1, 2) + i.d(2, 0);
    let t = d + 2.0 * 3.0; // travel time = distance in random instances, plus service
    let v = &i.vehicles[0];
    let traction = v.co2_per_dist * d;
    let refrig = v.refrig_per_hour * t + v.refrig_per_stop * 2.0 + v.refrig_per_start;
    assert!((r.total_co2_traction - traction).abs() < 1e-9);
    assert!((r.total_co2_refrig - refrig).abs() < 1e-9);
    assert!((r.objective_value - (traction + refrig)).abs() < 1e-9);
    let w = validate(&i, &plan, Objective::Weighted { wc: 0.25, we: 2.0 });
    assert!((w.objective_value - (0.25 * w.total_cost + 2.0 * w.total_co2)).abs() < 1e-9);
}

fn spec() -> Spec {
    Spec { caps: vec![(12, 20.0, 1.0), (15, 30.0, 1.4), (25, 60.0, 2.2)], max_duration: Some(400.0), service: 5.0 }
}

/// `runs` solver seeds per instance; the best of them must equal the optimum, and every run
/// must be feasible and agree with the validator.
/// Known limitation (2026-12-08): on 7-customer instances ILS-A caps its removal degree at n/2,
/// and a single 1000-iteration run can stay in a local optimum (e.g. instance seed 129 with the
/// CO2 objective: 14 of 30 runs optimal). Plain ILS (5 to 7 removals here) is checked per run.
fn check_optimum(obj: Objective, method: Method, seeds: std::ops::RangeInclusive<u64>, runs: u64) {
    let mut solved = 0;
    for seed in seeds {
        let inst = random_instance(7, seed, &spec());
        let opt = brute_force_obj(&inst, obj);
        let mut best_g = f64::INFINITY;
        for k in 0..runs {
            let p = Params { method, obj, seed: seed * 100 + k, max_iters: Some(1000), ..Default::default() };
            let r = solve(&inst, &p);
            if opt.is_none() {
                assert_ne!(r.status, Status::Feasible, "seed {seed}");
                continue;
            }
            assert_eq!(r.status, Status::Feasible, "seed {seed}");
            let best = r.best.unwrap();
            let g = best.total();
            let rep = validate(&inst, &Plan::from_solution(&inst, &best), obj);
            assert!(rep.feasible && (rep.objective_value - g).abs() < 1e-6 * (1.0 + g.abs()));
            best_g = best_g.min(g);
        }
        if let Some(o) = opt {
            assert!((best_g - o).abs() < 1e-6 * (1.0 + o.abs()), "seed {seed} {:?} {:?}: solver {best_g} vs optimum {o}", obj, method);
            solved += 1;
        }
    }
    assert!(solved >= 5, "too few feasible instances ({solved})");
}

#[test]
fn reaches_optimum_co2_objective() {
    check_optimum(Objective::Co2, Method::Ils, 101..=130, 1);
    check_optimum(Objective::Co2, Method::IlsA, 101..=130, 5);
}

#[test]
fn reaches_optimum_weighted_objective() {
    let w = Objective::Weighted { wc: 0.004, we: 0.03 };
    check_optimum(w, Method::Ils, 101..=130, 1);
    check_optimum(w, Method::IlsA, 101..=130, 5);
}

