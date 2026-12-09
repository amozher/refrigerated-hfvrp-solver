//! Each kind of invalid plan must be rejected with an explicit error.
mod common;
use common::*;
use vrp_laitier::ils::{solve, Params, Status};
use vrp_laitier::instance::Instance;
use vrp_laitier::plan::{Plan, PlanRoute};
use vrp_laitier::solution::Objective;
use vrp_laitier::validate::validate;

fn inst() -> Instance {
    let spec = Spec { caps: vec![(20, 10.0, 1.0), (20, 10.0, 1.0), (40, 20.0, 1.5)], max_duration: Some(1000.0), service: 1.0 };
    random_instance(6, 3, &spec)
}
fn plan(routes: &[(&str, &[&str])]) -> Plan {
    Plan {
        routes: routes
            .iter()
            .map(|(v, s)| PlanRoute { vehicle_id: v.to_string(), stops: s.iter().map(|x| x.to_string()).collect() })
            .collect(),
        ..Default::default()
    }
}
fn errs(i: &Instance, p: &Plan) -> Vec<String> {
    validate(i, p, Objective::Cost).errors
}

#[test]
fn accepts_solver_output() {
    let i = inst();
    let r = solve(&i, &Params { max_iters: Some(50), ..Default::default() });
    assert_eq!(r.status, Status::Feasible);
    let rep = validate(&i, &Plan::from_solution(&i, r.best.as_ref().unwrap()), Objective::Cost);
    assert!(rep.feasible, "{:?}", rep.errors);
    assert!((rep.objective_value - r.best.unwrap().total()).abs() < 1e-9);
}

#[test]
fn rejects_missing_and_duplicate_customers() {
    let i = inst();
    let e = errs(&i, &plan(&[("V3", &["1", "2", "3", "4", "5"])]));
    assert!(e.iter().any(|x| x.contains("customer 6 is not served")), "{e:?}");
    let e = errs(&i, &plan(&[("V3", &["1", "2", "3", "4", "5", "6"]), ("V1", &["2"])]));
    assert!(e.iter().any(|x| x.contains("customer 2 is served 2 times")), "{e:?}");
}

#[test]
fn rejects_unknown_stop_depot_and_vehicle_errors() {
    let mut i = inst();
    let all: &[&str] = &["1", "2", "3", "4", "5", "6"];
    assert!(errs(&i, &plan(&[("V9", all)])).iter().any(|x| x.contains("unknown vehicle")));
    assert!(errs(&i, &plan(&[("V3", &["1", "2", "3", "4", "5", "6", "99"])])).iter().any(|x| x.contains("unknown stop")));
    assert!(errs(&i, &plan(&[("V3", &["0", "1", "2", "3", "4", "5", "6"])])).iter().any(|x| x.contains("depot")));
    assert!(errs(&i, &plan(&[("V3", &["1", "2", "3"]), ("V3", &["4", "5", "6"])])).iter().any(|x| x.contains("more than one route")));
    i.vehicles[2].available = false;
    assert!(errs(&i, &plan(&[("V3", all)])).iter().any(|x| x.contains("not available")));
}

#[test]
fn rejects_overload_duration_and_missing_arc() {
    let mut i = inst();
    let all: &[&str] = &["1", "2", "3", "4", "5", "6"];
    i.vehicles[0].capacity = 1;
    assert!(errs(&i, &plan(&[("V1", all)])).iter().any(|x| x.contains("overload")));
    i.vehicles[2].max_duration = Some(1.0);
    assert!(errs(&i, &plan(&[("V3", all)])).iter().any(|x| x.contains("duration")));
    let n = i.n;
    i.dist[2 * n + 3] = f64::NAN;
    i.time[2 * n + 3] = f64::NAN;
    i.vehicles[2].max_duration = None;
    assert!(errs(&i, &plan(&[("V3", all)])).iter().any(|x| x.contains("missing arc 2 -> 3")));
}

#[test]
fn proven_infeasible_is_distinguished() {
    let mut i = inst();
    for v in &mut i.vehicles {
        v.capacity = 1;
    }
    let r = solve(&i, &Params { max_iters: Some(10), ..Default::default() });
    assert_eq!(r.status, Status::ProvenInfeasible);
    assert!(!r.proofs.is_empty());
}

#[test]
fn no_plan_found_is_not_a_proof() {
    // Total capacity and per-customer checks pass, but the bin packing is impossible:
    // demands 6,6,6 with two vehicles of capacity 9 (total 18 >= 18).
    let spec = Spec { caps: vec![(9, 0.0, 1.0), (9, 0.0, 1.0)], max_duration: None, service: 0.0 };
    let mut i = random_instance(3, 1, &spec);
    i.demand = vec![0, 6, 6, 6];
    assert!(i.infeasibility_proofs().is_empty());
    let r = solve(&i, &Params { max_iters: Some(10), construct_attempts: 5, ..Default::default() });
    assert_eq!(r.status, Status::NoPlanFound);
    assert!(r.proofs.is_empty());
}
