#![allow(dead_code)]
use vrp_laitier::instance::{Instance, Vehicle};
use vrp_laitier::rng::Rng;
use vrp_laitier::solution::Objective;

pub struct Spec {
    pub caps: Vec<(i64, f64, f64)>, // capacity, fixed, var
    pub max_duration: Option<f64>,
    pub service: f64,
}

/// Random Euclidean instance with `n` customers on a 100x100 grid (integer coordinates).
pub fn random_instance(n: usize, seed: u64, spec: &Spec) -> Instance {
    let mut rng = Rng::new(seed);
    let mut xy = vec![(50.0, 50.0)];
    let mut demand = vec![0i64];
    for _ in 0..n {
        xy.push((rng.below(101) as f64, rng.below(101) as f64));
        demand.push(rng.range(1, 10) as i64);
    }
    let m = n + 1;
    let mut dist = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            dist[i * m + j] = ((xy[i].0 - xy[j].0).powi(2) + (xy[i].1 - xy[j].1).powi(2)).sqrt();
        }
    }
    let mut service = vec![spec.service; m];
    service[0] = 0.0;
    let vehicles = spec
        .caps
        .iter()
        .enumerate()
        .map(|(k, &(c, f, v))| Vehicle {
            id: format!("V{}", k + 1),
            capacity: c,
            fixed_cost: f,
            cost_per_dist: v,
            max_duration: spec.max_duration,
            available: true,
            co2_per_dist: 0.3 * v,
            refrig_per_hour: 0.05 * (k as f64 + 1.0),
            refrig_per_stop: 0.1,
            refrig_per_start: 1.0,
        })
        .collect();
    Instance::new(
        format!("rand{n}_{seed}"),
        (0..m).map(|i| i.to_string()).collect(),
        demand,
        service,
        dist.clone(),
        dist,
        vehicles,
    )
    .unwrap()
}

fn permute_best(inst: &Instance, v: usize, nodes: &mut Vec<usize>, k: usize, best: &mut f64, obj: Objective) {
    if k == nodes.len() {
        let s = vrp_laitier::solution::eval_seq(inst, nodes.iter().copied());
        if vrp_laitier::solution::route_feasible(inst, v, &s) {
            let c = vrp_laitier::solution::route_cost(inst, v, &s, obj);
            if c < *best {
                *best = c;
            }
        }
        return;
    }
    for i in k..nodes.len() {
        nodes.swap(k, i);
        permute_best(inst, v, nodes, k + 1, best, obj);
        nodes.swap(k, i);
    }
}

/// Exact optimum (cost objective) by enumeration; None if infeasible. For n <= 7.
pub fn brute_force(inst: &Instance) -> Option<f64> {
    brute_force_obj(inst, Objective::Cost)
}

/// Exact optimum for any objective by enumeration (route_cost is the objective's own
/// per-route term, recomputed from eval_seq). None if infeasible. For n <= 7.
pub fn brute_force_obj(inst: &Instance, obj: Objective) -> Option<f64> {
    let n = inst.n_customers();
    let full = (1usize << n) - 1;
    let m = inst.vehicles.len();
    // route[v][mask]
    let mut route = vec![vec![f64::INFINITY; full + 1]; m];
    for v in 0..m {
        route[v][0] = 0.0;
        for mask in 1..=full {
            let mut nodes: Vec<usize> = (0..n).filter(|b| mask >> b & 1 == 1).map(|b| b + 1).collect();
            let mut best = f64::INFINITY;
            permute_best(inst, v, &mut nodes, 0, &mut best, obj);
            route[v][mask] = best;
        }
    }
    // f[k][mask] = min cost to serve mask with vehicles k..m
    let mut f = vec![vec![f64::INFINITY; full + 1]; m + 1];
    f[m][0] = 0.0;
    for k in (0..m).rev() {
        for mask in 0..=full {
            let mut s = mask;
            let mut best = f64::INFINITY;
            loop {
                let c = route[k][s] + f[k + 1][mask & !s];
                if c < best {
                    best = c;
                }
                if s == 0 {
                    break;
                }
                s = (s - 1) & mask;
            }
            f[k][mask] = best;
        }
    }
    let r = f[0][full];
    r.is_finite().then_some(r)
}
