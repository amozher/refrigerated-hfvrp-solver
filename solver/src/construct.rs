//! Regret-2 insertion: repeatedly insert the unassigned customer whose best and second-best
//! feasible insertions differ the most. Customers with a single feasible option go first.

use crate::instance::Instance;
use crate::rng::Rng;
use crate::solution::{route_cost, Objective, RouteStats, Solution, EPS};

/// Cost delta of inserting `u` at position `p` of route `v`, or None if infeasible.
#[inline]
pub fn insertion_delta(inst: &Instance, sol: &Solution, v: usize, u: usize, p: usize) -> Option<f64> {
    let veh = &inst.vehicles[v];
    if !veh.available {
        return None;
    }
    let st = &sol.stats[v];
    if st.load + inst.demand[u] > veh.capacity {
        return None;
    }
    let r = &sol.routes[v];
    let prev = if p == 0 { 0 } else { r[p - 1] };
    let next = if p == r.len() { 0 } else { r[p] };
    if !inst.arc_ok(prev, u) || !inst.arc_ok(u, next) {
        return None;
    }
    let dd = inst.d(prev, u) + inst.d(u, next) - inst.d(prev, next);
    let dt = inst.t(prev, u) + inst.service[u] + inst.t(u, next) - inst.t(prev, next);
    if let Some(m) = veh.max_duration {
        if st.time + dt > m + EPS {
            return None;
        }
    }
    let new = RouteStats {
        load: st.load + inst.demand[u],
        dist: st.dist + dd,
        time: st.time + dt,
        arcs_ok: true,
        empty: false,
        stops: st.stops + 1,
    };
    Some(route_cost(inst, v, &new, sol.obj) - sol.costs[v])
}

/// Route slots worth trying: every non-empty available route, plus one empty
/// representative per distinct vehicle type (identical empty vehicles are interchangeable).
pub fn candidate_slots(inst: &Instance, sol: &Solution) -> Vec<usize> {
    let mut out = Vec::new();
    let mut sigs: Vec<(i64, u64, u64, u64)> = Vec::new();
    for (v, veh) in inst.vehicles.iter().enumerate() {
        if !veh.available {
            continue;
        }
        if !sol.routes[v].is_empty() {
            out.push(v);
            continue;
        }
        let sig = (
            veh.capacity,
            veh.fixed_cost.to_bits(),
            veh.cost_per_dist.to_bits(),
            veh.max_duration.unwrap_or(f64::INFINITY).to_bits(),
        );
        if !sigs.contains(&sig) {
            sigs.push(sig);
            out.push(v);
        }
    }
    out
}

pub fn insert_at(inst: &Instance, sol: &mut Solution, v: usize, u: usize, p: usize) {
    sol.routes[v].insert(p, u);
    sol.refresh(inst, v);
}

/// Insert all of `sol.unassigned`. Returns true if every customer was inserted.
/// `noise` multiplies each candidate cost by a factor in [1-noise, 1+noise].
pub fn regret_insert(inst: &Instance, sol: &mut Solution, rng: &mut Rng, noise: f64) -> bool {
    let big = 1e15;
    while !sol.unassigned.is_empty() {
        let slots = candidate_slots(inst, sol);
        let mut pick: Option<(usize, usize, usize, f64)> = None; // (k in unassigned, v, p, score)
        for (k, &u) in sol.unassigned.iter().enumerate() {
            let (mut b1, mut b2) = (f64::INFINITY, f64::INFINITY);
            let mut where1 = (usize::MAX, 0);
            for &v in &slots {
                // second-best is taken across routes only (regret between routes)
                let mut route_best = f64::INFINITY;
                let mut route_pos = 0;
                for p in 0..=sol.routes[v].len() {
                    if let Some(mut c) = insertion_delta(inst, sol, v, u, p) {
                        if noise > 0.0 {
                            c *= 1.0 + noise * (2.0 * rng.unit() - 1.0);
                        }
                        if c < route_best {
                            route_best = c;
                            route_pos = p;
                        }
                    }
                }
                if route_best < b1 {
                    b2 = b1;
                    b1 = route_best;
                    where1 = (v, route_pos);
                } else if route_best < b2 {
                    b2 = route_best;
                }
            }
            if !b1.is_finite() {
                return false; // u cannot be inserted anywhere
            }
            let score = if b2.is_finite() { b2 - b1 } else { big - b1 };
            if pick.is_none_or(|(_, _, _, s)| score > s) {
                pick = Some((k, where1.0, where1.1, score));
            }
        }
        let (k, v, p, _) = pick.expect("non-empty unassigned");
        let u = sol.unassigned.swap_remove(k);
        insert_at(inst, sol, v, u, p);
    }
    true
}

/// Insert all of `sol.unassigned` one by one in random order, each at its cheapest feasible
/// position (costs multiplied by a factor in [1-noise, 1+noise]). Cheaper and more diverse
/// than regret insertion. Returns true if every customer was inserted.
pub fn greedy_insert(inst: &Instance, sol: &mut Solution, rng: &mut Rng, noise: f64) -> bool {
    rng.shuffle(&mut sol.unassigned);
    while let Some(u) = sol.unassigned.pop() {
        let slots = candidate_slots(inst, sol);
        let mut best = (f64::INFINITY, usize::MAX, 0);
        for &v in &slots {
            for p in 0..=sol.routes[v].len() {
                if let Some(mut c) = insertion_delta(inst, sol, v, u, p) {
                    if noise > 0.0 {
                        c *= 1.0 + noise * (2.0 * rng.unit() - 1.0);
                    }
                    if c < best.0 {
                        best = (c, v, p);
                    }
                }
            }
        }
        if best.1 == usize::MAX {
            sol.unassigned.push(u);
            return false;
        }
        insert_at(inst, sol, best.1, u, best.2);
    }
    true
}

/// Build an initial complete solution. The first attempt is deterministic (no noise);
/// later attempts shuffle the customer order and add noise. Returns the solution and the
/// number of attempts used, or None after `max_attempts` failures.
pub fn construct(
    inst: &Instance,
    obj: Objective,
    rng: &mut Rng,
    max_attempts: usize,
) -> (Option<Solution>, usize) {
    for a in 0..max_attempts {
        let mut sol = Solution::empty(inst, obj);
        let noise = if a == 0 { 0.0 } else { (0.05 * a as f64).min(0.5) };
        if a > 0 {
            rng.shuffle(&mut sol.unassigned);
        }
        if regret_insert(inst, &mut sol, rng, noise) {
            return (Some(sol), a + 1);
        }
    }
    (None, max_attempts)
}
