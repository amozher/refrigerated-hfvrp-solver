//! ILS-A: ruin-and-recreate with two mechanisms taken from AILS (Máximo, Cordeau & Nascimento,
//! AILS for the HFVRP, arXiv:2111.12821):
//!
//! 1. Adaptive perturbation degree. Each removal heuristic H (concentric, random, sequence) has
//!    its own degree ω_H. Every `gamma` uses of H: ω_H ← min(n, max(1, ω_H · d_β / d̄_H)),
//!    where d̄_H is the mean distance between the reference solution and the solution obtained
//!    after perturbation + local search, and the distance is the number of edges in the
//!    symmetric difference of the two edge sets.
//! 2. Acceptance criterion. The new solution becomes the reference if its cost is
//!    ≤ b = f_min + η (f_avg − f_min), where f_min is the best cost of the last `lambda`
//!    local optima and f_avg their running mean (cumulative for the first `lambda` iterations,
//!    exponential with weight 1/lambda afterwards).
//!
//! Deliberate differences from AILS (to report in the paper): reinsertion is a cheapest
//! insertion in random order with 10% cost noise (`greedy_share`, default 1.0) or our noisy
//! regret-2 insertion, instead of AILS's own insertion criteria; there is no feasibility phase (an
//! infeasible recreation is retried once without noise, then discarded, and the degree ω_H of the
//! heuristic used is multiplied by 0.9); d_β and ω are capped at n/2 (matters only for n < 30); the local search is our first-improvement VND without
//! granular neighbourhoods; the stopping rule is an iteration or time budget. Hence the name
//! ILS-A, never "AILS".

use crate::construct::{greedy_insert, regret_insert};
use crate::ils::{Params, RunResult};
use crate::instance::Instance;
use crate::ls::local_search;
use crate::rng::Rng;
use crate::solution::{Solution, EPS};
use std::time::Instant;

pub const D_BETA: f64 = 15.0;
pub const ETA: f64 = 0.2;
pub const GAMMA: usize = 20;
pub const LAMBDA: usize = 100;
/// Our addition (no feasibility phase): factor applied to ω_H after a failed recreation.
pub const FAIL_SHRINK: f64 = 0.9;

fn edges(sol: &Solution) -> Vec<(usize, usize)> {
    let mut e = Vec::new();
    for r in sol.routes.iter().filter(|r| !r.is_empty()) {
        let mut prev = 0;
        for &c in r.iter().chain(std::iter::once(&0)) {
            e.push((prev.min(c), prev.max(c)));
            prev = c;
        }
    }
    e.sort_unstable();
    e
}

/// Size of the multiset symmetric difference of the two edge sets.
pub fn distance(a: &Solution, b: &Solution) -> usize {
    let (x, y) = (edges(a), edges(b));
    let (mut i, mut j, mut d) = (0, 0, 0);
    while i < x.len() && j < y.len() {
        match x[i].cmp(&y[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                d += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                d += 1;
                j += 1;
            }
        }
    }
    d + (x.len() - i) + (y.len() - j)
}

fn remove(inst: &Instance, sol: &mut Solution, rem: &[usize]) {
    for v in 0..sol.routes.len() {
        let before = sol.routes[v].len();
        sol.routes[v].retain(|c| !rem.contains(c));
        if sol.routes[v].len() != before {
            sol.refresh(inst, v);
        }
    }
    sol.unassigned.extend_from_slice(rem);
}

/// H1 concentric, H2 random, H3 sequence (adjacent customers of one route, continuing
/// in other routes if the route is shorter than ω).
fn perturb(inst: &Instance, sol: &mut Solution, rng: &mut Rng, h: usize, omega: usize) {
    let assigned: Vec<usize> = sol.routes.iter().flatten().copied().collect();
    if assigned.is_empty() {
        return;
    }
    let k = omega.clamp(1, assigned.len());
    let mut rem: Vec<usize> = Vec::with_capacity(k);
    match h {
        0 => {
            let seed = assigned[rng.below(assigned.len())];
            let mut a = assigned.clone();
            a.sort_by(|&x, &y| inst.d(seed, x).total_cmp(&inst.d(seed, y)));
            rem.extend_from_slice(&a[..k]);
        }
        1 => {
            let mut a = assigned.clone();
            rng.shuffle(&mut a);
            rem.extend_from_slice(&a[..k]);
        }
        _ => {
            let mut used: Vec<usize> =
                (0..sol.routes.len()).filter(|&v| !sol.routes[v].is_empty()).collect();
            rng.shuffle(&mut used);
            for v in used {
                let r = &sol.routes[v];
                let start = rng.below(r.len());
                for t in 0..r.len() {
                    if rem.len() == k {
                        break;
                    }
                    rem.push(r[(start + t) % r.len()]);
                }
                if rem.len() == k {
                    break;
                }
            }
        }
    }
    remove(inst, sol, &rem);
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    inst: &Instance,
    p: &Params,
    cur: &mut Solution,
    best: &mut Solution,
    res: &mut RunResult,
    rng: &mut Rng,
    t0: Instant,
    nb: Option<&crate::ls::Neighbors>,
) {
    assert!(p.max_iters.is_some() || p.time_limit.is_some(), "ILS-A needs a budget");
    let n = inst.n_customers();
    // Our adaptation for small instances: the target distance and the degree are capped at n/2,
    // otherwise ω saturates at n (full rebuild) when d_β cannot be reached. No effect for n >= 30.
    let half = (n as f64 / 2.0).max(1.0);
    let d_beta = D_BETA.min(half);
    let mut omega = [d_beta; 3];
    let mut dist_sum = [0.0f64; 3];
    let mut uses = [0usize; 3];
    let mut f_avg = cur.total();
    let mut recent: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    let mut it_ls = 0usize;
    loop {
        let elapsed = t0.elapsed().as_secs_f64();
        let prog_it = p.max_iters.map(|m| res.iterations as f64 / m.max(1) as f64);
        let prog_t = p.time_limit.map(|t| elapsed / t.max(1e-9));
        if prog_it.unwrap_or(0.0).max(prog_t.unwrap_or(0.0)) >= 1.0 {
            break;
        }
        res.iterations += 1;
        let h = rng.below(3);
        let mut s = cur.clone();
        perturb(inst, &mut s, rng, h, omega[h].round() as usize);
        let backup = s.clone();
        let ok = if rng.unit() < p.greedy_share {
            greedy_insert(inst, &mut s, rng, 0.1)
        } else {
            regret_insert(inst, &mut s, rng, 0.1)
        };
        if !ok {
            // retry once with deterministic regret insertion; if it still fails, shrink ω_H
            s = backup;
            if !regret_insert(inst, &mut s, rng, 0.0) {
                res.failed_recreates += 1;
                omega[h] = (omega[h] * FAIL_SHRINK).max(1.0);
                continue;
            }
        }
        local_search(inst, &mut s, rng, nb);
        // adaptive perturbation degree
        dist_sum[h] += distance(&s, cur) as f64;
        uses[h] += 1;
        if uses[h] == GAMMA {
            let mean = (dist_sum[h] / GAMMA as f64).max(1.0);
            omega[h] = (omega[h] * d_beta / mean).clamp(1.0, half);
            dist_sum[h] = 0.0;
            uses[h] = 0;
        }
        // acceptance statistics over local optima
        let f = s.total();
        it_ls += 1;
        if it_ls <= LAMBDA {
            f_avg += (f - f_avg) / it_ls as f64;
        } else {
            f_avg += (f - f_avg) / LAMBDA as f64;
        }
        recent.push_back(f);
        if recent.len() > LAMBDA {
            recent.pop_front();
        }
        let f_min = recent.iter().copied().fold(f64::INFINITY, f64::min);
        let threshold = f_min + ETA * (f_avg - f_min);
        if f < best.total() - EPS {
            *best = s.clone();
            res.time_to_best_s = t0.elapsed().as_secs_f64();
        }
        if f <= threshold + EPS {
            *cur = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edge_distance() {
        let mut a = Solution {
            obj: crate::solution::Objective::Cost,
            routes: vec![vec![1, 2, 3], vec![]],
            stats: vec![Default::default(); 2],
            costs: vec![0.0; 2],
            unassigned: vec![],
        };
        let b = a.clone();
        assert_eq!(distance(&a, &b), 0);
        a.routes = vec![vec![1, 3, 2], vec![]]; // edges 0-1,1-3,3-2,2-0 vs 0-1,1-2,2-3,3-0
        assert_eq!(distance(&a, &b), 4);
    }
}
