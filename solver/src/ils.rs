//! Driver: construction, local search, and iterated ruin-and-recreate (ILS-RR).
//! Plain iterated local search with ruin-and-recreate perturbation. Not AILS-II.

use crate::construct::{construct, regret_insert};
use crate::instance::Instance;
use crate::ls::local_search;
use crate::rng::Rng;
use crate::solution::{Objective, Solution, EPS};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// regret-2 insertion only
    Greedy,
    /// regret-2 insertion + local search
    GreedyLs,
    /// greedy-ls + iterated ruin-and-recreate
    Ils,
    /// greedy-ls + ruin-and-recreate with AILS-inspired adaptive perturbation degree and
    /// acceptance criterion (see `adaptive.rs`). Not a reproduction of AILS / AILS-II.
    IlsA,
}

impl Method {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "greedy" => Ok(Method::Greedy),
            "greedy-ls" => Ok(Method::GreedyLs),
            "ils" => Ok(Method::Ils),
            "ils-a" => Ok(Method::IlsA),
            _ => Err(format!("unknown method `{s}` (greedy|greedy-ls|ils|ils-a)")),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Method::Greedy => "greedy",
            Method::GreedyLs => "greedy-ls",
            Method::Ils => "ils",
            Method::IlsA => "ils-a",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub method: Method,
    pub obj: Objective,
    pub seed: u64,
    /// Maximum ILS iterations (deterministic budget). None = unlimited.
    pub max_iters: Option<u64>,
    /// Wall-clock limit in seconds. None = unlimited. At least one budget must be set for ILS.
    pub time_limit: Option<f64>,
    pub construct_attempts: usize,
    pub ruin_min: usize,
    pub ruin_max: usize,
    /// Record-to-record acceptance: accept if cost < best * (1 + threshold * (1 - progress)).
    pub threshold: f64,
    /// Granular neighbourhood size (k nearest customers). 0 = full neighbourhoods.
    pub granular: usize,
    /// ILS-A only: probability of reinserting removed customers by greedy insertion in random
    /// order instead of regret-2 insertion (1.0 = always greedy).
    pub greedy_share: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            method: Method::Ils,
            obj: Objective::Cost,
            seed: 1,
            max_iters: Some(5000),
            time_limit: None,
            construct_attempts: 100,
            ruin_min: 5,
            ruin_max: 25,
            threshold: 0.01,
            granular: 0,
            greedy_share: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// a complete plan satisfying every constraint was found
    Feasible,
    /// the heuristic found no complete plan within its budget; this proves nothing
    NoPlanFound,
    /// a necessary condition fails: no feasible plan can exist
    ProvenInfeasible,
}

impl Status {
    pub fn name(&self) -> &'static str {
        match self {
            Status::Feasible => "feasible",
            Status::NoPlanFound => "no_plan_found",
            Status::ProvenInfeasible => "proven_infeasible",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RunResult {
    pub status: Status,
    pub proofs: Vec<String>,
    pub best: Option<Solution>,
    pub construct_attempts: usize,
    pub initial_cost: Option<f64>,
    pub iterations: u64,
    pub failed_recreates: u64,
    pub elapsed_s: f64,
    pub time_to_best_s: f64,
}

pub(crate) fn ruin(inst: &Instance, sol: &mut Solution, rng: &mut Rng, k: usize) {
    let assigned: Vec<usize> = sol.routes.iter().flatten().copied().collect();
    if assigned.is_empty() {
        return;
    }
    let k = k.min(assigned.len());
    let mut remove: Vec<usize> = Vec::with_capacity(k);
    if rng.unit() < 0.5 {
        // random removal
        let mut a = assigned.clone();
        rng.shuffle(&mut a);
        remove.extend_from_slice(&a[..k]);
    } else {
        // related removal: a seed customer and its nearest assigned neighbours
        let seed = assigned[rng.below(assigned.len())];
        let mut a = assigned.clone();
        a.sort_by(|&x, &y| inst.d(seed, x).total_cmp(&inst.d(seed, y)));
        remove.extend_from_slice(&a[..k]);
    }
    for v in 0..sol.routes.len() {
        let before = sol.routes[v].len();
        sol.routes[v].retain(|c| !remove.contains(c));
        if sol.routes[v].len() != before {
            sol.refresh(inst, v);
        }
    }
    sol.unassigned.extend_from_slice(&remove);
}

pub fn solve(inst: &Instance, p: &Params) -> RunResult {
    let t0 = Instant::now();
    let mut rng = Rng::new(p.seed);
    let proofs = inst.infeasibility_proofs();
    let mut res = RunResult {
        status: Status::NoPlanFound,
        proofs: proofs.clone(),
        best: None,
        construct_attempts: 0,
        initial_cost: None,
        iterations: 0,
        failed_recreates: 0,
        elapsed_s: 0.0,
        time_to_best_s: 0.0,
    };
    if !proofs.is_empty() {
        res.status = Status::ProvenInfeasible;
        res.elapsed_s = t0.elapsed().as_secs_f64();
        return res;
    }
    let (init, attempts) = construct(inst, p.obj, &mut rng, p.construct_attempts.max(1));
    res.construct_attempts = attempts;
    let Some(mut cur) = init else {
        res.elapsed_s = t0.elapsed().as_secs_f64();
        return res;
    };
    res.initial_cost = Some(cur.total());
    let nb = (p.granular > 0).then(|| crate::ls::Neighbors::new(inst, p.granular));
    if p.method != Method::Greedy {
        local_search(inst, &mut cur, &mut rng, nb.as_ref());
    }
    let mut best = cur.clone();
    res.time_to_best_s = t0.elapsed().as_secs_f64();

    if p.method == Method::IlsA {
        crate::adaptive::run(inst, p, &mut cur, &mut best, &mut res, &mut rng, t0, nb.as_ref());
    }
    if p.method == Method::Ils {
        assert!(
            p.max_iters.is_some() || p.time_limit.is_some(),
            "ILS needs an iteration or time budget"
        );
        let n = inst.n_customers();
        let (rmin, rmax) = (p.ruin_min.min(n).max(1), p.ruin_max.min(n).max(1));
        let (rmin, rmax) = (rmin.min(rmax), rmax);
        loop {
            let elapsed = t0.elapsed().as_secs_f64();
            let prog_it = p.max_iters.map(|m| res.iterations as f64 / m.max(1) as f64);
            let prog_t = p.time_limit.map(|t| elapsed / t.max(1e-9));
            let progress = prog_it.unwrap_or(0.0).max(prog_t.unwrap_or(0.0));
            if progress >= 1.0 {
                break;
            }
            res.iterations += 1;
            let mut s = cur.clone();
            let k = rng.range(rmin, rmax);
            ruin(inst, &mut s, &mut rng, k);
            if !regret_insert(inst, &mut s, &mut rng, 0.1) {
                res.failed_recreates += 1;
                continue;
            }
            local_search(inst, &mut s, &mut rng, nb.as_ref());
            let limit = best.total() * (1.0 + p.threshold * (1.0 - progress));
            if s.total() < best.total() - EPS {
                best = s.clone();
                res.time_to_best_s = t0.elapsed().as_secs_f64();
                cur = s;
            } else if s.total() < cur.total() - EPS || s.total() <= limit {
                cur = s;
            }
        }
    }
    debug_assert!(best.is_complete() && best.all_routes_feasible(inst));
    res.status = Status::Feasible;
    res.best = Some(best);
    res.elapsed_s = t0.elapsed().as_secs_f64();
    res
}
