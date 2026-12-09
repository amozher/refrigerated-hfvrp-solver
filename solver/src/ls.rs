//! Local search, first improvement. Neighbourhoods:
//! Shift (relocate one customer, intra/inter route, including to an unused vehicle),
//! Swap (exchange two customers between routes), 2-opt (intra-route reversal),
//! 2-opt* (exchange route tails), and vehicle exchange (swap the vehicles of two routes).
//! Only feasible moves are accepted; every accepted move strictly decreases the objective.

use crate::construct::candidate_slots;
use crate::instance::Instance;
use crate::rng::Rng;
use crate::solution::{eval_seq, route_cost, route_feasible, RouteStats, Solution, EPS};

/// Granular neighbourhoods: for each customer, its `k` nearest customers (by distance,
/// both directions averaged). Moves are only tried when they create an arc towards one of them.
pub struct Neighbors {
    pub lists: Vec<Vec<usize>>,
}

impl Neighbors {
    pub fn new(inst: &Instance, k: usize) -> Self {
        let mut lists = vec![Vec::new(); inst.n];
        for u in 1..inst.n {
            let mut c: Vec<usize> = (1..inst.n).filter(|&v| v != u && inst.arc_ok(u, v)).collect();
            c.sort_by(|&a, &b| {
                (inst.d(u, a) + inst.d(a, u)).total_cmp(&(inst.d(u, b) + inst.d(b, u)))
            });
            c.truncate(k);
            lists[u] = c;
        }
        Neighbors { lists }
    }
}

/// loc[c] = (route, position) of customer c.
fn locate(sol: &Solution, n: usize) -> Vec<(usize, usize)> {
    let mut loc = vec![(usize::MAX, 0); n];
    for (v, r) in sol.routes.iter().enumerate() {
        for (i, &c) in r.iter().enumerate() {
            loc[c] = (v, i);
        }
    }
    loc
}

#[inline]
fn cost_if(inst: &Instance, sol: &Solution, v: usize, s: &RouteStats) -> Option<f64> {
    if route_feasible(inst, v, s) {
        Some(route_cost(inst, v, s, sol.obj))
    } else {
        None
    }
}

fn shift(inst: &Instance, sol: &mut Solution, rng: &mut Rng, nb: Option<&Neighbors>) -> bool {
    let mut pos: Vec<(usize, usize)> = Vec::new();
    for (v, r) in sol.routes.iter().enumerate() {
        for i in 0..r.len() {
            pos.push((v, i));
        }
    }
    rng.shuffle(&mut pos);
    let slots = candidate_slots(inst, sol);
    let empty_slots: Vec<usize> = slots.iter().copied().filter(|&v| sol.routes[v].is_empty()).collect();
    let loc = if nb.is_some() { locate(sol, inst.n) } else { Vec::new() };
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for &(a, i) in &pos {
        let ra = &sol.routes[a];
        let u = ra[i];
        let prev = if i == 0 { 0 } else { ra[i - 1] };
        let next = if i + 1 == ra.len() { 0 } else { ra[i + 1] };
        let sa = sol.stats[a];
        // A without u
        let a_new = if ra.len() == 1 {
            eval_seq(inst, std::iter::empty())
        } else {
            RouteStats {
                load: sa.load - inst.demand[u],
                dist: sa.dist + inst.d(prev, next) - inst.d(prev, u) - inst.d(u, next),
                time: sa.time + inst.t(prev, next)
                    - inst.t(prev, u)
                    - inst.service[u]
                    - inst.t(u, next),
                arcs_ok: inst.arc_ok(prev, next),
                empty: false,
                stops: sa.stops - 1,
            }
        };
        let Some(ca_new) = cost_if(inst, sol, a, &a_new) else { continue };
        let gain_a = ca_new - sol.costs[a];
        // inter-route candidates (route, position)
        cands.clear();
        match nb {
            None => {
                for &b in &slots {
                    if b != a {
                        for j in 0..=sol.routes[b].len() {
                            cands.push((b, j));
                        }
                    }
                }
            }
            Some(nb) => {
                for &w in &nb.lists[u] {
                    let (b, pw) = loc[w];
                    if b != a && b != usize::MAX {
                        cands.push((b, pw));
                        cands.push((b, pw + 1));
                    }
                }
                for &b in &empty_slots {
                    if b != a {
                        cands.push((b, 0));
                    }
                }
            }
        }
        for &(b, j) in &cands {
            {
            let vb = &inst.vehicles[b];
            let sb = sol.stats[b];
            if sb.load + inst.demand[u] > vb.capacity {
                continue;
            }
            let rb = &sol.routes[b];
                let p = if j == 0 { 0 } else { rb[j - 1] };
                let q = if j == rb.len() { 0 } else { rb[j] };
                if !inst.arc_ok(p, u) || !inst.arc_ok(u, q) {
                    continue;
                }
                let nbs = RouteStats {
                    load: sb.load + inst.demand[u],
                    dist: sb.dist + inst.d(p, u) + inst.d(u, q) - inst.d(p, q),
                    time: sb.time + inst.t(p, u) + inst.service[u] + inst.t(u, q) - inst.t(p, q),
                    arcs_ok: true,
                    empty: false,
                    stops: sb.stops + 1,
                };
                let Some(cb_new) = cost_if(inst, sol, b, &nbs) else { continue };
                if gain_a + cb_new - sol.costs[b] < -EPS {
                    sol.routes[a].remove(i);
                    sol.routes[b].insert(j, u);
                    sol.refresh(inst, a);
                    sol.refresh(inst, b);
                    return true;
                }
            }
        }
        // intra-route: move u to position j of the route without u (O(1) evaluation)
        let ra = &sol.routes[a];
        let len1 = ra.len() - 1; // length without u
        let at = |k: usize| -> usize { if k < i { ra[k] } else { ra[k + 1] } };
        let rem_d = inst.d(prev, next) - inst.d(prev, u) - inst.d(u, next);
        let rem_t = inst.t(prev, next) - inst.t(prev, u) - inst.t(u, next);
        let rem_ok = inst.arc_ok(prev, next);
        for j in 0..=len1 {
            if j == i {
                continue; // same position
            }
            let p = if j == 0 { 0 } else { at(j - 1) };
            let q = if j == len1 { 0 } else { at(j) };
            if !rem_ok || !inst.arc_ok(p, u) || !inst.arc_ok(u, q) {
                continue;
            }
            let st = RouteStats {
                load: sa.load,
                dist: sa.dist + rem_d + inst.d(p, u) + inst.d(u, q) - inst.d(p, q),
                time: sa.time + rem_t + inst.t(p, u) + inst.t(u, q) - inst.t(p, q),
                arcs_ok: true,
                empty: false,
                stops: sa.stops,
            };
            if let Some(c) = cost_if(inst, sol, a, &st) {
                if c - sol.costs[a] < -EPS {
                    let r = &mut sol.routes[a];
                    r.remove(i);
                    r.insert(j, u);
                    sol.refresh(inst, a);
                    return true;
                }
            }
        }
    }
    false
}

fn repl_stats(inst: &Instance, r: &[usize], s: &RouteStats, i: usize, new: usize) -> RouteStats {
    let old = r[i];
    let p = if i == 0 { 0 } else { r[i - 1] };
    let q = if i + 1 == r.len() { 0 } else { r[i + 1] };
    RouteStats {
        load: s.load - inst.demand[old] + inst.demand[new],
        dist: s.dist - inst.d(p, old) - inst.d(old, q) + inst.d(p, new) + inst.d(new, q),
        time: s.time - inst.t(p, old) - inst.service[old] - inst.t(old, q)
            + inst.t(p, new)
            + inst.service[new]
            + inst.t(new, q),
        arcs_ok: inst.arc_ok(p, new) && inst.arc_ok(new, q),
        empty: false,
        stops: s.stops,
    }
}

/// Try swapping customers at (a,i) and (b,j); apply if improving.
fn try_swap(inst: &Instance, sol: &mut Solution, a: usize, i: usize, b: usize, j: usize) -> bool {
    let (u, w) = (sol.routes[a][i], sol.routes[b][j]);
    let na = repl_stats(inst, &sol.routes[a], &sol.stats[a], i, w);
    let Some(ca) = cost_if(inst, sol, a, &na) else { return false };
    let nbs = repl_stats(inst, &sol.routes[b], &sol.stats[b], j, u);
    let Some(cb) = cost_if(inst, sol, b, &nbs) else { return false };
    if ca + cb - sol.costs[a] - sol.costs[b] < -EPS {
        sol.routes[a][i] = w;
        sol.routes[b][j] = u;
        sol.refresh(inst, a);
        sol.refresh(inst, b);
        return true;
    }
    false
}

fn swap_granular(inst: &Instance, sol: &mut Solution, rng: &mut Rng, nb: &Neighbors) -> bool {
    let loc = locate(sol, inst.n);
    let mut custs: Vec<usize> = (1..inst.n).filter(|&c| loc[c].0 != usize::MAX).collect();
    rng.shuffle(&mut custs);
    for u in custs {
        let (a, i) = loc[u];
        for &w in &nb.lists[u] {
            let (b, j) = loc[w];
            if b == usize::MAX || b == a {
                continue;
            }
            // swapping u and w creates arcs next to w's old neighbours; also try w's neighbours' side
            if try_swap(inst, sol, a, i, b, j) {
                return true;
            }
        }
    }
    false
}

/// Prefix and suffix statistics of a route, for O(1) evaluation of route concatenations.
/// pre[k]: depot -> r[0..k] (no return); suf[k]: r[k..] -> depot. Each entry: (load, dist, time, arcs_ok).
struct Cut {
    pre: Vec<(i64, f64, f64, bool)>,
    suf: Vec<(i64, f64, f64, bool)>,
}

impl Cut {
    fn new(inst: &Instance, r: &[usize]) -> Self {
        let l = r.len();
        let mut pre = Vec::with_capacity(l + 1);
        pre.push((0, 0.0, 0.0, true));
        let mut prev = 0;
        for &c in r {
            let (ld, d, t, ok) = *pre.last().unwrap();
            pre.push((ld + inst.demand[c], d + inst.d(prev, c), t + inst.t(prev, c) + inst.service[c], ok && inst.arc_ok(prev, c)));
            prev = c;
        }
        let mut suf = vec![(0, 0.0, 0.0, true); l + 1];
        let mut next = 0;
        for k in (0..l).rev() {
            let c = r[k];
            let (ld, d, t, ok) = suf[k + 1];
            suf[k] = (ld + inst.demand[c], d + inst.d(c, next), t + inst.service[c] + inst.t(c, next), ok && inst.arc_ok(c, next));
            next = c;
        }
        Cut { pre, suf }
    }
}

/// Stats of ra[..i] + rb[j..] in O(1).
#[inline]
fn join(inst: &Instance, ra: &[usize], ca: &Cut, i: usize, rb: &[usize], cb: &Cut, j: usize) -> RouteStats {
    if i == 0 && j == rb.len() {
        return eval_seq(inst, std::iter::empty());
    }
    let last = if i == 0 { 0 } else { ra[i - 1] };
    let first = if j == rb.len() { 0 } else { rb[j] };
    let (l1, d1, t1, o1) = ca.pre[i];
    let (l2, d2, t2, o2) = cb.suf[j];
    // when j == len(rb), suf[j] is empty and the link last -> first is last -> depot
    RouteStats {
        load: l1 + l2,
        dist: d1 + inst.d(last, first) + d2,
        time: t1 + inst.t(last, first) + t2,
        arcs_ok: o1 && o2 && inst.arc_ok(last, first),
        empty: false,
        stops: i + rb.len() - j,
    }
}

fn two_opt_star_granular(inst: &Instance, sol: &mut Solution, rng: &mut Rng, nb: &Neighbors) -> bool {
    let loc = locate(sol, inst.n);
    let empty: Vec<usize> = candidate_slots(inst, sol).into_iter().filter(|&v| sol.routes[v].is_empty()).collect();
    let cuts: Vec<Cut> = sol.routes.iter().map(|r| Cut::new(inst, r)).collect();
    let mut custs: Vec<usize> = (1..inst.n).filter(|&c| loc[c].0 != usize::MAX).collect();
    rng.shuffle(&mut custs);
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for x in custs {
        let (a, px) = loc[x];
        let i = px + 1; // A' = A[..i] + B[j..] creates arc x -> B[j]
        cands.clear();
        for &w in &nb.lists[x] {
            let (b, pw) = loc[w];
            if b != usize::MAX && b != a {
                cands.push((b, pw));
            }
        }
        for &e in &empty {
            if e != a {
                cands.push((e, 0));
            }
        }
        for &(b, j) in &cands {
            let (ra, rb) = (&sol.routes[a], &sol.routes[b]);
            if (i == ra.len() && j == rb.len()) || (i == 0 && j == 0) {
                continue;
            }
            let na = join(inst, ra, &cuts[a], i, rb, &cuts[b], j);
            let Some(ca) = cost_if(inst, sol, a, &na) else { continue };
            let nbs = join(inst, rb, &cuts[b], j, ra, &cuts[a], i);
            let Some(cb) = cost_if(inst, sol, b, &nbs) else { continue };
            if ca + cb - sol.costs[a] - sol.costs[b] < -EPS {
                let new_a: Vec<usize> = ra[..i].iter().chain(rb[j..].iter()).copied().collect();
                let new_b: Vec<usize> = rb[..j].iter().chain(ra[i..].iter()).copied().collect();
                sol.routes[a] = new_a;
                sol.routes[b] = new_b;
                sol.refresh(inst, a);
                sol.refresh(inst, b);
                return true;
            }
        }
    }
    false
}

fn swap(inst: &Instance, sol: &mut Solution, rng: &mut Rng) -> bool {
    let used: Vec<usize> = (0..sol.routes.len()).filter(|&v| !sol.routes[v].is_empty()).collect();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for x in 0..used.len() {
        for y in x + 1..used.len() {
            pairs.push((used[x], used[y]));
        }
    }
    rng.shuffle(&mut pairs);
    let repl = |r: &Vec<usize>, s: &RouteStats, i: usize, new: usize| -> RouteStats {
        let old = r[i];
        let p = if i == 0 { 0 } else { r[i - 1] };
        let q = if i + 1 == r.len() { 0 } else { r[i + 1] };
        RouteStats {
            load: s.load - inst.demand[old] + inst.demand[new],
            dist: s.dist - inst.d(p, old) - inst.d(old, q) + inst.d(p, new) + inst.d(new, q),
            time: s.time - inst.t(p, old) - inst.service[old] - inst.t(old, q)
                + inst.t(p, new)
                + inst.service[new]
                + inst.t(new, q),
            arcs_ok: inst.arc_ok(p, new) && inst.arc_ok(new, q),
            empty: false,
            stops: s.stops,
        }
    };
    for &(a, b) in &pairs {
        let (ra, rb) = (&sol.routes[a], &sol.routes[b]);
        for i in 0..ra.len() {
            for j in 0..rb.len() {
                let (u, w) = (ra[i], rb[j]);
                let na = repl(ra, &sol.stats[a], i, w);
                let Some(ca) = cost_if(inst, sol, a, &na) else { continue };
                let nb = repl(rb, &sol.stats[b], j, u);
                let Some(cb) = cost_if(inst, sol, b, &nb) else { continue };
                if ca + cb - sol.costs[a] - sol.costs[b] < -EPS {
                    sol.routes[a][i] = w;
                    sol.routes[b][j] = u;
                    sol.refresh(inst, a);
                    sol.refresh(inst, b);
                    return true;
                }
            }
        }
    }
    false
}

fn two_opt(inst: &Instance, sol: &mut Solution) -> bool {
    for a in 0..sol.routes.len() {
        let r = &sol.routes[a];
        let len = r.len();
        if len < 2 {
            continue;
        }
        for i in 0..len - 1 {
            for j in i + 1..len {
                let seq = r[..i]
                    .iter()
                    .chain(r[i..=j].iter().rev())
                    .chain(r[j + 1..].iter())
                    .copied();
                let s = eval_seq(inst, seq);
                if let Some(c) = cost_if(inst, sol, a, &s) {
                    if c - sol.costs[a] < -EPS {
                        sol.routes[a][i..=j].reverse();
                        sol.refresh(inst, a);
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn two_opt_star(inst: &Instance, sol: &mut Solution, rng: &mut Rng) -> bool {
    let slots = candidate_slots(inst, sol);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for x in 0..slots.len() {
        for y in x + 1..slots.len() {
            let (a, b) = (slots[x], slots[y]);
            if !sol.routes[a].is_empty() || !sol.routes[b].is_empty() {
                pairs.push((a, b));
            }
        }
    }
    rng.shuffle(&mut pairs);
    let cuts: Vec<Cut> = sol.routes.iter().map(|r| Cut::new(inst, r)).collect();
    for &(a, b) in &pairs {
        let (ra, rb) = (&sol.routes[a], &sol.routes[b]);
        for i in 0..=ra.len() {
            for j in 0..=rb.len() {
                if (i == ra.len() && j == rb.len()) || (i == 0 && j == 0) {
                    continue; // identity
                }
                let na = join(inst, ra, &cuts[a], i, rb, &cuts[b], j);
                let Some(ca) = cost_if(inst, sol, a, &na) else { continue };
                let nb = join(inst, rb, &cuts[b], j, ra, &cuts[a], i);
                let Some(cb) = cost_if(inst, sol, b, &nb) else { continue };
                if ca + cb - sol.costs[a] - sol.costs[b] < -EPS {
                    let new_a: Vec<usize> = ra[..i].iter().chain(rb[j..].iter()).copied().collect();
                    let new_b: Vec<usize> = rb[..j].iter().chain(ra[i..].iter()).copied().collect();
                    sol.routes[a] = new_a;
                    sol.routes[b] = new_b;
                    sol.refresh(inst, a);
                    sol.refresh(inst, b);
                    return true;
                }
            }
        }
    }
    false
}

fn vehicle_exchange(inst: &Instance, sol: &mut Solution) -> bool {
    let m = sol.routes.len();
    for a in 0..m {
        if sol.routes[a].is_empty() || !inst.vehicles[a].available {
            continue;
        }
        for b in 0..m {
            if a == b || !inst.vehicles[b].available {
                continue;
            }
            let (sa, sb) = (sol.stats[a], sol.stats[b]);
            let Some(ca) = cost_if(inst, sol, a, &sb) else { continue };
            let Some(cb) = cost_if(inst, sol, b, &sa) else { continue };
            if ca + cb - sol.costs[a] - sol.costs[b] < -EPS {
                sol.routes.swap(a, b);
                sol.refresh(inst, a);
                sol.refresh(inst, b);
                return true;
            }
        }
    }
    false
}

/// Run all neighbourhoods until none improves. Returns the number of moves applied.
pub fn local_search(inst: &Instance, sol: &mut Solution, rng: &mut Rng, nb: Option<&Neighbors>) -> u64 {
    let mut moves = 0;
    loop {
        let mut improved = false;
        while shift(inst, sol, rng, nb) {
            moves += 1;
            improved = true;
        }
        while match nb {
            Some(n) => swap_granular(inst, sol, rng, n),
            None => swap(inst, sol, rng),
        } {
            moves += 1;
            improved = true;
        }
        while two_opt(inst, sol) {
            moves += 1;
            improved = true;
        }
        while match nb {
            Some(n) => two_opt_star_granular(inst, sol, rng, n),
            None => two_opt_star(inst, sol, rng),
        } {
            moves += 1;
            improved = true;
        }
        while vehicle_exchange(inst, sol) {
            moves += 1;
            improved = true;
        }
        if !improved {
            return moves;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance::{Instance, Vehicle};

    /// O(1) concatenation (Cut/join) must equal a full evaluation, with asymmetric arcs.
    #[test]
    fn join_matches_eval_seq() {
        let n = 9;
        let mut rng = Rng::new(7);
        let m = n + 1;
        let dist: Vec<f64> = (0..m * m).map(|_| 1.0 + 50.0 * rng.unit()).collect();
        let time: Vec<f64> = (0..m * m).map(|_| 1.0 + 30.0 * rng.unit()).collect();
        let veh = Vehicle {
            id: "V".into(), capacity: 100, fixed_cost: 0.0, cost_per_dist: 1.0, max_duration: None,
            available: true, co2_per_dist: 0.0, refrig_per_hour: 0.0, refrig_per_stop: 0.0, refrig_per_start: 0.0,
        };
        let inst = Instance::new("t".into(), (0..m).map(|i| i.to_string()).collect(),
            (0..m).map(|i| if i == 0 { 0 } else { i as i64 }).collect(),
            (0..m).map(|i| if i == 0 { 0.0 } else { 2.0 }).collect(), dist, time, vec![veh.clone(), Vehicle { id: "W".into(), ..veh }]).unwrap();
        let ra = vec![1, 2, 3, 4, 5];
        let rb = vec![6, 7, 8, 9];
        let (ca, cb) = (Cut::new(&inst, &ra), Cut::new(&inst, &rb));
        for i in 0..=ra.len() {
            for j in 0..=rb.len() {
                let fast = join(&inst, &ra, &ca, i, &rb, &cb, j);
                let slow = eval_seq(&inst, ra[..i].iter().chain(rb[j..].iter()).copied());
                assert_eq!(fast.load, slow.load);
                assert_eq!(fast.stops, slow.stops);
                assert_eq!(fast.empty, slow.empty);
                assert!((fast.dist - slow.dist).abs() < 1e-9 && (fast.time - slow.time).abs() < 1e-9, "i {i} j {j}");
            }
        }
    }
}
