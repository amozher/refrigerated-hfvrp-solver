//! Solution representation: one route slot per vehicle (empty slot = vehicle unused).

use crate::instance::Instance;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Objective {
    /// fixed cost of each used vehicle + cost_per_dist * distance
    Cost,
    /// total distance only
    Distance,
    /// total CO2 (traction + refrigeration), see `route_co2`
    Co2,
    /// wc * cost + we * co2 (linear form of the normalised alpha-weighted objective)
    Weighted { wc: f64, we: f64 },
}

impl Objective {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "cost" => Ok(Objective::Cost),
            "distance" => Ok(Objective::Distance),
            "co2" => Ok(Objective::Co2),
            _ => Err(format!("unknown objective `{s}` (cost|distance|co2|weighted)")),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Objective::Cost => "cost",
            Objective::Distance => "distance",
            Objective::Co2 => "co2",
            Objective::Weighted { .. } => "weighted",
        }
    }
}

pub const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RouteStats {
    pub load: i64,
    pub dist: f64,
    pub time: f64,
    pub arcs_ok: bool,
    pub empty: bool,
    pub stops: usize,
}

/// Evaluate depot -> seq -> depot.
pub fn eval_seq<I: IntoIterator<Item = usize>>(inst: &Instance, seq: I) -> RouteStats {
    let mut s = RouteStats { arcs_ok: true, empty: true, ..Default::default() };
    let mut prev = 0usize;
    for c in seq {
        s.empty = false;
        s.stops += 1;
        if !inst.arc_ok(prev, c) {
            s.arcs_ok = false;
        }
        s.dist += inst.d(prev, c);
        s.time += inst.t(prev, c) + inst.service[c];
        s.load += inst.demand[c];
        prev = c;
    }
    if !s.empty {
        if !inst.arc_ok(prev, 0) {
            s.arcs_ok = false;
        }
        s.dist += inst.d(prev, 0);
        s.time += inst.t(prev, 0);
    }
    s
}

#[inline]
pub fn route_feasible(inst: &Instance, v: usize, s: &RouteStats) -> bool {
    if s.empty {
        return true;
    }
    let veh = &inst.vehicles[v];
    veh.available
        && s.arcs_ok
        && s.load <= veh.capacity
        && veh.max_duration.is_none_or(|m| s.time <= m + EPS)
}

#[inline]
pub fn route_cost(inst: &Instance, v: usize, s: &RouteStats, obj: Objective) -> f64 {
    if s.empty {
        return 0.0;
    }
    let veh = &inst.vehicles[v];
    match obj {
        Objective::Cost => veh.fixed_cost + veh.cost_per_dist * s.dist,
        Objective::Distance => s.dist,
        Objective::Co2 => route_co2(inst, v, s).0,
        Objective::Weighted { wc, we } => {
            wc * (veh.fixed_cost + veh.cost_per_dist * s.dist) + we * route_co2(inst, v, s).0
        }
    }
}

/// CO2 of a non-empty route: (total, traction, refrigeration), in kg.
/// traction = co2_per_dist * distance;
/// refrigeration = refrig_per_hour * duration in hours (travel + service)
///               + refrig_per_stop * number of stops + refrig_per_start (one start per route).
pub fn route_co2(inst: &Instance, v: usize, s: &RouteStats) -> (f64, f64, f64) {
    if s.empty {
        return (0.0, 0.0, 0.0);
    }
    let veh = &inst.vehicles[v];
    let traction = veh.co2_per_dist * s.dist;
    let refrig = veh.refrig_per_hour * s.time * inst.hours_per_time_unit
        + veh.refrig_per_stop * s.stops as f64
        + veh.refrig_per_start;
    (traction + refrig, traction, refrig)
}

#[derive(Clone, Debug)]
pub struct Solution {
    pub obj: Objective,
    /// routes[v] = customer sequence served by vehicle v (empty = unused)
    pub routes: Vec<Vec<usize>>,
    pub stats: Vec<RouteStats>,
    pub costs: Vec<f64>,
    pub unassigned: Vec<usize>,
}

impl Solution {
    pub fn empty(inst: &Instance, obj: Objective) -> Self {
        let m = inst.vehicles.len();
        Solution {
            obj,
            routes: vec![Vec::new(); m],
            stats: vec![eval_seq(inst, std::iter::empty()); m],
            costs: vec![0.0; m],
            unassigned: (1..inst.n).collect(),
        }
    }
    pub fn refresh(&mut self, inst: &Instance, v: usize) {
        self.stats[v] = eval_seq(inst, self.routes[v].iter().copied());
        self.costs[v] = route_cost(inst, v, &self.stats[v], self.obj);
    }
    pub fn refresh_all(&mut self, inst: &Instance) {
        for v in 0..self.routes.len() {
            self.refresh(inst, v);
        }
    }
    pub fn total(&self) -> f64 {
        self.costs.iter().sum()
    }
    pub fn total_distance(&self) -> f64 {
        self.stats.iter().map(|s| s.dist).sum()
    }
    pub fn vehicles_used(&self) -> usize {
        self.routes.iter().filter(|r| !r.is_empty()).count()
    }
    pub fn is_complete(&self) -> bool {
        self.unassigned.is_empty()
    }
    pub fn all_routes_feasible(&self, inst: &Instance) -> bool {
        (0..self.routes.len()).all(|v| route_feasible(inst, v, &self.stats[v]))
    }
}
