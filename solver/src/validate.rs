//! Plan validator. Independent of the search code: it only uses the instance data and
//! recomputes every quantity from the plan.

use crate::instance::Instance;
use crate::plan::Plan;
use crate::solution::{Objective, EPS};
use serde::Serialize;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RouteReport {
    pub vehicle_id: String,
    pub capacity: i64,
    pub load: i64,
    pub distance: f64,
    pub duration: f64,
    pub max_duration: Option<f64>,
    pub cost: f64,
    pub n_stops: usize,
    pub co2: f64,
    pub co2_traction: f64,
    pub co2_refrig: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub instance: String,
    pub feasible: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub objective: String,
    pub objective_value: f64,
    pub total_cost: f64,
    pub total_distance: f64,
    pub total_co2: f64,
    pub total_co2_traction: f64,
    pub total_co2_refrig: f64,
    pub vehicles_used: usize,
    pub total_duration: f64,
    pub max_route_duration: f64,
    pub total_load: i64,
    pub routes: Vec<RouteReport>,
}

pub fn validate(inst: &Instance, plan: &Plan, obj: Objective) -> Report {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut visits = vec![0usize; inst.n];
    let mut vused = vec![false; inst.vehicles.len()];
    let mut routes = Vec::new();

    for (k, r) in plan.routes.iter().enumerate() {
        let tag = format!("route {} (vehicle {})", k + 1, r.vehicle_id);
        let v = match inst.vehicle(&r.vehicle_id) {
            Some(v) => v,
            None => {
                errors.push(format!("{tag}: unknown vehicle"));
                continue;
            }
        };
        let veh = &inst.vehicles[v];
        if !veh.available {
            errors.push(format!("{tag}: vehicle is not available"));
        }
        if vused[v] {
            errors.push(format!("{tag}: vehicle used by more than one route"));
        }
        vused[v] = true;
        if r.stops.is_empty() {
            warnings.push(format!("{tag}: empty route ignored"));
            continue;
        }
        let mut seq = Vec::new();
        for s in &r.stops {
            match inst.node(s) {
                None => errors.push(format!("{tag}: unknown stop {s}")),
                Some(0) => errors.push(format!("{tag}: depot {s} listed as a stop")),
                Some(c) => {
                    visits[c] += 1;
                    seq.push(c);
                }
            }
        }
        let (mut load, mut dist, mut dur) = (0i64, 0.0f64, 0.0f64);
        let mut prev = 0usize;
        for &c in seq.iter().chain(std::iter::once(&0usize)) {
            if !inst.arc_ok(prev, c) {
                errors.push(format!("{tag}: missing arc {} -> {}", inst.ids[prev], inst.ids[c]));
            } else {
                dist += inst.d(prev, c);
                dur += inst.t(prev, c);
            }
            dur += inst.service[c];
            load += inst.demand[c];
            prev = c;
        }
        if load > veh.capacity {
            errors.push(format!("{tag}: overload {load} > capacity {}", veh.capacity));
        }
        if let Some(m) = veh.max_duration {
            if dur > m + EPS {
                errors.push(format!("{tag}: duration {dur:.2} exceeds limit {m:.2}"));
            }
        }
        let cost = veh.fixed_cost + veh.cost_per_dist * dist;
        // CO2 recomputed here from the vehicle factors (kg CO2): traction per distance unit,
        // refrigeration per hour of route duration (service included), per stop and per start.
        let co2_traction = veh.co2_per_dist * dist;
        let co2_refrig = veh.refrig_per_hour * dur * inst.hours_per_time_unit
            + veh.refrig_per_stop * seq.len() as f64
            + veh.refrig_per_start;
        routes.push(RouteReport {
            vehicle_id: veh.id.clone(),
            capacity: veh.capacity,
            load,
            distance: dist,
            duration: dur,
            max_duration: veh.max_duration,
            cost,
            n_stops: seq.len(),
            co2: co2_traction + co2_refrig,
            co2_traction,
            co2_refrig,
        });
    }
    for c in 1..inst.n {
        match visits[c] {
            0 => errors.push(format!("customer {} is not served", inst.ids[c])),
            1 => {}
            k => errors.push(format!("customer {} is served {k} times", inst.ids[c])),
        }
    }
    let total_cost: f64 = routes.iter().map(|r| r.cost).sum();
    let total_distance: f64 = routes.iter().map(|r| r.distance).sum();
    let total_co2: f64 = routes.iter().map(|r| r.co2).sum();
    Report {
        instance: inst.name.clone(),
        feasible: errors.is_empty(),
        objective: obj.name().into(),
        objective_value: match obj {
            Objective::Cost => total_cost,
            Objective::Distance => total_distance,
            Objective::Co2 => total_co2,
            Objective::Weighted { wc, we } => wc * total_cost + we * total_co2,
        },
        total_cost,
        total_distance,
        total_co2,
        total_co2_traction: routes.iter().map(|r| r.co2_traction).sum(),
        total_co2_refrig: routes.iter().map(|r| r.co2_refrig).sum(),
        vehicles_used: routes.len(),
        total_duration: routes.iter().map(|r| r.duration).sum(),
        max_route_duration: routes.iter().map(|r| r.duration).fold(0.0, f64::max),
        total_load: routes.iter().map(|r| r.load).sum(),
        errors,
        warnings,
        routes,
    }
}
