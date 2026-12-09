//! Instance model. Node 0 is the depot; nodes 1..n are customers.

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub id: String,
    pub capacity: i64,
    pub fixed_cost: f64,
    pub cost_per_dist: f64,
    /// Maximum route duration (travel time + service time). `None` = no limit.
    pub max_duration: Option<f64>,
    pub available: bool,
    /// kg CO2 per distance unit (traction)
    pub co2_per_dist: f64,
    /// refrigeration unit: kg CO2 per hour of route duration, per customer stop, per route start
    pub refrig_per_hour: f64,
    pub refrig_per_stop: f64,
    pub refrig_per_start: f64,
}

#[derive(Clone, Debug)]
pub struct Instance {
    pub name: String,
    pub n: usize,
    /// External node identifiers (index -> id). ids[0] is the depot.
    pub ids: Vec<String>,
    pub demand: Vec<i64>,
    pub service: Vec<f64>,
    /// Row-major n*n distance matrix; NaN marks a missing arc.
    pub dist: Vec<f64>,
    /// Row-major n*n travel-time matrix; NaN marks a missing arc.
    pub time: Vec<f64>,
    pub vehicles: Vec<Vehicle>,
    pub lb: Option<f64>,
    pub bks: Option<f64>,
    /// Number of hours in one time unit of the time matrix (1/60 when times are in minutes).
    pub hours_per_time_unit: f64,
    node_index: HashMap<String, usize>,
    vehicle_index: HashMap<String, usize>,
}

impl Instance {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: String,
        ids: Vec<String>,
        demand: Vec<i64>,
        service: Vec<f64>,
        mut dist: Vec<f64>,
        mut time: Vec<f64>,
        vehicles: Vec<Vehicle>,
    ) -> Result<Self, String> {
        let n = ids.len();
        if n < 2 {
            return Err("an instance needs a depot and at least one customer".into());
        }
        if demand.len() != n || service.len() != n || dist.len() != n * n || time.len() != n * n {
            return Err("inconsistent instance dimensions".into());
        }
        if demand[0] != 0 {
            return Err(format!("depot demand must be 0, got {}", demand[0]));
        }
        if demand.iter().any(|&d| d < 0) {
            return Err("negative demand".into());
        }
        for i in 0..n {
            dist[i * n + i] = 0.0;
            time[i * n + i] = 0.0;
        }
        let mut node_index = HashMap::new();
        for (k, id) in ids.iter().enumerate() {
            if node_index.insert(id.clone(), k).is_some() {
                return Err(format!("duplicate node id {id}"));
            }
        }
        let mut vehicle_index = HashMap::new();
        for (k, v) in vehicles.iter().enumerate() {
            if vehicle_index.insert(v.id.clone(), k).is_some() {
                return Err(format!("duplicate vehicle id {}", v.id));
            }
        }
        Ok(Instance {
            name,
            n,
            ids,
            demand,
            service,
            dist,
            time,
            vehicles,
            lb: None,
            bks: None,
            hours_per_time_unit: 1.0,
            node_index,
            vehicle_index,
        })
    }

    #[inline]
    pub fn d(&self, i: usize, j: usize) -> f64 {
        self.dist[i * self.n + j]
    }
    #[inline]
    pub fn t(&self, i: usize, j: usize) -> f64 {
        self.time[i * self.n + j]
    }
    #[inline]
    pub fn arc_ok(&self, i: usize, j: usize) -> bool {
        self.d(i, j).is_finite() && self.t(i, j).is_finite()
    }
    pub fn n_customers(&self) -> usize {
        self.n - 1
    }
    pub fn node(&self, id: &str) -> Option<usize> {
        self.node_index.get(id).copied()
    }
    pub fn vehicle(&self, id: &str) -> Option<usize> {
        self.vehicle_index.get(id).copied()
    }
    pub fn total_demand(&self) -> i64 {
        self.demand.iter().sum()
    }
    pub fn available_capacity(&self) -> i64 {
        self.vehicles.iter().filter(|v| v.available).map(|v| v.capacity).sum()
    }

    /// Necessary conditions for feasibility. Any returned reason is a proof that
    /// no feasible plan exists ("proven infeasible"). An empty list proves nothing.
    pub fn infeasibility_proofs(&self) -> Vec<String> {
        let mut out = Vec::new();
        let avail: Vec<&Vehicle> = self.vehicles.iter().filter(|v| v.available).collect();
        if avail.is_empty() {
            out.push("no available vehicle".into());
            return out;
        }
        let (td, cap) = (self.total_demand(), self.available_capacity());
        if td > cap {
            out.push(format!("total demand {td} exceeds available fleet capacity {cap}"));
        }
        // Minimum number of vehicles by capacity (largest first) vs fleet size.
        for c in 1..self.n {
            let served_alone = avail.iter().any(|v| {
                v.capacity >= self.demand[c]
                    && self.arc_ok(0, c)
                    && self.arc_ok(c, 0)
                    && v.max_duration.is_none_or(|m| {
                        self.t(0, c) + self.service[c] + self.t(c, 0) <= m + 1e-9
                    })
            });
            if !served_alone {
                out.push(format!(
                    "customer {} cannot be served even alone by any available vehicle \
                     (demand, missing depot arc or duration)",
                    self.ids[c]
                ));
            }
        }
        out
    }

    /// Lower bound on the number of vehicles: smallest k such that the k largest
    /// available capacities cover total demand.
    pub fn min_vehicles_by_capacity(&self) -> Option<usize> {
        let mut caps: Vec<i64> =
            self.vehicles.iter().filter(|v| v.available).map(|v| v.capacity).collect();
        caps.sort_unstable_by(|a, b| b.cmp(a));
        let td = self.total_demand();
        let mut acc = 0;
        for (k, c) in caps.iter().enumerate() {
            acc += c;
            if acc >= td {
                return Some(k + 1);
            }
        }
        None
    }
}
