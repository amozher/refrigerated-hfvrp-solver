//! External plan format (JSON), using external node and vehicle identifiers so that a plan
//! built by hand can be validated the same way.
//!
//! { "instance": "demo_40", "routes": [ { "vehicle_id": "V05", "stops": ["N012", "N007"] } ] }

use crate::instance::Instance;
use crate::solution::Solution;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PlanRoute {
    pub vehicle_id: String,
    pub stops: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Plan {
    #[serde(default)]
    pub instance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    pub routes: Vec<PlanRoute>,
}

impl Plan {
    pub fn from_solution(inst: &Instance, sol: &Solution) -> Plan {
        let routes = sol
            .routes
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.is_empty())
            .map(|(v, r)| PlanRoute {
                vehicle_id: inst.vehicles[v].id.clone(),
                stops: r.iter().map(|&c| inst.ids[c].clone()).collect(),
            })
            .collect();
        Plan { instance: inst.name.clone(), routes, ..Default::default() }
    }

    pub fn read(path: &std::path::Path) -> Result<Plan, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        serde_json::from_str(&txt).map_err(|e| format!("invalid plan {}: {e}", path.display()))
    }
}
