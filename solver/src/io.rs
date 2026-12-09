//! Instance loaders.
//!
//! * `load_csv_dir`: project CSV format (nodes.csv, arcs.csv, vehicles.csv, optional scenario.json).
//! * `load_hfvrp`: text format of the classic HFVRP instances (header comment lines start with `//`).

use crate::instance::{Instance, Vehicle};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// Minimal CSV reader for simple files (no quoted fields). Returns header map and rows.
fn read_csv(path: &Path) -> Result<(HashMap<String, usize>, Vec<Vec<String>>), String> {
    let txt = read(path)?;
    let mut lines = txt.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or_else(|| format!("{} is empty", path.display()))?;
    let header = header.trim_start_matches('\u{feff}');
    let cols: HashMap<String, usize> =
        header.split(',').enumerate().map(|(i, c)| (c.trim().to_string(), i)).collect();
    let rows = lines
        .map(|l| l.split(',').map(|f| f.trim().to_string()).collect::<Vec<_>>())
        .collect();
    Ok((cols, rows))
}

fn col(cols: &HashMap<String, usize>, name: &str, file: &str) -> Result<usize, String> {
    cols.get(name).copied().ok_or_else(|| format!("column `{name}` missing in {file}"))
}

fn num<T: std::str::FromStr>(s: &str, what: &str) -> Result<T, String> {
    s.parse::<T>().map_err(|_| format!("bad number `{s}` for {what}"))
}

#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub service_time: Option<f64>,
    pub max_duration: Option<f64>,
    pub no_max_duration: bool,
    /// csv format only: read the fleet from this file instead of <dir>/vehicles.csv
    /// (fleet-composition scenarios without copying the matrices).
    pub vehicles_file: Option<std::path::PathBuf>,
}

/// Load the project CSV format from a directory.
///
/// nodes.csv:    idx,source_id,is_depot,demand_crates[,lat,lon]   (idx 0 = depot, contiguous)
/// arcs.csv:     from_idx,to_idx,distance_km,travel_time_min      (missing arcs allowed)
/// vehicles.csv: vehicle_id,capacity_crates,fixed_cost,cost_per_km[,available]
///               [,emission_kg_co2_per_km,refrig_kg_co2_per_hour,refrig_kg_co2_per_stop,refrig_kg_co2_per_start]
/// scenario.json (optional): service_time_min.value, max_route_duration_min.value
pub fn load_csv_dir(dir: &Path, ov: &Overrides) -> Result<Instance, String> {
    let (c, rows) = read_csv(&dir.join("nodes.csv"))?;
    let (ci, cs, cd) = (
        col(&c, "idx", "nodes.csv")?,
        col(&c, "source_id", "nodes.csv")?,
        col(&c, "demand_crates", "nodes.csv")?,
    );
    let n = rows.len();
    let mut ids = vec![String::new(); n];
    let mut demand = vec![0i64; n];
    let mut seen = vec![false; n];
    for r in &rows {
        let i: usize = num(&r[ci], "idx")?;
        if i >= n || seen[i] {
            return Err(format!("nodes.csv: idx {i} out of range or duplicated"));
        }
        seen[i] = true;
        ids[i] = r[cs].clone();
        demand[i] = num(&r[cd], "demand_crates")?;
    }

    let mut sc_service = 0.0;
    let mut sc_maxdur: Option<f64> = None;
    let scen = dir.join("scenario.json");
    if scen.exists() {
        let v: serde_json::Value =
            serde_json::from_str(&read(&scen)?).map_err(|e| format!("scenario.json: {e}"))?;
        if let Some(x) = v.pointer("/service_time_min/value").and_then(|x| x.as_f64()) {
            sc_service = x;
        }
        sc_maxdur = v.pointer("/max_route_duration_min/value").and_then(|x| x.as_f64());
    }
    let service_val = ov.service_time.unwrap_or(sc_service);
    let mut service = vec![service_val; n];
    service[0] = 0.0;
    let max_duration =
        if ov.no_max_duration { None } else { ov.max_duration.or(sc_maxdur) };

    let (c, rows) = read_csv(&dir.join("arcs.csv"))?;
    let (cf, ct, ckm, cmin) = (
        col(&c, "from_idx", "arcs.csv")?,
        col(&c, "to_idx", "arcs.csv")?,
        col(&c, "distance_km", "arcs.csv")?,
        col(&c, "travel_time_min", "arcs.csv")?,
    );
    let mut dist = vec![f64::NAN; n * n];
    let mut time = vec![f64::NAN; n * n];
    for r in &rows {
        let (i, j): (usize, usize) = (num(&r[cf], "from_idx")?, num(&r[ct], "to_idx")?);
        if i >= n || j >= n {
            return Err(format!("arcs.csv: arc ({i},{j}) refers to an unknown node"));
        }
        dist[i * n + j] = num(&r[ckm], "distance_km")?;
        time[i * n + j] = num(&r[cmin], "travel_time_min")?;
    }

    let vpath = ov.vehicles_file.clone().unwrap_or_else(|| dir.join("vehicles.csv"));
    let (c, rows) = read_csv(&vpath)?;
    let (cv, cc, cfx, ckmc) = (
        col(&c, "vehicle_id", "vehicles.csv")?,
        col(&c, "capacity_crates", "vehicles.csv")?,
        col(&c, "fixed_cost", "vehicles.csv")?,
        col(&c, "cost_per_km", "vehicles.csv")?,
    );
    let ca = c.get("available").copied();
    let opt = |r: &Vec<String>, name: &str| -> Result<f64, String> {
        match c.get(name) {
            Some(&k) if !r[k].is_empty() => num(&r[k], name),
            _ => Ok(0.0),
        }
    };
    let mut vehicles = Vec::new();
    for r in &rows {
        vehicles.push(Vehicle {
            id: r[cv].clone(),
            capacity: num(&r[cc], "capacity_crates")?,
            fixed_cost: num(&r[cfx], "fixed_cost")?,
            cost_per_dist: num(&r[ckmc], "cost_per_km")?,
            max_duration,
            available: ca.map(|k| r[k] != "0").unwrap_or(true),
            co2_per_dist: opt(r, "emission_kg_co2_per_km")?,
            refrig_per_hour: opt(r, "refrig_kg_co2_per_hour")?,
            refrig_per_stop: opt(r, "refrig_kg_co2_per_stop")?,
            refrig_per_start: opt(r, "refrig_kg_co2_per_start")?,
        });
    }
    let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut inst = Instance::new(name, ids, demand, service, dist, time, vehicles)?;
    inst.hours_per_time_unit = 1.0 / 60.0; // travel_time_min and service are in minutes
    Ok(inst)
}

/// Load a classic HFVRP text instance. Distances are real (unrounded) Euclidean;
/// travel time = distance. Vehicle ids are `T{type}-{k}`.
pub fn load_hfvrp(path: &Path, ov: &Overrides) -> Result<Instance, String> {
    let txt = read(path)?;
    let mut lines = txt
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .map(|l| l.split_whitespace().collect::<Vec<_>>());
    let h = lines.next().ok_or("empty file")?;
    if h.len() < 2 {
        return Err("bad header line".into());
    }
    let ncust: usize = num(h[0], "N")?;
    let ntypes: usize = num(h[1], "T")?;
    let range: f64 = h.get(2).map(|s| num(s, "range")).transpose()?.unwrap_or(f64::INFINITY);
    let svc: f64 = h.get(3).map(|s| num(s, "service")).transpose()?.unwrap_or(0.0);
    let lb: Option<f64> = h.get(4).map(|s| num(s, "LB")).transpose()?;
    let bks: Option<f64> = h.get(5).map(|s| num(s, "BKS")).transpose()?;
    let max_duration = if ov.no_max_duration {
        None
    } else if let Some(m) = ov.max_duration {
        Some(m)
    } else if range >= 999_999.0 {
        None
    } else {
        Some(range)
    };
    let mut vehicles = Vec::new();
    for t in 0..ntypes {
        let l = lines.next().ok_or("missing vehicle type line")?;
        let count: usize = num(l[0], "vehicle count")?;
        for k in 0..count {
            vehicles.push(Vehicle {
                id: format!("T{}-{}", t + 1, k + 1),
                capacity: num::<f64>(l[1], "capacity")? as i64,
                fixed_cost: num(l[2], "fixed cost")?,
                cost_per_dist: num(l[3], "variable cost")?,
                max_duration,
                available: true,
                co2_per_dist: 0.0,
                refrig_per_hour: 0.0,
                refrig_per_stop: 0.0,
                refrig_per_start: 0.0,
            });
        }
    }
    let n = ncust + 1;
    let mut xy = Vec::with_capacity(n);
    let mut demand = vec![0i64; n];
    let dep = lines.next().ok_or("missing depot line")?;
    xy.push((num::<f64>(dep[0], "x")?, num::<f64>(dep[1], "y")?));
    for (c, d) in demand.iter_mut().enumerate().skip(1) {
        let l = lines.next().ok_or_else(|| format!("missing customer line {c}"))?;
        xy.push((num(l[0], "x")?, num(l[1], "y")?));
        *d = num::<f64>(l[2], "demand")? as i64;
    }
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            dist[i * n + j] = ((xy[i].0 - xy[j].0).powi(2) + (xy[i].1 - xy[j].1).powi(2)).sqrt();
        }
    }
    let time = dist.clone();
    let service_val = ov.service_time.unwrap_or(svc);
    let mut service = vec![service_val; n];
    service[0] = 0.0;
    let ids = (0..n).map(|i| i.to_string()).collect();
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut inst = Instance::new(name, ids, demand, service, dist, time, vehicles)?;
    inst.lb = lb;
    inst.bks = bks;
    Ok(inst)
}

pub fn load(format: &str, path: &Path, ov: &Overrides) -> Result<Instance, String> {
    match format {
        "csv" => load_csv_dir(path, ov),
        "hfvrp" => load_hfvrp(path, ov),
        f => Err(format!("unknown format `{f}` (expected csv or hfvrp)")),
    }
}
