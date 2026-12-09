//! Command-line interface.
//!
//!   vrp info     --format csv|hfvrp --input PATH
//!   vrp solve    --format csv|hfvrp --input PATH [--method greedy|greedy-ls|ils] [--seed N]
//!                [--iters N] [--time-limit SEC] [--objective cost|distance|co2|weighted] [--granular K]
//!                [--alpha A --cost-bounds CMIN,CMAX --co2-bounds EMIN,EMAX]   (weighted only)
//!                [--out-plan plan.json] [--out-routes routes.csv] [--metrics metrics.csv]
//!   vrp construct-stats --format F --input PATH [--trials 100] [--noise 0.1] [--seed 1]
//!   vrp validate --format csv|hfvrp --input PATH --plan plan.json [--objective ...]
//!                [--out-report report.json]
//!
//! Common options: --service-min X, --max-duration X, --no-max-duration (override instance data),
//!                 --vehicles FILE (csv format: fleet file replacing <input>/vehicles.csv).
//! Exit codes: 0 feasible | 1 usage/data error | 2 no plan found | 3 internal validation failure
//!             | 4 proven infeasible | 5 plan rejected by the validator.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use vrp_laitier::ils::{self, Method, Params, Status};
use vrp_laitier::io::{self, Overrides};
use vrp_laitier::plan::Plan;
use vrp_laitier::solution::Objective;
use vrp_laitier::validate::{validate, Report};

struct Args {
    cmd: String,
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().ok_or("missing command (info|solve|validate)")?;
    let mut kv = HashMap::new();
    let mut flags = Vec::new();
    let rest: Vec<String> = it.collect();
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        let Some(key) = a.strip_prefix("--") else { return Err(format!("unexpected argument `{a}`")) };
        if key == "no-max-duration" || key == "quiet" {
            flags.push(key.to_string());
            i += 1;
        } else {
            let v = rest.get(i + 1).ok_or_else(|| format!("missing value for --{key}"))?;
            kv.insert(key.to_string(), v.clone());
            i += 2;
        }
    }
    Ok(Args { cmd, kv, flags })
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    fn req(&self, k: &str) -> Result<&str, String> {
        self.get(k).ok_or_else(|| format!("--{k} is required"))
    }
    fn parse<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, String> {
        self.get(k)
            .map(|s| s.parse::<T>().map_err(|_| format!("bad value for --{k}: {s}")))
            .transpose()
    }
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
}

/// Weighted objective: alpha * (C - Cmin)/(Cmax - Cmin) + (1 - alpha) * (E - Emin)/(Emax - Emin).
/// The solver minimises the equivalent linear form wc*C + we*E (the constant is dropped).
#[derive(Clone, Copy)]
struct WeightSpec {
    alpha: f64,
    cmin: f64,
    cmax: f64,
    emin: f64,
    emax: f64,
}

impl WeightSpec {
    fn normalised(&self, cost: f64, co2: f64) -> f64 {
        self.alpha * (cost - self.cmin) / (self.cmax - self.cmin)
            + (1.0 - self.alpha) * (co2 - self.emin) / (self.emax - self.emin)
    }
}

fn parse_pair(a: &Args, k: &str) -> Result<(f64, f64), String> {
    let s = a.req(k)?;
    let v: Vec<&str> = s.split(',').collect();
    let bad = || format!("bad value for --{k}: `{s}` (expected MIN,MAX with MIN < MAX)");
    if v.len() != 2 {
        return Err(bad());
    }
    let lo: f64 = v[0].trim().parse().map_err(|_| bad())?;
    let hi: f64 = v[1].trim().parse().map_err(|_| bad())?;
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return Err(bad());
    }
    Ok((lo, hi))
}

fn parse_objective(a: &Args) -> Result<(Objective, Option<WeightSpec>), String> {
    let name = a.get("objective").unwrap_or("cost");
    if name != "weighted" {
        return Ok((Objective::parse(name)?, None));
    }
    let alpha: f64 = a.parse("alpha")?.ok_or("--objective weighted requires --alpha")?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(format!("--alpha must be in [0,1], got {alpha}"));
    }
    let (cmin, cmax) = parse_pair(a, "cost-bounds")?;
    let (emin, emax) = parse_pair(a, "co2-bounds")?;
    let w = WeightSpec { alpha, cmin, cmax, emin, emax };
    let obj = Objective::Weighted { wc: alpha / (cmax - cmin), we: (1.0 - alpha) / (emax - emin) };
    Ok((obj, Some(w)))
}

fn write_routes_csv(path: &Path, rep: &Report, plan: &Plan) -> Result<(), String> {
    let mut s = String::from(
        "route,vehicle_id,capacity,load,distance,duration,max_duration,cost,co2,co2_traction,co2_refrig,n_stops,stops\n",
    );
    for (k, (r, p)) in rep.routes.iter().zip(plan.routes.iter()).enumerate() {
        s.push_str(&format!(
            "{},{},{},{},{:.4},{:.4},{},{:.4},{:.4},{:.4},{:.4},{},{}\n",
            k + 1,
            r.vehicle_id,
            r.capacity,
            r.load,
            r.distance,
            r.duration,
            r.max_duration.map(|m| m.to_string()).unwrap_or_default(),
            r.cost,
            r.co2,
            r.co2_traction,
            r.co2_refrig,
            r.n_stops,
            p.stops.join(" ")
        ));
    }
    std::fs::write(path, s).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn append_metrics(path: &Path, header: &str, row: &str) -> Result<(), String> {
    let new = !path.exists();
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    if new {
        writeln!(f, "{header}").map_err(|e| e.to_string())?;
    }
    writeln!(f, "{row}").map_err(|e| e.to_string())
}

fn run() -> Result<u8, String> {
    let a = parse_args()?;
    let ov = Overrides {
        service_time: a.parse("service-min")?,
        max_duration: a.parse("max-duration")?,
        no_max_duration: a.flag("no-max-duration"),
        vehicles_file: a.get("vehicles").map(PathBuf::from),
    };
    if a.get("vehicles").is_some() && a.get("format").unwrap_or("csv") != "csv" {
        return Err("--vehicles is only valid with --format csv".into());
    }
    let format = a.get("format").unwrap_or("csv");
    let input = PathBuf::from(a.req("input")?);
    let inst = io::load(format, &input, &ov)?;
    let (obj, wspec) = parse_objective(&a)?;
    let quiet = a.flag("quiet");

    match a.cmd.as_str() {
        "info" => {
            println!("instance          {}", inst.name);
            println!("customers         {}", inst.n_customers());
            println!("total demand      {}", inst.total_demand());
            println!("vehicles          {} ({} available)", inst.vehicles.len(),
                inst.vehicles.iter().filter(|v| v.available).count());
            println!("available capacity {}", inst.available_capacity());
            println!("min vehicles (capacity bound) {:?}", inst.min_vehicles_by_capacity());
            let md: Vec<_> = inst.vehicles.iter().map(|v| v.max_duration).collect();
            println!("max duration      {:?}", md.first().copied().flatten());
            println!("service (cust 1)  {}", inst.service[1]);
            println!("LB / BKS          {:?} / {:?}", inst.lb, inst.bks);
            let p = inst.infeasibility_proofs();
            if p.is_empty() {
                println!("necessary conditions: all satisfied (this does not prove feasibility)");
            } else {
                for r in p {
                    println!("PROVEN INFEASIBLE: {r}");
                }
                return Ok(4);
            }
            Ok(0)
        }
        "solve" => {
            let method = Method::parse(a.get("method").unwrap_or("ils"))?;
            let mut p = Params { method, obj, ..Default::default() };
            p.seed = a.parse("seed")?.unwrap_or(1);
            let iters: Option<u64> = a.parse("iters")?;
            let tl: Option<f64> = a.parse("time-limit")?;
            if iters.is_some() || tl.is_some() {
                p.max_iters = iters;
                p.time_limit = tl;
            }
            if let Some(x) = a.parse("granular")? {
                p.granular = x;
            }
            if let Some(x) = a.parse("greedy-share")? {
                p.greedy_share = x;
            }
            if let Some(x) = a.parse("attempts")? {
                p.construct_attempts = x;
            }
            let res = ils::solve(&inst, &p);
            let mut code = match res.status {
                Status::Feasible => 0,
                Status::NoPlanFound => 2,
                Status::ProvenInfeasible => 4,
            };
            let (mut rep, mut plan) = (None, None);
            if let Some(best) = &res.best {
                let mut pl = Plan::from_solution(&inst, best);
                pl.method = Some(method.name().into());
                pl.seed = Some(p.seed);
                pl.objective = Some(obj.name().into());
                let r = validate(&inst, &pl, obj);
                if !r.feasible || (r.objective_value - best.total()).abs() > 1e-6 * (1.0 + best.total()) {
                    eprintln!("INTERNAL ERROR: solver output rejected by the validator: {:?}", r.errors);
                    code = 3;
                }
                rep = Some(r);
                plan = Some(pl);
            }
            if let (Some(path), Some(pl)) = (a.get("out-plan"), &plan) {
                std::fs::write(path, serde_json::to_string_pretty(pl).unwrap())
                    .map_err(|e| format!("cannot write {path}: {e}"))?;
            }
            if let (Some(path), Some(r), Some(pl)) = (a.get("out-routes"), &rep, &plan) {
                write_routes_csv(Path::new(path), r, pl)?;
            }
            let val = rep.as_ref().map(|r| r.objective_value);
            let gap = match (val, inst.bks) {
                (Some(v), Some(b)) if b > 0.0 => format!("{:.4}", 100.0 * (v - b) / b),
                _ => String::new(),
            };
            let f = |x: Option<f64>| x.map(|v| format!("{v:.4}")).unwrap_or_default();
            let header = "instance,method,objective,seed,iters_budget,time_limit_s,threads,status,\
validated,objective_value,total_cost,total_distance,vehicles_used,max_route_duration,\
construct_attempts,initial_objective,iterations,failed_recreates,elapsed_s,time_to_best_s,bks,gap_pct,solver_version,granular,\
total_co2,co2_traction,co2_refrig,alpha,cost_bounds,co2_bounds,normalised_objective,greedy_share";
            let row = format!(
                "{},{},{},{},{},{},1,{},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{},{},{},{},{},{},{},{},{},{},{},{}",
                inst.name,
                method.name(),
                obj.name(),
                p.seed,
                if matches!(method, Method::Ils | Method::IlsA) { p.max_iters.map(|x| x.to_string()).unwrap_or_default() } else { String::new() },
                p.time_limit.map(|x| x.to_string()).unwrap_or_default(),
                res.status.name(),
                rep.as_ref().map(|r| r.feasible.to_string()).unwrap_or_default(),
                f(val),
                f(rep.as_ref().map(|r| r.total_cost)),
                f(rep.as_ref().map(|r| r.total_distance)),
                rep.as_ref().map(|r| r.vehicles_used.to_string()).unwrap_or_default(),
                f(rep.as_ref().map(|r| r.max_route_duration)),
                res.construct_attempts,
                f(res.initial_cost),
                res.iterations,
                res.failed_recreates,
                res.elapsed_s,
                res.time_to_best_s,
                inst.bks.map(|b| b.to_string()).unwrap_or_default(),
                gap,
                vrp_laitier::VERSION,
                p.granular,
                f(rep.as_ref().map(|r| r.total_co2)),
                f(rep.as_ref().map(|r| r.total_co2_traction)),
                f(rep.as_ref().map(|r| r.total_co2_refrig)),
                wspec.map(|w| w.alpha.to_string()).unwrap_or_default(),
                wspec.map(|w| format!("{} {}", w.cmin, w.cmax)).unwrap_or_default(),
                wspec.map(|w| format!("{} {}", w.emin, w.emax)).unwrap_or_default(),
                f(wspec.and_then(|w| rep.as_ref().map(|r| w.normalised(r.total_cost, r.total_co2)))),
                if p.method == Method::IlsA { p.greedy_share.to_string() } else { String::new() },
            );
            if let Some(path) = a.get("metrics") {
                append_metrics(Path::new(path), header, &row)?;
            }
            if !quiet {
                println!("status            {}", res.status.name());
                for pr in &res.proofs {
                    println!("proof             {pr}");
                }
                println!("construct attempts {}", res.construct_attempts);
                if let Some(r) = &rep {
                    println!("validated         {}", r.feasible);
                    println!("{:<17} {:.4}", obj.name(), r.objective_value);
                    if obj != Objective::Cost {
                        println!("cost              {:.4}", r.total_cost);
                    }
                    println!("distance          {:.4}", r.total_distance);
                    println!("co2 (kg)          {:.4} (traction {:.4}, refrigeration {:.4})",
                        r.total_co2, r.total_co2_traction, r.total_co2_refrig);
                    if let Some(w) = wspec {
                        println!("normalised obj.   {:.6} (alpha {})", w.normalised(r.total_cost, r.total_co2), w.alpha);
                    }
                    println!("vehicles used     {}", r.vehicles_used);
                    println!("max route duration {:.2}", r.max_route_duration);
                }
                if !gap.is_empty() {
                    println!("gap to BKS (%)    {gap}");
                }
                println!("iterations        {}", res.iterations);
                println!("elapsed (s)       {:.3}", res.elapsed_s);
            }
            Ok(code)
        }
        "validate" => {
            let plan = Plan::read(Path::new(a.req("plan")?))?;
            let rep = validate(&inst, &plan, obj);
            let js = serde_json::to_string_pretty(&rep).unwrap();
            if let Some(path) = a.get("out-report") {
                std::fs::write(path, &js).map_err(|e| format!("cannot write {path}: {e}"))?;
            }
            if !quiet {
                println!("{js}");
            }
            Ok(if rep.feasible { 0 } else { 5 })
        }
        "construct-stats" => {
            // Measures how often a single construction attempt yields a complete plan:
            // the deterministic attempt (no noise), then `trials` randomised attempts
            // (shuffled order, insertion-cost noise `--noise`, default 0.1).
            let trials: usize = a.parse("trials")?.unwrap_or(100);
            let noise: f64 = a.parse("noise")?.unwrap_or(0.1);
            let seed: u64 = a.parse("seed")?.unwrap_or(1);
            let mut rng = vrp_laitier::rng::Rng::new(seed);
            let mut s0 = vrp_laitier::solution::Solution::empty(&inst, obj);
            let det = vrp_laitier::construct::regret_insert(&inst, &mut s0, &mut rng, 0.0);
            let mut ok = 0;
            for _ in 0..trials {
                let mut s = vrp_laitier::solution::Solution::empty(&inst, obj);
                rng.shuffle(&mut s.unassigned);
                if vrp_laitier::construct::regret_insert(&inst, &mut s, &mut rng, noise) {
                    ok += 1;
                }
            }
            println!("instance,deterministic_ok,trials,noise,random_ok,random_fail_rate");
            println!("{},{},{},{},{},{:.4}", inst.name, det, trials, noise, ok,
                1.0 - ok as f64 / trials.max(1) as f64);
            Ok(0)
        }
        c => Err(format!("unknown command `{c}` (info|solve|validate|construct-stats)")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(c) => ExitCode::from(c),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
