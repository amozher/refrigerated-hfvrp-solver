//! End-to-end test of the `vrp` binary on a small CSV instance written to a temp folder.
use std::path::PathBuf;
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vrp"))
}

fn write_instance(cap_big: i64) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vrp_cli_{}_{cap_big}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // depot 0 at (0,0); 4 customers on a square of side 10 (km), 1 min per km
    let pts = [(0.0f64, 0.0f64), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (-10.0, 0.0)];
    let dem = [0, 4, 4, 4, 4];
    let mut nodes = String::from("idx,source_id,is_depot,demand_crates\n");
    for i in 0..5 {
        nodes += &format!("{i},{},{},{}\n", 100 + i, (i == 0) as u8, dem[i]);
    }
    let mut arcs = String::from("from_idx,to_idx,distance_km,travel_time_min\n");
    for i in 0..5 {
        for j in 0..5 {
            if i != j {
                let d = ((pts[i].0 - pts[j].0).powi(2) + (pts[i].1 - pts[j].1).powi(2)).sqrt();
                arcs += &format!("{i},{j},{d},{d}\n");
            }
        }
    }
    let vehicles = format!(
        "vehicle_id,capacity_crates,fixed_cost,cost_per_km,available\nA,8,100,1,1\nB,{cap_big},100,1,1\nC,8,100,1,0\n"
    );
    std::fs::write(dir.join("nodes.csv"), nodes).unwrap();
    std::fs::write(dir.join("arcs.csv"), arcs).unwrap();
    std::fs::write(dir.join("vehicles.csv"), vehicles).unwrap();
    std::fs::write(
        dir.join("scenario.json"),
        r#"{"service_time_min":{"value":5},"max_route_duration_min":{"value":200}}"#,
    )
    .unwrap();
    dir
}

#[test]
fn solve_then_validate_roundtrip() {
    let dir = write_instance(16);
    let plan = dir.join("plan.json");
    let metrics = dir.join("metrics.csv");
    let routes = dir.join("routes.csv");
    let out = bin()
        .args(["solve", "--format", "csv", "--input"])
        .arg(&dir)
        .args(["--method", "ils", "--iters", "50", "--seed", "3", "--quiet", "--out-plan"])
        .arg(&plan)
        .arg("--metrics")
        .arg(&metrics)
        .arg("--out-routes")
        .arg(&routes)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let m = std::fs::read_to_string(&metrics).unwrap();
    assert!(m.lines().count() == 2 && m.contains(",feasible,true,"), "{m}");
    assert!(std::fs::read_to_string(&routes).unwrap().contains("vehicle_id"));
    // one vehicle (B, capacity 16) serves all: 100 + perimeter 10+10+10+20+10 ... check via validate
    let v = bin()
        .args(["validate", "--format", "csv", "--input"])
        .arg(&dir)
        .arg("--plan")
        .arg(&plan)
        .output()
        .unwrap();
    assert_eq!(v.status.code(), Some(0));
    let js: serde_json::Value = serde_json::from_slice(&v.stdout).unwrap();
    assert_eq!(js["feasible"], true);
    assert_eq!(js["vehicles_used"], 1);
}

#[test]
fn validator_rejects_bad_plan_with_exit_5() {
    let dir = write_instance(16);
    let bad = dir.join("bad.json");
    // C is unavailable, customer 104 missing, A overloaded is fine (8) -> errors expected
    std::fs::write(&bad, r#"{"routes":[{"vehicle_id":"C","stops":["101","102","103"]}]}"#).unwrap();
    let v = bin()
        .args(["validate", "--format", "csv", "--input"])
        .arg(&dir)
        .arg("--plan")
        .arg(&bad)
        .output()
        .unwrap();
    assert_eq!(v.status.code(), Some(5));
    let js: serde_json::Value = serde_json::from_slice(&v.stdout).unwrap();
    let errs = js["errors"].to_string();
    assert!(errs.contains("not available") && errs.contains("104 is not served"), "{errs}");
    assert!(errs.contains("overload"), "{errs}");
}

#[test]
fn proven_infeasible_exit_4() {
    let dir = write_instance(4); // total available capacity 12 < demand 16
    let out = bin().args(["solve", "--format", "csv", "--input"]).arg(&dir).output().unwrap();
    assert_eq!(out.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&out.stdout).contains("proven_infeasible"));
}

#[test]
fn bad_usage_exit_1() {
    let out = bin().args(["frobnicate", "--input", "x"]).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn loads_hfvrp_format() {
    let dir = std::env::temp_dir().join(format!("vrp_hf_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("mini.txt");
    std::fs::write(
        &f,
        " // comment\n 3 2 999999.0 0.0 10.0 12.0\n 1 10 0 1.0\n 1 20 0 1.5\n 0 0\n 3 4 5\n 0 4 6\n 3 0 7\n",
    )
    .unwrap();
    let inst = vrp_laitier::io::load_hfvrp(&f, &Default::default()).unwrap();
    assert_eq!(inst.n, 4);
    assert_eq!(inst.vehicles.len(), 2);
    assert_eq!(inst.total_demand(), 18);
    assert!((inst.d(0, 1) - 5.0).abs() < 1e-12);
    assert_eq!(inst.bks, Some(12.0));
    assert!(inst.vehicles.iter().all(|v| v.max_duration.is_none()));
}

#[test]
fn weighted_objective_options() {
    let dir = write_instance(8); // no CO2 columns: CO2 factors default to 0
    let base = || {
        let mut c = bin();
        c.args(["solve", "--format", "csv", "--input"]).arg(&dir).args(["--iters", "30", "--quiet"]);
        c
    };
    // missing --alpha or bounds, or alpha outside [0,1], is a usage error
    let o = base().args(["--objective", "weighted"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    let o = base().args(["--objective", "weighted", "--alpha", "1.5", "--cost-bounds", "0,1", "--co2-bounds", "0,1"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    let o = base().args(["--objective", "weighted", "--alpha", "0.5", "--cost-bounds", "5,1", "--co2-bounds", "0,1"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    // alpha = 1 with zero CO2 factors: same cost as the cost objective
    let metrics = dir.join("w_metrics.csv");
    let _ = std::fs::remove_file(&metrics);
    let o = base()
        .args(["--objective", "weighted", "--alpha", "1", "--cost-bounds", "100,400", "--co2-bounds", "0,1", "--metrics"])
        .arg(&metrics)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let m = std::fs::read_to_string(&metrics).unwrap();
    let mut l = m.lines();
    let h: Vec<&str> = l.next().unwrap().split(',').collect();
    let r: Vec<&str> = l.next().unwrap().split(',').collect();
    assert_eq!(h.len(), r.len());
    let col = |k: &str| r[h.iter().position(|x| *x == k).unwrap()];
    let cost: f64 = col("total_cost").parse().unwrap();
    let norm: f64 = col("normalised_objective").parse().unwrap();
    assert_eq!(col("alpha"), "1");
    assert!((norm - (cost - 100.0) / 300.0).abs() < 1e-3, "{norm} vs cost {cost}");
}
