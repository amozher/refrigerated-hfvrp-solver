#!/usr/bin/env python3
"""Independent plan checker (standard library only, Python >= 3.10).

It does NOT use the solver's processed files: for the Moroccan case it reads the raw
sources (retailer_demands.json, square distance matrix in metres, duration matrix in
seconds, and the real vehicle file upload_2026-12-08b/vehicles.csv with costs and CO2
factors; --vehicles-json switches back to the old uniform vehicles.json); for HFVRP it re-reads the .txt file and recomputes
Euclidean distances. Plans use external IDs (source node IDs, vehicle IDs).

Examples
  python check_plan.py casa --raw ../data/raw --plan plan.json --service-min 10 --max-duration-min 480
  python check_plan.py casa --raw ../data/raw --plan plan.json --service-min 10 --max-duration-min 480 \
      --expect-cost 75422.978 --expect-co2 1766.3828
  python check_plan.py hfvrp --file ../data/raw/benchmarks/hfvrp_13-20/HVRP13.txt --plan plan.json
Exit code 0 = valid plan, 5 = invalid plan.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


NO_CO2 = {"co2_km": 0.0, "ref_h": 0.0, "ref_stop": 0.0, "ref_start": 0.0}


def load_casa(raw: Path, service_min: float, max_dur: float | None, vehicles_json: bool = False):
    up = raw / "upload_2026-12-08"
    mx = raw / "matrices_2026-07-30"
    demand = {k: int(v) for k, v in json.loads((up / "retailer_demands.json").read_text()).items()}
    depot = "95"
    if vehicles_json:
        vehicles = {
            str(v["vehicle_id"]): {
                "capacity": int(v["capacity"]),
                "fixed": float(v["fixed_cost"]),
                "per_dist": float(v["cost_per_km"]),
                "max_duration": max_dur,
                **NO_CO2,
            }
            for v in json.loads((up / "vehicles.json").read_text())
        }
    else:
        vehicles = {
            str(r["vehicle_id"]): {
                "capacity": int(r["capacity"]),
                "fixed": float(r["fixed_cost_mad_day"]),
                "per_dist": float(r["variable_cost_mad_km"]),
                "max_duration": max_dur,
                "co2_km": float(r["emission_factor_kg_co2_km"]),
                "ref_h": float(r["refrigeration_emission_kg_co2_hour"]),
                "ref_stop": float(r["refrigeration_stop_kg_co2"]),
                "ref_start": float(r["refrigeration_start_kg_co2"]),
            }
            for r in csv.DictReader((raw / "upload_2026-12-08b" / "vehicles.csv").open(encoding="utf-8"))
        }

    def square(path, scale):
        rows = list(csv.reader(path.open(encoding="utf-8")))
        ids = rows[0][1:]
        m = {}
        for r in rows[1:]:
            for j, x in zip(ids, r[1:]):
                m[(r[0], j)] = float(x) * scale
        return m

    dist = square(up / "distance_matrix_m_square.csv", 1 / 1000.0)  # km
    time = square(mx / "duration_matrix_s.csv", 1 / 60.0)  # minutes
    service = {k: (0.0 if k == depot else service_min) for k in demand}
    return depot, demand, service, dist, time, vehicles, None


def load_hfvrp(path: Path, service_override: float | None):
    lines = [l.split() for l in path.read_text().splitlines()
             if l.strip() and not l.strip().startswith("//")]
    n, t = int(lines[0][0]), int(lines[0][1])
    rng, svc, bks = float(lines[0][2]), float(lines[0][3]), float(lines[0][5])
    max_dur = None if rng >= 999999 else rng
    vehicles = {}
    for k in range(t):
        cnt, cap, fx, var = lines[1 + k]
        for j in range(int(cnt)):
            vehicles[f"T{k + 1}-{j + 1}"] = {"capacity": int(float(cap)), "fixed": float(fx),
                                             "per_dist": float(var), "max_duration": max_dur,
                                             **NO_CO2}
    xy = {"0": tuple(map(float, lines[1 + t][:2]))}
    demand = {"0": 0}
    for c in range(1, n + 1):
        x, y, d = lines[1 + t + c][:3]
        xy[str(c)] = (float(x), float(y))
        demand[str(c)] = int(float(d))
    dist = {(i, j): math.dist(xy[i], xy[j]) for i in xy for j in xy}
    s = svc if service_override is None else service_override
    service = {k: (0.0 if k == "0" else s) for k in xy}
    return "0", demand, service, dist, dict(dist), vehicles, bks


def check(depot, demand, service, dist, time, vehicles, plan):
    errors, routes = [], []
    seen, vused = {}, set()
    for k, r in enumerate(plan["routes"], 1):
        vid, stops = str(r["vehicle_id"]), [str(s) for s in r["stops"]]
        tag = f"route {k} (vehicle {vid})"
        if vid not in vehicles:
            errors.append(f"{tag}: unknown vehicle")
            continue
        if vid in vused:
            errors.append(f"{tag}: vehicle used twice")
        vused.add(vid)
        v = vehicles[vid]
        if not stops:
            continue
        load = km = minutes = 0.0
        prev = depot
        for s in stops + [depot]:
            if s not in demand:
                errors.append(f"{tag}: unknown stop {s}")
                continue
            if (prev, s) not in dist or (prev, s) not in time:
                errors.append(f"{tag}: missing arc {prev}->{s}")
            else:
                km += dist[(prev, s)]
                minutes += time[(prev, s)]
            minutes += service[s]
            load += demand[s]
            prev = s
        for s in stops:
            if s == depot:
                errors.append(f"{tag}: depot listed as a stop")
            seen[s] = seen.get(s, 0) + 1
        if load > v["capacity"]:
            errors.append(f"{tag}: overload {load:.0f} > {v['capacity']}")
        if v["max_duration"] is not None and minutes > v["max_duration"] + 1e-6:
            errors.append(f"{tag}: duration {minutes:.2f} > {v['max_duration']}")
        # CO2 (kg): traction per km + refrigeration per hour of route duration (travel and
        # service, minutes / 60) + per stop + one start per route.
        co2_tr = v["co2_km"] * km
        co2_rf = v["ref_h"] * minutes / 60.0 + v["ref_stop"] * len(stops) + v["ref_start"]
        routes.append({"vehicle_id": vid, "load": load, "distance": km, "duration": minutes,
                       "cost": v["fixed"] + v["per_dist"] * km, "stops": len(stops),
                       "co2_traction": co2_tr, "co2_refrig": co2_rf, "co2": co2_tr + co2_rf})
    for c in demand:
        if c == depot:
            continue
        k = seen.get(c, 0)
        if k != 1:
            errors.append(f"customer {c} served {k} times")
    return {
        "feasible": not errors,
        "errors": errors,
        "vehicles_used": len(routes),
        "total_distance": sum(r["distance"] for r in routes),
        "total_cost": sum(r["cost"] for r in routes),
        "total_co2": sum(r["co2"] for r in routes),
        "total_co2_traction": sum(r["co2_traction"] for r in routes),
        "total_co2_refrig": sum(r["co2_refrig"] for r in routes),
        "max_route_duration": max((r["duration"] for r in routes), default=0.0),
        "routes": routes,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["casa", "hfvrp"])
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--raw", type=Path, help="data/raw folder (casa)")
    ap.add_argument("--file", type=Path, help="instance .txt (hfvrp)")
    ap.add_argument("--service-min", type=float)
    ap.add_argument("--max-duration-min", type=float)
    ap.add_argument("--expect-cost", type=float, help="compare with the solver's reported cost")
    ap.add_argument("--vehicles-json", action="store_true",
                    help="casa: use the old uniform vehicles.json instead of the real vehicles.csv")
    ap.add_argument("--exclude-vehicles", default="",
                    help="comma-separated vehicle IDs that are not available (fleet scenarios)")
    ap.add_argument("--expect-co2", type=float, help="compare with the solver's reported CO2 (kg)")
    ap.add_argument("--expect-distance", type=float, help="compare with the solver's reported distance")
    a = ap.parse_args()
    if a.kind == "casa":
        data = load_casa(a.raw, a.service_min if a.service_min is not None else 0.0, a.max_duration_min,
                         a.vehicles_json)
    else:
        data = load_hfvrp(a.file, a.service_min)
    *core, bks = data
    for vid in filter(None, (x.strip() for x in a.exclude_vehicles.split(","))):
        if core[5].pop(vid, None) is None:
            sys.exit(f"--exclude-vehicles: unknown vehicle {vid}")
    rep = check(*core, json.loads(a.plan.read_text()))
    if bks:
        rep["bks"] = bks
    mism = []
    if a.expect_cost is not None and abs(rep["total_cost"] - a.expect_cost) > 1e-6 * max(1.0, abs(a.expect_cost)):
        mism.append(f"cost {rep['total_cost']:.6f} != solver {a.expect_cost:.6f}")
    if a.expect_distance is not None and abs(rep["total_distance"] - a.expect_distance) > 1e-3:
        mism.append(f"distance {rep['total_distance']:.6f} != solver {a.expect_distance:.6f}")
    if a.expect_co2 is not None and abs(rep["total_co2"] - a.expect_co2) > 1e-6 * max(1.0, abs(a.expect_co2)):
        mism.append(f"co2 {rep['total_co2']:.6f} != solver {a.expect_co2:.6f}")
    rep["mismatches"] = mism
    print(json.dumps({k: v for k, v in rep.items() if k != "routes"}, indent=2))
    sys.exit(0 if rep["feasible"] and not mism else 5)


if __name__ == "__main__":
    main()
