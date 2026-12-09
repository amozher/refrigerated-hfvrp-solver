#!/usr/bin/env python3
"""Cost-CO2 trade-off campaign on casa_167 (standard library only, Python >= 3.10).

For each scenario (route-duration limit x fleet composition):
  1. payoff table: single-objective runs (min cost, min CO2) over the bound seeds. Among all
     these plans, the cheapest gives (C_min, E_max) and the lowest-CO2 gives (C_max, E_min).
     These are heuristic bounds: they are recorded, never tuned.
  2. alpha grid: the solver minimises
        alpha * (C - C_min)/(C_max - C_min) + (1 - alpha) * (E - E_min)/(E_max - E_min)
     for every alpha and seed (alpha = 1 is cost only, alpha = 0 is CO2 only).
  3. every plan is re-checked by tools/check_plan.py from the raw files (cost, CO2, feasibility).
  4. pareto.csv: non-dominated (cost, CO2) plans among all feasible runs of the scenario.

Raw outputs go to results/raw/<campaign>/ and are never overwritten:
  runs.csv (one row per run: scenario, phase, alpha, seed, solver metrics, checker result),
  bounds.csv, pareto.csv, plans/, fleets/, env.json

Usage (from the codes folder):
  python tools/run_tradeoff.py --campaign tradeoff_dev --seeds 1-2 --iters 1000 --jobs 4
  python tools/run_tradeoff.py --campaign tradeoff_final --seeds 1-20 --iters 5000 --jobs 1
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # codes/
EXE = ROOT / "solver" / "target" / "release" / ("vrp.exe" if sys.platform == "win32" else "vrp")
CASA = ROOT / "data" / "processed" / "casa_167"
RAW = ROOT / "data" / "raw"

# name -> vehicle IDs removed from the fleet (IDs 1-6 small_120, 7-11 medium_220, 12-15 large_340)
FLEETS = {"full": [], "minus_small": ["6"], "minus_medium": ["11"], "minus_large": ["15"]}


def seeds(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def fleet_file(out: Path, name: str, removed: list[str]) -> Path:
    """Copy of vehicles.csv with available = 0 for the removed vehicles."""
    src = list(csv.DictReader((CASA / "vehicles.csv").open(encoding="utf-8")))
    ids = {r["vehicle_id"] for r in src}
    unknown = set(removed) - ids
    if unknown:
        sys.exit(f"fleet {name}: unknown vehicle IDs {sorted(unknown)}")
    for r in src:
        if r["vehicle_id"] in removed:
            r["available"] = "0"
    p = out / "fleets" / f"vehicles_{name}.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(src[0]))
        w.writeheader()
        w.writerows(src)
    return p


def run_one(job, out: Path, iters: int, service: float):
    sc, phase, alpha, seed, objective, extra = job
    tag = f"{sc['name']}_{phase}_a{'' if alpha is None else f'{alpha:.2f}'}_s{seed}"
    plan = out / "plans" / f"{tag}.json"
    met = out / "metrics" / f"{tag}.csv"
    cmd = [str(EXE), "solve", "--format", "csv", "--input", str(CASA), "--vehicles", str(sc["vehicles"]),
           "--max-duration", str(sc["max_duration"]), "--method", "ils-a", "--greedy-share", "0",
           "--objective", objective,
           "--seed", str(seed), "--iters", str(iters), "--quiet", "--out-plan", str(plan),
           "--metrics", str(met), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    row = {"scenario": sc["name"], "max_duration_min": sc["max_duration"], "fleet": sc["fleet"],
           "phase": phase, "alpha_req": "" if alpha is None else alpha, "seed": seed, "exit": r.returncode}
    if met.exists():
        row.update(list(csv.DictReader(met.open()))[-1])
    if r.returncode not in (0, 2, 4):
        row["stderr"] = r.stderr.strip()[-300:]
    if plan.exists() and r.returncode == 0:
        c = subprocess.run([sys.executable, "-I", str(HERE / "check_plan.py"), "casa", "--raw", str(RAW),
                            "--service-min", str(service), "--max-duration-min", str(sc["max_duration"]),
                            "--exclude-vehicles", ",".join(sc["removed"]), "--plan", str(plan),
                            "--expect-cost", row["total_cost"], "--expect-co2", row["total_co2"],
                            "--expect-distance", row["total_distance"]], capture_output=True, text=True)
        rep = json.loads(c.stdout)
        row.update({"checker_feasible": rep["feasible"], "checker_cost": f"{rep['total_cost']:.4f}",
                    "checker_co2": f"{rep['total_co2']:.4f}",
                    "checker_issues": "; ".join(rep["mismatches"] + rep["errors"])})
    print(f"{tag:40s} exit {r.returncode} cost {row.get('total_cost', '')} co2 {row.get('total_co2', '')}",
          flush=True)
    return row


def pareto(rows):
    pts = sorted({(float(r["total_cost"]), float(r["total_co2"])) for r in rows})
    front, best_e = [], float("inf")
    for c, e in pts:
        if e < best_e - 1e-9:
            front.append((c, e))
            best_e = e
    return front


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--seeds", default="1-20", help="seeds of the alpha-grid runs")
    ap.add_argument("--bound-seeds", help="seeds of the payoff-table runs (default: --seeds)")
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--durations", default="480,360", help="route-duration limits in minutes")
    ap.add_argument("--fleets", default="full,minus_small,minus_medium,minus_large",
                    help=f"fleet scenarios among {list(FLEETS)}; non-base durations use the full fleet only")
    ap.add_argument("--jobs", type=int, default=1, help="parallel solver processes (1 thread each)")
    a = ap.parse_args()

    out = ROOT / "results" / "raw" / a.campaign
    if out.exists():
        sys.exit(f"{out} already exists: choose a new campaign name (raw results are never overwritten)")
    for d in ("plans", "metrics", "fleets"):
        (out / d).mkdir(parents=True)
    service = json.loads((CASA / "scenario.json").read_text())["service_time_min"]["value"]
    durations = [float(x) for x in a.durations.split(",")]
    fleets = a.fleets.split(",")
    scenarios = []
    for k, dur in enumerate(durations):
        for fl in (fleets if k == 0 else ["full"]):
            scenarios.append({"name": f"d{dur:g}_{fl}", "max_duration": dur, "fleet": fl,
                              "removed": FLEETS[fl], "vehicles": fleet_file(out, fl, FLEETS[fl])})
    ver = subprocess.run([str(EXE), "info", "--input", str(CASA)], capture_output=True, text=True)
    cargo = subprocess.run(["cargo", "--version"], capture_output=True, text=True, cwd=ROOT / "solver")
    (out / "env.json").write_text(json.dumps({
        "platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
        "cargo": cargo.stdout.strip(), "threads_per_run": 1, "parallel_runs": a.jobs, "method": "ils-a",
        "iters": a.iters, "seeds": a.seeds, "bound_seeds": a.bound_seeds or a.seeds, "alphas": a.alphas,
        "service_min": service, "scenarios": [{k: str(v) for k, v in s.items()} for s in scenarios],
        "instance_info": ver.stdout,
    }, indent=2))

    all_rows, bounds = [], []
    pool = ThreadPoolExecutor(max_workers=a.jobs)
    for sc in scenarios:
        bseeds = seeds(a.bound_seeds or a.seeds)
        jobs = [(sc, ph, None, s, ph.removeprefix("min_"), []) for ph in ("min_cost", "min_co2") for s in bseeds]
        rows = list(pool.map(lambda j: run_one(j, out, a.iters, service), jobs))
        all_rows += rows
        ok = lambda ph: [r for r in rows if r["phase"] == ph and r.get("checker_feasible") is True
                         and not r.get("checker_issues")]
        # best plan for each objective among ALL payoff-phase plans (a min-cost run may find a
        # lower-CO2 plan than the min-CO2 runs, and vice versa)
        mc = me = ok("min_cost") + ok("min_co2")
        if not mc:
            bounds.append({"scenario": sc["name"], "status": "no checked plan in the payoff phase"})
            print(f"{sc['name']}: no feasible plan, alpha grid skipped", flush=True)
            continue
        bc = min(mc, key=lambda r: float(r["total_cost"]))
        be = min(me, key=lambda r: float(r["total_co2"]))
        cmin, emax = float(bc["total_cost"]), float(bc["total_co2"])
        emin, cmax = float(be["total_co2"]), float(be["total_cost"])
        b = {"scenario": sc["name"], "status": "ok", "c_min": cmin, "c_max": cmax, "e_min": emin, "e_max": emax,
             "c_min_run": f"{bc['phase']} s{bc['seed']}", "e_min_run": f"{be['phase']} s{be['seed']}"}
        bounds.append(b)
        if not (cmax > cmin and emax > emin):
            b["status"] = "degenerate bounds (no conflict found between cost and CO2)"
            continue
        jobs = [(sc, "grid", al, s, "weighted",
                 ["--alpha", f"{al:g}", "--cost-bounds", f"{cmin},{cmax}", "--co2-bounds", f"{emin},{emax}"])
                for al in (float(x) for x in a.alphas.split(",")) for s in seeds(a.seeds)]
        all_rows += list(pool.map(lambda j: run_one(j, out, a.iters, service), jobs))

    keys = []
    for r in all_rows:
        keys += [k for k in r if k not in keys]
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    with (out / "bounds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "status", "c_min", "c_max", "e_min", "e_max",
                                          "c_min_run", "e_min_run"])
        w.writeheader()
        w.writerows(bounds)
    with (out / "pareto.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "total_cost", "total_co2"])
        for sc in scenarios:
            good = [r for r in all_rows if r["scenario"] == sc["name"] and r.get("checker_feasible") is True
                    and not r.get("checker_issues")]
            for c, e in pareto(good):
                w.writerow([sc["name"], f"{c:.4f}", f"{e:.4f}"])
    checked = [r for r in all_rows if "checker_feasible" in r]
    bad = [r for r in checked if r["checker_feasible"] is not True or r["checker_issues"]]
    print(f"\n{len(all_rows)} runs, {len(checked)} plans checked, {len(bad)} rejected or inconsistent")


if __name__ == "__main__":
    main()
