#!/usr/bin/env python3
"""Run a campaign: every (instance, method, objective, seed) through the Rust CLI, then check
every plan with the independent checker. Standard library only (Python >= 3.10).

Raw outputs (never edited by hand) go to results/raw/<campaign>/:
  metrics.csv (one row per run, written by the solver), plans/*.json, checks.csv, env.json

Usage (from the codes folder):
  python tools/run_pilot.py --campaign pilot_2026-12-08 --seeds 1-5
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
HF = RAW / "benchmarks" / "hfvrp_13-20"


def seeds(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def runs(args):
    out = []
    methods = args.methods.split(",")
    if not args.skip_hfvrp:
        for f in sorted(HF.glob("HVRP*.txt")):
            for m in methods:
                out.append(("hfvrp", f, m, "cost", args.hf_iters))
    if not args.skip_casa and CASA.exists():
        for m in methods:
            for obj in ("cost", "distance"):
                out.append(("csv", CASA, m, obj, args.casa_iters))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--hf-iters", type=int, default=5000)
    ap.add_argument("--casa-iters", type=int, default=2000)
    ap.add_argument("--skip-casa", action="store_true")
    ap.add_argument("--skip-hfvrp", action="store_true")
    ap.add_argument("--methods", default="greedy,greedy-ls,ils,ils-a")
    ap.add_argument("--hf-granular", type=int, default=0,
                    help="granular neighbourhood size for ils and ils-a on HFVRP (0 = full)")
    ap.add_argument("--time-limit", type=float,
                    help="wall-clock seconds per ils/ils-a run, replacing the iteration budget (equal-time comparison)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel runs (1 thread each); keep 1 when computing times are compared")
    args = ap.parse_args()

    out = ROOT / "results" / "raw" / args.campaign
    (out / "plans").mkdir(parents=True, exist_ok=True)
    metrics = out / "metrics.csv"
    if metrics.exists():
        sys.exit(f"{metrics} already exists: choose a new campaign name (raw results are never overwritten)")
    ver = subprocess.run(["cargo", "--version"], capture_output=True, text=True, cwd=ROOT / "solver")
    (out / "env.json").write_text(json.dumps({
        "platform": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(), "cargo": ver.stdout.strip(),
        "threads_per_run": 1, "seeds": args.seeds,
        "hf_iters": args.hf_iters, "casa_iters": args.casa_iters, "methods": args.methods,
        "hf_granular": args.hf_granular, "time_limit": args.time_limit, "parallel_runs": args.jobs,
    }, indent=2))

    mdir = out / "metrics"
    mdir.mkdir()

    def one(job):
        fmt, path, method, obj, iters, s = job
        name = path.stem if fmt == "hfvrp" else path.name
        tag = f"{name}_{method}_{obj}_s{s}"
        plan = out / "plans" / f"{tag}.json"
        met = mdir / f"{tag}.csv"
        cmd = [str(EXE), "solve", "--format", fmt, "--input", str(path), "--method", method,
               "--objective", obj, "--seed", str(s), "--quiet",
               "--out-plan", str(plan), "--metrics", str(met)]
        if method in ("ils", "ils-a") and args.time_limit:
            cmd += ["--time-limit", str(args.time_limit)]
        else:
            cmd += ["--iters", str(iters)]
        if method in ("ils", "ils-a") and fmt == "hfvrp" and args.hf_granular > 0:
            cmd += ["--granular", str(args.hf_granular)]
        if method == "ils-a" and fmt == "csv":
            cmd += ["--greedy-share", "0"]  # fixed in the protocol (regret-2 reinsertion on casa_167)
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(f"{name:10s} {method:9s} {obj:8s} seed {s:2d} exit {r.returncode}", flush=True)
        if r.returncode not in (0, 2, 4):
            print(r.stderr, file=sys.stderr)
        if not plan.exists() or not met.exists():
            return {"plan": plan.name, "checker_feasible": "", "checker_distance": "",
                    "checker_cost": "", "mismatches": "no plan"}
        row = list(csv.DictReader(met.open()))[-1]
        if fmt == "hfvrp":
            ck = ["hfvrp", "--file", str(path)]
        else:
            sc = json.loads((CASA / "scenario.json").read_text())
            ck = ["casa", "--raw", str(RAW), "--service-min", str(sc["service_time_min"]["value"]),
                  "--max-duration-min", str(sc["max_route_duration_min"]["value"])]
        c = subprocess.run([sys.executable, "-I", str(HERE / "check_plan.py"), *ck, "--plan", str(plan),
                            "--expect-cost", row["total_cost"], "--expect-distance", row["total_distance"]],
                           capture_output=True, text=True)
        rep = json.loads(c.stdout)
        return {"plan": plan.name, "checker_feasible": rep["feasible"],
                "checker_distance": f"{rep['total_distance']:.4f}",
                "checker_cost": f"{rep['total_cost']:.4f}",
                "mismatches": "; ".join(rep["mismatches"] + rep["errors"])}

    jobs = [(*r, s) for r in runs(args) for s in seeds(args.seeds)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        checks = list(pool.map(one, jobs))
    # one metrics file for the campaign, rows in job order
    header, rows = None, []
    for fmt, path, method, obj, iters, s in jobs:
        name = path.stem if fmt == "hfvrp" else path.name
        met = mdir / f"{name}_{method}_{obj}_s{s}.csv"
        if met.exists():
            lines = met.read_text().splitlines()
            header = header or lines[0]
            rows += lines[1:]
    metrics.write_text("\n".join([header or ""] + rows) + "\n")
    with (out / "checks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    bad = [c for c in checks if c["checker_feasible"] is not True or c["mismatches"]]
    print(f"\n{len(checks)} runs, {len(bad)} plans rejected or inconsistent by the independent checker")


if __name__ == "__main__":
    main()
