#!/usr/bin/env python3
"""Build summary tables from a campaign's raw metrics.csv (never adds data of its own).

Usage: python tools/summarize.py results/raw/<campaign>
Writes results/tables/<campaign>_summary.csv and .md
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


PUBLISHED = Path(__file__).resolve().parent.parent / "data" / "raw" / "benchmarks" / "hfvrp_13-20" / "bks_published.csv"


def main():
    raw = Path(sys.argv[1])
    rows = list(csv.DictReader((raw / "metrics.csv").open()))
    # Gaps are recomputed against the published BKS (bks_published.csv) when available;
    # the BKS written in the instance files can be outdated (e.g. HVRP13).
    pub = {r["instance"]: float(r["bks"]) for r in csv.DictReader(PUBLISHED.open())} if PUBLISHED.exists() else {}
    for r in rows:
        if r["instance"] in pub and r["objective_value"]:
            b = pub[r["instance"]]
            r["bks"] = str(b)
            r["gap_pct"] = f"{100 * (float(r['objective_value']) - b) / b:.4f}"
    groups = defaultdict(list)
    for r in rows:
        groups[(r["instance"], r["method"], r["objective"])].append(r)
    out = []
    for (inst, m, obj), rs in sorted(groups.items()):
        ok = [r for r in rs if r["status"] == "feasible" and r["validated"] == "true"]
        vals = [float(r["objective_value"]) for r in ok]
        gaps = [float(r["gap_pct"]) for r in ok if r["gap_pct"]]
        out.append({
            "instance": inst, "method": m, "objective": obj, "runs": len(rs),
            "feasible_rate": f"{len(ok) / len(rs):.2f}",
            "best": f"{min(vals):.2f}" if vals else "",
            "mean": f"{st.mean(vals):.2f}" if vals else "",
            "sd": f"{st.stdev(vals):.2f}" if len(vals) > 1 else "",
            "best_gap_pct": f"{min(gaps):.2f}" if gaps else "",
            "mean_gap_pct": f"{st.mean(gaps):.2f}" if gaps else "",
            "mean_km": f"{st.mean(float(r['total_distance']) for r in ok):.2f}" if ok else "",
            "vehicles_min_max": f"{min(int(r['vehicles_used']) for r in ok)}-{max(int(r['vehicles_used']) for r in ok)}" if ok else "",
            "mean_time_s": f"{st.mean(float(r['elapsed_s']) for r in rs):.3f}",
            "mean_construct_attempts": f"{st.mean(int(r['construct_attempts']) for r in rs):.2f}",
            "bks": rs[0]["bks"],
        })
    tables = raw.parent.parent / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    name = raw.name + "_summary"
    with (tables / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    cols = list(out[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in out]
    (tables / f"{name}.md").write_text(f"Generated from {raw.as_posix()}/metrics.csv\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
