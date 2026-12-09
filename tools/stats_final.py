#!/usr/bin/env python3
"""Statistics and LaTeX tables for the final campaign, computed only from raw result files.

Standard library only (Python >= 3.10). Never edits raw files and never adds data of its own.

Usage (from the codes folder):
  python tools/stats_final.py --iters results/raw/final_iters_2026-12-09 \
      --time results/raw/final_time20_2026-12-09 --tradeoff results/raw/tradeoff_final_2026-12-09 \
      --out results/tables/final_2026-12-09

Writes <out>_stats.md (all tests and numbers) and <out>_latex/*.tex (tables for the manuscript).

Tests, as fixed in the experimental protocol (section 6):
  * ILS vs ILS-A: two-sided Wilcoxon signed-rank test on the paired runs (instance x seed), plus one
    test per instance with a Holm correction over the instances;
  * four methods: Friedman test on the per-instance mean gaps, then pairwise Wilcoxon tests on the
    per-instance mean gaps with a Holm correction;
  * effect size: median paired difference of the gaps, percentile bootstrap 95 % CI (fixed seed).
Only runs that are feasible, validated by the solver and accepted by the independent checker count.
"""
import argparse
import csv
import itertools
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BKS_FILE = ROOT / "data" / "raw" / "benchmarks" / "hfvrp_13-20" / "bks_published.csv"
METHODS = ["greedy", "greedy-ls", "ils", "ils-a"]
LABEL = {"greedy": "Greedy", "greedy-ls": "Greedy-LS", "ils": "ILS", "ils-a": "ILS-A"}
WITHIN = 0.5  # % of the BKS


# ---------------------------------------------------------------- statistics (stdlib only)
def _rank(values):
    """Average ranks (1-based) with ties."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def wilcoxon(x, y, eps=1e-9):
    """Two-sided Wilcoxon signed-rank test on pairs (x_i, y_i). Zero differences are dropped
    (Wilcoxon's method). Exact null distribution when there are no ties and n <= 25, otherwise the
    normal approximation with tie and continuity corrections. Returns (n_nonzero, W+, p)."""
    d = [a - b for a, b in zip(x, y) if abs(a - b) > eps]
    n = len(d)
    if n == 0:
        return 0, 0.0, 1.0
    r = _rank([abs(v) for v in d])
    wplus = sum(ri for ri, v in zip(r, d) if v > 0)
    ties = len(set(r)) < n
    if n <= 25 and not ties:
        # exact: number of subsets of {1..n} with each rank sum
        maxs = n * (n + 1) // 2
        cnt = [0] * (maxs + 1)
        cnt[0] = 1
        for k in range(1, n + 1):
            for s in range(maxs, k - 1, -1):
                cnt[s] += cnt[s - k]
        total = 2 ** n
        w = round(wplus)
        lo = sum(cnt[: min(w, maxs - w) + 1]) / total
        return n, wplus, min(1.0, 2 * lo)
    mean = n * (n + 1) / 4
    tie_term = 0.0
    for v in set(r):
        t = r.count(v)
        tie_term += t ** 3 - t
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (abs(wplus - mean) - 0.5) / math.sqrt(var)
    return n, wplus, min(1.0, 2 * _norm_sf(max(z, 0.0)))


def _gammaincc(a, x):
    """Regularised upper incomplete gamma Q(a, x) (Numerical Recipes style)."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        s, term, ap = 1.0 / a, 1.0 / a, a
        for _ in range(1000):
            ap += 1
            term *= x / ap
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def friedman(blocks):
    """blocks: list of rows, one value per treatment (lower is better). Returns (chi2, df, p, mean ranks)."""
    n, k = len(blocks), len(blocks[0])
    ranks = [_rank(row) for row in blocks]
    rbar = [sum(r[j] for r in ranks) / n for j in range(k)]
    # tie-corrected statistic
    ssum = sum((sum(r[j] for r in ranks) - n * (k + 1) / 2) ** 2 for j in range(k))
    tie = 0.0
    for r in ranks:
        for v in set(r):
            t = r.count(v)
            tie += t ** 3 - t
    denom = n * k * (k + 1) / 12 - tie / (12 * (k - 1))
    chi2 = ssum / denom if denom > 0 else 0.0
    return chi2, k - 1, _gammaincc((k - 1) / 2, chi2 / 2), rbar


def holm(pvals):
    """Holm-adjusted p-values, same order as the input."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def boot_median_ci(d, reps=10000, seed=12345):
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(d, k=len(d))) for _ in range(reps))
    return meds[int(0.025 * reps)], meds[int(0.975 * reps) - 1]


# ---------------------------------------------------------------- loading
def load_checked(raw: Path):
    """Rows of metrics.csv whose plan is feasible, validated and accepted by the checker."""
    rows = list(csv.DictReader((raw / "metrics.csv").open()))
    checks = {c["plan"]: c for c in csv.DictReader((raw / "checks.csv").open())}
    out = []
    for r in rows:
        name = r["instance"] if r["instance"].startswith("HVRP") else "casa_167"
        tag = f"{name}_{r['method']}_{r['objective']}_s{r['seed']}.json"
        c = checks.get(tag)
        r["checked"] = bool(c) and c["checker_feasible"] == "True" and not c["mismatches"]
        r["ok"] = r["status"] == "feasible" and r["validated"] == "true" and r["checked"]
        out.append(r)
    return out


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tex_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def g2(x):
    """Gap with two decimals, without a negative zero (HVRP13 is solved 0.0002 % below its BKS)."""
    return f"{0.0 if abs(x) < 0.005 else x:.2f}"


def num(x, d=2):
    return f"{x:,.{d}f}".replace(",", "{,}")


# ---------------------------------------------------------------- benchmarks
def bench(rows, bks, methods):
    """gap[(inst, method)][seed] = gap %, plus times."""
    gap, tim = defaultdict(dict), defaultdict(dict)
    for r in rows:
        if r["instance"] in bks and r["ok"]:
            b = bks[r["instance"]]
            gap[(r["instance"], r["method"])][int(r["seed"])] = 100 * (float(r["objective_value"]) - b) / b
            tim[(r["instance"], r["method"])][int(r["seed"])] = float(r["elapsed_s"])
    insts = sorted({k[0] for k in gap})
    return gap, tim, insts, [m for m in methods if any((i, m) in gap for i in insts)]


def pair_test(gap, insts, a, b, md, label):
    xs, ys, per = [], [], []
    for i in insts:
        seeds = sorted(set(gap[(i, a)]) & set(gap[(i, b)]))
        x = [gap[(i, a)][s] for s in seeds]
        y = [gap[(i, b)][s] for s in seeds]
        xs += x
        ys += y
        n, w, p = wilcoxon(x, y)
        wins = sum(u < v - 1e-9 for u, v in zip(y, x))  # b better than a
        loss = sum(u > v + 1e-9 for u, v in zip(y, x))
        per.append((i, len(seeds), st.mean(x), st.mean(y), wins, len(seeds) - wins - loss, loss, p))
    n, w, p = wilcoxon(xs, ys)
    d = [u - v for u, v in zip(ys, xs)]  # b - a (negative: b better)
    lo, hi = boot_median_ci(d)
    adj = holm([q[-1] for q in per])
    md.append(f"\n### {label}: {LABEL[a]} vs {LABEL[b]} (paired by instance and seed)\n")
    md.append(f"- Pooled: {len(xs)} pairs, {n} non-zero differences, W+ = {w:.1f}, two-sided p = {fmt_p(p)}.")
    md.append(f"- Median paired difference of the gap ({LABEL[b]} - {LABEL[a]}): {st.median(d):.3f} "
              f"percentage points, bootstrap 95 % CI [{lo:.3f}, {hi:.3f}].")
    md.append(f"- {LABEL[b]} better / equal / worse on {sum(q[4] for q in per)} / {sum(q[5] for q in per)} / "
              f"{sum(q[6] for q in per)} pairs.\n")
    md.append(f"| instance | pairs | mean gap {LABEL[a]} | mean gap {LABEL[b]} | {LABEL[b]} better/equal/worse | p | p (Holm) |")
    md.append("|---|---|---|---|---|---|---|")
    for q, pa in zip(per, adj):
        md.append(f"| {q[0]} | {q[1]} | {q[2]:.3f} | {q[3]:.3f} | {q[4]}/{q[5]}/{q[6]} | {fmt_p(q[7])} | {fmt_p(pa)} |")
    return {"p": p, "per": per, "adj": adj, "median": st.median(d), "ci": (lo, hi), "pairs": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", required=True, type=Path)
    ap.add_argument("--time", required=True, type=Path)
    ap.add_argument("--tradeoff", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    texdir = Path(str(args.out) + "_latex")
    texdir.mkdir(parents=True, exist_ok=True)
    bks = {r["instance"]: float(r["bks"]) for r in csv.DictReader(BKS_FILE.open())}
    md = [f"# Statistics of the final campaign\n",
          f"Generated by tools/stats_final.py from `{args.iters.name}`, `{args.time.name}` and "
          f"`{args.tradeoff.name}`. Gaps are relative to the published BKS ({BKS_FILE.name}).\n"]

    # ---- run accounting
    it_rows, tm_rows = load_checked(args.iters), load_checked(args.time)
    md.append("## Run accounting\n")
    for name, rows in (("equal iterations", it_rows), ("equal time", tm_rows)):
        md.append(f"- {name}: {len(rows)} runs, {sum(r['ok'] for r in rows)} feasible and accepted by the "
                  f"independent checker, {sum(not r['checked'] for r in rows)} rejected or unchecked.")

    # ---- E2 equal iterations
    g_it, t_it, insts, meths = bench(it_rows, bks, METHODS)
    g_tm, t_tm, insts_t, _ = bench(tm_rows, bks, ["ils", "ils-a"])
    md.append("\n## E2 benchmarks, equal iterations: all methods\n")
    md.append("| method | mean gap % | mean sd over seeds | runs within 0.5 % | instances with BKS reached | mean time s |")
    md.append("|---|---|---|---|---|---|")
    summ = {}
    for m in meths:
        gaps = [v for i in insts for v in g_it[(i, m)].values()]
        sds = [st.stdev(g_it[(i, m)].values()) if len(g_it[(i, m)]) > 1 else 0 for i in insts]
        reach = sum(min(g_it[(i, m)].values()) < 0.005 for i in insts)
        within = sum(v <= WITHIN for v in gaps)
        times = [v for i in insts for v in t_it[(i, m)].values()]
        summ[m] = (st.mean(gaps), st.mean(sds), within, len(gaps), reach, st.mean(times))
        md.append(f"| {LABEL[m]} | {summ[m][0]:.2f} | {summ[m][1]:.2f} | {within}/{len(gaps)} | {reach}/{len(insts)} | {summ[m][5]:.3f} |")

    # Friedman on per-instance mean gaps
    blocks = [[st.mean(g_it[(i, m)].values()) for m in meths] for i in insts]
    chi2, df, pf, rbar = friedman(blocks)
    md.append(f"\nFriedman test on the per-instance mean gaps ({len(insts)} instances, {len(meths)} methods): "
              f"chi2 = {chi2:.2f}, df = {df}, p = {fmt_p(pf)}. Mean ranks: "
              + ", ".join(f"{LABEL[m]} {r:.2f}" for m, r in zip(meths, rbar)) + ".\n")
    pairs = list(itertools.combinations(meths, 2))
    praw = [wilcoxon([b[meths.index(a)] for b in blocks], [b[meths.index(c)] for b in blocks])[2] for a, c in pairs]
    padj = holm(praw)
    md.append("| pair | Wilcoxon p (per-instance means, exact) | p (Holm) |")
    md.append("|---|---|---|")
    for (a, c), p, q in zip(pairs, praw, padj):
        md.append(f"| {LABEL[a]} vs {LABEL[c]} | {fmt_p(p)} | {fmt_p(q)} |")
    md.append(f"\nNote: with {len(insts)} instances, the smallest two-sided exact p-value of this test is "
              f"{2 / 2 ** len(insts):.4f}.")

    res_it = pair_test(g_it, insts, "ils", "ils-a", md, "Equal iterations")
    res_tm = pair_test(g_tm, insts_t, "ils", "ils-a", md, "Equal time")

    # ---- LaTeX: benchmark table per instance
    L = [r"\begin{tabular}{lr rrr rrr rr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Equal iterations (5,000)} & \multicolumn{3}{c}{Equal time} & \multicolumn{2}{c}{$p$ (Holm), ILS vs ILS-A} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"Instance & BKS & Greedy-LS & ILS & ILS-A & ILS & ILS-A & best ILS-A & iter. & time \\", r"\midrule"]
    per_it = {q[0]: pa for q, pa in zip(res_it["per"], res_it["adj"])}
    per_tm = {q[0]: pa for q, pa in zip(res_tm["per"], res_tm["adj"])}
    for i in insts:
        def mg(g, m):
            return g2(st.mean(g[(i, m)].values())) if (i, m) in g else "--"
        best = g2(min(g_tm[(i, 'ils-a')].values())) if (i, "ils-a") in g_tm else "--"
        L.append(f"{i} & {num(bks[i])} & {mg(g_it, 'greedy-ls')} & {mg(g_it, 'ils')} & {mg(g_it, 'ils-a')} & "
                 f"{mg(g_tm, 'ils')} & {mg(g_tm, 'ils-a')} & {best} & {tex_p(per_it.get(i, 1))} & {tex_p(per_tm.get(i, 1))} \\\\")
    L.append(r"\midrule")

    def avg(g, m, ins):
        return f"{st.mean(st.mean(g[(i, m)].values()) for i in ins):.2f}"
    L.append(f"Mean & & {avg(g_it, 'greedy-ls', insts)} & {avg(g_it, 'ils', insts)} & {avg(g_it, 'ils-a', insts)} & "
             f"{avg(g_tm, 'ils', insts_t)} & {avg(g_tm, 'ils-a', insts_t)} & & {tex_p(res_it['p'])}$^a$ & {tex_p(res_tm['p'])}$^a$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "tab_bench.tex").write_text("\n".join(L) + "\n")

    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Method & Mean gap (\%) & Mean s.d. & Runs within 0.5\% & BKS reached & Mean time (s) \\", r"\midrule"]
    for m in meths:
        s = summ[m]
        L.append(f"{LABEL[m]} & {s[0]:.2f} & {s[1]:.2f} & {s[2]}/{s[3]} & {s[4]}/{len(insts)} & {s[5]:.3f} \\\\")
    for m in ("ils", "ils-a"):
        gaps = [v for i in insts_t for v in g_tm[(i, m)].values()]
        sds = [st.stdev(g_tm[(i, m)].values()) for i in insts_t]
        reach = sum(min(g_tm[(i, m)].values()) < 0.005 for i in insts_t)
        tl = st.mean(v for i in insts_t for v in t_tm[(i, m)].values())
        L.append(f"{LABEL[m]} (equal time) & {st.mean(gaps):.2f} & {st.mean(sds):.2f} & "
                 f"{sum(v <= WITHIN for v in gaps)}/{len(gaps)} & {reach}/{len(insts_t)} & {tl:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "tab_methods.tex").write_text("\n".join(L) + "\n")
    (texdir / "stats_macros.tex").write_text("\n".join([
        f"\\newcommand{{\\FriedmanChi}}{{{chi2:.2f}}}",
        f"\\newcommand{{\\FriedmanP}}{{{tex_p(pf)}}}",
        f"\\newcommand{{\\NInst}}{{{len(insts)}}}",
        f"\\newcommand{{\\PairsIt}}{{{res_it['pairs']}}}",
        f"\\newcommand{{\\PairsTm}}{{{res_tm['pairs']}}}",
        f"\\newcommand{{\\WilcoxItP}}{{{tex_p(res_it['p'])}}}",
        f"\\newcommand{{\\WilcoxTmP}}{{{tex_p(res_tm['p'])}}}",
        f"\\newcommand{{\\MedDiffIt}}{{{res_it['median']:.3f}}}",
        f"\\newcommand{{\\MedDiffItCI}}{{[{res_it['ci'][0]:.3f}, {res_it['ci'][1]:.3f}]}}",
        f"\\newcommand{{\\MedDiffTm}}{{{res_tm['median']:.3f}}}",
        f"\\newcommand{{\\MedDiffTmCI}}{{[{res_tm['ci'][0]:.3f}, {res_tm['ci'][1]:.3f}]}}",
        f"\\newcommand{{\\SigInstIt}}{{{sum(p < 0.05 for p in res_it['adj'])}}}",
        f"\\newcommand{{\\SigInstTm}}{{{sum(p < 0.05 for p in res_tm['adj'])}}}",
    ]) + "\n")

    # ---- casa_167 (equal iterations)
    md.append("\n## casa_167, equal iterations\n")
    md.append("| method | objective | ok/runs | mean objective | sd | best | mean km | mean CO2 kg | vehicles | mean time s |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    casa = defaultdict(list)
    allc = defaultdict(int)
    for r in it_rows:
        if r["instance"].startswith("casa"):
            allc[(r["method"], r["objective"])] += 1
            if r["ok"]:
                casa[(r["method"], r["objective"])].append(r)
    L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Objective & Method & Mean & s.d. & Best & Vehicles & Mean time (s) \\", r"\midrule"]
    for obj in ("cost", "distance"):
        for m in METHODS:
            rs = casa.get((m, obj), [])
            if not rs:
                continue
            v = [float(r["objective_value"]) for r in rs]
            veh = sorted(int(r["vehicles_used"]) for r in rs)
            km = st.mean(float(r["total_distance"]) for r in rs)
            co2 = [float(r["total_co2"]) for r in rs if r.get("total_co2")]
            tm = st.mean(float(r["elapsed_s"]) for r in rs)
            vr = f"{veh[0]}" if veh[0] == veh[-1] else f"{veh[0]}--{veh[-1]}"
            md.append(f"| {LABEL[m]} | {obj} | {len(rs)}/{allc[(m, obj)]} | {st.mean(v):.2f} | {st.stdev(v):.2f} | "
                      f"{min(v):.2f} | {km:.1f} | {st.mean(co2) if co2 else float('nan'):.1f} | {vr} | {tm:.2f} |")
            unit = "MAD" if obj == "cost" else "km"
            L.append(f"{obj.capitalize()} ({unit}) & {LABEL[m]} & {num(st.mean(v), 1)} & {num(st.stdev(v), 1)} & "
                     f"{num(min(v), 1)} & {vr} & {tm:.2f} \\\\")
        if obj == "cost":
            L.append(r"\midrule")
    for obj in ("cost", "distance"):
        a = {int(r["seed"]): float(r["objective_value"]) for r in casa.get(("ils", obj), [])}
        b = {int(r["seed"]): float(r["objective_value"]) for r in casa.get(("ils-a", obj), [])}
        s = sorted(set(a) & set(b))
        if s:
            n, w, p = wilcoxon([a[k] for k in s], [b[k] for k in s])
            md.append(f"\nILS vs ILS-A on casa_167 ({obj}): {len(s)} pairs, two-sided Wilcoxon p = {fmt_p(p)}; "
                      f"ILS-A better on {sum(b[k] < a[k] - 1e-9 for k in s)} seeds.")
            with (texdir / "stats_macros.tex").open("a") as f:
                f.write(f"\\newcommand{{\\CasaP{obj.capitalize()}}}{{{tex_p(p)}}}\n")
    L += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "tab_casa.tex").write_text("\n".join(L) + "\n")

    # ---- E3/E4 trade-off
    tr = list(csv.DictReader((args.tradeoff / "runs.csv").open()))
    ok = [r for r in tr if r["status"] == "feasible" and r["checker_feasible"] == "True" and not r["checker_issues"]]
    md.append("\n## E3/E4 cost-CO2 trade-off\n")
    md.append(f"- {len(tr)} runs, {len(ok)} feasible and accepted by the independent checker; statuses of the others: "
              + ", ".join(f"{s} {n}" for s, n in sorted(
                  {(s, sum(r['status'] == s for r in tr if r not in ok)) for s in {r['status'] for r in tr if r not in ok}})) + ".")
    by = defaultdict(list)
    for r in ok:
        by[(r["scenario"], r["phase"], r["alpha_req"])].append(r)

    def m_(rs, k):
        return st.mean(float(r[k]) for r in rs)

    def sd_(rs, k):
        return st.stdev(float(r[k]) for r in rs) if len(rs) > 1 else 0.0

    scen = list(dict.fromkeys(r["scenario"] for r in tr))
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Scenario & Plan & Cost (MAD) & CO$_2$ (kg) & Refrig. share & Distance (km) & Vehicles & Runs \\", r"\midrule"]
    labels = {"d480_full": "480 min, full fleet", "d480_minus_small": "480 min, $-1$ small",
              "d480_minus_medium": "480 min, $-1$ medium", "d480_minus_large": "480 min, $-1$ large",
              "d360_full": "360 min, full fleet"}
    md.append("| scenario | plan | runs ok | cost | CO2 | refrig share | km | vehicles |")
    md.append("|---|---|---|---|---|---|---|---|")
    for sc in scen:
        first = True
        for ph, nm in (("min_cost", "Min.\\ cost"), ("min_co2", "Min.\\ CO$_2$")):
            rs = by.get((sc, ph, ""), [])
            alln = sum(r["scenario"] == sc and r["phase"] == ph for r in tr)
            lab = labels.get(sc, sc) if first else ""
            first = False
            if not rs:
                stt = {r["status"] for r in tr if r["scenario"] == sc and r["phase"] == ph}
                L.append(f"{lab} & {nm} & \\multicolumn{{5}}{{c}}{{{', '.join(sorted(stt)).replace('_', ' ')}}} & 0/{alln} \\\\")
                md.append(f"| {sc} | {ph} | 0/{alln} | {', '.join(sorted(stt))} | | | | |")
                continue
            sh = st.mean(float(r["co2_refrig"]) / float(r["total_co2"]) for r in rs)
            L.append(f"{lab} & {nm} & {num(m_(rs, 'total_cost'), 0)} $\\pm$ {num(sd_(rs, 'total_cost'), 0)} & "
                     f"{num(m_(rs, 'total_co2'), 1)} $\\pm$ {num(sd_(rs, 'total_co2'), 1)} & {100 * sh:.1f}\\% & "
                     f"{num(m_(rs, 'total_distance'), 1)} & {m_(rs, 'vehicles_used'):.2f} & {len(rs)}/{alln} \\\\")
            md.append(f"| {sc} | {ph} | {len(rs)}/{alln} | {m_(rs, 'total_cost'):.1f} ± {sd_(rs, 'total_cost'):.1f} | "
                      f"{m_(rs, 'total_co2'):.1f} ± {sd_(rs, 'total_co2'):.1f} | {100 * sh:.1f} % | "
                      f"{m_(rs, 'total_distance'):.1f} | {m_(rs, 'vehicles_used'):.2f} |")
    L += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "tab_scenarios.tex").write_text("\n".join(L) + "\n")

    # relative changes vs d480_full (min-cost plans), paired by seed
    md.append("\nChanges of the minimum-cost plans relative to d480_full (paired by seed, means of the relative differences):\n")
    base = {r["seed"]: r for r in by.get(("d480_full", "min_cost", ""), [])}
    macros = []
    for sc in scen:
        if sc == "d480_full":
            continue
        cur = {r["seed"]: r for r in by.get((sc, "min_cost", ""), [])}
        s = sorted(set(base) & set(cur), key=int)
        if not s:
            continue
        for k, nm in (("total_cost", "Cost"), ("total_co2", "COtwo"), ("total_distance", "Km")):
            rel = [100 * (float(cur[x][k]) - float(base[x][k])) / float(base[x][k]) for x in s]
            p = wilcoxon([float(cur[x][k]) for x in s], [float(base[x][k]) for x in s])[2]
            md.append(f"- {sc}, {k}: {st.mean(rel):+.2f} % (Wilcoxon p = {fmt_p(p)}, {len(s)} seeds)")
            tag = {"d480_minus_small": "MinusSmall", "d480_minus_medium": "MinusMedium",
                   "d480_minus_large": "MinusLarge", "d360_full": "ShortDuration"}.get(sc, "Other")
            macros.append(f"\\newcommand{{\\Rel{tag}{nm}}}{{{st.mean(rel):+.1f}}}")
    # min-cost vs min-co2 in d480_full
    a = by.get(("d480_full", "min_cost", ""), [])
    b = by.get(("d480_full", "min_co2", ""), [])
    if a and b:
        dc = 100 * (m_(b, "total_cost") - m_(a, "total_cost")) / m_(a, "total_cost")
        de = 100 * (m_(b, "total_co2") - m_(a, "total_co2")) / m_(a, "total_co2")
        md.append(f"\nd480_full: the minimum-CO2 plans cost {dc:+.2f} % and emit {de:+.2f} % relative to the minimum-cost plans (means).")
        macros += [f"\\newcommand{{\\TradeCost}}{{{dc:+.1f}}}", f"\\newcommand{{\\TradeCOtwo}}{{{de:+.1f}}}"]
        sh = st.mean(float(r["co2_refrig"]) / float(r["total_co2"]) for r in a + b)
        macros.append(f"\\newcommand{{\\RefrigShare}}{{{100 * sh:.0f}}}")

    # alpha grid, d480_full
    L = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
         r"$\alpha$ & Cost (MAD) & CO$_2$ (kg) & Traction & Refrigeration & Distance (km) & Vehicles \\", r"\midrule"]
    grid = sorted({r["alpha_req"] for r in tr if r["phase"] == "grid" and r["scenario"] == "d480_full"}, key=float)
    for al in grid:
        rs = by.get(("d480_full", "grid", al), [])
        if rs:
            L.append(f"{float(al):.1f} & {num(m_(rs, 'total_cost'), 0)} $\\pm$ {num(sd_(rs, 'total_cost'), 0)} & "
                     f"{num(m_(rs, 'total_co2'), 1)} $\\pm$ {num(sd_(rs, 'total_co2'), 1)} & {num(m_(rs, 'co2_traction'), 1)} & "
                     f"{num(m_(rs, 'co2_refrig'), 1)} & {num(m_(rs, 'total_distance'), 1)} & {m_(rs, 'vehicles_used'):.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "tab_alpha.tex").write_text("\n".join(L) + "\n")
    # alpha monotonicity check (spearman-like count of inversions of mean cost)
    means = [m_(by[("d480_full", "grid", al)], "total_cost") for al in grid if by.get(("d480_full", "grid", al))]
    inv = sum(means[i + 1] > means[i] + 1e-9 for i in range(len(means) - 1))
    md.append(f"\nd480_full alpha grid: the mean cost increases between {inv} of {len(means) - 1} consecutive alpha "
              f"values although it should not increase with alpha (seed noise).")

    # Pareto set, d480_full, with marginal abatement cost
    par = [r for r in csv.DictReader((args.tradeoff / "pareto.csv").open()) if r["scenario"] == "d480_full"]
    par.sort(key=lambda r: float(r["total_cost"]))
    L = [r"\begin{tabular}{rrr}", r"\toprule",
         r"Cost (MAD) & CO$_2$ (kg) & $\Delta$cost / $\Delta$CO$_2$ (MAD/kg) \\", r"\midrule"]
    md.append("\nNon-dominated plans, d480_full:\n")
    prev = None
    for r in par:
        c, e = float(r["total_cost"]), float(r["total_co2"])
        mac = f"{(c - prev[0]) / (prev[1] - e):.1f}" if prev and prev[1] > e else "--"
        L.append(f"{num(c, 0)} & {num(e, 1)} & {mac} \\\\")
        md.append(f"- {c:.1f} MAD, {e:.1f} kg, marginal cost {mac} MAD/kg")
        prev = (c, e)
    L += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "tab_pareto.tex").write_text("\n".join(L) + "\n")
    with (texdir / "stats_macros.tex").open("a") as f:
        f.write("\n".join(macros) + "\n")

    Path(str(args.out) + "_stats.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
