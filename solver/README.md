# vrp_laitier — Rust solver V1

Heterogeneous, limited-fleet vehicle routing for one depot and one day: one route per vehicle,
unsplit deliveries, different capacities, return to the depot, service time per customer and a
maximum route duration. No time windows, no thermal model.

## Method
1. **Regret-2 insertion** (`construct.rs`). The first attempt is deterministic; if it fails,
   up to `--attempts` (default 100) randomised attempts follow (shuffled order, noisy insertion costs).
2. **Local search** (`ls.rs`), first improvement: Shift (relocate, intra/inter route, also to an
   unused vehicle), Swap, 2-opt, 2-opt* (tail exchange) and vehicle exchange.
3. **Iterated ruin-and-recreate** (`ils.rs`): remove 5–25 customers (random or related), reinsert
   with noisy regret insertion, local search, record-to-record acceptance (1% threshold decreasing to 0).

4. **ILS-A** (`adaptive.rs`): step 3 with two mechanisms taken from AILS for the HFVRP
   (Máximo, Cordeau & Nascimento, arXiv:2111.12821): an adaptive perturbation degree per removal
   heuristic (concentric, random, sequence; target edge distance d_β = 15, update every γ = 20 uses)
   and the acceptance threshold b = f_min + η (f_avg − f_min) with η = 0.2 over λ = 100 local optima.
   Differences from AILS: regret-2 reinsertion; no feasibility phase (a failed recreation is retried
   once without noise, then discarded and ω_H × 0.9); d_β and ω capped at n/2 (only matters for n < 30);
   granular neighbourhoods optional (`--granular 20`); iteration/time budget. It is therefore called ILS-A, never AILS or AILS-II.

Methods available: `greedy` (step 1), `greedy-ls` (1+2), `ils` (1+2+3), `ils-a` (1+2+4).

## Statuses
- `feasible`: complete plan, re-checked by the validator.
- `no_plan_found`: the heuristic failed within its budget. This proves nothing.
- `proven_infeasible`: a necessary condition fails (total demand > fleet capacity, or a customer
  cannot be served even alone by any vehicle). The reason is printed.

## Build and test
Linux / macOS:
```bash
cd solver
cargo build --release
cargo test --release
```
Windows PowerShell:
```powershell
cd solver
cargo build --release
cargo test --release
```

## Commands
Linux (`./target/release/vrp`) or PowerShell (`.\target\release\vrp.exe`), from `solver/`:
```bash
# instance summary and necessary conditions
vrp info  --format csv   --input ../data/processed/demo_40
vrp info  --format hfvrp --input ../data/raw/benchmarks/hfvrp_13-20/HVRP13.txt

# solve with an explicit seed and budget; export the plan, the routes and one metrics row
vrp solve --format csv --input ../data/processed/demo_40 --method ils --seed 1 --iters 2000 \
          --objective cost --out-plan plan.json --out-routes routes.csv --metrics metrics.csv

# validate any plan (solver output or a manual plan written in the same JSON format)
vrp validate --format csv --input ../data/processed/demo_40 --plan plan.json

# how often a single construction attempt fails
vrp construct-stats --format hfvrp --input ../data/raw/benchmarks/hfvrp_13-20/HVRP13.txt --trials 200
```
In PowerShell, replace the trailing `\` by a backtick `` ` `` or write the command on one line.

Options: `--iters N` (deterministic budget), `--time-limit SEC` (wall clock; not reproducible),
`--objective cost|distance|co2|weighted`, `--attempts N`, `--granular K` (restrict Shift, Swap and 2-opt* to moves
creating an arc towards one of the K nearest customers; 0 = full neighbourhoods, default), `--service-min X`, `--max-duration X`, `--no-max-duration`,
`--vehicles FILE` (csv format: fleet file replacing `vehicles.csv`, e.g. a fleet scenario).

## Cost and CO2 model
- cost of a route = fixed cost + cost per km × distance;
- CO2 (kg) = traction (kg/km × distance) + refrigeration (kg/h × route duration in hours, travel and
  service included, + kg per stop × stops + kg per start, one start per route). The factors are the
  optional columns `emission_kg_co2_per_km`, `refrig_kg_co2_per_hour`, `refrig_kg_co2_per_stop`,
  `refrig_kg_co2_per_start` of `vehicles.csv` (0 when absent; always 0 for `hfvrp`).
- `--objective weighted --alpha A --cost-bounds CMIN,CMAX --co2-bounds EMIN,EMAX` minimises
  A·(C−Cmin)/(Cmax−Cmin) + (1−A)·(E−Emin)/(Emax−Emin), solved in the equivalent linear form.
  The metrics row gives `total_co2`, `co2_traction`, `co2_refrig`, `alpha`, the bounds and
  `normalised_objective`. `tools/run_tradeoff.py` builds the bounds (payoff table), runs the alpha
  grid and the duration and fleet scenarios, and checks every plan with `tools/check_plan.py`.

Exit codes: 0 feasible, 1 usage or data error, 2 no plan found, 3 internal validation failure,
4 proven infeasible, 5 plan rejected by `validate`.

## Plan format (JSON, external IDs)
```json
{ "instance": "demo_40",
  "routes": [ { "vehicle_id": "V05", "stops": ["N012", "N007", "N031"] } ] }
```
Stops use the `source_id` of the nodes; the depot is never listed. A plan built by hand can be
written in this format and checked with `vrp validate`.

## Input formats
- `csv` (folder): `nodes.csv`, `arcs.csv`, `vehicles.csv`, optional `scenario.json`; see
  `data/processed/demo_40/` and `tools/make_demo.py`. Missing arcs are allowed and are never used.
- `hfvrp` (file): classic HFVRP text format. Real (unrounded) Euclidean distances; travel time = distance.
