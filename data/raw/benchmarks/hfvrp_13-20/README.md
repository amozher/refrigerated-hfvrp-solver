# HFVRP benchmark instances 13–20 (limited heterogeneous fleet)

Instances 13–20 of the HFVRP literature, derived from Golden et al. (1984) in the limited-fleet
version used by Taillard (1999). The eight `.txt` files are unchanged.

- Format (see the comment lines at the top of each file): line 6 = number of customers, number of
  vehicle types, route range, service time, lower bound, best-known solution; then one line per
  type (number of vehicles, capacity, fixed cost, cost per distance unit); depot coordinates; then
  X, Y and demand of each customer.
- In all eight files the fixed cost is 0, there is no route-length limit and no service time.
  Objective = sum over routes of (variable cost of the vehicle type × Euclidean distance), with real
  (unrounded) distances.
- `bks_published.csv` gives the best-known solutions reported by Máximo, Cordeau and Nascimento,
  arXiv:2111.12821, Table 7. The value written in `HVRP13.txt` (1518.05) is older than the published
  1517.84; the tools use `bks_published.csv`.
