# Evening log

One entry per evening session on branch `evening-work`.

## Sun 6 Dec 2026 — evening 1/7: H1 gap analysis

**Done**
- `experiments/h1_gap.py`: for every EC4.5 configuration, finds the cheapest exact tree (Optimal-J or Optimal (errors), depth ≤ 4) with equal-or-better training accuracy, and reports gap = EC4.5 training expected cost / that tree's, next to ln(n_train). Also the test-cost ratio, and the λ chosen by the validation rule.
- Outputs: `results/h1_gap.csv` (540 rows = 6 datasets × 2 costs × 5 seeds × 9 λ), `results/h1_gap_summary.csv`, `figures/h1_gap.png`.
- REPORT.md: new section "H1: RIR's measured approximation gap" (before §6), with the table and the interpretation.
- `tests/test_h1_gap.py`: 9 tests (reference selection, caps, failed fits, ratios, selection flag, the capped runner on synthetic data, the plot). Full suite: 199 passed + 9 skipped before (oracle tests, no env vars), 208 passed + 9 skipped after.

**Key numbers (selected λ, training cost)**
- Gap defined on 21 of 60 seeds: bank 10/10, default 9/10, breast-w 2/10, tic-tac-toe / spambase / letter 0/10 (no depth-≤4 tree reaches EC4.5's training accuracy).
- Bank + default: gap 1.3–14.7×, median 5.7×; ln n ≈ 10. One seed above ln n (bank, random, seed 1: 14.7).
- breast-w: 1.15 (unit, seed 4) and 0.75 (random, seed 0; below 1 because the exact grid lacks a cheap tree of that accuracy).
- Reading: the gap mostly prices EC4.5's class identification (depth 11–24 trees) that buys no accuracy on the near-majority datasets. ZG's bound is against the pure-leaf optimum, so this is not a violation. All gaps are lower bounds (finite grid, depth ≤ 4).

**Left open**
- **Depth-capped EC4.5 (max_depth 2/3/4) was not run**: OpenML is blocked from the cloud session (proxy 403), and `data_cache/` is not in the repo. The code is ready: `python experiments/h1_gap.py --run-capped` on a machine with the data (breast-w, bank, default; 3 caps × 9 λ × 2 costs × 5 seeds, greedy only, should take minutes). It writes `results/raw/ec45_capped/` and the CSV, figure and summary pick it up; the REPORT table and text then need updating with the cap 2/3/4 rows.
- A tighter reference (true min cost subject to accuracy ≥ a, e.g. a finer β sweep or a constrained solve) would turn the lower bounds into exact gaps.
- REPORT §1/§3/§7 still say "208 tests"; the suite now has 217 (208 + 9 new).
