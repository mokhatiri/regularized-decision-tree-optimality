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

## Mon 7 Dec 2026 — evening 2/7: cost-sensitive model selection

**Done**
- `experiments/selection.py`: re-selects every method, per seed, from the existing candidate configurations (`results/all_configs.csv`, nothing refitted) under four extra rules, identical for all methods: (a) min validation error + β·expected cost for β ∈ {0.001, 0.01}; (b) max validation AUC s.t. validation cost ≤ k tests' worth (k ∈ {2, 4}; 5.5·k for random costs), falling back to the cheapest config and flagging it when nothing fits. The main `acc` rule is included for reference.
- Outputs: `results/summary_selection_{acc,J_beta0.001,J_beta0.01,auc_budget2,auc_budget4}.md`, `results/selection_comparison.md` (bank + default, all rules side by side), `results/summary_selection.csv`, `results/selected_selection.csv`.
- REPORT.md: new section "Cost-sensitive model selection" (before §6); §5 caveat, §6 item 4, §7 and the test counts updated.
- `tests/test_selection.py`: 7 tests. Suite: 208 passed + 9 skipped before, 215 passed + 9 skipped after.

**Key numbers (test set, mean of 5 seeds)**
- bank unit, Optimal-J AUC: 0.585 (`acc`) → 0.741 (J β=0.001, cost 2.83) → 0.793 (AUC, 4-test budget, cost 2.90). EC4.5 0.87–0.90 at cost 8–9.5. At the same 4-test budget C4.5 reaches 0.857 and the hybrid 0.823.
- bank random, Optimal-J AUC 0.620 → 0.711 (J 0.001) / 0.758 (budget 4); with J β=0.01 it picks the single leaf (cost 0, AUC 0.5).
- default: AUC 0.66–0.73 for everyone under nearly every rule; little changes.
- Our methods are cheapest in 11–12 of 12 settings under every rule but `auc_budget2` (9/12); Optimal-J / EC4.5 median cost ratio 0.30–0.42 under every rule.
- Reading: the low AUC was mostly the selection rule, but error-optimal leaves do not rank well, so a depth-capped greedy tree beats Optimal-J on AUC at equal budget on bank.

**Left open**
- EC4.5 has no candidate under the budget on bank/default (λ alone cannot make it shallow): add depth-capped EC4.5 once `python experiments/h1_gap.py --run-capped` is run locally, then re-run `python experiments/selection.py`.
- No figures for the selection rules (tables only).
- A ranking-aware leaf objective for the imbalanced datasets is a possible follow-up (REPORT §6 item 4).

## Tue 8 Dec 2026 — evening 3/7: Numba depth-2 solver (REPORT §6 item 1)

**Done**
- Profiled `OptimalTree` on bank-sized data (depth 4, β = 0.003, 29 s): `depth2.pair_counts` 61%, per-node `C[rows].sum` / cheap-bound bookkeeping ~15%, `solve_depth2` ~10%, the rest Python recursion.
- `costtree/_numba_kernels.py`: sparse pair counting (each merged row adds to the pairs of its active features only), fused (f, g) minimisation with the numpy path's exact tie-breaking, plus small kernels for per-node class counts and the irreducible-error sum. `depth2.SparseRows`, `solve_depth2(..., use_numba)`, `OptimalTree(use_numba=None)`: default = Numba if installed; `use_numba=False` or `COSTTREE_NUMBA=0` = pure numpy path. `numba>=0.61` added to requirements.txt (optional).
- `tests/test_numba.py` (193 tests): same J, same tree, same search stats as numpy on the 150 brute-force oracle instances × every solver variant, 40 larger random datasets (depth ≤ 4, 2–3 classes), kernel-level checks on 200 random count tables, the fallback flag, and the benchmark script. Suite: 215 passed + 9 skipped before, 408 passed + 9 skipped after.
- `experiments/speedup.py` → `results/speedup.csv`; REPORT §4.5 "Numba backend" paragraph + table, §6 item 1, test counts in §1/§3/§7.

**Key numbers** (synthetic stand-ins with the real training-split shape; 4-core Linux cloud box)
- breast-w (489 × 45): depth 3 0.026 → 0.009 s (2.7×), depth 4 0.76 → 0.26 s (2.9×).
- bank (31,647 × 76): depth 3 0.78 → 0.29 s (2.7×), depth 4 31.6 → 7.0 s (**4.5×**).
- Numba compile: 2.5 s first time, ~0.1 s from cache afterwards.

**Left open**
- **Times are on synthetic data, not the real datasets**: OpenML (and GitHub raw) are blocked from the cloud session. On a machine with `data_cache/`: `pip install numba` then `python experiments/speedup.py` adds `data = real` rows to `results/speedup.csv`; update the REPORT §4.5 table with them.
- The Python recursion (`solve`, `_general`, `lower_bound`, cache keys from `rows.tobytes()`) is now most of the remaining time; porting it is the next speed step (depth 5, spambase depth 4).
- Numba was not tested on Windows / Python 3.12 here; if it fails to install there, the numpy path is used automatically and nothing else changes.

## Wed 9 Dec 2026 — evening 4/7: depth-5 exact trees

**Done**
- **No real depth-5 results**: OpenML is still blocked from the cloud session (proxy 403 on api.openml.org / openml.org), and `data_cache/` is not in the repo. Everything below is ready to run on Mohammed's PC; no `results/depth5.csv` was produced here.
- `experiments/depth5.py`: Optimal-J at depth 5 on breast-w (6 β × 2 m, α = 0), bank and default (β = 0.003 first, then 0.0003, m = 1), both costs, 5 seeds. 900 s limit per fit, 900 s budget per (dataset, costs, seed), 4 workers: worst case ≈ 75 min + a few min for breast-w. Timeouts / skipped fits are written as such. Outputs `results/raw/optimal_cost_d5/`, `results/depth5.csv`, `results/depth5_summary.csv` (Optimal-J selected from d ≤ 4 vs d ≤ 5 grids, EC4.5, best training accuracy, timeouts). `--calibrate` times synthetic stand-ins → `results/depth5_calibration.csv`.
- `experiments/h1_gap.py`: adds depth-5 fits to the reference pool when present; writes `results/h1_gap_d4_vs_d5.csv` (gap with d ≤ 4 vs d ≤ 5 pool). Without depth-5 files its outputs are unchanged (checked: `results/h1_gap*.csv` identical).
- **Solver memory fix** (`costtree/optimal.py`): cache keys are now 128-bit BLAKE2b digests of the row set instead of raw bytes. A depth-5 fit on default-sized data went past 8 GB before; now it peaks at 2.0 GB. Same J, tree and search stats (new test). `tests/test_bounds.py` cache-validity test uses raw keys via `_Solver.hash_keys = False`.
- `tests/test_depth5.py`: 7 tests. Suite: 408 passed + 9 skipped before, 415 passed + 9 skipped after.
- REPORT.md: depth-5 note in §4.2, H1 section bullet, §6 item 1, §7 commands, test counts.

**Key numbers** (synthetic stand-ins, β = 0.003, unit costs, 4-core Linux, Numba)
- breast-w: depth 4 0.24 s → depth 5 4.5 s; bank: 7.5 s → 219 s (326k search nodes, 0.75 GB); default: 18 s → 838 s (1.2M nodes, 2.0 GB).
- From the existing main table, depth 5 can only change accuracy on breast-w among these three datasets (bank/default Optimal-J already matches EC4.5); the real depth ceiling (tic-tac-toe, spambase, letter) is not in this run.

**Left open**
- **Mohammed to run locally**: `pip install numba` then `python experiments/depth5.py` (≈75 min; `--jobs 3` if memory is tight), then `python experiments/h1_gap.py`. Then fill in REPORT §4.2 "Depth 5" and the H1 bullet with `results/depth5_summary.csv` and `results/h1_gap_d4_vs_d5.csv`.
- Default at β = 0.0003 will mostly be skipped by the budget; tic-tac-toe and letter at depth 5 (where the accuracy gap actually is) are not covered.
- Still pending from earlier evenings: `h1_gap.py --run-capped`, `speedup.py` real rows, `selection.py` rerun.

## Thu 10 Dec 2026 — local runs on Mohammed's laptop (real data)

**Done** (8-core Windows laptop, fresh clone, venv with Python 3.14.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, numba 0.68.1; the pinned 3.12 versions were not installed, Python 3.12 is not on this machine)
- `python experiments/speedup.py` → `data = real` rows in `results/speedup.csv`, REPORT §4.5 real-data table. Same J and tree on every row.
- `python experiments/h1_gap.py --run-capped` → `results/raw/ec45_capped/`, capped rows in `results/h1_gap*.csv`, REPORT H1 bullet.
- `python experiments/depth5.py --jobs 3` (only ~1 GB of RAM free) → `results/raw/optimal_cost_d5/`, `results/depth5.csv`, `results/depth5_summary.csv`; 30/30 tasks, 105 min. REPORT §4.2 depth-5 table.
- `python experiments/h1_gap.py` again with the depth-5 pool → `results/h1_gap_d4_vs_d5.csv`, REPORT H1 table + bullets.
- `python experiments/selection.py` re-run: outputs identical apart from last-digit float noise (not committed). It does not read the capped EC4.5 fits.

**Key numbers**
- Numba speed-up on real data: breast-w d3 2.7×, d4 3.6×; bank d3 1.8×, d4 3.1× (75.8 → 24.5 s).
- Depth 5: breast-w 120/120 fits ok (median 3–8 s); selected Optimal-J unit 92.9 → 93.3% acc at cost 1.69 → 2.86, random 91.4 → 90.7% at 2.92 → 4.10 (EC4.5: 94.0 / 93.4). Bank β = 0.003 ok (528–772 s), all β = 0.0003 timed out. Default: unit 0 fits ok (5 timeouts, 5 skipped), random 2 ok / 5 timeouts / 3 skipped. On bank/default no depth-5 tree was selected.
- H1, uncapped, d ≤ 5 pool: bank+default headline unchanged (19/20 seeds, median 5.7×, 1.3–14.7×); breast-w gap now defined on 10/10 seeds, 0.74–1.50×.
- H1, capped EC4.5 (d = 2/3/4): median 1.87×, range 0.80–3.96× on 81/90 selected rows; 9 rows (bank/default random costs) are infinite because the capped tree is no better than the majority class.

**Left open**
- Add the capped EC4.5 fits as candidates in `selection.py` (needs a code change), then re-run it.
- Depth 5 on default (and bank at β = 0.0003) needs the search itself out of Python, or a longer budget.

## Thu 10 Dec 2026 — evening 5/7: attribute-level costs (REPORT §2.1 caveat, §6 item 3)

**Done**
- Option `attributes=` (attribute id per binary test) on `OptimalTree.fit`, `GreedyTree.fit`, `Objective`: a path pays each original attribute once. Costs must be equal within an attribute (checked). `attributes=None` is the old per-test model, unchanged (same cache keys, same trees; the 415 earlier tests pass untouched).
- Exact solver (`costtree/optimal.py`): subproblem state (rows, d, P), P = paid attributes as a bitmask reduced to attributes with ≥ 2 tests. P is in the cache key (appended only when non-empty) and in the similarity-bound store. The cheap bound uses c_min = 0 when P ≠ ∅. The depth-2 solver takes an F × F child-cost matrix (`depth2.solve_depth2(..., paid)`; attribute case is numpy-only, the Numba kernel still serves per-test costs).
- Evaluator / pruning (`objective.py`), `tree.path_costs(..., attributes)`, `TreeModel.expected_cost` charge distinct attributes per path. Greedy cost term is the path-dependent cost; free tests (cost 0) are taken first by numerator.
- `costtree/data.py`: `attribute_index(feature_names)` (from the Binarizer's names) and `make_attribute_costs`.
- `notes/derivation.md` §7: decomposition with a paid set, recursion, why (rows, d) alone is unsound, the P-reduction, bounds, greedy, what is not covered.
- `tests/test_attribute_costs.py` (450 tests): brute force on 150 tiny instances × 6 solver variants × both backends (`tests/bruteforce.py` now counts attributes once per path, directly); 200 "duplicated bin" instances where the same rows meet different paid sets (dropping P from the key fails 14 of them, checked by mutation); singleton attributes = per-test trees; larger instances, all variants agree and J ≤ per-test J; evaluator, prune, greedy, helpers, the experiment script. Suite: 415 passed + 9 skipped before, 865 passed + 9 skipped after.
- `experiments/attr_costs.py`: breast-w and bank, depth 3, random attribute costs, 5 seeds; per-test vs attribute Optimal-J (BETAS × m) and EC4.5 (λ ∈ {100, 10, 1, 0}), every tree scored under both accountings. REPORT: new "Attribute-level costs" section before §6, §2.1, §3, §6 item 3, §7, test counts.

**Key numbers** (synthetic stand-ins only, OpenML still 403 on 10 Dec)
- Same (β, m): the attribute optimum differs from the per-test one in 24/60 configs on breast-w and 6/60 on bank; attribute-level J gain mean 0.95% / 0.14%, max 12.3% / 2.8%. When they differ it mostly buys accuracy with free bins (breast-w s3 β = 0.03: 85.1% vs 79.0% train acc).
- Per-test accounting overstates the true (attribute) cost: Optimal-J trees 1.17–1.18×, EC4.5 1.32–1.48×.
- Fit time unchanged in practice (bank depth 3: 0.16 vs 0.19 s).

**Left open**
- **Mohammed to run locally**: `python experiments/attr_costs.py` (a few minutes; needs `data_cache/`), then replace the synthetic table in REPORT "Attribute-level costs" with `results/attr_costs_summary.csv` / `results/attr_costs_paired.csv`.
- Hybrid with attribute costs (raises NotImplementedError); Numba kernel for the attribute depth-2 case; tighter P reduction (drop attributes constant on D) and a tighter cheap bound.
- Attribute index is parsed from feature names (`col=value`, `col in [a,b)`); a column name containing "=" would be split wrongly. Not checked against the real feature names (no data here): worth a glance at `attribute_index(split.feature_names)` on bank before trusting the run.

## Fri 11 Dec 2026 — evening 6/7: real test costs (REPORT §6 item 6)

**Done**
- `costtree/data.py`: three UCI medical datasets with Turney's (1995, JAIR 2, Appendix A) published test prices: heart-cleveland (OpenML 49), hepatitis (55), pima-diabetes (37). `TURNEY_COSTS` (standalone CAD prices, group discounts ignored), `real_attribute_costs` (cents, one price per column, unknown column = KeyError), `attribute_names`, and `load_split(..., cost_setting="real")`, which also sets `Split.attributes`. Prices checked against the paper's appendix text (the UCI `.cost` files themselves were not readable from here).
- Thursday's attribute-level mode is used (evening-log says it works; 865 tests). Optimal-J and EC4.5 optimise attribute-level cost; the hybrid has no attribute mode, so it is fitted per-test and scored attribute-level (said in the REPORT).
- `experiments/real_costs.py`: CART, EC4.5 (uncapped + capped 2/3/4), Optimal (errors), Optimal-J (d ≤ 4, 7 β per dollar × α × m), hybrid, 5 seeds; H1 gap via `h1_gap.gap_rows`. `--synthetic` builds schema-matched stand-ins (same columns, types, sizes, class balance).
- `tests/test_real_costs.py` (12 tests). Suite: 865 passed + 9 skipped before, 877 passed + 9 skipped after.
- REPORT: new section "Real test costs" before §6, §6 item 6, §7 command, test counts. `results/real_costs_synthetic*.csv` committed.

**Key numbers** (synthetic stand-ins only: OpenML and archive.ics.uci.edu both 403 from the cloud on 11 Dec)
- Heart stand-in: Optimal-J 75.4% at $111 per patient vs CART 76.1% / $193 and Optimal (errors) 76.7% / $206; EC4.5 60.0% / $6.7.
- H1, capped EC4.5, selected λ, median: heart 1.27 / 1.16 / 1.98 (d = 2/3/4), hepatitis ∞ / 1.43 / 1.34, pima 0.91 / 1.10 / 1.36. Uncapped: no depth ≤ 4 reference on 14/15 seeds.
- Whole run ≈ 110 s, max 0.7 s per fit.

**Left open**
- **Mohammed to run locally**: `python experiments/real_costs.py` (≈ 2 min, downloads 3 small OpenML datasets), then replace the synthetic table and H1 line in REPORT "Real test costs" with `results/real_costs_summary.csv` and `results/real_costs_h1_summary.csv`, and rewrite the "How to read it" bullets from the real numbers. If it raises KeyError "no published cost for column(s)", OpenML's column names differ from the ones checked on 11 Dec (feature lists of ids 49/55/37): add the alias in `TURNEY_COSTS`.
- Turney's group discounts (set-dependent costs), hybrid with attribute costs, repeated CV for these tiny validation sets (15–77 rows), thyroid / BUPA liver (also priced by Turney) not added.

## Sat 12 Dec 2026 — evening 7/7: consolidate for the write-up

**Done**
- Read the whole log and the diff `main...evening-work` (109 files). Slices 1–4 complete; the 10 Dec local runs filled in their real numbers. Slices 5 (attribute costs) and 6 (real costs) are complete as code + tests, but their REPORT tables are still from synthetic stand-ins: OpenML is still 403 from the cloud (checked 12 Dec).
- Small leftover fixed: `experiments/selection.py` now reads the capped EC4.5 fits (`results/raw/ec45_capped/`) as one extra method, "EC4.5 + depth cap" (uncapped λ grid + λ × max_depth 2/3/4), on breast-w, bank and default. Plain EC4.5 and every other row are unchanged (checked against the previous `summary_selection.csv`: max difference 0). New figure `figures/selection_budget.png` (AUC vs cost at the 4-test budget). 3 new tests in `tests/test_selection.py`.
- `figures/h1_gap.png`: count labels no longer overlap; caption now mentions the depth-5 and capped references.
- Regenerated all figures (`analyze.py`, `h1_gap.py`, `selection.py`). The regenerated CSVs were identical to the committed ones up to row order, so only the figures and the selection outputs were committed.
- REPORT.md: new short answer (H1, selection, engineering, what is synthetic), §5 "Honest comparison" rewritten with the H1, depth-5, selection and cost results, selection section's caveat replaced by the capped-EC4.5 results and table, §6 rewritten as a prioritised list (done vs left), §7 updated (run order, what is still synthetic, test count). Test counts made consistent (were 874 / 877 / 886 in three places).
- `notes/writeup-outline.md`: one-page outline for the final submission, key numbers, figures, open points for Fatimazahra.
- Suite: 877 passed + 9 skipped before, 880 passed + 9 skipped after.

**Key numbers**
- `auc_budget4`, EC4.5 + depth cap fits the budget on 5/5 seeds everywhere (λ-only EC4.5: 0–2/5). Test AUC / cost: bank unit 0.857 / 4.00 vs Optimal-J 0.793 / 2.90; bank random 0.809 / 11.74 vs 0.758 / 9.26; default unit 0.730 / 4.00 vs 0.705 / 2.85; default random 0.726 / 12.66 vs 0.706 / 8.92. Optimal-J stays 0.7–0.8× cheaper, ranks 0.02–0.06 AUC lower.
- Cost ranking unchanged: one of our methods cheapest in 11–12/12 settings under every rule but `auc_budget2` (9/12).

**Left open (future work, marked in REPORT §6/§7)**
- **Mohammed to run locally before submission** (minutes, needs OpenML): `python experiments/attr_costs.py` and `python experiments/real_costs.py`, then swap the synthetic tables in "Attribute-level costs" and "Real test costs".
- Depth 5 on default / bank at small β and on the deep datasets (needs the search out of Python); H1 on tic-tac-toe, spambase, letter; tighter H1 reference; ranking-aware leaves; hybrid with attribute costs.
