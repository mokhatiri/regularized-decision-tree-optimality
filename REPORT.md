# Cost-aware optimal decision trees
### Combining Zhang & Gionis (2023) and MurTree (Demirović et al., 2022)

**Question.** Zhang & Gionis (ZG) build trees greedily with a guarantee on *expected test cost*. MurTree builds trees that are *exactly optimal* for accuracy. Can we get exactly optimal trees for a single objective that prices both errors and test cost, and can the two methods help each other?

**Short answer.**
- **Yes, for depth ≤ 4 (and depth 5 on small data).** The exact dynamic programme carries over to the combined objective, and to attribute-level costs once the set of paid attributes is added to the state. Brute force checks it, and so does the original MurTree binary.
- **Three claims in the project brief were wrong or incomplete, and are corrected here:**
  - the similarity lower bound (§2.3);
  - the warm-start upper bound (§2.5);
  - the hybrid's "inherited" guarantee, which needs caveats (§2.4).
- On the benchmarks, the exact cost-aware trees give the **cheapest trees by a wide margin** (Optimal-J is 1.2–9×, median about 3×, cheaper than ZG's EC4.5), at a clear **accuracy cost on datasets that need deep trees** (results in §4). Depth 5 does not remove that cost (§4.2).
- **H1, RIR's real gap** ("H1" section). Against the cheapest exact tree with at least its training accuracy, uncapped EC4.5 pays **1.3–14.7× (median 5.7×)** on bank and default, the same order as ln n ≈ 10, because it grows deep trees to identify classes that buy no accuracy. **With depth held fixed** (EC4.5 capped at 2/3/4), the gap is **0.80–3.96×, median 1.87×**, far below ln n. On tic-tac-toe, spambase and letter no exact tree of depth ≤ 4 reaches EC4.5's accuracy, so H1 is open there.
- **Selection matters as much as the solver on imbalanced data.** A cost-aware selection rule lifts Optimal-J's bank AUC from 0.585 to 0.74–0.79 at under 3 tests, but at a 4-test budget a depth-capped greedy tree still ranks better (AUC 0.857 vs 0.793). Optimal-J wins on cost at a given accuracy, not on ranking.
- **Real medical test prices** (Turney 1995; "Real test costs"). The β trade-off is real: on heart disease, Optimal-J goes from 83% accuracy at $130 per patient to 78% at $1 (history questions only). On pima, Optimal-J keeps the $17.61 glucose test and 75%, while EC4.5, which divides gain by cost, never buys it and sits near the majority rate (62–68%). Capped EC4.5 is within 1.3–2.5× of the cheapest exact tree (median per depth), again far below ln n.
- **Attribute-level costs** (pay a column once) are implemented and run on real data: the exact attribute-aware tree improves J by 4.0% on average on breast-w (0.3% on bank), and per-test accounting overstates the true bill of the selected trees by 16% (Optimal-J) and 21–35% (EC4.5), so the §4 cost tables are conservative.
- Engineering: a Numba depth-2 solver gives **1.8–3.6×** on real data.

---

## 1. What was implemented

| Module | Content |
|---|---|
| `costtree/objective.py` | The objective J, computed **exactly in integer units** (§2.3b). An independent evaluator, and J-optimal pruning. |
| `costtree/optimal.py` | Exact MurTree-style search for J: cache keyed on the set of examples at a node, upper-bound pruning, three families of lower bounds, dynamic child ordering, optional greedy warm start. |
| `costtree/depth2.py` | MurTree's specialised depth-2 solver (frequency counts), extended to J. The counts of the larger child are obtained by subtraction. |
| `costtree/greedy.py` | ZG's Algorithm 1, Z = (B + E + λ·D)/c, vectorised over all tests. Also the classic impurity greedy (C4.5-style). A `compat='zg_code'` mode reproduces the authors' released code **exactly**. |
| `costtree/hybrid.py` | Part 3: greedy top levels, exact depth-≤3 subtrees at the frontier, (1+ε) cost acceptance. |
| `costtree/data.py`, `baselines.py` | OpenML loading, ZG's binarisation (5 k-means bins + one-hot, fitted on the training split only), row merging, costs, CART wrapper. |
| `tests/` | 889 tests (§3). |
| `experiments/` | Experiment driver and analysis (§4). |

Every model exposes `fit`, `predict`, `predict_proba`, `expected_cost(X)`, `n_nodes`, `depth`.

The objective, for a tree T on training data D:

    J(T) = Σ_x [ 1{T misclassifies x} + β·c(T,x) ] + α·#splits,   depth ≤ d, every leaf ≥ m examples

Dividing by N gives J/N = error rate + β·(expected test cost) + (α/N)·#splits. So β is the accuracy we are willing to give up for one unit of expected cost.

**Reference code.** Both repositories could be cloned.
- MurTree (C++) was compiled with MinGW. Two include fixes were needed for a modern GCC. It reproduces the README's sanity value (anneal: 91 errors).
- ZG's Python code runs once its unused `incense` import is stubbed.

Both serve as test oracles.

## 2. Which theoretical claims held, and which needed fixing

Full proofs and counterexamples are in [`notes/derivation.md`](notes/derivation.md). Summary:

### 2.1 The recursion and caching — **holds**
J splits cleanly over the two children, because a split on f at a node with examples D charges exactly β·c(f)·|D| + α. The recursion

    J(D,d) = min{ leaf(D),  min_{f: |D(f)|,|D(¬f)| ≥ m} β·c(f)·|D| + α + J(D(¬f), d−1) + J(D(f), d−1) }

is exact, and it depends only on (examples at the node, remaining depth). So MurTree's dataset cache is valid.

*Caveat we discovered.* This relies on **costs per binary test**, which is what ZG's code does.
If a cost belonged to the original attribute and were paid once per path (e.g. measuring *age* once reveals all of its one-hot bins), J would depend on the path, and the cache key would need the set of attributes already paid for.
*Now implemented as an option* (`fit(..., attributes=...)`): the state becomes (examples, depth, paid attributes), with the proof in `notes/derivation.md` §7, brute-force checks, and first numbers in "Attribute-level costs" below.

### 2.2 The depth-2 solver — **holds**
Every new term (`c(g)`, `|D(¬f)|`, `|D(f)|`, and the feasibility weights `|D(±f,±g)|`) is a constant or a sum of the per-class pair counts MurTree already computes. A leaf becomes one more option in each minimum.

### 2.3 Lower bounds — **one claim false, one subtle**
**(a) Similarity bound `J(D_old) − |D_out|(1 + β·d·c_max)`: false for m ≥ 2.**
- The "removing examples" step holds for every m. Adding examples to the optimal tree for D_same only enlarges its leaves.
- The "adding examples cannot lower J" step **fails**. With one feature and m = 2:
  - D = {(f=0,y=0), (f=0,y=0), (f=1,y=1)} has J = 1, because the split would leave a leaf of size 1;
  - adding (f=1,y=1) makes a perfect split feasible, so J = 0.
  - So the bound claims 1 ≤ 0.
- Adding *one* example can lower J by about m − 1, so no per-example correction can repair it.

**Corrected bound used:** `lb(D_old) − |D_out|·(1 + β·C_d)`, where C_d is the sum of the d largest costs (tighter than d·c_max). It is enabled only when **m = 1, or D_new ⊆ D_old** (then the faulty step is not needed). It also works with a stored *lower bound* of D_old, not only its optimum.

**(b) MurTree's "search failed under UB ⇒ J ≥ UB + 1" assumes integer objectives.** With real α and β it is unsound.
Fix: α and β are rounded to 10⁻⁶ and J is computed in integer micro-units. This makes the rule exact. It also removes floating-point ties from the brute-force comparison.
MurTree's refined bound (RLB) uses the recursion on the same dataset, so it carries over for every m.

### 2.4 The hybrid's (1+ε) guarantee — **the inequality holds, the interpretation needs care**
Only subtrees below the frontier change, and each accepted one costs at most (1+ε) times the greedy subtree it replaces. Hence

    c(hybrid) ≤ c(greedy) + ε·(cost paid below the frontier) ≤ (1+ε)·c(greedy) ≤ (1+ε)·O(log n)·C*_NGI.

But:
1. **The hybrid is not a solution of ZG's problem (NGI).** Its leaves can be impure and large. So this bounds its *cost* against the optimum of a stricter problem. It is not an approximation ratio, and it says nothing about accuracy. A single leaf (cost 0) satisfies it too.
2. **It holds on the training distribution only.**
3. **The reference must be the complete greedy tree**, not one truncated at the frontier.

The test suite and every experimental configuration check the inequality (§4.4).

### 2.5 Warm start — **needed a fix**
ZG's tree is generally deeper than d, and its stopping rule θ is *not* a minimum leaf size. So its J can lie *below* the constrained optimum, and using it as an upper bound would cut off the true answer.

Fix: run the same greedy rule under the exact problem's constraints (depth ≤ d, children ≥ m), and prune it J-optimally. That tree's J is a valid upper bound, and the result is provably unchanged. A test checks this.

### 2.6 Two discrepancies between ZG's paper and its released code
1. **Discrimination term.** The code computes `ig = h(S) − Σ_v p(S^v)·h(S^v)` with unconditional child probabilities. That rescales λ by p(S) below the root.
2. **Useless tests.** Because of (1), a test that **does not split the node** gets a positive score, so the code sometimes pays for a test that does nothing (we observed it at nodes with 3 objects).

We implement the paper's formula. The compat mode reproduces the code and matches it tree-for-tree (§3).

## 3. Verification (tests must pass before experiments)

`python -m pytest tests` gives **880 passed** (9 oracle tests skip; 193 check the Numba backend, §4.5; 450 check attribute-level costs, see "Attribute-level costs"; 12 check the real-cost loader and experiment, see "Real test costs"). With `MURTREE_EXE` and `ZG_CODE_DIR` set, the two oracle tests also run.

| Test | What it establishes |
|---|---|
| **Brute force** (`test_optimal.py`) | On 150 random instances (≤ 12 rows, ≤ 5 features, depth ≤ 3, 2–3 classes, unit or random costs, α ∈ {0, 0.5, 2}, β ∈ {0, 0.05, 0.3}, m ∈ {1, 2, 3}), every combination of solver components (plain DP / depth-2 solver / bounds / similarity bound / warm start) returns **exactly** the brute-force optimum. The brute force enumerates trees explicitly and evaluates J example by example, independently of the DP. The full (α, β, m, d) grid is also checked on fixed instances. |
| **Sanity limits** | β = α = 0, m = 1 equals minimum misclassification. Huge β or α gives a single leaf. With unit costs, the β term equals β·N·(average depth). |
| **MurTree oracle** | On 12 random datasets and depths 2–4, our errors-only optimum equals the **original MurTree binary**'s. |
| **Bounds** (`test_bounds.py`) | The corrected similarity bound never exceeds the true optimum on 4,500 random (D_old, D_new) pairs (m = 1, 2, 3). The cheap bound passes on 2,000 subproblems. **Every cache entry** (DL8.5/RLB bounds and exact values) from 150 full searches passes, with more than 1,000 entries checked. The brief's bound is confirmed to fail, both on the counterexample and on random data with m ≥ 2. |
| **ZG oracle** (`test_greedy.py`) | Our compat mode builds **the same tree** as the authors' code, with the same expected cost (entropy and Gini, λ ∈ {0, 5, 50}, unit and random costs, 2 and 3 classes), and the same trees on breast-w. On tic-tac-toe the trees match except at **exact mathematical ties**: e.g. two tests scoring exactly 1/670, which their loop-based arithmetic separates by rounding noise. The test verifies that each divergence is such a tie. |
| **Attribute-level costs** (`test_attribute_costs.py`) | The paid-attribute solver equals brute force (which charges each attribute once per path, counted directly) on 150 random instances × every solver variant × both backends. It also passes 200 instances built so that the same rows are reached under different paid sets; leaving the paid set out of the cache key fails 14 of them. Singleton attributes reproduce the per-test trees exactly. |
| **Hybrid** (`test_hybrid.py`) | Expected cost ≤ (1+ε)·greedy (and the sharper form) for ε ∈ {0, 0.1, 1}. Accepted replacements always lower J. |

## 4. Experiments

### 4.1 Setup

| dataset | examples | binary features | positive rate | train rows (distinct) | notes |
|---|---|---|---|---|---|
| tic-tac-toe | 958 | 27 | 34.7% | 670 (670) | |
| breast-cancer-wisconsin | 699 | 45 | 34.5% | 489 (242) | |
| spambase | 4,601 | 285 | 39.4% | 3,220 (2,422) | depth ≤ 3 in the grid (§4.5) |
| bank-marketing | 45,211 | 76 | 11.7% | 31,647 (24,299) | |
| default-credit-card | 30,000 | 110 | 22.1% | 21,000 (11,631) | OpenML 42477, via its parquet file |
| letter | 20,000 | 80 | 49.7% | 14,000 (9,627) | **binary: A–M vs N–Z**, all rows, no subsampling |

**Protocol.**
- **Splits:** stratified 70/10/20 train/validation/test, seeds 0–4.
- **Binarisation:** ZG's scheme (categoricals one-hot, numerics into 5 k-means bins), **fitted on the training split only**. Duplicate training rows are merged with class counts, which is exact.
- **Costs:** one cost per binary test, either *unit* (all 1) or *random* (integers 1–10, cost seed = 1000 + seed).
- **Metrics:** "expected cost" is the mean, over test examples, of the summed costs of the tests on the example's path. ROC AUC uses leaf class frequencies.

**Methods and grids.** Each method is tuned on the validation set over its own grid.

| method | what it is | grid |
|---|---|---|
| CART | sklearn, Gini | d ∈ {2,3,4,∞} × ccp_α ∈ {0, 1e-4, 1e-3, 3e-3, 1e-2} |
| C4.5 | entropy gain, θ = 0.005 stop | d ∈ {2,3,4,∞} |
| EC4.5 (ZG) | Z = (B+E+λD)/c, θ = 0.005 | λ ∈ {1000, 300, 100, 30, 10, 3, 1, 0.3, 0} |
| Optimal (errors) | our exact solver with α = β = 0, m = 1 (= MurTree) | d ∈ {2,3,4} |
| **Optimal-J** | exact minimiser of J | d ∈ {2,3,4} × β ∈ {3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1} × α/N ∈ {0, 0.001} (0 only at d = 4) × m ∈ {1, ⌈0.005·N⌉} |
| **Hybrid** | EC4.5 (λ tuned as above) + exact depth-3 subtrees below depth 1 or 2, ε = 0.1 | top ∈ {1,2} × β ∈ {0.003, 0.01, 0.03, 0.1} × α/N ∈ {0, 0.002, 0.01} × m |

In total, 8,510 configurations were fitted.

**Selection rule (the same for every method).** On validation data:
1. keep every configuration within 1 point of the best validation accuracy;
2. among those, take the one with the lowest validation expected cost;
3. break ties by higher accuracy, then fewer nodes.

This follows ZG's tuning philosophy: keep accuracy, cut cost. It is also the main lever on the results (§5).

### 4.2 Main results

The cell format is **test accuracy % / expected test cost**, as a mean over 5 seeds. **Bold** marks the lowest cost.
- Full tables with standard deviations, AUC, #nodes, depth and time: [`results/summary_unit.md`](results/summary_unit.md), [`results/summary_random.md`](results/summary_random.md).
- As images: [`figures/summary_unit.png`](figures/summary_unit.png), [`figures/summary_random.png`](figures/summary_random.png).

**Unit costs** (expected cost = average number of tests per prediction)

| dataset (majority-class acc.) | CART | C4.5 | EC4.5 (ZG) | Optimal (errors) | Optimal-J (ours) | Hybrid (ours) |
|---|---|---|---|---|---|---|
| tic-tac-toe (65.3) | 94.3 / 4.76 | 92.6 / 4.97 | 95.3 / 4.90 | 77.6 / 3.71 | 79.5 / **3.43** | 94.0 / 4.83 |
| breast-w (65.5) | 93.9 / 3.06 | 93.7 / 3.16 | 94.0 / 3.73 | 92.7 / 2.20 | 92.9 / **1.69** | 94.1 / 2.38 |
| spambase (60.6) | 87.8 / 7.10 | 88.6 / 14.32 | 88.5 / 11.11 | 84.4 / 3.00 | 84.0 / **2.56** | 87.1 / 7.15 |
| bank-marketing (88.3) | 89.6 / 1.97 | 89.4 / 2.00 | 89.4 / 8.03 | 89.7 / 2.00 | 89.4 / **1.03** | 89.4 / 1.45 |
| default-credit (77.9) | 80.9 / 1.38 | 80.9 / 2.00 | 80.2 / 8.57 | 80.9 / 2.00 | 80.9 / **1.23** | 80.7 / 2.13 |
| letter (50.3) | 89.2 / 11.63 | 85.3 / 10.89 | 85.1 / 9.68 | 77.0 / 4.00 | 76.7 / **3.94** | 85.0 / 9.32 |

**Random costs (1–10)**

| dataset | CART | C4.5 | EC4.5 (ZG) | Optimal (errors) | Optimal-J (ours) | Hybrid (ours) |
|---|---|---|---|---|---|---|
| tic-tac-toe | 94.3 / 23.53 | 92.6 / 24.47 | 88.5 / 17.99 | 77.6 / 21.00 | 78.2 / **13.97** | 88.6 / 16.40 |
| breast-w | 93.9 / 14.03 | 93.7 / 16.72 | 93.4 / 9.05 | 92.7 / 13.57 | 91.4 / **2.92** | 90.7 / 3.19 |
| spambase | 87.8 / 37.08 | 88.6 / 78.56 | 87.4 / 33.86 | 84.4 / 15.66 | 83.9 / **10.50** | 86.6 / 17.57 |
| bank-marketing | 89.6 / 10.99 | 89.4 / 10.00 | 89.2 / 25.35 | 89.7 / 11.16 | 89.3 / 3.10 | 88.7 / **2.60** |
| default-credit | 80.9 / 8.91 | 80.9 / 13.87 | 80.2 / 28.60 | 81.0 / 11.20 | 80.6 / 4.07 | 80.1 / **3.30** |
| letter | 89.2 / 62.34 | 85.3 / 57.64 | 82.7 / 26.77 | 77.0 / 19.76 | 76.5 / **16.71** | 82.8 / 26.52 |

Paired per-seed differences for every (ours, reference) pair are in [`results/head_to_head.csv`](results/head_to_head.csv). The main ones:

- **Optimal-J vs the errors-only optimal tree, at the same depths.** This isolates the effect of putting cost into the exact objective. Optimal-J is cheaper on average in all 12 (dataset, cost) settings, with mean cost ratios of 0.26–0.83 for random costs and 0.52–0.98 for unit costs. Mean accuracy changes by −1.3 to +1.9 points. On random costs the savings are large, because the errors-only tree ignores which tests are expensive.
- **Optimal-J vs EC4.5.**
  - The cost ratio is 0.11–0.82.
  - Accuracy is equal or slightly better on bank and default (+0.0 to +0.6), 1–2 points lower on breast-w, and 3.5–16 points lower on spambase, letter and tic-tac-toe.
- **Hybrid vs EC4.5.**
  - The cost ratio is 0.10–0.99, and the hybrid is cheaper in 50 of 60 (seed, setting) pairs.
  - Accuracy is within ±0.5 points in 8 of the 12 settings. The largest losses are breast-w random (−2.7), spambase (−0.9 / −1.4) and tic-tac-toe unit (−1.35).

**Depth 5 (real data, run 10 Dec 2026).** [`experiments/depth5.py`](experiments/depth5.py) fits Optimal-J at depth 5 on breast-w (β ∈ BETAS × both m, α = 0: 12 fits per seed), bank and default (β = 0.003, then 0.0003, m = 1), both cost settings, 5 seeds, with a 900 s limit per fit and a 900 s budget per (dataset, costs, seed); timeouts and skipped fits are recorded as such. Results: [`results/depth5.csv`](results/depth5.csv), [`results/depth5_summary.csv`](results/depth5_summary.csv), which compares Optimal-J selected by the main rule from the d ≤ 4 grid with the same grid plus the depth-5 fits, next to EC4.5. Run on an 8-core Windows laptop (Python 3.14, Numba 0.68.1, 3 workers, low free RAM): 105 min wall-clock.

| dataset | costs | depth-5 fits ok / timeout / skipped | fit time (median) | Optimal-J d ≤ 4: test acc / cost | d ≤ 5: test acc / cost | seeds picking a d-5 tree | EC4.5: test acc / cost |
|---|---|---|---|---|---|---|---|
| breast-w | unit | 60 / 0 / 0 | 8.3 s | 92.9 / 1.69 | 93.3 / 2.86 | 3/5 | 94.0 / 3.73 |
| breast-w | random | 60 / 0 / 0 | 2.6 s | 91.4 / 2.92 | 90.7 / 4.10 | 3/5 | 93.4 / 9.05 |
| bank | unit | 5 / 5 / 0 | 656 s | 89.4 / 1.03 | unchanged | 0/5 | 89.4 / 8.03 |
| bank | random | 5 / 5 / 0 | 528 s | 89.3 / 3.10 | unchanged | 0/5 | 89.2 / 25.35 |
| default | unit | 0 / 5 / 5 | – | 80.9 / 1.23 | unchanged | 0/5 | 80.2 / 8.57 |
| default | random | 2 / 5 / 3 | 878 s | 80.6 / 4.07 | unchanged | 0/5 | 80.2 / 28.60 |

- **Depth 5 does not close the accuracy gap on breast-w.** With unit costs the selected tree gains 0.4 points at 1.7× the cost (still 0.7 points below EC4.5, at 0.77× its cost); with random costs it *loses* 0.7 points at 1.4× the cost (validation picks a d-5 tree that does worse on test). The depth-5 trees do reach 100% training accuracy (vs 99.1% at d ≤ 4), so the remaining gap is overfitting/selection, not the depth ceiling.
- **Bank and default:** every β = 0.0003 fit timed out (bank) or was skipped/timed out (default), and on default with unit costs even β = 0.003 timed out at 900 s in all 5 seeds. The depth-5 fits that finished (bank β = 0.003, 2 seeds of default random) were never selected: the selected Optimal-J tree is the same as at depth ≤ 4. No timed-out fit is reported as optimal.
- As before, the datasets where depth ≤ 4 is the real ceiling (tic-tac-toe, spambase, letter) are not in this run.
- Calibration on shape-matched synthetic stand-ins (4-core Linux machine, Numba backend, β = 0.003, unit costs; [`results/depth5_calibration.csv`](results/depth5_calibration.csv)) had predicted 219 s on bank and 838 s on default; the real fits on this laptop were slower (bank 528–772 s, default > 900 s with unit costs), partly because the laptop ran with under 1 GB of free RAM and 3 fits in parallel.
- Memory: the solver's cache was keyed on the raw bytes of each node's row set (up to 168 kB per key), which took a depth-5 fit on default-sized data past 8 GB. Keys are now 128-bit BLAKE2b digests (`_Solver._key`): the same fit peaks at 2.0 GB, and results are unchanged (same J, tree and search statistics as raw keys, `tests/test_depth5.py`; the bound-validity test still decodes raw keys).

### 4.3 Accuracy vs cost as β varies

![Pareto, unit costs](figures/pareto_unit.png)
![Pareto, random costs](figures/pareto_random.png)

Each line averages test accuracy and test cost over seeds for α = 0 and m = 1, as β goes from 0 (errors-only optimum) to 0.1. The gray markers are the tuned baselines. Three observations:

1. **β behaves as intended.** It slides the exact tree from the most accurate depth-d tree towards a single leaf (cost 0, majority-class accuracy). The curves are concave on the four larger datasets: the first units of cost buy most of the accuracy.
   - On bank-marketing and default-credit the d = 3/4 curves pass *above and to the left of* CART, C4.5 and EC4.5: Optimal-J dominates all three greedy baselines there.
   - On breast-w and tic-tac-toe the lines are noisy, because the test sets have 140–190 examples and one example is 0.5–0.7 points.
2. **Depth is the binding constraint on tic-tac-toe and letter.** Even at β = 0, depth-4 trees reach about 80% (tic-tac-toe) and about 77% (letter), against 85–95% for deep greedy trees. Cost-awareness cannot recover accuracy that the depth limit removes. This is the main **loss** of the exact approach (§5).
3. **The hybrid bridges the two regimes.** At small β it accepts no replacement and *is* EC4.5. As β grows, it trades accuracy for cost along a curve close to the exact trees'. On tic-tac-toe, letter and spambase this is the only way we have to reach the accuracy of deep trees while controlling cost; the depth-≤ 4 exact trees cannot reach it.

### 4.4 Hybrid: replacements and the (1+ε) guarantee on real data

From [`results/hybrid_stats.csv`](results/hybrid_stats.csv), over 2,880 hybrid configurations:

- The guarantee c_train(hybrid) ≤ (1+ε)·c_train(greedy) **held in every configuration**. The largest observed ratio was 1.0002, so accepted replacements are almost never *more* expensive than the greedy subtree. The smallest ratio was 0.02.
- Replacements are frequent once α or β are not tiny:
  - 71–100% of configurations replace at least one frontier subtree;
  - on bank and default, every frontier subtree is replaced in every configuration.
- The exact subtrees are much shallower than the greedy ones. On bank and default, the selected hybrid is essentially "the top split of EC4.5 + an exact depth-3 tree" (5–9 nodes instead of 500–900).
- The guarantee is a training-set statement (§2.4). On the test set the hybrid's cost was also never above 1.1 × EC4.5's on average (ratio ≤ 0.99). But that is an empirical observation, not a theorem.

### 4.5 Runtime

![Runtime](figures/runtime.png)

All times are wall-clock times from one Windows laptop (Python 3.12, 10 cores), with 3–4 experiment workers in parallel. They are only comparable **within one study**: the same machine was about 2× slower on a later day.

**(a, b) Warm start (Part 2): no speed-up.** Each of 176 problems (depth 3 and 4; β ∈ {0.001, 0.01}; α/N ∈ {0, 0.001}; both m values; seed 0; both cost settings) was solved cold and then warm, back to back in one process. Data: [`results/warmstart.csv`](results/warmstart.csv).
- The optimum was identical in all 176 pairs, as the corrected warm start guarantees (§2.5).
- The greedy upper bound is good: its J is a median 0.7–30% above the optimum, depending on the dataset.
- Yet the **number of search nodes falls by a median of only 0.1%**, at best by 32% (breast-w). The search time excluding the greedy fits falls by a median of 5%.
- Total time, including the four greedy fits used as candidates, **rises** by a median of 18%. On bank, default and letter at depth 3 it rises 2.2–2.9×, because the greedy fits on 14–31k rows take longer than the exact search.
- Why so little gain:
  1. Most of the work happens in the depth-2 solver. It computes all pair counts whatever the upper bound, as in MurTree, so a bound only prunes at depth ≥ 3 nodes.
  2. The cold search finds a near-optimal tree within its first few root splits anyway. MurTree's dynamic ordering and our cheap lower bound then do the pruning that a warm start would have done.

**(c) Ablation (unit costs, seed 0; 120 s limit per fit).** Data: [`results/ablation.csv`](results/ablation.csv).

| component removed | effect |
|---|---|
| depth-2 solver | **decisive.** Depth 3 on bank, default, letter and spambase goes from 1–6 s to >120 s. tic-tac-toe depth 4 goes from 0.8 s to 61–94 s. breast-w depth 4 goes from 1.4–2.3 s to >120 s. |
| all lower bounds / only the similarity bound | no measurable gain: the time without bounds is 0.85–1.19× the time with them (median 0.94). Their bookkeeping costs as much as it saves once the depth-2 solver does the bulk of the work. Without the depth-2 solver, the bounds alone are *slower* than plain DP on the small datasets (8 s vs 4 s on tic-tac-toe at depth 3). |

**Depth 4 and the BLAS lesson.**
- Depth-4 fits in the main experiment run (median / max): tic-tac-toe 0.3 / 0.4 s, breast-w 0.5 / 0.7 s, letter 17.5 / 19 s, bank 26 / 32 s, default 31 / 44 s.
- spambase (285 binary features) at depth 4 takes 12–13 minutes per fit (701 s at β = 0, 799 s at β = 0.003, about 29–30k search nodes, measured standalone; an earlier day's measurement was about 4.5 minutes). That is too slow for a 5-seed × 2-cost × 24-point grid, which is why spambase uses d ≤ 3.
- A bug we found on the way: the frequency counts are many small matrix products, and numpy's default of 16 OpenBLAS threads made them **10–20× slower** (bank depth 3: 20 s instead of 2.8 s). In the first full run, this, most likely together with memory pressure (under 1 GB free), caused 7 spurious timeouts. The solver now caps BLAS at one thread during the search. The 7 affected runs and both runtime studies were re-run. Accuracy, cost, tree size and J do not depend on the fix: 12 result files re-run under it, and every hybrid configuration that completed in both runs, are bit-identical apart from timing.
- The solver is Python + numpy, with an optional Numba backend for the depth-2 solver (below). The C++ MurTree binary solves the errors-only problem far faster. The comparison with it is for correctness only (§3), not speed.

**Numba backend for the depth-2 solver (added after the main run).**
- *Profile* (bank-marketing-sized data, depth 4, β = 0.003, 29 s): pair counting (`depth2.pair_counts`) takes **61%** of the fit, the per-node numpy bookkeeping (`C[rows].sum`, cheap bounds) about 15%, the depth-2 minimisation 10%, the rest is the Python recursion.
- *Change* (`costtree/_numba_kernels.py`): the binarised data is sparse (one 1 per bin group, about 18 ones in 76 columns on bank), so each merged row adds its class counts only to the pairs of its *active* features, O(n·nnz²) instead of dense O(n·F²·k) matrix products; the (f, g) minimisation is one fused loop with the same tie-breaking; per-node class counts and bounds skip the fancy-indexing copies. It is used when numba is installed. `OptimalTree(use_numba=False)` or `COSTTREE_NUMBA=0` gives the pure numpy path.
- *Exactness* (`tests/test_numba.py`): both backends return **the same J, the same tree and the same search statistics** on the 150 brute-force oracle instances (every solver variant), on 40 larger random datasets up to depth 4, and kernel by kernel on 200 random count tables, including tie-heavy unit costs.
- *Times* ([`results/speedup.csv`](results/speedup.csv); seed 0, unit costs, β = 0.003, α = 0, m = 1; median of 3 fits, 1 for bank depth 4; 4-core Linux cloud machine, so not comparable with the laptop times above). OpenML was unreachable from that machine, so these rows use **synthetic stand-ins with the real training-split shape** (same rows and binary features, one-hot bin groups, same positive rate), marked `data = synthetic`. Its numpy times are close to the real ones of the main run (bank depth 3: 0.78 s vs 0.9 s; depth 4: 32 s vs 26–30 s).

| dataset (synthetic stand-in) | depth | numpy | Numba | speed-up |
|---|---|---|---|---|
| breast-w (489 × 45) | 3 | 0.026 s | 0.009 s | 2.7× |
| breast-w | 4 | 0.76 s | 0.26 s | 2.9× |
| bank (31,647 × 76) | 3 | 0.78 s | 0.29 s | 2.7× |
| bank | 4 | 31.6 s | 7.0 s | **4.5×** |

- *Real data* (`data = real` rows of the same CSV; same settings; 8-core Windows laptop, Python 3.14, Numba 0.68.1, run 10 Dec 2026). Both backends gave the same J and the same tree on every row. The laptop was memory-constrained (under 1 GB free), so absolute times are higher than in the main run; the ratios are the point.

| dataset (real) | depth | numpy | Numba | speed-up |
|---|---|---|---|---|
| breast-w (489 × 45, 242 distinct) | 3 | 0.080 s | 0.030 s | 2.7× |
| breast-w | 4 | 2.13 s | 0.59 s | 3.6× |
| bank (31,647 × 76, 24,299 distinct) | 3 | 2.56 s | 1.45 s | 1.8× |
| bank | 4 | 75.8 s | 24.5 s | **3.1×** |

- On real data the speed-up is 1.8–3.6×, a bit below the synthetic 2.7–4.5× (bank depth 3 gains least: few search nodes, so fixed per-node overhead dominates).
- Numba compiles once per machine: 2.5 s the first time on the Linux box (11.7 s on the Windows laptop), then about 0.1 s from its on-disk cache.
- What is left: with the counts fast, the Python recursion (`solve`, `_general`, `lower_bound`, the solver cache) is now most of the time. Moving the whole search to Numba or C++ is the next step for depth 5 or spambase at depth 4 (§6 item 1).

## 5. Honest comparison: where the combination wins and where it does not

This section summarises §4 and the four follow-up sections after it (H1, cost-sensitive selection, attribute-level costs, real test costs).

**Wins**
- **Cheapest trees.** In every one of the 12 (dataset, cost) settings, one of our two methods has the lowest expected test cost: Optimal-J in 10 settings, the hybrid in 2. Against the cost-aware greedy baseline (EC4.5), Optimal-J is 1.2–9× cheaper (median about 3×). This survives every selection rule we tried: one of our methods is cheapest in 11–12 of 12 settings under every rule except the 2-test AUC budget (9 of 12), and Optimal-J's median cost ratio to EC4.5 is 0.30–0.42 under all of them.
- **Cost-awareness inside the exact objective works.** At equal depth, Optimal-J is cheaper on average than the errors-only optimal tree in every setting, and usually much cheaper with non-uniform costs, at the same accuracy within noise.
- **On "shallow" problems (bank, default) Optimal-J is the best trade-off outright:** greedy-level accuracy at a fraction of the cost and with 5–13 nodes.
- **The hybrid keeps greedy accuracy and cuts cost.** It stays within about 1.5 points of EC4.5's accuracy in 11 of the 12 settings (the exception is breast-w random, −2.7), at 0.1–1.0× its cost. The (1+ε) cost bound held in all 2,880 configurations.
- **H1 has a measured answer where it is defined.** Uncapped EC4.5 is 1.3–14.7× (median 5.7×) more expensive than the cheapest exact tree of equal training accuracy on bank and default, the order of ln n. Held to the same depth, it is within 0.80–3.96× (median 1.87×). The large gaps come from depth spent on class identification that buys no accuracy, not from poor greedy choices at a given depth.
- **The exact machinery extends.** Attribute-level costs need only the paid set in the DP state (proof and brute-force checks: derivation §7, 450 tests); on real data the attribute-aware optimum lowers J by 4.0% on average on breast-w, mostly by buying accuracy with already-paid bins. The solver runs 1.8–3.6× faster with the Numba depth-2 kernel, with identical trees.
- **With real prices, the exact objective finds the expensive test that matters.** On pima, Optimal-J pays for glucose ($17.61) and stays at CART's accuracy (75%); EC4.5 never does and loses 7–12 points. On heart, it exposes the price of the last points: 83% at $130 per patient vs 78% at $1.

**Losses and caveats**
- **Depth ≤ 4 is a hard ceiling, and depth 5 does not lift it in Python.** On tic-tac-toe (−15 points vs EC4.5 with unit costs), letter (−8) and spambase (−4.5), the exact trees cannot match deep greedy trees, whatever β is. Depth 5 (§4.2) runs in seconds on breast-w but gains only 0.4 points there (unit costs; −0.7 with random costs), takes 9–13 minutes per fit on bank, and times out on default. The datasets where depth is the real ceiling were not run at depth 5.
- **H1 is undefined on the deep datasets.** On tic-tac-toe, spambase and letter no exact tree in our pool reaches EC4.5's training accuracy, so we have no gap there. Every gap we report is a lower bound: the reference is the cheapest tree in a finite (β, α, m, d) grid, not the true constrained optimum.
- **On the imbalanced datasets Optimal-J does not rank well.** Under the main rule its bank AUC is 0.585 (EC4.5: 0.87). Cost-sensitive rules raise it to 0.74–0.79, but at the same 4-test budget a depth-capped greedy tree (C4.5, or EC4.5 with a depth cap) reaches 0.857 on bank (unit costs) and 0.81–0.84 with random costs, against 0.79 / 0.76 for Optimal-J. Error-optimal leaves on a 12%-positive dataset mostly predict the majority class.
- **Our methods were tuned over larger grids:** 48 configurations per run for the hybrid and 48–60 for Optimal-J, against 9 for EC4.5 (36 with the depth caps) and 4 for C4.5. Selecting on validation from more candidates is a mild advantage.
- **The warm start (Part 2) does not deliver a speed-up** (§4.5). It is correct and costs little at depth 4, but we cannot claim the speed-up the brief hoped for.
- **The main costs are synthetic** (unit, or random per binary test). Only the three medical datasets carry real prices ("Real test costs"), and they are small (155–768 rows, 15–77 validation rows), so their per-method numbers are noisy. Per-test accounting overstates the true attribute-level cost of the selected trees on breast-w and bank (Optimal-J 1.16×, EC4.5 1.21–1.35×), so the §4 cost tables are, if anything, conservative for every method, and more so for EC4.5.
- **Hybrid times exclude the EC4.5 fit it reuses** (0.02–2 s), and the hybrid has no attribute-level mode yet.

## H1: RIR's measured approximation gap

**Question (H1).** How far is ZG's greedy (EC4.5 / RIR) from the cheapest tree in practice, compared with its O(log n) guarantee?

**Measure.** For each EC4.5 configuration of the main experiment, the reference is the *cheapest exact tree with equal-or-better training accuracy*: among all Optimal-J and Optimal (errors) fits (depth ≤ 4) of the same seed and cost setting, the one with the lowest training expected cost. The gap is expected cost(EC4.5) / expected cost(reference), on the training split, where ZG's guarantee lives. It is put next to ln(n_train), the shape of the bound (whose constant is unspecified). Code: [`experiments/h1_gap.py`](experiments/h1_gap.py). Per-configuration rows: [`results/h1_gap.csv`](results/h1_gap.csv); summary: [`results/h1_gap_summary.csv`](results/h1_gap_summary.csv); figure: [`figures/h1_gap.png`](figures/h1_gap.png).

"Selected λ" is the EC4.5 configuration chosen by the validation rule (§4.1), one per seed. "Seeds with a gap" counts seeds where some exact tree in the pool reaches EC4.5's training accuracy; elsewhere the gap is undefined. The pool is depth ≤ 4, plus the depth-5 Optimal-J fits on breast-w, bank and default (§4.2), which were run on 10 Dec 2026.

| dataset | costs | ln n_train | seeds with a gap | gap, selected λ: median [min–max] | test-cost gap (median) | all λ: configs with a gap | all λ: median gap |
|---|---|---|---|---|---|---|---|
| tic-tac-toe | unit | 6.51 | 0/5 | – | – | 0/45 | – |
| breast-w | unit | 6.19 | 5/5 | 1.18 [0.95–1.50] | 1.22 | 45/45 | 1.07 |
| spambase | unit | 8.08 | 0/5 | – | – | 4/45 | 3.04 |
| bank-marketing | unit | 10.36 | 5/5 | 3.78 [3.69–7.75] | 3.77 | 25/45 | 7.80 |
| default-credit | unit | 9.95 | 5/5 | 6.93 [5.48–6.96] | 6.93 | 24/45 | 6.90 |
| letter | unit | 9.55 | 0/5 | – | – | 11/45 | 2.73 |
| tic-tac-toe | random | 6.51 | 0/5 | – | – | 1/45 | 0.70 |
| breast-w | random | 6.19 | 5/5 | 0.87 [0.74–1.04] | 0.80 | 45/45 | 1.02 |
| spambase | random | 8.08 | 0/5 | – | – | 0/45 | – |
| bank-marketing | random | 10.36 | 5/5 | 3.73 [1.30–14.68] | 3.70 | 32/45 | 9.07 |
| default-credit | random | 9.95 | 4/5 | 5.16 [2.75–9.43] | 5.19 | 30/45 | 5.95 |
| letter | random | 9.55 | 0/5 | – | – | 13/45 | 1.19 |

![H1 gap](figures/h1_gap.png)

**What the gap looks like.**
- Where it is defined for the selected λ (bank and default, 19 of 20 seeds), EC4.5 pays **1.3–14.7× (median 5.7×)** the training cost of the cheapest exact tree with at least its training accuracy. That is the same order as ln n ≈ 10, and one seed (bank, random costs, seed 1: 18.5 vs 1.26) exceeds it. Test-cost ratios agree to within 2%, so this is not overfitting of the cost.
- This is **not a violation of ZG's theorem**. Their bound compares with the cheapest tree that *identifies* the classes (pure leaves), not with the cheapest tree of equal accuracy. On bank and default, EC4.5 grows depth 11–24 trees to separate noisy classes, while exact trees of depth 2–4 (median training cost 2.2) already reach the same training accuracy, only 1–4 points above the majority class. The measured gap mostly prices identification that buys no accuracy.
- On breast-w, the depth-5 trees define the gap on **all 10 seeds** (2 of 10 at depth ≤ 4): EC4.5 pays 0.74–1.50× (median 0.87 random, 1.18 unit) the cost of the cheapest exact tree of equal training accuracy, far below ln n ≈ 6.2. Where the greedy tree has to separate the classes (breast-w trains to 99–100%), it is close to the exact cost.
- On the datasets that need deep trees (tic-tac-toe, spambase, letter), **no depth-≤4 exact tree reaches EC4.5's training accuracy**, so the gap is undefined there. H1 cannot be answered on these datasets from the existing runs.
- Every number is a **lower bound** on the true gap: the reference is the cheapest tree in a finite (β, α, m, d) grid, capped at depth 4, not the true optimum min{cost : accuracy ≥ a}. The breast-w values below 1 (down to 0.74) show this: there the grid simply lacks a cheap tree of that accuracy.
- **Depth 5 in the reference pool** ([`results/h1_gap_d4_vs_d5.csv`](results/h1_gap_d4_vs_d5.csv)). A bigger pool can only lower the reference cost, so the gap can only grow or become defined. Result: on breast-w the gap becomes defined on 5/5 seeds per cost setting (from 1/5), with a depth-5 reference on every seed. On bank, one seed per cost setting gets a cheaper depth-5 reference (bank unit seed min 2.34 → 3.69); the medians are unchanged (3.78 / 3.73). On default nothing changes (the depth-5 fits mostly timed out). The bank + default headline above (19 of 20 seeds, median 5.7×, 1.3–14.7×) is unchanged.
- **Depth-capped comparison** (`h1_gap.py --run-capped`, run 10 Dec 2026; rows with `cap` = 2, 3, 4 in [`results/h1_gap.csv`](results/h1_gap.csv) and [`results/h1_gap_summary.csv`](results/h1_gap_summary.csv)). EC4.5 with max_depth ∈ {2, 3, 4} against the cheapest exact tree of the same or smaller depth with equal-or-better training accuracy: the like-for-like gap is **0.80–3.96×, median 1.87×** over 81 of the 90 selected (dataset, costs, cap, seed) rows, rising slowly with the cap (median 1.68 at d = 2, 1.75 at d = 3, 1.95 at d = 4). It is well below ln n (6.2–10.4) everywhere. The other 9 rows (bank and default, random costs) have an infinite ratio: the capped EC4.5 tree is no more accurate than the majority class on training, so a single leaf (cost 0) matches it; they are kept in the CSV and left out of the medians. Once depth is held fixed, the greedy is within about 2× of the exact cost; the 4–7× gaps of the uncapped trees come from depth spent on identification that buys no accuracy.

## Cost-sensitive model selection

**Question.** §5 notes that on the imbalanced datasets the main selection rule (accuracy within 1 point of the best, then cheapest) picks near-majority trees, e.g. Optimal-J on bank-marketing with test AUC 0.585. How much of that is the rule, and do the conclusions survive a cost-sensitive rule?

**Rules.** All are applied identically to every method, on validation data, to the configurations already computed in the main grid (`results/all_configs.csv`; nothing was refitted). Code: [`experiments/selection.py`](experiments/selection.py).

| rule | definition |
|---|---|
| `acc` | the main rule (§4.1), for reference |
| `J_beta0.001`, `J_beta0.01` | (a) minimise validation J/N = error rate + β · expected cost, with one evaluation β for all methods. For Optimal-J and the hybrid the training β is just another tuned hyperparameter. The α·#splits term is a regulariser and is left out. |
| `auc_budget2`, `auc_budget4` | (b) maximise validation AUC subject to validation expected cost ≤ k tests' worth (k for unit costs, 5.5·k for random costs, 5.5 being the mean test cost). If none of a method's configurations fits, its cheapest one is taken and the seed is counted as over budget. |

Full tables per rule (accuracy, AUC, cost, size; and seeds within budget): [`results/summary_selection_<rule>.md`](results/); bank and default side by side: [`results/selection_comparison.md`](results/selection_comparison.md); per-seed choices: `results/selected_selection.csv`.

**bank-marketing** (test set, mean of 5 seeds; accuracy % / AUC / expected cost)

| method | `acc` | `J_beta0.001` | `J_beta0.01` | `auc_budget4` |
|---|---|---|---|---|
| *unit costs* | | | | |
| C4.5 | 89.4 / 0.766 / 2.00 | 89.7 / 0.838 / 3.60 | 89.4 / 0.766 / 2.00 | 89.9 / 0.857 / 4.00 |
| EC4.5 (ZG) | 89.4 / 0.871 / 8.03 | 89.9 / 0.900 / 9.48 | 89.8 / 0.881 / 8.12 | 89.0 / 0.864 / 8.00 † |
| Optimal-J (ours) | 89.4 / 0.585 / 1.03 | 89.9 / 0.741 / 2.83 | 89.4 / 0.585 / 1.05 | 89.9 / 0.793 / 2.90 |
| Hybrid (ours) | 89.4 / 0.741 / 1.45 | 90.0 / 0.798 / 2.36 | 89.5 / 0.746 / 1.54 | 89.9 / 0.823 / 3.28 |
| *random costs* | | | | |
| C4.5 | 89.4 / 0.766 / 10.00 | 89.4 / 0.766 / 10.00 | 89.4 / 0.766 / 10.00 | 89.5 / 0.837 / 18.75 |
| EC4.5 (ZG) | 89.2 / 0.833 / 25.35 | 89.4 / 0.857 / 26.09 | 88.5 / 0.795 / 22.81 | 88.7 / 0.813 / 23.39 † |
| Optimal-J (ours) | 89.3 / 0.620 / 3.10 | 89.7 / 0.711 / 6.21 | 88.3 / 0.500 / 0.00 | 89.9 / 0.758 / 9.26 |
| Hybrid (ours) | 88.7 / 0.633 / 2.60 | 89.2 / 0.660 / 3.60 | 88.3 / 0.612 / 1.80 | 89.4 / 0.696 / 5.20 |

**default-credit**

| method | `acc` | `J_beta0.001` | `J_beta0.01` | `auc_budget4` |
|---|---|---|---|---|
| *unit costs* | | | | |
| CART | 80.9 / 0.696 / 1.38 | 80.9 / 0.701 / 1.75 | 80.9 / 0.696 / 1.38 | 80.9 / 0.733 / 4.00 |
| EC4.5 (ZG) | 80.2 / 0.690 / 8.57 | 80.5 / 0.717 / 9.25 | 80.4 / 0.709 / 8.70 | 79.7 / 0.657 / 8.54 † |
| Optimal-J (ours) | 80.9 / 0.693 / 1.23 | 81.3 / 0.696 / 1.55 | 81.0 / 0.694 / 1.35 | 81.2 / 0.705 / 2.85 |
| Hybrid (ours) | 80.7 / 0.706 / 2.13 | 81.3 / 0.709 / 2.57 | 81.1 / 0.712 / 2.39 | 81.2 / 0.714 / 2.47 |
| *random costs* | | | | |
| CART | 80.9 / 0.696 / 8.91 | 80.9 / 0.696 / 8.91 | 80.4 / 0.691 / 8.48 | 80.9 / 0.721 / 19.51 |
| EC4.5 (ZG) | 80.2 / 0.717 / 28.60 | 80.0 / 0.704 / 26.88 | 79.5 / 0.688 / 24.89 | 79.7 / 0.695 / 25.21 † |
| Optimal-J (ours) | 80.6 / 0.656 / 4.07 | 80.9 / 0.686 / 5.82 | 79.0 / 0.563 / 0.92 | 81.4 / 0.706 / 8.92 |
| Hybrid (ours) | 80.1 / 0.633 / 3.30 | 80.6 / 0.666 / 5.06 | 79.5 / 0.593 / 2.53 | 80.8 / 0.683 / 6.36 |

† EC4.5 is over budget: its λ grid has no tree under about 8 tests on bank/default with unit costs (0/5 seeds within budget), and only 2/5 (bank) and 1/5 (default) seeds fit with random costs. Its row is then its cheapest configuration, not a feasible one.

**What changes.**
- **The 0.585 AUC was mostly the rule.** With a small cost weight (β = 0.001) or an AUC objective under a 4-test budget, Optimal-J's bank AUC rises to 0.74–0.79 (unit) and 0.71–0.76 (random), at 0.4–0.6 points *higher* accuracy. Its cost rises with it (1.0 → 2.8–2.9 tests; 3.1 → 6.2–9.3 with random costs) but stays at 0.24–0.40 × EC4.5's.
- **It does not close the AUC gap on bank.** EC4.5's deep trees keep the best AUC (0.86–0.90 with unit costs). More telling, at the *same* 4-test budget, a depth-capped C4.5 reaches 0.857, against 0.823 for the hybrid and 0.793 for Optimal-J. Optimal-J minimises errors, and on a 12%-positive dataset almost every error-optimal leaf predicts the majority class, so the tree is not built to rank. Its advantage is cost at a given accuracy, not ranking quality at a given cost.
- **On default-credit the rule matters little.** All methods sit at AUC 0.66–0.73 under every rule except β = 0.01 with random costs. Under `auc_budget4`, Optimal-J and the hybrid are within 0.04 AUC of the best method (CART, which uses the whole budget), at 0.3–0.35 × EC4.5's cost.
- **A large cost weight selects "test nothing".** With β = 0.01 and random costs, one average test (5.5) is worth 5.5 points of error, more than any split buys on bank: Optimal-J then picks the single leaf (cost 0, AUC 0.5, majority-class accuracy). That is the correct answer under that utility, which is why β has to come from the application.
- **The cost ranking is robust.** One of our two methods is the cheapest in 11 or 12 of the 12 (dataset, cost) settings under every rule except `auc_budget2` (9 of 12; Optimal (errors) and C4.5 take the other 3). Optimal-J's median cost ratio to EC4.5 is 0.30–0.42 under every rule.
- **On the deep datasets a budget narrows the accuracy gap.** With unit costs, the J rule at β = 0.001 changes almost nothing on tic-tac-toe, spambase and letter. Under a 4-test budget, CART and C4.5 lose their depth: Optimal-J is within 1 point of the best within-budget method on spambase and letter (unit costs), but tic-tac-toe stays 8 points behind CART (79.8 vs 87.7). Full numbers in the per-rule tables.

**EC4.5 with a depth cap (added 12 Dec 2026).** The budget rule was unfair to EC4.5 as gridded: λ alone cannot make it shallow. `selection.py` now adds one more method, "EC4.5 + depth cap", whose candidates are the 9 uncapped EC4.5 configurations plus the 27 capped fits from `h1_gap.py --run-capped` (λ × max_depth ∈ {2, 3, 4}). Capped fits exist only for breast-w, bank and default, so the method appears only there. The plain EC4.5 rows, and every number above, are unchanged (checked: identical to the previous run).

![Selection under a 4-test budget](figures/selection_budget.png)

| `auc_budget4`, test AUC / cost (seeds within budget) | bank unit | bank random | default unit | default random |
|---|---|---|---|---|
| EC4.5 (λ only) | 0.864 / 8.00 (0/5) | 0.813 / 23.39 (2/5) | 0.657 / 8.54 (0/5) | 0.695 / 25.21 (1/5) |
| EC4.5 + depth cap | 0.857 / 4.00 (5/5) | 0.809 / 11.74 (5/5) | 0.730 / 4.00 (5/5) | 0.726 / 12.66 (5/5) |
| Optimal-J (ours) | 0.793 / 2.90 | 0.758 / 9.26 | 0.705 / 2.85 | 0.706 / 8.92 |
| Hybrid (ours) | 0.823 / 3.28 | 0.696 / 5.20 | 0.714 / 2.47 | 0.683 / 6.36 |

- With a depth cap, EC4.5 fits the budget on every seed, and at that budget it has the **best or second-best AUC among the methods within budget** in all four settings (best on default with random costs). Its accuracy is within 0.7 points of Optimal-J's (slightly lower).
- Optimal-J stays **cheaper** (0.7–0.8× the capped EC4.5's cost) but ranks worse by 0.02–0.06 AUC. This confirms the reading above: the exact tree's advantage is cost at a given accuracy, not ranking at a given budget.
- Under the main `acc` rule the capped variant mostly picks a depth-2 tree (bank and default unit: cost 2.00, the same tree C4.5 picks), so the main table's conclusions do not change.
- Full tables: the "EC4.5 + depth cap" rows of [`results/summary_selection_<rule>.md`](results/) and [`results/selection_comparison.md`](results/selection_comparison.md).

## Attribute-level costs

**Model.** Every original column gets one cost. Its one-hot levels and k-means bins share it, and an example pays it once, however many of those bins its path tests. The per-test model used everywhere else in this report charges each bin again.

**Solver.** The exact DP is the one of §2.1 with the paid set P in the state: J(D, d, P). A split on f costs β·|D|·c(f) only if f's attribute is not in P, and its children get P ∪ {attribute of f}. Details:
- P is a bitmask, kept to attributes with at least two tests. Under per-test costs it is always empty, so nothing changes there: same keys, same trees, and the 415 earlier tests still pass.
- The bounds carry over with P in their key (derivation §7.4). The cheap bound treats tests as possibly free when P ≠ ∅.
- The depth-2 solver takes an F × F child-cost matrix (numpy path only).
- EC4.5 takes the cost at the node, 0 for an already-paid attribute. Free tests go first. ZG's O(log n) bound is not claimed for this variant.

**Experiment (real data, depth 3, random attribute costs in {1..10}, 5 seeds, β grid × m ∈ {1, θN}).** Run on 13 Dec 2026 with `python experiments/attr_costs.py` (50 s on a 4-core Linux machine): [`results/attr_costs.csv`](results/attr_costs.csv) (every fit), [`results/attr_costs_paired.csv`](results/attr_costs_paired.csv) (both exact trees at the same β, m), [`results/attr_costs_summary.csv`](results/attr_costs_summary.csv) (selected trees). The synthetic stand-in versions (`*_synthetic*`) are kept for comparison.

| dataset | J gain of the attribute optimum (same β, m) | configs where the trees differ | per-test accounting ÷ true cost, selected per-test trees |
|---|---|---|---|
| breast-w | mean 4.0%, max 15.2% | 42 / 60 | Optimal-J 1.16×, EC4.5 1.21× |
| bank | mean 0.32%, max 3.1% | 16 / 60 | Optimal-J 1.16×, EC4.5 1.35× |

Selected trees (rule of §4.1 with attribute-level validation cost; test accuracy / attribute-level cost):

| dataset | Optimal-J, per-test | Optimal-J, attribute-level | EC4.5, per-test | EC4.5, attribute-level |
|---|---|---|---|---|
| breast-w | 92.9% / 6.48 | 93.1% / 5.04 | 91.7% / 6.59 | 91.7% / 5.91 |
| bank | 89.5% / 4.50 | 89.7% / 5.22 | 88.3% / 4.41 | 88.3% / 4.24 |

**How to read it.**
- The attribute optimum never has a higher attribute-level J than the per-test optimum (checked on every row). The real gains are larger than on the stand-ins (breast-w: 4.0% mean vs 0.95%), because real columns have more informative bins.
- When the two trees differ, the attribute solver mostly **buys accuracy with already-paid bins**: higher training accuracy in 32 of 42 differing configurations on breast-w (15 of 16 on bank), lower cost in 17 (4). The largest case (breast-w seed 2, β = 0.01): 94.9% vs 92.2% training accuracy, for 4.9 vs 4.0 cost. So the per-test model under-uses multi-bin splits of one attribute.
- After selection, the attribute-aware Optimal-J is 22% cheaper than the per-test one on breast-w at the same accuracy; on bank the selected tree is slightly more accurate and slightly more expensive, within seed noise.
- Per-test accounting overstates the true bill by about 16% for Optimal-J and 21–35% for EC4.5's deeper trees. The cost tables in §4 are therefore conservative for every method, and more so for EC4.5.
- The fit time is about the same (bank: 0.27 vs 0.29 s per depth-3 fit).

## Real test costs

**Data and prices.** Three UCI medical datasets for which Turney (1995) published the price of every test (JAIR 2, 369–409, Appendix A, Tables 17, 19, 21; the `costs/*.cost` files distributed with the UCI data). Prices are Canadian dollars from the Ontario Health Insurance fee schedule. They are hard-coded in `costtree/data.py` (`TURNEY_COSTS`) and selected with `load_split(name, seed, "real")`.

| dataset (OpenML id) | rows / train | tests | prices |
|---|---|---|---|
| heart-cleveland (49) | 303 / 212 | 13 | $1 (age, sex, chest pain, blood pressure), $5.20–7.27 (blood), $15.50 (ECG), $87.30 (exercise test), $100.90 (fluoroscopy), $102.90 (thallium) |
| hepatitis (55) | 155 / 108 | 19 | $1 (history and exam, histology question), $7.27 (four blood tests), $8.30 (protime) |
| pima-diabetes (37) | 768 / 537 | 8 | $1, except glucose $17.61 and insulin $22.78 |

- Costs are **attribute-level** (Thursday's mode, "Attribute-level costs"): a patient pays a test once, however many of its bins the path uses. Optimal-J and EC4.5 optimise that directly; CART ignores costs. The hybrid has no attribute-level mode yet, so it is fitted with per-test costs and scored like the others.
- We use Turney's standalone prices and **ignore his group discounts** (a second blood test from the same draw, or a second reading of the same exercise test, is cheaper). Every cost below is therefore an upper bound on Turney's accounting; the exercise-test group on heart is where this matters most.
- Prices are integers in cents for the solver. β is quoted per dollar: β = 0.001/$ means $1,000 of tests are worth one error. Grid: β ∈ {0.0001, …, 0.1}/$ (7 values), α as in §4.1, m ∈ {1, θN}, d ∈ {2, 3, 4}. Hybrid: top 1–2 levels, exact depth 3, β ∈ {0.001, …, 0.03}/$.
- Selection is the rule of §4.1 (best validation accuracy − 1%, then lowest validation cost). The validation sets are tiny (30 / 15 / 77 rows), so expect noisy selection.

**Data.** Run on 13 Dec 2026 with `python experiments/real_costs.py` (2 min 19 s, 4-core Linux, Numba). api.openml.org was unreachable from that machine, so the three tables were read from the Weka ARFF files that OpenML 37, 49 and 55 were created from (`experiments/arff_cache.py` writes them into `data_cache/` in the format of the loader's OpenML fallback). Their row counts, class balance and missing values match the OpenML versions (heart 303 rows, 165/138, 7 missing; hepatitis 155, 123/32, 167 missing; pima 768, 500/268). Files: [`results/real_costs.csv`](results/real_costs.csv) (every configuration), [`results/real_costs_summary.csv`](results/real_costs_summary.csv), [`results/real_costs_h1_summary.csv`](results/real_costs_h1_summary.csv); figure: [`figures/real_costs.png`](figures/real_costs.png).

**Results** (selected tree per seed, mean of 5 seeds; test accuracy / expected $ per patient, attribute-level):

| real data, 5 seeds | CART | EC4.5 | Optimal (errors) | Optimal-J | hybrid |
|---|---|---|---|---|---|
| heart | 83.9% / $181 | 70.8% / $17.7 | 80.0% / $177 | 78.4% / $82.7 | 77.7% / $4.5 |
| hepatitis | 76.9% / $7.9 | 73.8% / $4.0 | 78.8% / $8.6 | 83.1% / $0.68 | 74.4% / $3.2 |
| pima | 74.7% / $21.5 | 62.5% / $6.2 | 75.3% / $22.1 | 74.8% / $22.0 | 66.2% / $3.7 |

Majority-class accuracy: heart 54.5%, hepatitis 79.4%, pima 65.1%. Test sets have 61 / 31 / 154 patients, so one patient is 1.6 / 3.2 / 0.6 points; the standard deviations over seeds are 1–11 points (summary CSV).

Optimal-J's trade-off curve (for each β, the validation rule picks d, α, m; mean of seeds):

| β per $ | 0.0001 | 0.0003 | 0.001 | 0.003 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|---|---|---|
| heart | 83.0% / $130 | 76.4% / $60 | 75.7% / $16.5 | 76.7% / $2.8 | 76.1% / $2.5 | 76.7% / $1.5 | 77.7% / $1.0 |
| hepatitis | 81.2% / $7.1 | 81.2% / $7.1 | 81.2% / $7.1 | 81.2% / $4.3 | 80.6% / $2.5 | 80.6% / $1.7 | 78.1% / $0 |
| pima | 74.5% / $22.5 | 74.8% / $18.8 | 74.3% / $16.6 | 74.8% / $15.7 | 67.1% / $2.3 | 66.6% / $1.4 | 64.9% / $0 |

H1 with real prices (EC4.5 cost ÷ cheapest exact tree of equal or better training accuracy, selected λ, median over seeds; ln n_train = 5.36 / 4.68 / 6.29): capped at depth 2/3/4, heart 1.48 / 1.83 / 2.33, hepatitis 1.76 / 2.53 / 2.15, pima 1.29 / 1.51 / 1.86. Uncapped EC4.5 (depth 7–15) is out of reach of the depth ≤ 4 pool on 13 of 15 seeds; on the 2 hepatitis seeds where it is not, the gap is 0.34 (the grid caveat below).

**How to read it.**
- **Heart: the last 5–6 points cost about $130 per patient.** With only the $1 questions (age, sex, chest pain, blood pressure), Optimal-J at β = 0.1/$ reaches 77.7%, and the depth-2 EC4.5 77.7% at $1.44. The 83–84% trees (CART, Optimal-J at β = 0.0001/$) use the thallium scan, fluoroscopy or exercise test ($87–103), which matches the literature, where those tests are among the most informative. The selected Optimal-J (78.4% / $83) sits between the two ends because 30 validation patients cannot separate them reliably (seed std $68).
- **Pima: the ratio criterion skips the test that matters.** Glucose ($17.61) carries most of the signal. Optimal-J keeps it for β ≤ 0.003/$ and matches CART (74.8% vs 74.7%); EC4.5 divides gain by cost, so at every λ and depth cap it builds trees from the $1 tests and stays at 62–68%, near the 65% majority rate. The hybrid inherits EC4.5's top levels and the same problem (66.2%).
- **Hepatitis: cheap questions are enough.** Optimal-J's selected trees have 0–2 splits, mostly on $1 history and exam questions (83.1% at $0.68), better than every other method, but with 31 test patients the differences between methods are 1–2 patients.
- **Uncapped EC4.5 is the weakest method here.** Its deep trees (depth 7–15 on 108–537 training rows) overfit: 71% on heart vs 78% for the depth-2 EC4.5 at a tenth of the cost. Capping depth is worth more than tuning λ on small data.
- **H1 again: depth-matched gaps are small.** With real prices, capped EC4.5 is 1.3–2.5× (median per depth) more expensive than the cheapest exact tree of equal training accuracy, well below ln n (4.7–6.3), as in the H1 section.
- Per-test accounting would overstate the bill by up to 1.6× (pima; column `test_cost_test`), most for the trees that re-test glucose and for EC4.5.
- H1 values below 1 mean the EC4.5 tree is cheaper than every exact tree in the finite (β, α, m) grid with the same accuracy: the grid's reference is not the true constrained optimum (same caveat as in the H1 section). ∞ (one seed each on hepatitis depth 3 and pima depth 2) means the exact reference is a single leaf at cost 0.
- Run time: under 1 s per fit, 139 s for everything.

## 6. What we would do with more time

Done since the first version of this report: the Numba depth-2 solver, depth-5 runs, the H1 gap (uncapped, capped, with depth-5 references), cost-sensitive selection (now with depth-capped EC4.5), attribute-level costs and real test costs, both on real data. What is left, most important first:

1. **Speed, for depth 5–6 and the deep datasets.** Depth 5 runs in seconds on breast-w and 9–13 min per fit on bank at β = 0.003, but times out (> 15 min) on default and on bank at β = 0.0003 (§4.2). With the counts in Numba, the Python recursion and cache are now most of the time: port them to C++ or Numba, or patch MurTree itself. The extension only changes the leaf and split costs (§2.2). This is also what H1 needs on tic-tac-toe, spambase and letter, where no depth-≤ 4 tree reaches EC4.5's accuracy.
2. **A tighter H1 reference.** Replace "cheapest tree in a finite grid" by the true min{cost : training accuracy ≥ a}, e.g. a constrained solve or a bisection on β per target accuracy. That turns the reported lower bounds into exact gaps.
3. **Ranking-aware leaves on imbalanced data.** Even with a cost-sensitive rule, a depth-capped greedy tree ranks better than Optimal-J at the same budget (cost-sensitive selection). A weighted or AUC-aware leaf objective is the natural next experiment.
4. **Better upper bounds where they matter.** Feed the greedy bound into the *depth-2 solver*, e.g. skip pair counts when the cheap bound exceeds the budget. That is where the time goes, so the warm start could help there.
5. **Hybrid with attribute-level costs** (frontier subtrees need their path's paid set), the attribute case in the Numba kernel, Turney's group discounts (a set-dependent cost, like the paid set of derivation §7), and repeated cross-validation for the small medical datasets, where one test example is 0.5–3 points.
6. **Deeper hybrid:** search the frontier depth and exact depth jointly. Use the hybrid's tree as a warm start for a deeper exact search.

## 7. Reproducing

```bash
pip install -r requirements.txt          # Python 3.12 (the 10 Dec local runs used 3.14)
python -m pytest tests                   # 889 tests (9 oracle tests skip without the env vars below)
python experiments/run_experiments.py --jobs 3    # results/raw/<method>/*.csv, resumable
python experiments/analyze.py                     # results/*.csv, results/summary_*.md, figures/{pareto,summary,runtime}*.png
python experiments/speedup.py                     # results/speedup.csv (Numba vs numpy backend, §4.5)
python experiments/depth5.py --jobs 3             # results/depth5*.csv: Optimal-J at depth 5 (~105 min on the laptop)
python experiments/h1_gap.py --run-capped         # capped EC4.5 fits, then the H1 gap with depth-5 references, figures/h1_gap.png
python experiments/selection.py                   # results/summary_selection_*.md, figures/selection_budget.png (reads the capped fits)
python experiments/attr_costs.py                  # results/attr_costs*.csv: attribute-level vs per-test costs, depth 3 (minutes)
python experiments/real_costs.py                  # results/real_costs*.csv: Turney's real test costs, all methods + H1 (~2 min)
```

- Run `h1_gap.py --run-capped` before `selection.py`: the selection script adds the capped EC4.5 fits when `results/raw/ec45_capped/` exists. `h1_gap.py` without the flag reuses existing capped fits.
- `attr_costs.py` and `real_costs.py` with `--synthetic` reproduce the stand-in versions (`*_synthetic*`) without network access. `real_costs.py` also draws `figures/real_costs.png`.
- Datasets are downloaded from OpenML on first use and cached in `data_cache/` (not in the repository). Without OpenML access: copy an existing `data_cache/sklearn/` from a machine that has it (the attribute-level run used the laptop's cache for breast-w and bank), and for the medical datasets run `python experiments/arff_cache.py heart-c.arff 49` (likewise `hepatitis.arff` 55, `diabetes.arff` 37) on Weka's ARFF files.
- Oracle tests:
  - set `MURTREE_EXE` to a compiled MurTree binary (github.com/MurTree/murtree);
  - set `ZG_CODE_DIR` to a checkout of Zhang & Gionis' code.
- All seeds are fixed. Re-running gives identical accuracy, cost and trees; times vary with the machine. Re-running `analyze.py` and `h1_gap.py` on 12 Dec 2026 (Linux, Python 3.13) reproduced every committed CSV exactly, up to row order.
