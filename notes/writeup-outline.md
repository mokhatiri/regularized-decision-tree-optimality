# Final write-up: one-page outline (due Mon 14 Dec 2026)

Source of every number: `REPORT.md` on branch `evening-work` (13 Dec 2026). Section names below refer to it.

## Sections (suggested length for ~8 pages)

1. **Introduction (0.5 p).** Cost-aware trees: ZG's RIR/EC4.5 has an O(log n) cost guarantee but is greedy; MurTree is exact but cost-blind. Question: exact trees for J = errors + β·expected test cost + α·#splits, and does the combination help? State H1: measure RIR's real approximation gap against the exact expected-cost optimum.
2. **Method (1.5 p).** Objective J and why it decomposes (REPORT §2.1); depth-2 solver extension (§2.2); the hybrid (greedy top + exact subtrees, §2.4). Attribute-level costs as an extension: paid set in the state (derivation §7). Keep proofs in an appendix.
3. **Corrections to the brief (1 p).** Similarity bound false for m ≥ 2, with the 3-row counterexample (§2.3a); integer-objective assumption and the micro-unit fix (§2.3b); warm start needs the constrained greedy (§2.5); hybrid guarantee caveats (§2.4); ZG paper vs code discrepancy (§2.6).
4. **Verification (0.5 p).** Brute force on 150 instances × every solver variant, MurTree and ZG oracles, Numba equivalence, attribute brute force (§3). 889 tests.
5. **Experiments (2.5 p).** Setup (§4.1); main tables (§4.2); Pareto curves (§4.3); hybrid guarantee (§4.4); runtime incl. Numba and depth 5 (§4.5, §4.2).
6. **H1: RIR's measured gap (1 p).** Uncapped vs depth-capped, the "identification vs accuracy" reading, lower-bound caveat ("H1" section).
7. **Selection and real costs (0.75 p).** Cost-sensitive selection incl. capped EC4.5; attribute-level costs (real data, breast-w and bank); Turney's real medical prices on heart, hepatitis, pima ("Real test costs", `figures/real_costs.png`).
8. **Discussion and limits (0.5 p).** REPORT §5 "Losses and caveats", §6 items 1–4.

## Key numbers to cite (pick 3–4)

1. **Cost:** Optimal-J has the lowest expected test cost in 10/12 settings (the hybrid in the other 2); 1.2–9× cheaper than EC4.5, median ~3× (§4.2, §5).
2. **H1 uncapped:** EC4.5 pays 1.3–14.7× (median 5.7×) the training cost of the cheapest equally accurate exact tree on bank + default (19/20 seeds), vs ln n ≈ 10.
3. **H1 capped:** at equal depth (2/3/4) the gap is 0.80–3.96×, median 1.87× (81/90 rows). The big gaps are depth spent on identification, not bad greedy choices.
4. **Accuracy cost of depth ≤ 4:** −15 (tic-tac-toe), −8 (letter), −4.5 (spambase) points vs EC4.5; depth 5 adds only +0.4 on breast-w and times out on default.
5. **Real prices:** on heart, Optimal-J goes from 83% at $130 per patient to 78% at $1; on pima it keeps the $17.61 glucose test (74.8%, = CART) while EC4.5 never buys it (62–68%, majority 65%). Capped EC4.5 H1 gap 1.3–2.5× with real prices.
- Backups: attribute-level costs lower J by 4.0% on breast-w, per-test accounting overstates bills by 16–35%; Numba 1.8–3.6× on real data, same trees; bank AUC 0.585 → 0.79 with a budget rule, but capped greedy 0.857 at the same budget; (1+ε) hybrid bound held in 2,880/2,880 configs.

## Figures to use

- `figures/pareto_unit.png` (or `_random`): the β trade-off and the depth ceiling, one picture.
- `figures/h1_gap.png`: H1, uncapped vs capped vs ln n.
- `figures/selection_budget.png`: AUC vs cost at a 4-test budget (bank, default).
- `figures/real_costs.png`: accuracy vs $ per patient with Turney's prices, all methods + Optimal-J's β path.
- Table: REPORT §4.2 unit-cost table (main result). Optional: `figures/runtime.png` for the warm-start/ablation story.

## Open points to confirm with Fatimazahra (do not contact from here)

1. **Real-cost data source:** done on 13 Dec with real data. The medical tables came from Weka's ARFF files (the source OpenML 37/49/55 were made from; counts match) because OpenML was blocked. Optional: re-run `python experiments/real_costs.py` on a machine with OpenML access to confirm identical numbers.
2. **Branch:** all evening work is on `mokhatiri/.../evening-work` (fork). Agree whether to merge it into her `main` before submission, and who does it.
3. **Framing of H1:** the gap is against "cheapest tree of equal accuracy", not ZG's pure-leaf optimum, so it does not contradict their theorem. Check she agrees with this framing and with calling the numbers lower bounds.
4. **Which costs in the headline:** unit, random, or both; and whether to lead with the main selection rule or the budget rule.
5. **Python version:** results were produced on 3.12 (main run) and 3.14 (10 Dec local runs); `requirements.txt` pins 3.12. Mention or re-pin.
6. **Page limit / format** of the submission and who writes which section.
