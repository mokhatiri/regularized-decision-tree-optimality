# Phase 0 — Checking the theory before writing code

This note checks every theoretical claim in the project brief against the two papers.
For each claim we either prove it or show that it fails and give a corrected version.
**The code uses only the corrected versions.**

| # | Claim | Verdict |
|---|-------|---------|
| 1 | The recursion for J is correct; caching on (examples at the node, remaining depth) is valid | **Holds** (given per-binary-test costs, §1.4) |
| 2 | MurTree's depth-2 solver extends to J using only frequency counts | **Holds** |
| 3a | Similarity bound `J(D_old) − |D_out|·(1 + β·d·c_max)` | **Fails for m ≥ 2** (counterexample). It holds for m = 1, and for any m when `D_new ⊆ D_old` |
| 3b | MurTree's cache bound "no tree within UB ⇒ LB = UB + 1" (and the refined RLB) | **Holds only for integer objectives.** Fixed by computing J exactly in integer units |
| 4 | Hybrid's expected cost ≤ (1+ε) × greedy's, so it "inherits O(log n)" | **The inequality holds.** "Inherits the guarantee" needs three caveats (§4.3) |
| — | (Part 2) Greedy tree's J is a valid initial upper bound | **Fails as stated.** Valid only after making the greedy tree feasible (depth ≤ d, leaves ≥ m) |
| 7 | (Evening 5) Attribute-level costs, paid once per path: exact DP with the paid-attribute set in the cache key | **Holds** (§7) |

---

## 0. Setting and notation

* Training data D: a multiset of examples with binary features F and class labels.
  Identical feature vectors are merged into one *row* `u` with class counts `n_u^y` and weight `n_u = Σ_y n_u^y`.
  Every quantity below is a weighted sum over rows, so merging is lossless.
  Unlike Zhang & Gionis (ZG), we do **not** relabel duplicates to their majority class in J; we keep the true counts.
* `|D| = Σ_u n_u`. `D(f)` and `D(¬f)` are the examples with feature f = 1 and f = 0.
* Each binary test f has an integer cost `c(f) ≥ 1`. `c(T, x)` is the sum of the costs of the tests on x's root-to-leaf path.
* `leaf(D) = |D| − max_y |D^y|` is the error count of a single majority leaf.
* Objective, for α, β ≥ 0:

      J(T; D) = Σ_{x∈D} [ 1{T misclassifies x} + β·c(T, x) ] + α·(#split nodes of T)

  Dividing by N = |D| gives `J/N = error rate + β·(expected test cost) + (α/N)·#splits`.
  So β directly prices one unit of expected cost against one unit of error *rate*, and does not depend on N.
  ZG's expected cost with the empirical distribution p(x) = n_x/N is exactly `Σ_x c(T,x)/N`.
* **Feasible tree** for (D, d, m): depth ≤ d, and every split has both children with weight ≥ m (m ≥ 1).
  For a non-root node, "every leaf has ≥ m examples" is equivalent:
  a node's weight is the sum of its leaves' weights, so leaves ≥ m implies children ≥ m, and the converse holds trivially.
  A single leaf is always feasible.
  With m ≥ 1, degenerate splits (an empty child) are automatically excluded, as in MurTree (Prop. 2).
* `J(D, d)` = the minimum of J over feasible trees.

Note: θ in ZG is a **stopping rule** ("do not split S if p(S) ≤ θ").
It is not a minimum leaf size, because a node with p(S) > θ may be split into arbitrarily small children.
Our m and ZG's θ are different constraints. This matters for Part 2 (§5) and Part 3 (§4).

---

## 1. Claim 1 — the recursion and caching

### 1.1 Decomposition lemma
Let T have root test f, left subtree T_L (on D(¬f)) and right subtree T_R (on D(f)). Then

    J(T; D) = β·c(f)·|D| + α + J(T_L; D(¬f)) + J(T_R; D(f)).

*Proof.* MurTree's Property 1 says D(¬f) and D(f) partition D.
- **Errors.** Every x reaches exactly one subtree, and that subtree classifies it. So errors add up.
- **Splits.** #splits(T) = 1 + #splits(T_L) + #splits(T_R).
- **Cost.** Every x passes through the root and pays c(f), then pays the costs inside its own subtree: c(T, x) = c(f) + c(T_child(x), x). Summing over x gives β·c(f)·|D| plus the two subtree cost sums. ∎

### 1.2 The recursion
For d ≥ 1, with `F_m(D) = { f : |D(f)| ≥ m and |D(¬f)| ≥ m }`:

    J(D, 0) = leaf(D)
    J(D, d) = min{ leaf(D),  min_{f ∈ F_m(D)} [ β·c(f)·|D| + α + J(D(¬f), d−1) + J(D(f), d−1) ] }

*Proof.*
- **(≥)** Every feasible tree is either a leaf, or has a root f ∈ F_m(D) whose subtrees are feasible for (D(¬f), d−1, m) and (D(f), d−1, m). By the lemma its value is at least the bracket for that f.
- **(≤)** Put optimal subtrees under any f ∈ F_m(D). The result is feasible (depth ≤ d, root children ≥ m, subtrees feasible), and its value equals the bracket. ∎

### 1.3 Caching is valid
The right-hand side depends only on the multiset of examples at the node (rows and counts), the remaining depth d, and the global constants (α, β, m, c).
It does not depend on the path from the root:
- No test cost depends on earlier tests.
- Repeating a test on a path is never feasible (one child would be empty, and m ≥ 1).
- m is a constraint on the node's own children.

So `(set of row ids at the node, d)` is a sound cache key, exactly as in MurTree's dataset cache (§4.5.2).
MurTree's Property 2 (order independence) holds too: D(f)(g) = D(g)(f).

### 1.4 Where Claim 1 would break (and why we don't hit it)
Suppose costs were attached to the **original attribute** with "pay once" semantics.
For example, after measuring *age* once, the other one-hot bins of *age* would be free.
Then c(T, x) would depend on which attributes were already paid higher up the path.
J would no longer be a function of (D, d) alone, and the cache key would also need the set of already-paid attributes.
We follow ZG's code instead (`tree.py`: `self.c = dict(zip(tests, cost))`): **costs are per binary test**.
So Claim 1 holds as stated. We mention this in the report as a modelling limitation.
*Update (evening 5):* the attribute-level variant is now implemented as an option; §7 gives the recursion with the paid set in the state.

---

## 2. Claim 2 — extending MurTree's depth-2 solver

Fix a node with data D. Let `FQ^y(f)` and `FQ^y(f, g)` be the *weighted* per-class counts of examples with f = 1, and with f = g = 1.
MurTree's Eqs. 2–5 give every polarity combination, for example `FQ^y(¬f, g) = FQ^y(g) − FQ^y(f, g)`.
Summing over y gives the weights `|D(¬f, g)|` and so on.

For a root f and a left child g (acting on D(¬f)), the best left subtree is:

    L(f) = min{ leaf(D(¬f)),
                min_{g : |D(¬f,g)| ≥ m, |D(¬f,¬g)| ≥ m}  α + β·c(g)·|D(¬f)| + CS(¬f,¬g) + CS(¬f,g) }

where `CS(a, b) = |D(a,b)| − max_y FQ^y(a,b)` is MurTree's Eq. 6, generalised to k classes.
`R(f)` is defined the same way on D(f).
The depth-2 optimum is then:

    J(D, 2) = min{ leaf(D),  min_{f ∈ F_m(D)} β·c(f)·|D| + α + L(f) + R(f) }

The depth-1 optimum is the same expression with L and R replaced by the leaf values.

Every new term (`c(g)`, `|D(¬f)|`, `|D(f)|`, the feasibility weights `|D(±f, ±g)|`) is either a constant or a sum of the per-class counts.
These are exactly the counts MurTree already computes.
Left and right subtrees are still optimised independently: this is Property 1 together with the decomposition lemma.
So the O(|F|²) second phase (Prop. 5) is unchanged.

**Claim 2 holds.**

One difference from MurTree: it fixes the number of split nodes (1, 2 or 3) and minimises errors.
We have no node-count budget; the α·#splits penalty replaces it.
So "leaf" is simply one more option in every min above.
(MurTree's Algorithm 6 is not needed: the penalty is additive and sits directly inside the recursion.)

Implementation: for k classes, `FQ^y(f,g)` is `Xᵀ diag(n^y) X`, one matrix product per class.
When the depth-3 loop splits on f, we compute the counts on the smaller child with a matrix product and get the larger child's counts by subtraction: FQ(D(¬f)) = FQ(D) − FQ(D(f)).
This is MurTree's incremental idea (§4.3.3) in a form that suits numpy.

---

## 3. Claim 3 — lower bounds

### 3a. Similarity bound: **fails for m ≥ 2**

Proposed bound: `LB(D_new) = J(D_old) − |D_out|·(1 + β·d·c_max)`.
Here `D_out = D_old \ D_new`, `D_in = D_new \ D_old`, `D_same = D_old ∩ D_new`, and the depth budget is d for both sets.
MurTree's proof (Eqs. 10–14) has two steps.

**Step A (removing examples): holds for every m.**
We show `J(D_old) ≤ J(D_same) + |D_out|·(1 + β·C_d)`, where C_d is the sum of the d largest test costs (≤ d·c_max).

*Proof.* Let T\* be optimal for D_same, and run D_old through it.
- **Feasible.** Every node's weight can only grow, so children with ≥ m stay ≥ m. Depth and number of splits are unchanged.
- **Errors.** With the leaf labels kept fixed, each added example adds at most 1 error. Relabelling to the majority can only reduce errors.
- **Cost.** Each added example pays at most β times the cost of one root-to-leaf path. Such a path has at most d *distinct* tests (a repeated test is infeasible), so it costs at most C_d.

So `J(D_old) ≤ J(T*; D_old) ≤ J(D_same) + |D_out|(1 + βC_d)`. ∎

Two refinements:
- C_d (the sum of the top-d costs) is tighter than d·c_max and still valid.
- Step A also works with a stored *lower bound* `lb(D_old) ≤ J(D_old)` in place of the exact optimum, since `J(D_same) ≥ J(D_old) − k ≥ lb(D_old) − k`. MurTree uses only exact optima.

**Step B ("adding examples cannot lower J"): holds for m = 1, FAILS for m ≥ 2.**

- *m = 1, proof.* Let T be optimal for D_new, and restrict it to D_same.
  The only way to become infeasible is for a child to become empty. Contract each such split: replace the node by its non-empty child, or by a leaf if nothing reaches it.
  Contraction leaves errors unchanged (no example went into the empty branch), removes one α, and removes c(f) from the paths of the examples that passed. So J does not increase.
  Restriction only removes error and cost terms.
  Hence J(D_same) ≤ J(D_new). ∎

- *m ≥ 2, counterexample* (one feature f, d = 1, m = 2, α = β = 0):

  | row | f | y |
  |-----|---|---|
  | a | 0 | 0 |
  | b | 0 | 0 |
  | c | 1 | 1 |
  | e | 1 | 1 |

  - With `D_same = {a, b, c}`, splitting on f gives children of size 2 and 1. That violates m = 2, so the only feasible tree is a leaf: **J(D_same) = 1.**
  - With `D_new = D_same ∪ {e}`, splitting on f is feasible and perfect: **J(D_new) = 0.**

  Adding one example lowered J. With `D_old = D_same` (so D_out = ∅), the proposed bound gives LB = 1 > 0 = J(D_new). **The bound is invalid.**
  With small α, β > 0 it is still invalid: J(D_new) = α + 4β·c(f) < 1.

  The violation is not bounded by any constant per added example.
  Take m rows (f=0, y=0) and m−1 rows (f=1, y=1): J(D_same) = m−1.
  Adding one row (f=1, y=1) makes J(D_new) = α + β·(2m)·c(f).
  So J can drop by about m − 1 when a single example is added.
  No correction of the form "subtract k·|D_in|" with k independent of m can fix this.

**Corrected bound (used in the code):**

    LB_sim(D_new) = lb(D_old) − w(D_out)·(1 + β·C_d)        (all weights in examples)

This is valid when **m = 1**, or **for any m when D_in = ∅** (that is, D_new ⊆ D_old, so D_same = D_new and Step B is not needed).
When m ≥ 2 and D_in ≠ ∅, the bound is switched off.

The subset case is not rare. With one-hot bins, sibling datasets such as D(¬bin₁) ⊇ D(bin₂) are nested.
`tests/test_bounds.py` checks the corrected bound on thousands of random subproblems.
It also checks that the uncorrected bound *does* fail on the counterexample, so the claim stays visibly refuted.

### 3b. MurTree's cache lower bound "infeasible under UB ⇒ LB = UB + 1"

Algorithm 2, line 25 relies on misclassifications being integers.
With real α, β, a failed search under UB only proves J > UB, not J ≥ UB + 1.
**Fix:** compute J exactly in integer units. α and β are rounded to multiples of 10⁻⁶ (`SCALE = 10⁶`), and

    J_int = SCALE·errors + round(SCALE·α)·#splits + round(SCALE·β)·Σ_x c(T,x)

Every term is an integer (weights and costs are integers), so J > UB implies J ≥ UB + 1 exactly.
Python integers have unbounded precision, so there is no overflow.
This also removes all floating-point ties from the brute-force tests.

The refined bound (MurTree Eqs. 15–17) uses only the recursion of §1.2 on the *same* dataset, so it carries over for any m:

    RLB(D, d) = min{ leaf(D),  min_{f ∈ F_m(D)} β·c(f)·|D| + α + LB(D(¬f), d−1) + LB(D(f), d−1) }
    J(D, d) ≥ max{ RLB(D, d), UB + 1 }   when the search under UB failed.

### 3c. Extra cheap bounds (valid for any m; used in the code)
All terms of J are non-negative, so:
- Any tree with a split costs at least `α + β·c_min·|D| + irr(D)`, where `irr(D) = Σ_u (n_u − max_y n_u^y)`.
  irr(D) counts errors that no tree can avoid, because identical rows always reach the same leaf.
  Hence `J(D,d) ≥ min{ leaf(D), α + β·c_min·|D| + irr(D) }`, and if `leaf(D) ≤ α + β·c_min·|D| + irr(D)`, the leaf is optimal.
- A split on f alone costs at least `α + β·c(f)·|D|`. A feature for which this exceeds the remaining budget is skipped.
- `J(D, d) ≥ irr(D)`.

---

## 4. Claim 4 — the hybrid's (1+ε) cost guarantee

### 4.1 Procedure (as implemented)
1. Grow ZG's greedy tree T_G **to completion**: stop only when a node is homogeneous (on majority-relabelled rows), p(S) ≤ θ, or no tests remain.
2. Let S₁, …, S_r be the internal nodes of T_G at depth k (the frontier). Write T_G(S_j) for the greedy subtree below S_j, and `C(T; S) = Σ_{x∈S} p(x)·c(T, x)` for the cost contributed inside a subtree.
3. For each j, solve the depth-≤3 problem on the data of S_j exactly with J, giving T_E(S_j).
4. Replace T_G(S_j) by T_E(S_j) iff **J(T_E; S_j) < J(T_G(S_j); S_j)** and **C(T_E; S_j) ≤ (1+ε)·C(T_G(S_j); S_j)**.

### 4.2 The inequality holds
Every x reaches exactly one frontier node, or stops above the frontier. The top part of the tree is unchanged. So

    c(T_H) = c_top + Σ_j C(chosen_j; S_j) ≤ c_top + (1+ε)·Σ_j C(T_G(S_j); S_j) ≤ (1+ε)·c(T_G),

using c_top ≥ 0. The bound is in fact slightly stronger: `c(T_H) ≤ c(T_G) + ε·Σ_j C(T_G(S_j); S_j)`.
By ZG's Theorem 1 and Corollary 2 (entropy or Gini, θ > 0),
`c(T_G) ≤ 20γ·C*_NGI = O(log n)·C*_NGI`, so

    c(T_H) ≤ (1+ε)·O(log n)·C*_NGI.  ∎

This holds whatever α, β, m are.

### 4.3 Caveats — what "inherits the guarantee" does and does not mean
1. **T_H is not a feasible NGI solution.** NGI (ZG, Problem 1) requires every leaf to be homogeneous or have p(S) ≤ θ.
   T_E's leaves can be impure and heavy. So the inequality compares T_H's cost with the optimum of a *stricter* problem (full identification).
   It is a true statement about cost, but it is **not an approximation ratio for any problem T_H solves**, and it says nothing about accuracy.
   (A single leaf has cost 0 and "satisfies" every such bound.) The honest reading: *the hybrid never pays more than (1+ε) times what the greedy tree pays, and the greedy tree is within O(log n) of the best fully-identifying tree.*
2. **It is a training-distribution statement.** p is the empirical distribution of the (merged) training rows. Nothing is guaranteed about expected cost on test data. We measure that empirically.
3. **The reference must be the full greedy tree.** If T_G were truncated at depth k, the C(T_G(S_j)) would be 0, and the rule would allow only leaves. The code always compares against the complete ZG tree.

Also, if C(T_G(S_j)) = 0 (S_j is a leaf in T_G), only a leaf can be accepted. That is why the frontier consists only of *internal* greedy nodes.

**Verdict:** the inequality c(T_H) ≤ (1+ε)·c(T_G) holds (and is unit-tested). "Inherits the O(log n) guarantee" is correct only in the restricted sense of caveat 1.

---

## 5. Part 2 — the warm start (a correction)

"Use the greedy tree's J as the initial upper bound" is valid only if the greedy tree is **feasible for the exact problem**.
ZG's tree generally is not:
- it is deeper than d;
- θ is a stopping rule, so its leaves can be smaller than m.

If it is infeasible, its J may be *below* J(D, d), and the search would wrongly prune the true optimum.

**Fix:** run the same greedy rule (B + E + λ·D, cost-weighted) under the exact problem's constraints:
- depth ≤ d;
- only tests with both children of weight ≥ m.

This gives T_G^feas. Its J is a valid upper bound:

    J(D, d) ≤ J(T_G^feas)

We call the DP with UB = J(T_G^feas). Its contract is "return an optimal tree if J* ≤ UB", and here J* ≤ UB always holds, so the DP still returns the exact optimum.
The warm start can only change runtime, never the result. `tests/test_optimal.py` checks this.

---

## 6. Two discrepancies found in the reference material (for the report)

1. **ZG code vs. paper, discrimination term.** The paper (Eq. 2 and §3) defines
   `D(d) = p(S)·(h(S) − Σ_v p(S^v)/p(S)·h(S^v))`.
   The released code (`tree.py`, `greedy_asr`) computes `ig = h(S) − Σ_v p(S^v)·h(S^v)` with *unconditional* child probabilities, then `z3 = λ·p(S)·ig`.
   These agree only at the root. Deeper down, the test-dependent part is scaled by an extra factor p(S), which weakens λ's effect.
   We implement the paper's formula by default. `GreedyTree(compat='zg_code')` reproduces the code, and a test checks that our compat mode picks exactly the same tree as the authors' code on the same data.

   *Found while cross-checking:* with the code's formula, a **non-splitting test** (every object takes the same branch) gets
   `ig = h(S) − p(S)·h(S) = h(S)·(1 − p(S)) > 0`, while B = E = 0.
   So for λ > 0, the released code sometimes *chooses a test that does not split the node*.
   That test is paid for by every example reaching the node and achieves nothing.
   Under the paper's formula such a test has D = 0, so Z = 0, and it is never chosen.
   (In our runs this happened at small nodes, e.g. 3 objects with λ = 5.)
   The compat mode reproduces it, so the cross-check is exact.
2. **ZG code, stopping rule.** The code also stops at nodes with ≤ 2 distinct objects (`min_samples_split=2`). This is not in the paper. We expose it as a parameter and use it only in compat mode.

---

## 7. Attribute-level costs, paid once per path

**Setting.** Each binary test f belongs to an original attribute `a(f)` (all one-hot levels and k-means bins of one column).
Each attribute has an integer cost `c(a) ≥ 1`, and `c(f) = c(a(f))`.
Measuring an attribute once reveals all of its tests, so an example pays each attribute on its path once:

    c(T, x) = Σ_{a ∈ A(T, x)} c(a),     A(T, x) = { a(f) : f tested on x's path }.

The objective J is unchanged otherwise. Per-test costs are the special case where every attribute has one test.

### 7.1 Decomposition with a paid set
For a set P of already-paid attributes, let `c_P(f) = 0` if a(f) ∈ P, else c(f), and let `c_P(T, x)` be the cost of x's path when the attributes in P are free.
`J_P(T; D)` is J with c_P in place of c, and J(T; D) = J_∅(T; D).

**Lemma.** If T has root f, left subtree T_L and right subtree T_R, and P' = P ∪ {a(f)}, then

    J_P(T; D) = β·c_P(f)·|D| + α + J_{P'}(T_L; D(¬f)) + J_{P'}(T_R; D(f)).

*Proof.* As in §1.1, errors and splits add up over the partition.
For the cost: x pays a(f) at the root unless a(f) ∈ P. Below the root, a(f) is paid (now or earlier), so x pays exactly the attributes of its subtree path that are not in P'. Hence c_P(T, x) = c_P(f) + c_{P'}(T_child(x), x). Sum over x. ∎

### 7.2 Recursion and cache key
With the same proof as §1.2:

    J(D, 0, P) = leaf(D)
    J(D, d, P) = min{ leaf(D),  min_{f ∈ F_m(D)} [ β·c_P(f)·|D| + α + J(D(¬f), d−1, P') + J(D(f), d−1, P') ] }

and the optimum of the original problem is J(D, d, ∅).
The right-hand side depends only on (D, d, P), so **(rows, d, P)** is a sound cache key. (D, d) alone is not: the same rows can be reached under different paid sets, with different optima. `tests/test_attribute_costs.py::test_cache_key_needs_paid_set` builds such cases (a bin of attribute B duplicates a bin of A). Dropping P from the key makes 14 of its 200 instances fail; with P all pass.

**Reducing P.** A test is never repeated on a path (§1.3). So if an attribute has a single test f and a(f) ∈ P, no test below ever asks whether a(f) is paid. Therefore J(D, d, P) = J(D, d, P ∩ R), with R the attributes that have at least two tests.
The solver keeps P ∩ R as a bitmask. With per-test costs R = ∅, so P is always empty and the cache keys are exactly those of §1.3.
(Finer reductions are possible, e.g. dropping attributes whose remaining tests are constant on D. They are not implemented.)

### 7.3 Depth-2 solver (Claim 2)
At a depth-2 subproblem with paid set P, the root costs `c_P(f)` and a child test g under f costs `c_{P ∪ {a(f)}}(g)`, which is 0 if a(g) ∈ P or a(g) = a(f).
Both are constants given (f, g), so the frequency-count argument of §2 holds unchanged. The child cost is an F × F matrix instead of a vector.
This path uses the numpy solver. The numba kernel takes one cost per test and is used only for per-test costs.

### 7.4 Lower bounds
All bounds are now bounds on J(D, d, P):
- **Cheap bound.** α + β·c_min·|D| + irreducible errors. If P ≠ ∅ after the reduction, some test of D may be free, so c_min is replaced by 0. (A tighter version would use the smallest c_P over the tests that split D.)
- **Cache bound and RLB (§3b).** These are statements about one subproblem, and J is still an integer, so they hold per (D, d, P).
- **Similarity bound (§3a).** The proof needs, for every example, an upper bound on its path cost in a depth-d tree. With paid attributes it is at most the sum of the d largest attribute costs among the attributes not in P, which is ≤ C_d (the sum of the d largest test costs). So the same correction `|D_out|·(1 + β·C_d)` is valid, provided D_old was solved with the **same P**. The solver therefore stores the similarity datasets per (d, P).
- **Warm start (§5).** The greedy tree, made feasible and J-optimally pruned (the pruning uses the lemma of §7.1 with P carried down), is a feasible tree. Its J is a valid upper bound.

**Monotonicity.** c_P(T, x) ≤ c(T, x) for every tree, so the attribute optimum is at most the per-test optimum for the same costs. The tests check this.

### 7.5 Greedy (EC4.5)
The cost in ZG's ratio Z(d) = (B + E + λD)/c(d) becomes `c_P(d)` at a node whose path has paid P.
A free test has an infinite ratio. So among free tests with a positive numerator, the largest numerator wins. Only if there is none are the paid tests ranked by the ratio.
**ZG's O(log n) guarantee is not claimed here.** Their analysis assumes fixed per-test costs; path-dependent costs are outside it.

### 7.6 Not covered
- The hybrid (Part 3) needs the paid set at each frontier node. It raises `NotImplementedError` for attribute costs.
- The numba depth-2 kernel (§7.3).

### 7.7 Verification (`tests/test_attribute_costs.py`)
- **Brute force:** 150 random tiny instances (one-hot data, or random bits with a random grouping), every solver variant and both backends. `tests/bruteforce.py` charges each attribute once per path directly from the path, without the solver's P bookkeeping.
- **Cache key:** 200 instances with duplicated bins (§7.2), checked against brute force.
- **Agreement:**
  - singleton attributes give the same J and the same tree as per-test costs, for the solver and the greedy;
  - on larger instances, all solver variants agree, the reported J equals the evaluated J, and it is ≤ the per-test optimum.
- **Evaluator, pruning and greedy:** a hand-computed path-cost example; prune equals evaluate; free bins are preferred by the greedy.
