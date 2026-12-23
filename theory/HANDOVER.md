# Handover: the mathematics

2026-12-23. Entry point for the mathematical work, without knowledge of the earlier conversations. It was closed and resumed the same day as purely mathematical work, without coordination with the session that builds and measures (the project owner). General rules: [../CLAUDE.md](../CLAUDE.md).

## 1. The question and where it stands
*Can the dispatch of an energy system over $T$ steps and $N$ nodes be sampled in $O(TN\log TN)$?* The project owner asked for a careful look at whether existing $n\log n$ proofs extend to it, or whether another approach shows such scaling.

- **If the density vanishes at the limits, yes in the number of draws:** $O(TN\log^2TN)$ for the whole dispatch with hard limits, voltage law, links and lossy stores (08, Theorems 7, 8). In operations it is near-linear in $T$ and a factor of about $N_s^2$ ($N_s$ stores) too many in space, because of the factorisation in every round (10, Theorem 11). With small weights on some limits the count of draws grows with one over the smallest weight (11 §11.3).
- **For the present, flat density it is open.** There is no proof, no counterexample that fits on a grid, and at 40 nodes the numbers look harmless (11 §11.5).
- Fixed weather and capacities throughout. Weather and capacities: 04 §4.5, 10 §10.6; capacities as variables: 12; line expansion: 13; mixing of the capacity step: 14, 15.

**Read** the verdict table in [README.md](README.md), then [08](08_full_model.md), [11](11_weights.md), [10](10_beyond_lines.md). [01](01_subspace_gibbs.md) only for the entropy method; 02 to 07 are special cases and the grid geometry; 09 is about the present sampler.

## 2. Decisions of the project owner
- **Latest (2026-12-23, after this handover was written):** *"I heavily lean towards keeping the linear density and treating the alternative as an analytical regularisation for now."* The ensemble keeps the linear density.
- *"I accept the modified density."* (superseded by the line above) Before it was known that $b=2$ on every level limit pins the stores (11 §11.2); the recommendation since then is 2 on power, line, link, shed and dump limits, $2/T$ on level limits. Weights and $\beta$ are not fixed.
- The test **E51** ([../docs/barrier_test.md](../docs/barrier_test.md)) shall also run the new method with the present density ($b=0$), on the small systems and at 40 nodes ("I think yes", 2026-12-23).
- Theory first: few numerical checks, small and deterministic; nothing on the real model without asking.

## 3. How firm the results are
**A first independent check is done** (2026-12-23, by an agent without part in the work: [reviews/01_proof_check.md](reviews/01_proof_check.md)). It re-derived Theorems 1, 7, 8, 9, 11, 12, 13, Prop. 14 and the corollary with weights. The theorems hold, two of them after small repairs. What did not hold were claims made by joining them: the draw count with small weights, the operation count of Theorem 11, "independent" and the first sample, an entropy version of Theorem 7 (impossible). All corrected in the notes. No human has read the proofs. Not checked: Theorem 10, Props. 7, 8, 12, 13, corollaries (a) to (f) of 01, the tables of 11 and 15.

The list from before that check:

| result | what to check |
|---|---|
| Theorem 7 and the corollary with weights (08 §8.3, 11 §11.3) | everything rests on it. Bessel's inequality for the scores of the Gamma variables, the projection step, Brascamp–Lieb on a polytope with a barrier. Checked by quadrature on small polytopes with 1 to 4 limits: 30 cases with equal weights, 16 with weights up to a factor 6 apart; no violation, the closest cases at the bound within the accuracy of the quadrature. Weights as small as $2/T$ are not checked |
| Theorem 8 (08 §8.4) | step (2), the comparison of $\tilde\pi$ with $\pi_r$ by Prékopa–Leindler over shells; needs $k\sim\log m$, while the sampler uses $k=2$ to 8 |
| Theorem 11 (10 §10.3) | short; the claim that two directions of equal depth share no limit. Checked numerically |
| Theorem 1 (01) | the regularity step is only sketched |
| Theorems 9, 10, Prop. 7 (08 §8.5, 10 §10.1–10.2) | the counterexample and why it does not fit on a grid |
| Prop. 8 (10 §10.4) | leading order in $1/k$ only, not a proof |

## 4. Open problems, by importance

**A. The flat density on a grid times time.** *Is there a constant, at most logarithmic in $T$ and $N$, with* $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, $G=\sum_aa_aa_a^\top/u_a^2$, *for the dispatch at $b=0$?* Then the rounds of 08 work without changing the ensemble.
- Known: $c_*\le16m$ for every polytope (useless); at least about 4.
- **Without help the answer is no:** the shift of a stiff store's level has $c=1.40\,T$ (11 §11.2). The right conjecture adds one draw per store along that shift $S_s$:
$$\mathrm{Var}f\ \le\ C\Big(\mathbb E\nabla f^\top G^{-1}\nabla f+\sum_s\mathbb E\,\mathrm{Var}(f\,|\,\text{all but the shift }S_s)\Big).$$
  A conjecture, not tested beyond §11.5. Intermediate scales in time (shifts over a season) may be needed as well. With capacities as variables, also the plain draw of each capacity (12 §12.4).
- *First step:* one store, $T$ steps, prices given, no network: a random walk between two walls with bounded steps. Then one step on a grid with lines at their limits.
- Data: 0.9 to 2.9 for six observables at 40 nodes, 88 for the mean hydro level.

**B. One pass per round.** How good is one sweep over the tree levels for step 2 of a round at $k=2$ to 8, and where a level limit has a small exponent $b_a(1+\kappa)$? Theorem 8 needs large $k$. Prediction 11 §11.4: one pass is enough. E51 measures it.

**C. The factor $N_s$ in space.** Every store answers every other in the exact directions. Directions cut off with $\lVert M^{1/2}(\tilde W-W)\rVert\le\epsilon$ keep the sampler exact and cost a factor $\big(\frac{1+\epsilon}{1-\epsilon}\big)^2$. Wanted: decay of the response with distance when the room to the limits ranges from 1 MW to 10 GW (10 §10.3, 04 §4.4). Until then the method is outside the project's scaling rule in space.

**D. Weather and capacities.** Two temperatures, so no joint density; an averaging argument is missing: how relaxed must the dispatch be between capacity steps, and what error has the averaged score (04 §4.5). The response step of 10 §10.6 is a proposal, untested. At one temperature: 12, with a bound on $c$ for one capacity and a general load curve as the first step. **Line expansion** with impedances that follow the capacity (13): not convex in general; on the 40-node grid one optimum from all starts (13 §13.6). The owner keeps both versions, frozen and following impedances. **The capacity chain itself:** 14 with relaxed dispatch; in 15 the lag has a theorem with constants (Theorem 13, discrete steps, kinks) and the score along the response is worked out (Prop. 14). Open there: **the link to Theorem 7** (13 needs contraction of the entropy, 7 gives it for the variance, and an entropy version is impossible; 15 §15.6), the gain near an optimum with scarce units (needs states from a run with moving capacities), several units sharing a partner, moving weather.

**E. All coordinates at once.** Prop. 8 as a theorem, with an error that does not grow with $n$: then a sample costs a few interior-point steps.

**From the two outside reports of 2026-12-23** (each with an addendum on what was checked):
- *Space* ([reviews/02](reviews/02_sparsity.md)): exact directions inside each step plus one chain over the year per store node. Exact, with a proved loss factor $K$ from single steps. $K$ grows from 40 to 76 nodes, so stores that replace each other need joint blocks. Next: which stores, and does $K$ stay bounded with them.
- *No chain* ([reviews/03](reviews/03_new_samplers.md)): independent draws plus one convex solve, in another ensemble with explicit density. It gives the free energy of the capacities in closed form. Next: the capacity scores of one recorded 40-node year from one solve, against the equilibrium run. If units above 200 MW agree, the capacities can be studied without sampling the dispatch.
- *Priced limits:* exact Gaussian rounds for the whole year (reviews/02 §4), slow where there is much room.

**F. Older, now less urgent:** an entropy argument for sign-consistent splittings (04 §4.1); two critical walls moved by the same units, units pressing both ways (06 §6.4); flat directions cut by several lines (05 §5.8).

## 5. What to do when E51 reports
Compare with the prediction in 11 §11.4 **as written**, and add an "Outcome" paragraph there, as in 09 §9.3. What would change the picture:
- $b=0$ scales as well as $b=2$: the ensemble need not change, and A becomes the main problem.
- $b=0$ grows with $N$ although the level draw is there: A is false as conjectured; look at which function is slow.
- Even $b=2$ grows: Theorem 7 forbids it for exact rounds, so either the passes fail (B) or there is an error in the proof or the code. Compare with step 2 run to convergence.

Also open on the measuring side: why a few pumped stores are so slow at 76 nodes (09 §9.3, Outcome). My mechanism is neither confirmed nor refuted.

## 6. Ideas that failed, so they are not tried again
- Extending Theorem 1 to hard walls by a linear splitting: impossible for overlapping directions (04 §4.1).
- Pair exchanges under the voltage law: can be arbitrarily slow at a sharp corner (05). The simplex basis as a remedy loses a factor $n$ near a change of basis (06).
- Larger blocks for the flat density in general: gain at most $p^2\log^2n$ (10, Theorem 10).
- Circuit imbalance as the network's constant: no useful bound (05 §5.2).
- A Gaussian for step 2 without accept test: samples the wrong density, one power of $u$ is lost; needs the correction by leverages (10 §10.4).
- One weight $b$ for all limits: 11 §11.2. A limit that repeats over time counts $T$ times.

## 7. Practical
- Scripts, with run times, are listed in [README.md](README.md); almost all take seconds. `/p/projects/coen/esm/env/venv/bin/python -I` with `OPENBLAS_NUM_THREADS=1 nice -n 19`; outputs in `results/theory/` (not versioned).
- Papers: [../literature/README.md](../literature/README.md). Most used: Gu, Shi, Tian, Yang 2026 (the rounds), Ascolani, Lavenant, Zanella (entropy contraction of Gibbs), Klartag 2023 (log-concave Poincaré).
- Reading sampled states: stores have another order in the state than in the model file (`load_case` in `scripts/check_pairs.py`); battery capacities are not in the snapshot (fitted in `scripts/check_needed.py`); discharge beyond the rating of a hydro store is spill, not forbidden; "binding" lines of a HiGHS solution overstate the count, count lines with a price.
- Predictions are written and committed before the data and not edited afterwards; the outcome goes below them.
