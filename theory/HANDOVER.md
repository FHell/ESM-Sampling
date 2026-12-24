# Handover: the mathematics

2026-12-23. Entry point for the mathematical work, without knowledge of the earlier conversations. It was closed and resumed the same day as purely mathematical work, without coordination with the session that builds and measures (the project owner). General rules: [../CLAUDE.md](../CLAUDE.md).

**What this session is for** (the project owner, 2026-12-24): explore existing and new theoretical ideas for the sampler. Guiding principle: reach sizes generic optimisers cannot, by using the concrete structure, and because sampling near the optimum may be simpler and more robust than finding an optimum. Keep the GPU in mind. Largest sizes: $N=T=10\,000$; costs like $NT^{1.25}$ are welcome. Small illustrative tests run here; implementing moves and larger runs belong to the measuring session.

## 1. The question and where it stands
*Can the dispatch of an energy system over $T$ steps and $N$ nodes be sampled in $O(TN\log TN)$?* The project owner asked for a careful look at whether existing $n\log n$ proofs extend to it, or whether another approach shows such scaling.

- **If the density vanishes at the limits, yes in the number of draws:** $O(TN\log^2TN)$ for the whole dispatch with hard limits, voltage law, links and lossy stores (08, Theorems 7, 8). In operations it is near-linear in $T$ and a factor of about $N_s^2$ ($N_s$ stores) too many in space, because of the factorisation in every round (10, Theorem 11). With small weights on some limits the count of draws grows with one over the smallest weight (11 §11.3).
- **For the present, flat density it is open, and the measurements speak for it.** There is no proof and no counterexample that fits on a grid. At 40 nodes the numbers look harmless (11 §11.5). In E51 one node with a store needs the same number of passes from 64 to 4 096 steps, once each store's level is also shifted as a whole and its energy exchanged between random pairs of steps.
- **A second product:** the solver inside the sampler, with free capacities, is a near-optimal optimiser with a proven gap ([16](16_optimiser.md)). Whether it scales hangs on the same open question as the sampler's cost in space.
- **The best candidate now (2026-12-24): rounds with a Gaussian second step** ([22](22_gaussian_rounds.md)): one linear solve per round, exact, no directions, fit for a GPU. On toy networks up to 100 nodes or 768 steps 4 to 30 rounds without visible growth, if walls that others imply get no variable ([26](26_skipping_walls.md)); 13 to 60 iterations of a cheap solver per round up to 4 096 nodes. **On the real 40 nodes × 365 steps** (E61, H40) it mixes as fast as the line draws, at one solve per round; with conjugate gradients instead of the factor of the year 0.21 s per round, 14 to 16 iterations (E64, first numbers). 12, 15, 18 iterations at 40, 76, 256 nodes. Coupled chains did not meet there because of the random pairs in time; without them they do so far (25 §25.5). The number of rounds at $b=0$ is measured, not proved. Two chains with the same random numbers meet in every coordinate, by $e$ in 30 to 50 rounds ([25](25_same_numbers.md)). Capacities can be further coordinates of the same draw: at one temperature they relax in 20 to 35 rounds with the dispatch ([23](23_prices.md) §23.5).
- **What to measure next, and why:** [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md).
- Fixed weather and capacities throughout. Weather and capacities: 04 §4.5, 10 §10.6; capacities as variables: 12; line expansion: 13; mixing of the capacity step: 14, 15.

**Read** the verdict table in [README.md](README.md), then [08](08_full_model.md), [11](11_weights.md), [10](10_beyond_lines.md). [01](01_subspace_gibbs.md) only for the entropy method; 02 to 07 are special cases and the grid geometry; 09 is about the present sampler.

## 2. Decisions of the project owner
- **Latest (2026-12-23, after this handover was written):** *"I heavily lean towards keeping the linear density and treating the alternative as an analytical regularisation for now."* The ensemble keeps the linear density.
- *"I accept the modified density."* (superseded by the line above) Before it was known that $b=2$ on every level limit pins the stores (11 §11.2); the recommendation of $2/T$ on level limits that followed has failed in E51 (11 §11.4, Outcome).
- The test **E51** ([../docs/barrier_test.md](../docs/barrier_test.md)) shall also run the new method with the present density ($b=0$), on the small systems and at 40 nodes ("I think yes", 2026-12-23).
- *"PyPSA with capacity optimisation is not possible at the largest sizes using sota generic solvers like Gurobi. Our work might well produce a novel custom optimizer that will enable solving PyPSA."* (2026-12-24) So write "generic solvers", and treat the optimiser as a wanted outcome (P7 in the ledger, note 16).
- Theory first: few numerical checks, small and deterministic; nothing on the real model without asking.

## 3. How firm the results are
**A first independent check is done** (2026-12-23, by an agent without part in the work: [reviews/01_proof_check.md](reviews/01_proof_check.md)). It re-derived Theorems 1, 7, 8, 9, 11, 12, 13, Prop. 14 and the corollary with weights. The theorems hold, two of them after small repairs. What did not hold were claims made by joining them: the draw count with small weights, the operation count of Theorem 11, "independent" and the first sample, an entropy version of Theorem 7 (impossible). All corrected in the notes. No human has read the proofs. Not checked: Theorem 10, Props. 7, 8, 12, 13, corollaries (a) to (f) of 01, the tables of 11 and 15.

The list from before that check:

| result | what to check |
|---|---|
| Theorem 7 and the corollary with weights (08 §8.3, 11 §11.3) | everything rests on it. Bessel's inequality for the scores of the Gamma variables, the projection step, Brascamp–Lieb on a polytope with a barrier. Checked by quadrature on small polytopes with 1 to 4 limits: 30 cases with equal weights, 16 with weights up to a factor 6 apart; no violation, the closest cases at the bound within the accuracy of the quadrature. Weights as small as $2/T$ are not checked |
| Theorem 8 (08 §8.4) | step (2), the comparison of $\tilde\pi$ with $\pi_r$ by Prékopa–Leindler over shells; needs $k\sim\log m$, while the sampler uses $k=2$ to 8 |
| Theorem 11 (10 §10.3) | short; the claim that two directions of equal depth share no limit. Checked numerically |
| **Theorem 14 (20)**: refereed and correct ([reviews/05](reviews/05_proof_check.md)) | the present state as a warm start given $r$ (step (c)), and the true accept test against the smoothed one (step (d)). As good as Chen and Gatmiry's Theorem 1, whose appendix was not checked |
| **Theorem 15 (21)**: refereed and correct, for free ends | Lemmas 1 and 2 (integration by parts at walls and power ends) and the last paragraph of the proof. Lemmas also checked on a grid. The cyclic year is not covered |
| **Theorem 16 (22)**: refereed and correct ([reviews/06](reviews/06_gaussian_rounds.md)) | what was wrong around it is repaired in the note: the number of refusals (hence $k$), $c_*$ instead of $C$ at $b=0$, inexact solves (now Prop. 19), the table for one store |
| **Theorem 21 (24)**: not refereed | step (i), the step from Lipschitz constants to the norm, and the definition of the memory with *both* ends fixed |
| **Props. 18, 19 (22), 20 (23)**: not refereed | 18 and 19 are short. 20: the exchange of derivative and mean, and a bound for the error $e$, are missing |
| Theorem 1 (01) | the regularity step is only sketched |
| Theorems 9, 10, Prop. 7 (08 §8.5, 10 §10.1–10.2) | the counterexample and why it does not fit on a grid |
| Prop. 8 (10 §10.4) | leading order in $1/k$ only, not a proof |

## 4. Open problems, by importance

**A. The flat density on a grid times time.** *Is there a constant, at most logarithmic in $T$ and $N$, with* $\mathrm{Var}f\le c_*\,\mathbb E\nabla f^\top G^{-1}\nabla f$, $G=\sum_aa_aa_a^\top/u_a^2$, *for the dispatch at $b=0$?* Then the rounds of 08 work without changing the ensemble.
- Known: $c_*\le16m$ for every polytope (useless); at least about 4.
- **In time, reduced to one number (2026-12-24, [24](24_memory.md), Theorem 21):** if the stores forget their level within $L$ steps, $c_*$ is bounded by a constant of one window of $2L$ steps, whatever $T$. Open: seasonal stores (with the shift as a move), and space.
- **The repeated walls of a store** were the reason for the growth with $T$ in the next points. A round needs no variables for walls that the others imply ([26](26_skipping_walls.md)); then the shift of a stiff store is bounded without $T$ (Prop. 23), and on toys segments and pairs are no longer needed. The conjecture should now be stated for these rounds, with $G$ replaced by its mean over the walls that get a variable.
- **Without help the answer is no:** the shift of a stiff store's level has $c=1.40\,T$ (11 §11.2), and E51 found a second slow kind, energy moved between distant steps at equal prices. The right conjecture adds, per store $s$, one draw along the shift $S_s$ and $T$ draws along random pairs of steps $P_{s,t,t'}$ (start uniform, distance log-uniform):
$$\mathrm{Var}f\ \le\ C\Big(\mathbb E\nabla f^\top G^{-1}\nabla f+\sum_s\mathbb E\,\mathrm{Var}(f\,|\,\text{all but }S_s)+\sum_sT\,\mathbb E_{t,t'}\mathbb E\,\mathrm{Var}(f\,|\,\text{all but }P_{s,t,t'})\Big).$$
  *No fourth term for pairs of nodes:* on one step of a grid the left–right balance of gas slows down 4.7 ± 1.1-fold from 16 to 1 024 nodes, and exchanges between random nodes do not change that (reported by the measuring session, 2026-12-24). What is slow is a collective shift of that balance and of the dump. On more grids (H33) 256 nodes need 16 to 114 passes at $k=2$; the slow case comes from the small $k$, not from the grid (17 §17.4).
  **Best evidence so far, one step on a grid:** the worst *linear* function has $C$ of 1 to 2 from 16 to 1 024 nodes, without any extra term (few states at 1 024), and at $k=4$ the passes grow by 1.7 over this factor of 64. Not linear functions: unknown.
  **Grid and time (E55):** the worst of 67 linear functions has $C\le5.5$ up to 4 096 steps and 256 nodes, no growth in $N$, flattening in $T$; shift and pairs both needed.
  A conjecture; how to measure $C$ and the worst $f$: [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md), X2. With capacities as variables, also the plain draw of each capacity (12 §12.4).
- **State on 2026-12-24 ([21](21_one_store.md)): the conjecture as written is false** when only a few steps of a season are free to exchange (uniform pairs miss them). What slows the rounds are the Gamma variables of the level limits, repeated at every step. With them at one step only, the constant is bounded for one store at every $T$ (Theorem 15, constant price and free ends; computed: at most 3.4 for other prices). *Right form now:* replace the third term by draws of a store's whole path (21 §21.5), or by pairs drawn by room.
- *Next:* the cyclic year; all prices; several stores; one step on a grid with lines at their limits.
- Data: 0.9 to 2.9 for six observables at 40 nodes, 88 for the mean hydro level.

**B. One pass per round.** *How large must $k$ be?* Theorem 8 needs $k\sim\log m$. For linear functions a fixed $k>8$ is enough at every size (Prop. 16, [17](17_choice_of_k.md)); $k\le4$ can cost a power. Measured on grids of one step up to 1 024 nodes: loss at most 3.4 at $k=8$ without a trend, up to $10^5$ at $k=2$; in passes $k=4$ is the fastest. **Open: the same for all functions,** that is, Theorem 8 with an average over the limits instead of a maximum. How good is one sweep over the tree levels for step 2 of a round at $k=2$ to 8, and where a level limit has a small exponent $b_a(1+\kappa)$? Theorem 8 needs large $k$. E51 runs one pass per round and passes its growth rule that way; what a second pass would bring is not measured at larger sizes.

**C. The factor $N_s$ in space.** Every store answers every other in the exact directions. Directions cut off with $\lVert M^{1/2}(\tilde W-W)\rVert\le\epsilon$ keep the sampler exact and cost a factor $\big(\frac{1+\epsilon}{1-\epsilon}\big)^2$. Wanted: decay of the response with distance when the room to the limits ranges from 1 MW to 10 GW (10 §10.3, 04 §4.4). Until then the method is outside the project's scaling rule in space. **State on 2026-12-24 ([18](18_reach.md)):** followers within two hops are not enough (E53), followers anywhere are. For *solves* that costs nothing (Prop. 17: iterations bounded by numbers of single steps, 45 at 256 nodes). For *draws* the far part has a small rank per region (four common responses); a way to use this exactly is sketched, not built. To prove: $K_t$ with followers anywhere is bounded in $N$.

**D. Weather and capacities.** *Newest (2026-12-24): [27](27_long_capacity_steps.md), few long capacity steps with prices from the solve: 100 to 500 rounds per independent state on toys, whatever the ratio of the temperatures; not proved, not tried on the real system (X17).* Two temperatures, so no joint density; an averaging argument is missing: how relaxed must the dispatch be between capacity steps, and what error has the averaged score (04 §4.5). The response step of 10 §10.6 is a proposal, untested. At one temperature: 12, with a bound on $c$ for one capacity and a general load curve as the first step. **Line expansion** with impedances that follow the capacity (13): not convex in general; on the 40-node grid one optimum from all starts (13 §13.6). The owner keeps both versions, frozen and following impedances. **The capacity chain itself:** 14 with relaxed dispatch; in 15 the lag has a theorem with constants (Theorem 13, discrete steps, kinks) and the score along the response is worked out (Prop. 14). Open there: **the link to Theorem 7** (13 needs contraction of the entropy, 7 gives it for the variance, and an entropy version is impossible; 15 §15.6), the gain near an optimum with scarce units (needs states from a run with moving capacities), several units sharing a partner, moving weather.

**E. All coordinates at once.** Prop. 8 as a theorem, with an error that does not grow with $n$: then a sample costs a few interior-point steps. **Exact alternative ([19](19_solver_ideas.md)):** one Hamiltonian trajectory per round with the round's matrix, or its preconditioner, as mass (Prop. 18). About $n^{1/4}$ solves, no far followers; on a toy grid up to 1 024 nodes as many rounds as line draws. **Proved: Theorem 14 ([20](20_trajectory_theorem.md))**, $\tilde O(n^{1/4})$ solves per round at any $b$. **Better: Theorem 16 ([22](22_gaussian_rounds.md))**, one solve per round with another auxiliary variable; being measured as E61 (X13), first acceptances on the real 40 nodes 64 to 86 %. Its prices give quiet capacity scores ([23](23_prices.md), X14). To measure: X11.

**From the three outside reports of 2026-12-23 and 24** (each with an addendum on what was checked):
- *Space* ([reviews/02](reviews/02_sparsity.md)): exact directions inside each step plus one chain over the year per store node. Exact, with a proved loss factor $K$ from single steps. $K$ grows with the grid if followers stay within two hops, and joint blocks do not cure it (E53); with followers anywhere it stays small (C above, [18](18_reach.md)).
- *No chain* ([reviews/03](reviews/03_new_samplers.md)): independent draws plus one convex solve, in another ensemble with explicit density. It gives the free energy of the capacities in closed form. Next: the capacity scores of one recorded 40-node year from one solve, against the equilibrium run. If units above 200 MW agree, the capacities can be studied without sampling the dispatch.
- *Priced limits:* exact Gaussian rounds for the whole year (reviews/02 §4), slow where there is much room.
- *Too large for generic solvers* ([reviews/04](reviews/04_beyond_optimisation.md)): sampling the whole dispatch is as hard as solving it to a gap of $n/\beta$ (proved; read the other way round, a solver: note 16), but the capacities need no such dispatch: one coarse model plus one correction per block in which only that block is fine. On one node the errors are at most 5 % (once 12 %), if the prices are made coarse and not the variables. No useful bound; next is a real year.

**The optimiser** (note 16). *Is the loss factor $K_t$ of steps + store chains bounded independently of the temperature,* that is, by a number that depends only on which limits are pressed? And can the capacities, which touch every step, be iterated with a bounded number of solves? Test: X10.

**F. Older, now less urgent:** an entropy argument for sign-consistent splittings (04 §4.1); two critical walls moved by the same units, units pressing both ways (06 §6.4); flat directions cut by several lines (05 §5.8).

## 5. E51: what it showed and what comes
- Stages A and B are done and compared with the prediction (11 §11.4, Outcome): $b=0$ passes in $T$ on one node with shifts and random pairs of steps. **The ensemble need not change, and problem A is the main one.**
- Stage C (the real 40 nodes) has its rules and is being prepared. Its verdict decides whether the new sampler goes on to 76 nodes.
- Not measured: grid and time together with these moves. [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md) lists this and the other gaps, with predictions and rules.
- Also open on the measuring side: why a few pumped stores are so slow at 76 nodes (09 §9.3, Outcome). My mechanism is neither confirmed nor refuted.

## 6. Ideas that failed, so they are not tried again
- Extending Theorem 1 to hard walls by a linear splitting: impossible for overlapping directions (04 §4.1).
- Pair exchanges under the voltage law: can be arbitrarily slow at a sharp corner (05). The simplex basis as a remedy loses a factor $n$ near a change of basis (06).
- Larger blocks for the flat density in general: gain at most $p^2\log^2n$ (10, Theorem 10).
- Circuit imbalance as the network's constant: no useful bound (05 §5.2).
- A Gaussian for step 2 without accept test: samples the wrong density, one power of $u$ is lost; needs the correction by leverages (10 §10.4).
- Long capacity steps with an accept test, or with the spread of a capacity as its width: 27 §27.1, §27.4. A small capacity step in every round with many capacities: 23 §23.5.
- Coupled chains with many exact interval draws between the rounds: 25 §25.5.
- One weight $b$ for all limits: 11 §11.2. A limit that repeats over time counts $T$ times. Weights $2/T$ on such limits instead: slow (E51).

## 7. Practical
- Scripts, with run times, are listed in [README.md](README.md); almost all take seconds. `/p/projects/coen/esm/env/venv/bin/python -I` with `OPENBLAS_NUM_THREADS=1 nice -n 19`; outputs in `results/theory/` (not versioned).
- Papers: [../literature/README.md](../literature/README.md). Most used: Gu, Shi, Tian, Yang 2026 (the rounds), Ascolani, Lavenant, Zanella (entropy contraction of Gibbs), Klartag 2023 (log-concave Poincaré).
- Reading sampled states: stores have another order in the state than in the model file (`load_case` in `scripts/check_pairs.py`); battery capacities are not in the snapshot (fitted in `scripts/check_needed.py`); discharge beyond the rating of a hydro store is spill, not forbidden; "binding" lines of a HiGHS solution overstate the count, count lines with a price.
- Predictions are written and committed before the data and not edited afterwards; the outcome goes below them.
