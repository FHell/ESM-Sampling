# Review 21: ideas for the implementation of the GPU sampler

2026-12-29. Written by a reviewer with no part in the work, from `docs/gpu_sampler.md`, theory/27, 30, 33,
`barrier/gpu/src` and the logs under `/p/tmp/hellmann/esm/runs/` (H91, H96, H98). Nothing was run.
Marks: **[M]** measured (file:line), **[D]** derived by arithmetic from measured numbers or array sizes,
**[G]** guess.

## 1. Where the time goes at 1 730 nodes hourly

- **A round** [M, `H91/trial.txt:96-97`]: set-up 6.04 s, solve 11.26 s, test and move 0.04 s; 240 iterations,
  50.2 GB. So 47 ms per iteration with starts and repairs, about 44 ms without [D].
- **A step of the way to a centre** [M, `H98/startB/search.txt:53-54`, 282 set-ups, 851 solves, 8 876
  iterations, 1 588 s]: set-up 3.51 s = coarse energies 1.41 + block energies 0.84 + factors 0.58 + block chains
  0.24 + layer tables 0.24 + coarse chain 0.19; solves 1.78 s (31 iterations per step, 10 per solve) [D].
  Of the 3.51 s, **2.69 s only serve the preconditioner**; the operator needs factors and tables (0.82 s).
  Each solve carries about 0.13 s that is not iterations (501.5 s − 8 876 × 44 ms, over 851 solves) [D].
  These are means over two regimes [M, `search.txt:5-24`]: the first 95 steps ran with 24 labels at 3.0 to
  3.4 s a step (2 to 7 iterations a solve), the steps near the centre with 162 to 234 labels at 4.4 to 5.1 s
  (18 to 111 iterations). A capacity step's way is of the second kind.
- **A capacity step** (theory/NEXT_EXPERIMENTS X55's estimate): 40 way steps × 5.3 s = 210 s, 18 rounds ×
  17.3 s = 310 s; 8.7 minutes, so 1 500 steps are 9 days on one card [D]. With X55 (rounds in a fifth of the
  steps) the way is 77 % of a step. **The way, not the round, is then the thing to make cheap.**
- **Distance from the memory bound** [D from the array sizes in `H91/trial.txt:4`, 3 TB/s assumed]: one
  iteration moves about 60 GB (two step solves 30, coarse chain 15, block chains 6, about 40 passes over level
  vectors 10), which is 20 ms; measured 44. By part: step solves at 55 % of the bound (13.4 GB in 7.9 ms,
  `docs/gpu_sampler.md:159`), chains 2.4 to 4.7 times off, vector kernels 2.7 times off (older split, line 158).
  **Perfect kernels would give 1.5 on the solve and perhaps 1.3 on the round.** The factor of 3 to 4 that "days,
  not weeks" needs is not in the kernels.
- Not found in any log: the split of the round's 6.0 s set-up at 292 labels (the search's 3.5 s is at 24 to
  234 labels, so it does not tell) and a split of the iteration after the layered solves. Both are one
  `clock=true` run. Everything below about the round's set-up is therefore [G].

## 2. Proposals, by gain per effort

**P1. Along the way to a centre, keep the preconditioner for several steps.** [not found as tried: theory/33
line 148 is about rounds, where all weights are drawn anew]
*Change:* `setup!` (`levels.jl:188`) gets `fresh=false`: `factor_steps!` and `tables!` as now (the operator
stays exact, `S.lam`, `S.own`, `Y` fresh), but `block_energies!`, the block chain's `factor!`, `coarse_matrix!`
and the coarse `factor!` are skipped. `weighted_centre!`/`jump!` (`centre.jl`, `capacity.jl:102`) ask for
`fresh=true` every k-th step and whenever the last solve took more than, say, 40 iterations.
*Gain* [D]: 2.69 s × (1 − 1/k) per step; k = 3 gives 1.8 s of 5.3 s, 34 % of the way, if the iterations stay.
It still pays while the iterations per step rise by less than 1.8 s / 44 ms = 41 (now 31): they may double.
*Effort:* 2 to 3 days. *Risk:* an old coarse matrix is no longer the exact Galerkin one, so the combined
preconditioner loses symmetry (Lemma 117); for rounds that cost 1.1 to 1.24 in iterations, and old block
chains failed outright. Along the way the weights change far less between neighbours, but single limits
change by 100 and more near the end. Nothing of the law depends on it: the way only has to arrive.
*Experiment:* the way at 256 × 3 h and 1 730 daily, k = 1, 2, 3, 4, and "coarse old, blocks fresh" (saves
1.6 s, lower risk): seconds and iterations. Kill if no k beats k = 1 by 15 %.

**P2. Let the way and the rounds each have the number of labels that suits them.** `capacity.jl:82` builds
`Pc` from `P` with other `digits` only, so the way to a centre pays for the rounds' 292 labels. The search
shows both sides [M, above]: with 24 labels a step costs 3.0 to 3.4 s, but near the centre it chose 162 to
234 and still needed up to 111 iterations; the rounds needed more labels than the search
(`docs/gpu_sampler.md:224`). Where the way's best number lies is not known; that it equals the rounds' would
be a coincidence.
*Experiment first, no new code:* `capacity_chain.jl` at 1 730 × 3 h with `labels=` 0, 64, 160: seconds of the
way and of the rounds, each against the labels. *Change, if the two optima differ:* `Pc` gets its own label
table (the first m of the learned stores); the coarse chain uses the upper-left part of the same memory.
*Gain* [G, bounded by D]: at most the coarse part of a way step, 1.4 to 1.6 s of 5.3 s (25 to 30 %), less
what the harder solves near the centre take back; it overlaps with P1's coarse part. *Effort:* 2 to 4 days
after the experiment. *Risk:* none beyond the time of the experiment.

**P3. Small deletions and savings (1 to 2 days, no risk).** [D from the sizes]
- `C.g .= 1` (`capacity.jl:102`): a 2.3 GB array of ones in capacity steps; make it a scalar or `nothing`.
- Scores `z` in Float32 (−1.15 GB; they are compared with thresholds, not summed into the solve); `a0`
  (1.78 GB) made on the fly from the series as `constants_kernel!` already does.
- Delete what hourly runs no longer use: `thin.jl` and its scratch rules, the cuBLAS path of `rings.jl`
  (`library=true`), `diff=false`, `Tc/Tf`, the cuDSS leftovers, one of the half/full answer paths if a
  measurement shows the other within 10 %. About 5 GB and several hundred lines; less to port in P4.
- Per solve 0.13 s outside the iterations (`answer!`, `centre.jl:62-67`: three `left!`, two `precondition!`,
  `energy`): do the closing check only for the solve whose answer is kept, or every n-th. About 10 s of a
  210 s way [D]. Small, but free.

**P4. One chain over the four cards of a node, split in time (the fundamental change).**
*What:* each card holds a quarter of the year (2 190 steps) with all its arrays. Everything in the set-up and
in a product with S is local to a step or couples neighbours in time. Per iteration only this crosses cards
[D]: the levels of one step at each of 4 cuts (3 664 doubles, 29 KB) per S product, the 4 separator steps of
the two cyclic chains (about 130 KB), and scalars for the dot products, summed on the host in a fixed order.
That is well under 1 ms through the host against about 11 ms of work per card; NVLink is not needed.
`ring_rounds(T; parts=4)` (`rings.jl`) already orders the cyclic reduction this way, and the random numbers
are keyed by the global step, so **the four-part order can be run and compared on one card first**.
*Gain:* about 3.5 in wall-clock per chain [G: 4 minus synchronisation]; a capacity step 8.7 → 2.5 minutes,
1 500 steps in 2.6 days, with X55 in about 1.3 days [D]. Memory per card falls to 13 GB, so room for more
labels or the coarse chain in double. **No gain in samples per card-hour**: four chains on four cards give
the same once they have burnt in. The gain is in the serial part, which is exactly what "weeks" is made of.
*How to keep it simple:* do not make kernels aware of devices. Replace `after/before(t, T)` in the about 60
kernels by t ± 1 into arrays padded with one halo step; one card is then the same code with the halo copied
from its own other end. One Julia task per card, the host loop of `descend!` unchanged.
*Effort:* 2 to 4 weeks. *Risk:* synchronisation cost per launch (about 80 launches per iteration today, see
P5); a four-card job is preempted as one. *Experiment:* (i) one card, `parts=4`, same answers to round-off;
(ii) two cards at 3 h: ms per iteration against one.
*Would I do it?* Yes, but after P1 to P3 and after X53 has said how many capacity steps a first independent
sample needs. If that number × 9 minutes is beyond a few days, this is the only item here that closes the gap
without touching the mathematics. Beyond one node I would not go: the same split works, but preemption and
the latency between nodes make it fragile for a gain that four more chains give more simply.

**P5. Chains and vector kernels nearer the memory bound.** *Change* (`rings.jl`, `levels.jl:precondition!`):
(a) a layout in which the downward (transposed) pass reads memory in order; (b) the last six or so levels of
the cyclic reduction in one launch; (c) `to_rows!`/`pad_rows!`/`from_rows!`/`apply_S!`/`coarse_side!`/
`coarse_spread!` and the axpy-like kernels fused, about 4 to 5 GB of traffic less; (d) theory/33's B and A_g
in 16 bits and the symmetric inverses stored half: a third of the chains' 12.6 GB and of their traffic.
*Gain* [D]: chains 20 → about 10 ms, vectors 4 → 2 ms: 44 → 32 ms, **round 17.3 → 14.5 s (1.2)**, 4 GB less.
*Effort:* 1 to 2 weeks. *Risk:* low; 16 bits needs the test theory named. *Experiment:* (b) and (c) alone on
the tiled year.

**P6. A second, shifted block partition.** The slow directions are swaps between about two stores in two
different blocks [M, H96 outputs; H98: 21 to 25 Ritz values below 0.1]. Blocks made from nodes were worse,
but that replaced the partition; here a second one is added so that each such pair shares a block in one of
the two (pairs read from the learned directions, as the labels are). *Cost* [D]: symmetric use needs two more
S products and block solves, 44 → about 100 ms; it pays only below 0.45 of the iterations. *Gain* [G]:
between nothing and 1.5. *Effort:* 2 days on the CPU (`barrier/src`) at the state of H96 round 60: count
iterations; build on the card only if they fall below 100.

**P7. Set-up kernels.** Coarse energies: the three batched products cost 2·3·r²·nx = 2.8 GFlop a step, 25
TFlop a round, at least 0.75 s of the 1.4 s [D; the card's FP64 rate is a guess]; the 3 452 coordinates of the
bottom layer could go through the groups' sparse form and leave 2 100 columns (2.6 times fewer flops).
Factors: 0.6 to 1.3 s is 50 to 100 times above their traffic, because 201 dependency levels run one after the
other; the layers of the solves could carry the factorisation too. Together at most 1.5 s of a 17 s round for
weeks of work: last, and only after P2 has shown how many labels remain.

**Considered and dropped.** Step-solve tables in single: Lemma 113 forbids it for speed (the error enters S at
first order; a second single pass repairs it and costs the same traffic); as a *memory* option (−6.7 GB, one
refinement with the double F) it is sound, and the note in `docs/gpu_sampler.md:412` should say so. Storing
S·Z to save the second S product: 225 GB. A second card that computes the next centre ahead, a card as
coarse-solve server, price rounds spread over cards: all dominated by P4 or made moot by X55. cuDSS, old
set-ups for rounds, additive combination, recycled directions: tried, and I see no reason they would go
differently.

## 3. What I would do first

1. **One clocked hourly run** (`time_round.jl` with `clock=true`, 292 labels; one way step and one round): the
   split of the round's 6.0 s set-up and of the 44 ms iteration. An hour of card time; it decides between P5
   and P7 and checks the estimates of §1.
2. **P1 and P2 as one experiment** on the ways of a capacity chain at 1 730 × 3 h (k as a new option, the
   labels by the option that exists), with P3's deletions done beside it. If both hold: the way about 1.5
   times cheaper, a capacity step with X55 from 4.5 to about 3.3 minutes [D from the gains above; G that they
   hold].
3. **The one-card test of `parts=4`** and the halo form of two kernels (`stiffness` and one ring pass), to learn
   what P4 really costs before deciding on it with X53's result.

## 4. Possible bugs

None found for certain. Checked by reading: the Philox rounds and keys (`numbers.jl`), the overlaps in the pool
(`levels.jl:layout`: factors against solve vectors, the lent coarse memory, `thin!`'s scratch), the in-place
coarse kernels, `keep!`, the scalings in `solve!`/`descend!`, the switch between `Pc` and `Pr`.
Minor: the docstring of `own_limits!` (`steps.jl:89`) promises a sum over the year that is not made; `large()`
(`steps.jl:9`) compiles-or-looks-up and sets the attribute at every call (harmless). Numbers that disagree:
the memory note (`docs/gpu_sampler.md:410`) has coarse chain 3.4 and blocks 2.5 GB from an older run, H91 has
8.97 and 3.65 (`trial.txt:4`); the task named 277 set-ups and 1 468 s for the hourly search, the log I found has
282 and 1 588 s.
