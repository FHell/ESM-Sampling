# The model with all sectors

Status: S0 and S1 of `theory/43_places.md`: any PyPSA network file as a linear program in the sampler's form, and its centre with free capacities for small pieces of time (direct solve). No rounds yet, no solver for long times.

- `src/network.jl`: the reader. Variables with one lower and one upper bound per step, balances, levels, capacities, limits over the whole time; no carrier is named. What it leaves out it lists (`Network.left`); an attribute it does not know and that is not at its default is an error. `part_of`: some of the steps as the whole time, with what a year has once (capital cost, a year's biomass, CO2 storage, bounds on energy) shrunk to their share.
- `src/checks.jl`: does a solution keep every constraint, and is every object's plan the best at the prices? The gaps add up to the distance from the optimum.
- `scripts/check_file.jl FILE [tied=F] [cut=1]`: both checks of the solution a file carries. `scripts/ties.jl FILE OUT`: free capacities that were tied to a partner in the solve, seen from the optimum. `scripts/solve.jl FILE OUT steps=1:64 every=8`: a small piece solved by HiGHS, then both checks.
- `src/centre.jl`, `scripts/centre.jl FILE OUT steps=.. betas=.. [against=REF]`: the centre, with its certificate (cost, bound from its own prices). `ways_out`: every balance gets a way out in both directions at a price (30 000 EUR per unit); not for nothing, since a free dump at the CO2 balance would undo the limit on emissions. `scripts/rays.jl`: is there a centre at all?
- Run from the repository root with `julia --project=. -t 4`.

## Test object

`data/raw/carbon_management.nc` (90 regions, 2 164 balances, 9 950 flows, 1 369 levels, 7 225 capacities, 3-hour steps). It holds **168 of the 2 920 steps** of its year, so its total cost, yearly limits, returning levels and what capacities earn cannot be checked on it.

| check | result |
|---|---|
| file's solution, 168 steps | balances, bounds, levels, cycles kept to 4e-5 MW; gaps of everything of fixed size 5.7e3 EUR of 6.9e11 |
| 8 steps as the whole time, HiGHS (ipx, 35 s) | every condition, capacities and limits included: gaps 90 EUR of 1.87e9 |

What the file does not say and its solution shows:
- **Ties:** battery and home battery dischargers have the charger's size over the efficiency (to 3e-13). Water tanks' pumps are not tied. The return direction of H2 and CO2 pipelines is not tied either: it carries flow where no pipe is built. For a study of places it should share the pipe's capacity.
- **Connections not in the solve:** 90 methanolisation links name a heat bus with factor 1, the solution has no such flow. Left out and listed: a connection without a recorded flow while its link runs.
- One line has an infinite reactance and carries nothing.

## Where the file leaves no centre

The logarithms need room inside every limit and an end in every direction. General rules of the reader and of `assemble`:
- A free capacity without cost and ceiling limits nothing, whatever its floor (251 existing gas pipelines): a flow without a limit.
- A store without ceiling that returns to its start and loses nothing (oil, methanol): its level can be lifted as a whole. No floor, one level fixed at 0.
- Equal floor and ceiling make a capacity a number; of size 0 they fix its flows and levels (62 CO2 storage sites).
- A limit on capacities that allows no more than their floors fixes them (not met in this file: the line without reactance leaves the volume limit some room).

## S1: centre with free capacities, 8 steps

132 142 variables, 176 061 limits (34 616 of them from the ways out, +24 %); optimum 1.8704531e9 EUR (HiGHS). Direct solve, 4 threads, 2.8 s a step.

| n/beta, share of the cost | Newton steps | centre above the optimum | cost less own bound, over n/beta |
|---|---|---|---|
| 1 % | 86 from nothing | 1.46e7 (0.78 %) | 0.905 |
| 0.1 % | 20 more | 1.47e6 | 0.905 |
| 0.01 % | 9 more | 1.46e5 | 0.905 |

The optimum lies between bound and cost each time. Below 1 because an object between two limits needs one 1/beta, not two. From nothing down to 0.001 and 0.0001 %: 9 and 12 more steps, enclosed, 1.45e4 and 1.39e3 EUR above the optimum. Capacities by kind (kinds above 1 % of the cost) against the optimum: within 1.1 % at n/beta = 1 %, 0.4 % at 0.1 %, 0.1 % from 0.01 % on. The ways out carry 1e-3 MW or less at every balance. Levels reach 1e8 MWh: the small numbers that keep the factors standing have to follow the size of each variable (with one number for all the prices stall at 1e-6), and GMRES on top of the factors replaces plain refinement.

## Towards long times: levels of a step together, block by block in time

The plain direct solve does not carry long times: 24 steps in a row take about half a minute a Newton step and more than 60 of them for the first temperature, 56 steps some half an hour for one (stopped). With the capacities held the flows and prices of a step can be eliminated, which leaves a matrix in the levels, block tridiagonal in time.

**Groups of levels and iterations do not do it** (`scripts/groups.jl`, 8 steps, every free level the same energy at the start, 1e-8 wanted, cut at 1 500 iterations): single levels, regions, kinds of store: not reached at any temperature. Regions and kinds, solves added: 721 at n/beta = 1 %, 1 392 at 0.1 %, not reached below. Softest directions: hydro levels lifted as a whole; with regions as groups hydrogen between regions.

**All levels at once does** (`scripts/block_form.jl`): W_t = k X_(t-1) k + Q_t, X_t = (H_t + W_t^-1)^-1, sums of positive matrices only, one triangle a step kept (22 GB in double for 1 369 levels and 2 920 steps). Error of a Newton step, flows and levels in the energy norm, against a direct solve with 128-bit residuals, after 1, 2, 3, 4 passes, all in double:

| n/beta | sums | pivots from the inverse of Q (differences) | smallest pivot of W over its diagonal |
|---|---|---|---|
| 0.01 % | 3.5e-4, 1.5e-7, 2.6e-10, 6.5e-12 | 1.4e-3, 7e-5, 1.1e-6, 4e-8 | 2e-11 |
| 0.001 % | 0.10, 1.2e-2, 2.0e-3, 4.5e-4 | 0.14, 0.06, 0.09, 0.10 | 2e-13 |
| 0.0001 % | fails | fails | 3e-15 |

Single precision fails at every temperature (tried with 8 roundings added to the diagonals). Nothing may be added to the diagonals (`nudge=0`): 2e-15 of them spoils 0.001 %. GMRES around it: 7e-7 after 10 steps at 0.001 %.

One pivot step on an H100 (`scripts/pivot_time.jl`; Cholesky, triangular solve, product): 1.5 ms in double at 1 369 levels (4.3 s for 2 920 steps), 3.5 ms at 2 738. 

The step's own solve (flows and prices of a step, one right side per level) would then be the larger part. A dense Cholesky over the balances loses Q already at 1 %. What works (`block_form.jl sparse=2`): the loosest flows carry the balances, a basis picked by a sparse LU with pivots by size; the rest is dense, one row per balance, and the difference left loses a bounded share (largest entry 1.2 where 1 is ideal). Errors after passes 1 to 4: 6.9e-4, 4.0e-7, 2.6e-10, 5.2e-12 at 0.01 %; 0.13, 1.4e-2, 1.6e-3, 1.7e-4 at 0.001 %. UMFPACK takes flows that touch one balance as pivots whatever their size unless told not to (`SINGLETONS` = 0). 138 of the 1 263 flows without limits lie outside every basis (they move contents between stores at one place for nothing): they get a curvature of 1e-14 / (beta v^2).

### With the capacities free: `src/year.jl`, `src/year_card.jl`

The whole Newton step (flows, levels, capacities, limits over the whole time) goes step by step through time, in double, with sums of positive matrices only (theory/43 §43.5); `centre.jl ... year=1` uses it on the processor, `card=1` puts the dense parts on a GPU, the sparse parts of a step stay on the processor's threads. Checks: `scripts/year_small.jl` (small random systems against a dense solve: 1e-14 to 1e-5 in the first pass, at most 1e-11 after one more), `scripts/year_test.jl` (the real system, relative corrections of passes 1 to 4 at 0.01 %: 1, 4e-5, 7e-10, 7e-12; at 0.001 %: 1, 5e-3, 2e-6, 2e-8).

Three options of `centre.jl` for long times, where a matrix is dear and a pass cheap (24 steps of the network of the study, straight to 0.011 %; cost 5.47078144e9 and gap ratio 0.9008 in all of them):

- `fixes=N`: a weighted mean of the first and the corrected direction (Colombo and Gondzio 2008), then up to N more solves that pull back products of distance and price (Gondzio 1996). N = 0, 1, 3: 110, 81, 67 factorisations.
- `rough=1`: the first solve of a step and these extra ones in one pass; what is left goes into the equations and the next step takes it out. N = 0, 1, 3, 5: 109, 79, 65, 59.
- `near=1`: the small curvature that keeps loose flows and levels finite stays in the step, a pull towards the present point with no slope there (a proximal step), so that the centre does not move. Without it the passes have to take it out, and its effect adds up over the time: at 730 steps the corrections of the first full solve fall 9e-5, 7e-6, 6e-7, at 2 920 steps the passes gain nothing in the end (32 in the first step). With it 3e-9 after one pass, with the same step lengths. N = 0, 3: 109, 65 factorisations.

Together at 168 steps: 118 factorisations in place of 206, the same cost (6.24071745e10) and gap ratio (0.9009). Five extra solves are no better there than three. At 2 920 steps with `home=1`, 32 threads and one H100: 133 s a factorisation (sparse 6, dense 109), 16 s a pass, 246 s a step, some 750 GB of main memory; the matrices are copied while the card computes the next step. At most 8 BLAS threads: with 32 a product takes ten times as long.

Centres from nothing on one H100 (`scripts/year.sbatch`), against the plain sparse solver:

| steps | Newton steps per temperature | time | cost against the plain solver | capacities, largest difference | gap over n/beta |
|---|---|---|---|---|---|
| 8 (spaced) | 86, 19, 9, 8 (to 0.001 %) | 259 s with compilation | 2e-9 and less | 3e-3, 6 MW | 0.904 to 0.905 |
| 24 (in a row) | 85, 16, 12 | 2.5 s a factorisation, 106 of them (plain: 85, 22, 24 in 4 244 s) | 8e-10 and less | 1.2e-2, 1 100 MW, of no weight in the cost (4e-10) | 0.909 to 0.911 |
| 168 (the whole file) | 108, 26, 20 | 3 645 s, 8.3 s a factorisation (sparse 2.4, dense 4.1), 151 of them | no reference | no reference | 0.909, 0.911, 0.911 |
| 168, straight to the last temperature, two stages | 135 | 8.7 s a factorisation | no reference; cost of the row above to 2.5e-13 | of the row above to 1.8e-6 | 0.911 |

**Levels held tightly in a second stage.** A level at one of its limits has a large curvature, and the correction lost digits there. In every step the levels whose curvature times their variance exceeds 1 are now taken out of the first elimination and put back in a second one of their own size (theory/43 §43.5 (i), Lemma 181; `Stage`, `levels` in `src/year.jl`). Relative corrections of the repeated solve at 0.01 % of the cost, capacities free (`scripts/year_test.jl`):

| steps | one stage, passes 2, 3, ... | two stages |
|---|---|---|
| 24 | not noted | 1.7e-4, 8.8e-8, 2.6e-10 |
| 168 | 2.9e-4, 6.7e-5, 2.5e-5, 9.8e-6, 3.2e-6, 1.2e-6, 4.0e-7 | 3.5e-5, 8.0e-8, 2.1e-10, 6.0e-13 |

A factorisation takes 15 % longer on a processor. `scripts/block_form.jl` has neither this nor the cap on fixed levels (curvature times variance at most 1e8) and must not be used for many steps in a row: the product reaches 6e19 on 24 steps.

**A year does not fit on a card.** The matrices of the steps (triangles of the balances, the levels' X, the answers J for the capacities) take 26 GB at 168 steps, so some 450 GB for 2 920. `home=1` (`centre.jl`, `year_card.jl`; `home=` of `Limited`) makes every step on the card, keeps it in main memory and does the repeated solves there. 168 steps, one H100 and 16 threads, same answers to all digits shown:

| kept | on the card | factorisation | one pass |
|---|---|---|---|
| on the card | 26 GB | 8.3 s (dense 4.9) | 0.33 s |
| in main memory | 0.7 GB | 12.4 s (dense and copying 6.8) | 1.2 to 1.5 s |

By proportion a Newton step of a year at 90 regions takes 4 minutes for the factors and 2 for six passes. X and the triangles are kept as full squares, twice what is needed.

With 8 steps the optimum of HiGHS lies inside the bounds at every temperature. Capacity by capacity against the optimum, sum of |change| x cost over the cost of all capacities: 0.9 %, 0.11 %, 0.015 %, 0.002 % at n/beta = 1 %, 0.1 %, 0.01 %, 0.001 %. The flat directions show at 1 %: onshore wind moves from IT1 1 (12.5 to 19.8 GW) and CH1 0 (0.09 to 9.0 GW), batteries between GB0 2 and GB0 5; at 0.01 % IT1 1 is at 12.8 GW, the largest change left.

Not determined by the model, and different between the two solvers: when the store of oil for all of Europe is filled (no size, no cost that depends on time), and a few flows of stores without limits. The capacities and the cost do not depend on it.

**The 168 steps as the whole time** (yearly amounts shrunk), which S1 asks for (theory/43 §43.2): cost less the bound from the centre's own prices is at most n/beta at all three temperatures, 3.49e8, 3.49e7 and 3.49e6 EUR of 2.51e10 (1.4 %, 0.14 %, 0.014 %). No other solver has solved this case, so its certificate is the only check. All ways out together take 1 300 MWh in each direction at the first temperature, 13 at the last. Distance to the centre 1.4e-4, 1.3e-5, 8.8e-5 spreads (the rule: below 0.01; with it every capacity is known to 1 % of its distance to its floor). Smallest pivots at the coldest: levels 7e-13, capacities 1e-10. Norm of D by all entries: up to 94 on the way, 13 at the coldest.

What a year of 2 920 steps then needs, by proportion (17.4 times): a factorisation 145 s, a centre some 18 h, since in that run a Newton step took 24 s and only 8 of them were the factorisation. Kept per step in double: X 15 MB, J 91 MB, the factor of T 40 MB; for a year 44, 267 and 117 GB. So the year does not fit one card even without J.

**The repeated solves** are shorter since then: the flows of all steps in parallel, and a solve ends once a pass moves the answer by less than 1e-6 of its length in spreads (GMRES only where passes stop helping). Before, it waited for the largest entry of the equations' residual, which falls more slowly than the error (`scripts/year_test.jl`, `case=`: the same with the capacities held or without the limits over time). The next Newton step takes out what is left, and the centre's own test on equations and prices is as strict as before. 24 steps in a row: 245 s in all (513 before), the same centres (capacities to 1e-7 and better); per Newton step 5.9, 5.7 and 7.2 passes for two solves, 0.5 to 0.6 s beside 1.4 s for the factorisation, GMRES never. That the plain solver's gas stores lay 1.2 % away at the coldest was its looser stop, not this solver. Not run again in full at 168 steps.

A centre keeps its state (`keep=1`, every `minutes=`) and goes on after a stop with the same bits as without one.
