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

One pivot step on an H100 (`scripts/pivot_time.jl`; Cholesky, triangular solve, product): 1.5 ms in double at 1 369 levels (4.3 s for 2 920 steps), 3.5 ms at 2 738. The sums form takes two Choleskys and two inverses a step (not timed). 

The step's own solve (flows and prices of a step, one right side per level) would then be the larger part. A dense Cholesky over the balances loses Q already at 1 %. What works (`block_form.jl sparse=2`): the loosest flows carry the balances, a basis picked by a sparse LU with pivots by size; the rest is dense, one row per balance, and the difference left loses a bounded share (largest entry 1.2 where 1 is ideal). Errors after passes 1 to 4: 6.9e-4, 4.0e-7, 2.6e-10, 5.2e-12 at 0.01 %; 0.13, 1.4e-2, 1.6e-3, 1.7e-4 at 0.001 %. UMFPACK takes flows that touch one balance as pivots whatever their size unless told not to (`SINGLETONS` = 0). 138 of the 1 263 flows without limits lie outside every basis (they move contents between stores at one place for nothing): they get a curvature of 1e-14 / (beta v^2).
