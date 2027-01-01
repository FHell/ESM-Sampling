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

The optimum lies between bound and cost each time. Below 1 because an object between two limits needs one 1/beta, not two. It did not stop at any of the three; lower was not tried. The ways out carry 1e-3 MW or less at every balance. Levels reach 1e8 MWh: the small numbers that keep the factors standing have to follow the size of each variable (with one number for all the prices stall at 1e-6), and GMRES on top of the factors replaces plain refinement.
