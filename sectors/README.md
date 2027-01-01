# The model with all sectors

Status: first rung (S0 of `theory/43_places.md`): any PyPSA network file as a linear program in the sampler's form. No centre, no rounds yet.

- `src/network.jl`: the reader. Variables with one lower and one upper bound per step, balances, levels, capacities, limits over the whole time; no carrier is named. What it leaves out it lists (`Network.left`); an attribute it does not know and that is not at its default is an error. `part_of`: some of the steps as the whole time, with what a year has once (capital cost, a year's biomass, CO2 storage, bounds on energy) shrunk to their share.
- `src/checks.jl`: does a solution keep every constraint, and is every object's plan the best at the prices? The gaps add up to the distance from the optimum.
- `scripts/check_file.jl FILE [tied=F] [cut=1]`: both checks of the solution a file carries. `scripts/ties.jl FILE OUT`: free capacities that were tied to a partner in the solve, seen from the optimum. `scripts/solve.jl FILE OUT steps=1:64 every=8`: a small piece solved by HiGHS, then both checks.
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
