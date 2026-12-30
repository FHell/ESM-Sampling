# The year cut into blocks that know of each other only through the stored energy at the cuts

A CPU prototype for theory/36 §36.5 and §36.6, rules and predictions in [NEXT_EXPERIMENTS.md](../NEXT_EXPERIMENTS.md), X68 and X69 (fixed before the code).
The year is cut at 12 or 52 dates. A block has the limits of its steps; the levels of all stores at its two ends are constants. No unit type is treated by its name.

- **X68:** the centre of the year for given capacities, found from the centres of the blocks, the levels at the cuts solved for. The law does not change.
- **X69:** law B, in which the filling shares at the cuts are sampled with the capacities, against law A, in which they are not. No Gaussian rounds; $\log Z$ is the value at the centre in both.

**Results in short.** X68: the same centre, but 1.5 to 1.8 times the work of today's way with 12 blocks and 1.7 to 2.3 times with 52; the bar was a half. X69: with 12 blocks the excess cost is 15 % larger, onshore wind lies 0.56 ± 0.08 spreads higher (the bar was 0.5),
the large reservoirs are 5.8 times slower than the slowest seasonal sum of A, and the Newton steps are 0.77 of A's (the bar was a third). The runs with 52 blocks did not mix.

## Files and how to run them

All from the repository root, after `export ESM_REACTANT_VARIANT=cpu; . hpc/env.sh; esm_load_julia`. Outputs: `/p/tmp/$USER/esm/theory/prototype_weeks/`.

| file | what |
|---|---|
| `blocks.jl` | the module: cutting, one block's way to its centre, the value and its derivatives, what a store can reach |
| `setup.jl` | the three systems and where their files lie |
| `check_blocks.jl` | the deterministic checks; 6 minutes with 8 threads |
| `outer.jl` | the step in the levels at the cuts, the ways of X68 |
| `solver.jl`, `solver.sbatch` | X68: `sbatch --array=0-8 .../solver.sbatch`; up to 1 h, 32 threads |
| `early.jl`, `early.sbatch` | the same with ways that end when the force on the capacities stands: `--array=0-4`; up to 1 h |
| `collect.jl` | the tables of X68 from the printed output |
| `sampler.jl`, `sampler.sbatch` | X69: `--array=0-5`; law A 2.3 h, law B 0.4 to 0.7 h for 3000 steps, 16 threads |
| `optimum.jl`, `judge.jl` | the least cost; the comparison of the laws: `judge.jl 59.860 401 A1.jls,A2.jls B12=... B52=...` |

Systems: d40: 40 nodes daily, 219 capacities, 117 stores (steps 1001 to 1010 of H67). h40: 40 nodes hourly, 217 and 129 (steps 1413 to 1432 of H108). d256: 256 nodes daily, 1344 and 631 (steps 1093 to 1112 of H86). Checks and X69: 40 nodes daily, 217 and 129, $\beta$ as in H58 times 3.97.

## Deterministic checks (all pass)

| check | 12 blocks | 52 blocks |
|---|---|---|
| (a) derivative along all capacities against central differences, relative, step 1e-3 / 1e-4 | 4.9e-7 / 4.9e-9 | 4.6e-5 / 4.6e-7 |
| (a) along all shares | 1.2e-3 / 1.2e-5 | 1.2e-4 / 1.8e-6 |
| (a) along both | 6.8e-6 / 7.2e-8 | 8.2e-5 / 6.5e-7 |
| (a) 12 single ones, step 1e-3 only, largest error | 3.6e-6 | 2.7e-3 |
| (c) at the best levels: value of the blocks less that of the year | -4.7e-10 | -7.0e-10 |
| (c) forces on the capacities, of its own size | 1.6e-15 | 1.8e-15 |
| (c) largest force on a level times the store's content (should be 0) | 4.3e-11 | 8.2e-9 |
| (d) levels just inside and outside of what a store can reach: `possible` agrees with whether a centre exists | 24 of 24 | 24 of 24 |

(b) One block against the solver of barrier/src: price sums within 4.1e-13 of their own size, levels within 1.8e-11 of a store's content, value within 7.0e-10. The errors of (a) fall with the square of the step, as they should.

## X68: the solver

Counted as the rule says: Newton steps of the blocks weighted by their length, plus one full step of the year for every outer step. "Today" is the whole year as one block, same start, same end test (every limit within 0.01, balance within 0.01).
- **blocks**: X68 as written: blocks to their centres, one step in the levels, repeat.
- **loose**: a full step first, and the blocks go on by themselves only until every limit is within 0.3. Added after the first numbers.

"Force right": the first time the force on the capacities is within 0.02 widths root mean square (0.2 single, 0.1 along a kind) of the end's, seen from outside; a rule cannot stop there, it only shows what is there to gain. Means over the ways that arrived, ratios against the same steps; "force right" over all ways.

| case, steps | today: whole, force right | 12 blocks: arrived, outer, together, of today's; force right, of today's | 12 loose | 52 blocks | 52 loose |
|---|---|---|---|---|---|
| d40 1001-1010 | 3.90, 2.40 | 10/10, 2.10, 6.00, **1.54**; 3.31, 1.38 | 10/10, 3.10, 3.78, **0.97**; 1.91, 0.86 | 10/10, 2.90, 6.61, **1.69**; 4.94, 2.06 | 10/10, 3.40, 4.05, **1.04**; 2.55, 1.06 |
| h40 1413-1417 | 8.40, 3.80 | 5/5, 3.00, 13.35, **1.59**; 6.42, 1.69 | 5/5, 4.20, 9.02, **1.07**; 5.38, 1.42 | 3/5, 3.33, 12.11, **1.45**; 8.88, 2.34 | 5/5, 5.40, 9.51, **1.13**; 5.96, 1.57 |
| h40 1418-1422 | 12.60, 6.20 | 5/5, 5.20, 20.43, **1.62**; 7.86, 1.27 | 4/5, 7.00, 14.60, **1.06**; 7.05, 1.14 | 4/5, 6.75, 21.69, **1.89**; 15.57, 2.51 | 3/5, 8.33, 14.84, **1.44**; 9.52, 1.54 |
| h40 1423-1427 | 8.40, 2.00 | 5/5, 2.60, 12.87, **1.53**; 6.55, 3.27 | 4/5, 4.50, 9.89, **1.20**; 5.65, 2.83 | 5/5, 5.60, 16.84, **2.00**; 9.95, 4.98 | 3/5, 6.00, 10.31, **1.24**; 5.52, 2.76 |
| h40 1428-1432 | 11.00, 5.40 | 5/5, 3.40, 15.40, **1.40**; 7.50, 1.39 | 5/5, 4.80, 11.03, **1.00**; 6.27, 1.16 | 5/5, 4.40, 15.90, **1.45**; 12.53, 2.32 | 5/5, 5.60, 10.85, **0.99**; 7.99, 1.48 |
| d256 1093-1097 | 6.80, 4.40 | 5/5, 3.20, 12.83, **1.89**; 9.77, 2.22 | 5/5, 4.40, 8.44, **1.24**; 5.65, 1.28 | 5/5, 6.60, 18.37, **2.70**; 17.09, 3.88 | 5/5, 6.80, 10.78, **1.59**; 8.58, 1.95 |
| d256 1098-1102 | 8.40, 6.40 | 3/5, 3.67, 13.05, **1.51**; 8.33, 1.30 | 4/5, 4.50, 8.83, **1.01**; 6.08, 0.95 | 5/5, 7.00, 17.20, **2.05**; 15.18, 2.37 | 5/5, 8.20, 11.86, **1.41**; 9.02, 1.41 |
| d256 1103-1107 | 10.20, 7.40 | 5/5, 4.00, 14.16, **1.39**; 10.01, 1.35 | 5/5, 5.00, 9.79, **0.96**; 6.79, 0.92 | 4/5, 9.00, 20.48, **2.05**; 19.63, 2.65 | 4/5, 12.00, 15.94, **1.56**; 12.19, 1.74 |
| d256 1108-1112 | 9.60, 7.60 | 4/5, 6.50, 22.11, **2.39**; 10.84, 1.43 | 1/5, 5.00, 10.41, **1.49**; 6.91, 0.91 | 3/5, 9.33, 22.26, **2.47**; 20.07, 2.68 | 2/5, 11.00, 15.63, **1.56**; 14.06, 1.85 |
| h40, all 20 | 10.10, 4.35 | 20/20, 3.55, 15.51, **1.54**; 7.08, 1.63 | 18/20, 5.06, 11.01, **1.07**; 6.09, 1.40 | 17/20, 5.12, 16.87, **1.71**; 11.73, 2.70 | 16/20, 6.12, 11.08, **1.16**; 7.25, 1.67 |
| d256, all 20 | 8.75, 6.45 | 17/20, 4.29, 15.44, **1.77**; 9.74, 1.51 | 15/20, 4.67, 9.12, **1.08**; 6.36, 0.99 | 17/20, 7.76, 19.21, **2.28**; 17.88, 2.81 | 16/20, 9.06, 13.01, **1.52**; 10.90, 1.73 |

**The rule.** (a) holds: at 40 nodes daily all ways arrive, with forces at most 0.0008 widths root mean square from the centre (form "blocks"). (b) fails in every case, for all four forms. A way needs more than today in 36 of the 37 arriving ways with 12 blocks and in all 34 with 52.

| prediction | |
|---|---|
| (a) holds (90 %) | held |
| (b) at most a half (45 %), at most a third (25 %) | both failed: 1.64 with 12 blocks, 1.97 with 52 over the 40 steps |
| outer steps 3 to 6 in the mean (60 %) | held with 12 blocks (3.9), not with 52 (6.4) |
| if it fails, by the hard ways, whose stores empty in the scarce week (65 %) | failed: easy ways miss the bar as clearly. Of the two hard ones 1422 is the only way below today's (14.3 against 17), 1102 is at 15.1 against 13 (12 blocks) |

**Why.** (1) In the first round every block needs 3 to 8 steps, not only the hard one, since the test asks for every single limit. (2) Every outer step costs a full step, and at least two are needed, about four in the mean with 12 blocks.
(3) Blocks centred at not yet right levels push stores against what they can charge or discharge by the next cut, so the step in the levels overshoots.

**Steps that leave the possible set.** The plain step (going 0.95 of the way to the wall) went to and fro for ever in several of the first ways at 256 nodes. So the step goes at most half of the way to the wall. With this rule all but 3 (12 blocks) and 6 (52 blocks) of the 40 ways arrive within 25 rounds; the others go to and fro
with hydro, PHS, battery and hydrogen stores, after a step taken in full. Where they are stopped, their force on the capacities is within 0.04 widths of the right one. A search along the value, which is concave in the levels, should mend this at the price of more rounds; not built.

**Stores empty or full at a cut.** Levels within 0.1 % of an end: with 12 blocks 8.5 of 1548 (h40) and 1.6 of 7572 (d256) in the mean, with 52 blocks 40 of 6708 and 59 of 32812. They are mostly the same before and after a step (with 12 blocks the distance to the end changes by a factor of at most 2.7), and the ways that fail do not fail at them: the stores concerned are
between 2.7 and 98.5 % full, most of them far from both ends. The hindrance is what a store can move between two cuts, not its being empty or full (read off the printed cases, not tested separately).

**Ways that end when the force stands** (34 §34.12: a step changes it by less than the bounds above). Today's way is ended by the same rule and goes on from its own last point, so this is the fair reference. Twelve blocks cost the same as the whole year, 52 blocks more:

| case, steps | today | 12 blocks: arrived, full steps, block years, together, of today's | 52 blocks |
|---|---|---|---|
| d40 1001-1010 | 3.20 | 10/10, 2.10, 1.07, 3.17, **0.99** | 10/10, 2.60, 1.31, 3.90, **1.22** |
| h40 1413-1422 | 5.70 | 10/10, 3.00, 3.67, 6.67, **1.17** | 10/10, 3.90, 3.91, 7.81, **1.37** |
| h40 1423-1432 | 4.30 | 10/10, 2.30, 2.58, 4.88, **1.14** | 10/10, 3.20, 2.85, 6.05, **1.41** |
| d256 1093-1102 | 5.10 | 10/10, 2.60, 2.96, 5.56, **1.09** | 9/10, 6.11, 5.35, 11.46, **2.19** |
| d256 1103-1112 | 8.40 | 10/10, 3.30, 4.08, 7.38, **0.88** | 10/10, 9.70, 8.43, 18.13, **2.16** |
| h40 and d256, all 40 | 5.88 | 40/40, 2.80, 3.32, 6.12, **1.04** | 39/40, 5.72, 5.13, 10.85, **1.83** |

Largest error of the force at the end, root mean square in widths: today 0.044, 12 blocks 0.009, 52 blocks 0.031. The blocks end closer to the centre, so at equal error they would be somewhat cheaper than the table says.

## X69: law B against law A

3000 steps each, the first 400 used for the widths and left out. $1/\beta_k$ = 5.5 bn EUR / 217, least cost 59.860 bn EUR. Means ± their error (spread times root of time over steps); differences in spreads of A, with the error of both.

| GW | A, runs 1, 2 | 12 blocks, runs 1, 2 | 12 blocks less A | 52 blocks, runs 1, 2 | 52 blocks less A |
|---|---|---|---|---|---|
| onshore wind | 147.6 ± 0.5, 148.4 ± 0.6 | 151.4 ± 0.5, 151.8 ± 0.5 | **+0.56 ± 0.08** | 149.5 ± 0.6, 147.6 ± 0.6 | +0.09 ± 0.09 |
| solar | 566.0 ± 1.2, 565.0 ± 1.6 | 564.3 ± 1.2, 563.4 ± 1.3 | -0.09 ± 0.07 | 569.4 ± 1.1, 570.0 ± 0.9 | +0.23 ± 0.07 |
| offshore wind | 4.56 ± 0.16, 4.26 ± 0.17 | 4.63 ± 0.13, 4.85 ± 0.14 | +0.27 ± 0.12 | 4.61 ± 0.18, 5.04 ± 0.19 | +0.34 ± 0.15 |
| gas | 57.1 ± 0.2, 57.6 ± 0.2 | 57.6 ± 0.1, 57.6 ± 0.2 | +0.12 ± 0.08 | 66.0 ± 0.3, 62.8 ± 0.2 | +3.2 (runs +3.95, +2.48) |
| battery | 30.5 ± 0.4, 30.2 ± 0.3 | 30.1 ± 0.3, 30.2 ± 0.3 | -0.06 ± 0.09 | 27.7 ± 0.3, 28.3 ± 0.4 | -0.62 ± 0.10 |
| hydrogen | 4.56 ± 0.04, 4.41 ± 0.05 | 4.31 ± 0.06, 4.31 ± 0.05 | -0.29 ± 0.08 | 3.72 ± 0.04, 3.75 ± 0.05 | -1.25 ± 0.08 |

| | A, runs 1, 2 | 12 blocks, runs 1, 2 | 52 blocks, runs 1, 2 |
|---|---|---|---|
| excess cost, bn EUR | 5.290 ± 0.036, 5.193 ± 0.024 | 6.037 ± 0.034, 6.016 ± 0.030 | 6.819 ± 0.075, 6.579 ± 0.042 |
| of A's | | **1.150 ± 0.006** | 1.278 ± 0.009 (runs 1.301, 1.255) |
| 90 % time of log kappa, steps | 35.9, 33.4 | 37.2, 37.1: **1.05** of A's | 45.9, 48.9: 1.34 |
| slowest seasonal sum, steps | 35.7, 54.9 (both: 40.7) | 236, 234: **5.8** of A's (hydro) | 372, 370: 9.1 (hydro) |
| stores turned round, per half drift | - | **1.8 %, 1.7 %** | 7.2 %, 6.7 % |
| steps with at least one store turned round | - | 99.2 %, 99.2 % | 100 %, 100 % |
| Newton steps in years, per step | 6.38, 6.79 | 5.08, 5.04: **0.77** of A's | 3.93, 4.02: 0.60 |
| seconds a step, 16 threads | 2.75, 2.59 | 0.82, 0.58 | 0.47, 0.71 |

Stored energy, TWh, mean of each twelfth of the year, both runs:

| | | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hydro | A | 9.7 | 4.2 | 3.3 | 4.6 | 7.0 | 9.6 | 13.5 | 17.7 | 19.7 | 19.5 | 19.2 | 12.7 |
| | 12 | 11.7 | 7.4 | 6.8 | 7.7 | 9.4 | 11.1 | 13.0 | 15.5 | 16.7 | 16.8 | 17.4 | 13.3 |
| | 52 | 11.7 | 7.0 | 4.3 | 5.3 | 8.5 | 11.4 | 14.8 | 17.6 | 18.8 | 18.5 | 18.4 | 14.0 |
| PHS | A | 1.53 | 0.48 | 0.48 | 0.81 | 0.81 | 0.74 | 1.03 | 2.09 | 2.00 | 1.44 | 1.74 | 0.78 |
| | 12 | 1.56 | 0.79 | 0.92 | 1.32 | 1.36 | 1.32 | 1.17 | 1.84 | 1.75 | 1.16 | 1.89 | 0.92 |
| | 52 | 1.66 | 1.14 | 1.05 | 1.23 | 1.24 | 1.32 | 1.32 | 1.46 | 1.55 | 1.38 | 1.38 | 1.28 |
| hydrogen | A | 0.47 | 0.24 | 0.29 | 0.32 | 0.32 | 0.35 | 0.35 | 0.44 | 0.46 | 0.37 | 0.49 | 0.23 |
| | 12 | 0.41 | 0.38 | 0.36 | 0.32 | 0.35 | 0.38 | 0.36 | 0.42 | 0.41 | 0.29 | 0.43 | 0.24 |
| | 52 | 0.31 | 0.30 | 0.29 | 0.31 | 0.31 | 0.33 | 0.28 | 0.30 | 0.29 | 0.31 | 0.32 | 0.29 |
| battery | A | 0.092 | 0.090 | 0.100 | 0.089 | 0.088 | 0.093 | 0.090 | 0.084 | 0.098 | 0.093 | 0.100 | 0.085 |
| | 12 | 0.092 | 0.087 | 0.099 | 0.088 | 0.087 | 0.090 | 0.088 | 0.086 | 0.098 | 0.092 | 0.096 | 0.082 |
| | 52 | 0.082 | 0.078 | 0.085 | 0.083 | 0.083 | 0.088 | 0.076 | 0.077 | 0.082 | 0.084 | 0.086 | 0.081 |

**The rule, at 12 blocks.**

| | asked | found |
|---|---|---|
| may stand in: excess cost | at most 25 % larger | 15.0 ± 0.6 %: met |
| may stand in: every sum | within 0.5 spreads | onshore wind 0.56 ± 0.08: missed, by less than one error; the other five within 0.29 |
| samples well: 90 % time of log kappa | at most 1.5 times | 1.05: met |
| samples well: slowest seasonal sum | at most 3 times | 5.8: missed |
| samples well: refused steps | below 1 % | 1.7 % of the stores per half drift; if a whole step were refused for one store, 99 % of the steps: missed |
| worth it: Newton steps | at most a third | 0.77: missed |
| length | 50 times of the slowest sum of A | 2600 steps per run, slowest sum of A 47 (offshore wind): 55 times. Of the slowest seasonal sum of B only 11 times per run |

| prediction | |
|---|---|
| excess cost 5 to 20 % larger (55 %) | held (15 %) |
| batteries or hydrogen fall, by 0.2 to 1 spread (55 %) | held by hydrogen (-0.29 ± 0.08); batteries -0.06 ± 0.09 |
| gas rises (60 %) | not decided: +0.12 ± 0.08 (at 52 blocks clearly up) |
| B may stand in for A (40 %) | failed as the rule is written, by onshore wind alone, within the error of the bar |
| times of kappa hold (65 %) | held |
| times of sigma hold (45 %) | failed |
| at most a third of the steps (60 %) | failed |

**The runs with 52 blocks did not mix.** Gas differs between the two by 3.2 GW, ten times the errors given, PHS in spring by a half (0.96 against 1.50 TWh). They started from the best shares of two different sets of capacities. So the errors in their columns are too small and their means are not those of the law.

Left out: with the first 1000 steps left out instead of 400 the numbers of 12 blocks stay (cost 1.153, onshore wind +0.58 ± 0.09, slowest seasonal sum 209 against 42).

## Where the code departs from the text

- A single store is turned round, not the whole step. What is possible is a product over the stores (nothing but its own rates limits a store's levels, as shed has no limit), so this is exact as well.
- The logarithms of the level limits at the cuts belong to the block that begins there. So the best shares give the year's centre exactly; the measure of a share is $(\sigma(1-\sigma))^r$ with $r$ = 2.5e-4, flat for every purpose.
- A thousandth of what a store can reach is kept free at both ends.
- Seasonal sums are of the stored energy over the year, not of the shares at the cuts alone, so that A has them too.
- The ends of all ways are also tested before the first step, so a block may need none.
- X68 (a) runs on the 40-node daily system whose capacities were recorded (219 capacities), the checks and X69 on the present one (217).

## Choices made after seeing numbers

X68: the forms "loose" and "early ends"; the end test before the first step; at most half of the way to the wall instead of 0.95; early ends: the change is divided by the share of the step taken, blocks move at least once after a shortened step, and after a failed way the next starts from the exact centre.
Tried and dropped: a share of the step for every store by itself (one way, 256 nodes, step 1098, 12 blocks: not there after 24 rounds, where the common share needs 3). No bar and no count was changed. The final jobs ran all steps anew.

X69: the margin of a thousandth (a hydro store stuck at a wall and heated its velocities); the widths of a store's shares as a matrix that knows what a store can do between two cuts, and in a second change what the changes of a year can add up to (single widths left hydro with times near 300; the matrix did not cure it).
The first 400 steps left out: the length of the learning, fixed before the final runs. Run 1 of A ran on the first version of the sampler; the later changes concern the shares only. A first run with 12 blocks and the older widths (2600 steps) gave cost 1.18 and onshore wind +0.73 ± 0.28, against a much shorter run of A.

## What is least certain, and what was not checked

1. **The sampler has no test against a known law, and no step is accepted or rejected.** The step size was 0.1 in all runs and not varied, so its bias is not known. The squared velocities are within 3 % of 1 for every kind and for the shares (both runs together; 7 % in a single run), and the largest of the 129 stores (2.40, 1.61) is what chance gives (2.39, 1.58). That is a necessary sign only.
2. **Both runs with 12 blocks start near the best shares** (0.9 of these, 0.1 of a middle point), not from far apart. Hydro has times near 235 steps, so 2600 steps hold 11 of them. Its curve, and what depends on it, is less certain than the errors say. The equal means of the two runs do not show that the start is forgotten.
3. Onshore wind at 0.56 ± 0.08 against the bar of 0.5: the runs do not decide this.
4. The centre's value stands for $\log Z$ in both laws. Whether what it leaves out changes the difference of A and B was not looked at.
5. X68: which ways fail to arrive depends on the 25 rounds and on the half; the means leave these ways out, which flatters the blocks.
6. "What a store can move between two cuts is the hindrance" is read off the printed cases.
7. Not done: X68 (c), any run on a card, law B at other sizes, checks (a) to (d) at other sizes than 40 nodes daily.
