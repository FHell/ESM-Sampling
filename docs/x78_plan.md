# X78: one weather year split over several cards. Plan and state (2026-12-31)
Theory: theory/38 §38.3 (a). Code: `src/split.jl` and hooks in the other files that do nothing on one card. *The plan was written before the code; the lists of arrays and of numbers over the year were completed after it.*

**Form.** The year is cut into P stretches of nearly equal length, stretch k on card k. Every card has a complete solver, search and chain of its own for its stretch, and a task that runs today's code on it (`round!`, `jump!`, `force!`); the tasks go in step and meet where a number has to cross. All decisions (steps, lengths, ends of solves, refusals, halvings) are taken on every card from the same collected numbers, so they are the same everywhere. The momentum move of the capacities is made once, for all.

Three numbers in `dims`: T, the steps of the stretch (what kernels run over); Th, the columns of arrays that are read across a step: T + 1 when split; Ta, the steps of the year. The last column belongs to the neighbours: in an array of levels it is the next stretch's first step, in an array of steps' forces or energies the last step of the stretch before. The kernels read "after the last" and "before the first" there already, as in the ring of a whole year, so they need no change.

**Arrays with a time index, the full grid at hourly steps** (1 730 nodes, 8 760 steps, 5 548 coordinates, 3 664 stores and 25 465 limits of the grid in a step, 292 labels; GB on one card, from the log of `runs/H112/side_1.txt`):

| | GB | split |
|---|---|---|
| costs and start of the solves (`V`), in "tables" | 1.29 | yes |
| patterns, orders, addresses, in "tables" | 0.05 | no, whole on every card |
| weights of merged rows and groups | 1.70 | yes |
| levels: own energies, weights Z | 1.11 | yes |
| capped limits | 8.33 | yes, but they stand where hours are scarce: uneven |
| chains of the blocks | 3.63 | yes |
| coarse chain | 8.97 | yes |
| pool: factors, energies in double, vectors, products of the layers | 16.3 | yes |
| pool: room for work in pieces | 4.0 | made smaller by P: a card has 1/P of the steps |
| search and rounds: state 12.14, weights 2.55, changes 5.24, kept 2.30, distances at 0 1.78, on the way 2.30, walls 0.51, moved limits 0.35 | 27.17 | yes |
| windows of scarce hours, up to 4 | 4.42 | whole windows, shared out evenly |
| sum | 77.0 | |

Expected per card: 77.0 / P + 0.1 GB if the capped limits are even: 38.6 (0.50) and 19.4 (0.25). All capped limits on one card: 42.8 (0.56) and 25.6 (0.33). So 0.60 / 0.35 can be met. The parallel form of the elimination already keeps two matrices beside each inverse: the filling that the theory expects costs nothing more here.

Which arrays these are (columns are steps; rows in brackets, n = 5 548 + 3 664, m = 25 465 + 2 × 3 664 limits):
- *read across a step, so with one more column when split:* `x`, `y1`, `f`, `R`, `z` and `V.ref` (n); levels `b y Sy w h p Sp l c up` and `Z`, `own2` (stores); `glam` (labels); right sides and row sums of the chains.
- *plain:* `s p u g d1 d2 kept` (m), `h` (m and walls), `wt wa own lam` (stores), `a0` (limits of the grid), `V.bc` (n), factors `L`, weights `wc wm Q`, products `K`, capped limits `a Di L X`, matrices `H E F` of the chains, series `base prof` of the moved limits.

**What crosses a cut:**
- *Chains (blocks, single stores, coarse):* elimination of the steps 2..T of a stretch, all cards side by side, towards its own first step and the next stretch's first step; left is a ring with one step per card. Couplings, row sums and right sides of this ring go to all cards, each solves it for itself (at most a few steps of 292 rows: cheaper than sending it to one card and back).
- *Levels of the next step / forces and energies of the step before:* one column, before each use.
- *Per step sums* (products of vectors, tests, energies, gains): the numbers of all steps go to all cards and are added there in the order of today.
- *Extremes and sums over the year that are not sums of numbers per step:* listed below.
- *Window of scarce hours:* chosen from the energies of the whole year; the cards that hold its steps send energies (set-up) and right sides (solve) to the card that has the window. The card is the one that holds most of it, unless that has its share of the windows already.

**Minima, maxima and sums over the year** (found by reading all of `src`):

| where | what | how |
|---|---|---|
| `shift!` | a store's least room to both sides | two numbers per store, largest 1/room over the cards, before the draw |
| `threshold` | least own energy of a store, sets which limits are capped | minimum over the cards |
| `coarse_matrix!` | mean over the year of a label's own energy; which steps are stiff; equal weights along runs of stiff steps (`even!`) | sum; flags of all steps; weights of the year to the first card (rare) |
| `worth_half`, `matrix!` | number of steps whose energies are made anew, or fail the test of the half solves: decides between half and full solves | sums |
| `window!` | medians and the scarcest hours of the year | energies of the year to the first card, the choice back to all |
| `total`, `parts!`, `steps_parts!` | products of vectors in the solves, `gain!`, lengths of steps in s and p, `distances!`, `balance!`, test of a round with `fix` and the smallest distance, `refresh!`, share of the way in `shorten!`, cost | numbers per step of all cards, then as today |
| `distances!` | mean product: divided by the limits of the year | count of the year |
| `sums_of` | price sums per part, clipped amounts, for the force, `stands!`, the early end, side checks | one vector over the cards |
| `products`, `shares_of` (labels) | extremes of distance x price; stores' shares in slow directions | extremes; one vector |
| `short_way!` | an error on one card (no room, a failed factor) that is caught and followed by the long way | all cards leave the way together |
| random numbers | keyed by step | step of the year, not of the stretch |

**Transport:** through main memory of the one process, no device-to-device copies: a column has at most 9 212 numbers (74 KB), the ring's matrices 1.4 MB, a window's energies 370 MB once a set-up. About 10 meetings in an iteration, each estimated at 50 to 100 µs, against 30 to 60 ms for an iteration on the full grid. It needs nothing of the node (NVLink or not). Cards side by side at 40 nodes will be slower than one.

**Not with a split year:** several years, the mixed year, `gains`, `trace`, `fresh`, `thin`, the choice of blocks and the volumetric passes of the search, chains not in the difference form.

**Stages:** (1) one linear solve, (2) ways to centres, (3) rounds, (4) capacity steps and the option `split=P` of `capacity_chain.jl`, each at 40 nodes hourly with P = 1, 2, 4; then the full grid (X78 b), script to be reviewed before it is sent.

**Risk for one card:** the hooks are in the code that a production run uses, not beside it. With a whole year they return at once and all arrays have today's sizes, so the bits should be today's. That is a claim until the records of the code before and after are compared (`test/split_chain.sbatch`); no merge before that. A copy of the solver for split years alone would leave the old code untouched, but double some 1 000 lines. Production runs from pinned code are not touched either way.

## State when the work was put aside (31 December, 10:20)
**The code of all four stages was written before the order to stop at the plan came; it stands as work in progress on this branch.** Two cards, 40 nodes hourly, start E68 of H108, `test/split.jl`, jobs 4224568 (stage 1, no windows) and 4224570 (all stages, windows of 96 stores, one of them across a cut):

| two cards against one | |
|---|---|
| one linear solve | 80 and 80 iterations, with and without windows; gains equal to about 1e-11 against one card with the same order of elimination |
| forces at three centres | apart by 6e-10, 6e-8, 2e-7 widths (limit 1e-4) |
| iterations of the solves on these ways | **not within 3 %:** way 2 has 15 for 10 in its last solve; way 3 differs from the fifth solve on, 28 steps for 27 |
| first 5 rounds | same decisions, same iterations; all 12 rounds the same decisions, iterations within 2 |
| five capacity steps, two of them with rounds | forces apart by 1e-5 widths (root mean square), 5e-5 at most; 26 for 15 iterations in the first way |
| taken from the card | 6.71 GB on one, 3.09 and 3.69 on two; mostly the room for work in pieces, so it says little about the full grid |

- **Open first: the ways.** One card with the other order of elimination has the same iterations in all three ways; two cards have not. So round-off of the order alone does not explain it. Cause not looked for yet; an error is possible.
- *Round-off in the rounds is large enough to change decisions:* one card with the other order decides rounds 1 and 5 differently from today's order. The test for "the same decisions" therefore depends on the order it is compared with.
- *Not done:* the cause above; the same bits on one card as before; 4 cards; the script with `split`, and records going from one to several cards and back (job 4224571 cancelled in its first run); the script for X78 (b); documents beside this one.
- *Nodes:* two cards of csl14c256 have NVLink (NV6), not used.
- *Beside X78:* in `capacity_chain.jl` the tasks that set up the years shared variables of `main`, a race with `cards` of 3 or more. Corrected on this branch only.

## When the work resumes (theory session's reading, 31 Dec 2026)

1. **15 against 10 iterations on a way: an error until explained.** The solves end by their
   residual, so a stale preconditioner still gives the right forces; the agreement of the forces
   says nothing about it. One fresh linear solve takes 80 and 80 iterations, so look for something
   kept from solve to solve: which steps have their energies made anew (`matrix!`, `worth_half`),
   which limits are capped (`threshold`), which steps count as stiff (`even!`), the extra column at
   the cut after only some steps were renewed. Tests: (a) make everything anew before the solve
   with 15; 10 iterations then mean something was stale. (b) compare these flags per step and the
   extra columns between one card and two just before that solve; the first difference is the place.
2. The criterion "same decisions in the first 5 rounds" is against one card **with the same order
   of elimination** (met). The 3 % for the iterations stays.
3. Memory: if 4 cards come near 0.35 of one card, choose the cuts by the number of capped limits
   per step instead of equal length.
