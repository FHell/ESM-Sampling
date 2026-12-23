# A space–time transport hierarchy of moves (phase 1: design, array-form core, predictor)

> Development note of experiment E36 ([experiments.md](experiments.md)): the user's request of
> 2026-11-28 for "a principled, theory driven hierarchy of moves" that is "genuinely spatio-temporal in
> nature from the start". Phase 1 is the design, its array-form kernel in `device/src/stx.jl` with
> deterministic tests (`device/test/test_stx.jl`), and a deterministic predictor on real states
> (`device/scripts/stx_predict.jl`) that says whether a GPU campaign (phase 2) is worth running. The
> family is not scheduled in any driver and not described in `system/moves/` yet. Phase 1b (§10) asks
> whether the closure rule or the support confines the two-slot exchanges
> (`device/scripts/exchange_predict.jl`); phase 1c (§11) whether the per-unit capacity scores see the
> unmet coordinates (`device/scripts/score_gap.jl`).

> **Corrected 2026-12-22** ([move_ladder.md](move_ladder.md) §2): the limit of one slot's slack per draw (§0, §3) holds for the charts tried here, not for every
> line move. A common logit shift of each half moves of the order of √m slots' slack.
> **Corrected 2026-12-23** ([move_ladder.md](move_ladder.md) §8): §10.2 reads single draws of the unit rule in time as having no drift. In sweeps with O(T) draws per unit, at single real nodes,
> it mixes the half-year contrast in 3–5 sweeps.

## 0. Verdict of phase 1

**The construction as built will not pass the acceptance test.** On the 40-node daily states of campaign
H17 (4 000 sweeps of every present family from the two starts of the instrument), no kind of site at any
pair of levels moves more than about 0.1–1 GWh of seasonal hydro energy per draw, whatever its support
(a single reservoir over two days or every reservoir of the network over the year), and the draws carry
no drift toward the other start (|mean displacement| ≲ 10⁻³ of the gap per draw, of mixed sign). The gap
between the starts along these directions is about 10³ draws wide (median draw/gap 10⁻⁴–3·10⁻³ for the
hydro sites; the present `slong` 1.4·10⁻³, `sblkg32` 10⁻⁴–7·10⁻²). Read as a random walk with every level
pair drawing once per sweep, the coarse hydro coordinate needs of the order of 10⁴ sweeps (§7.3), a factor
of up to 5 against today's e-folding of 10⁵ at a cost per sweep of several times today's: not the "few
thousand sweeps" of the acceptance test, and not by a margin that a GPU campaign would have to resolve.

**What causes it.** A single exact line draw is limited on these states by what the support's slots allow:
with the additive split of the frame (a tent of the state of charge, the followers pro rata) by the nearest
of thousands of walls (a follower at its bound, a reservoir at its zero-release wall, an instant at its
box: §7.2); with the charts of R4, which reach all walls together, by the Jacobian of the chart and the
followers' running cost (which units cover the change in each half), at the same energy scale. §3 shows why
no single line move can do better on a wall-bounded landscape: the energy it moves is of the order of one
slot's mean slack, not of the support's total (the volume argument), so the frame's R3 ("the energy it can
move grows with its support") holds in the quadratic idealisation and not at walls. The weakest point is
therefore not an engineering detail of the kernel but the move type: exact single-line Gibbs updates of a
collective coordinate whose slots are each confined. §9 names what could change that.

**Phase 1b (§10)** confirms the verdict and locates the cause: `slong`'s 131 MWh are physical slot walls
(zero release, a follower of the node at its bound), not the followers' cost slope (which alone would
allow 3–15 GWh); one named gas unit per slot instead of the pro rata followers lifts the time exchange by
1–5× to its slots' ceiling (median about 0.5 GWh per side for a daily hydro slot), and gas-against-gas in
space moves 9–10 GWh per draw with drift; but no time exchange, with either rule, drifts toward the other
start.

**Phase 1c (§11)**: at 40 nodes the per-unit capacity scores do not differ between the two starts
(no unit beyond 3 SE; per-unit precision 0.02–0.08 of the capex force for renewables and storage, 0.26
for gas), so the unmet seasonal coordinate is invisible to the capacity step there; at 256 nodes the
solar scores carry the unmet regional mode (±0.067 ± 0.009 of the capex force across the first country
contrast). The acceptance criterion should be the relaxation of the per-unit scores and their coarse
spatial contrasts, not the meeting of every operation coordinate.

What phase 1 built stands on its own: one kernel for every pair of levels and four kinds (:S, :F, :SF,
:X), exact on arrays by deterministic tests, with the follower charts and the slack exchange as tested
constructions of R4, and a predictor that reads the walls of any family from real states.

## 1. Principle

The operation at fixed weather and capacities is a flow problem on the space–time network. Energy is
conserved at every (node, step); it is transported in space by the line flows (the spatial difference
of the angle θ, a potential per step) and in time by the storage power (the time difference of the state
of charge e, a potential per storage unit); its sources are the dispatchable generation and the priced
residual (shed, dump). The node balance is the stiff coupling (a shed MWh costs 3000 €, 0.12 nats at
the defaults). The slow coordinates found by campaign H15 are balance-preserving rearrangements at large
scale: in which season the reservoirs of a region release against the dispatch that covers the
difference, and which region generates with the flows that carry it.

A move of the hierarchy is therefore a coarse circulation: it moves one or both potentials along a profile
over its support, a tree cell × a window of the year, and closes the balance of every (node, step) of the
support locally, with the dispatch of that node. Every hand-built family is one such circulation at one
scale with one closure (`tsoc`: one unit, two steps; `sblk{L}`: one unit, a plateau of L steps; `slong`: a
plateau of any length, power at two steps; `sblkg`: a class in a cell, a plateau; `tcut`: an angle bump
over a cell, flow on its cut only; `xloc`: a generator pair with re-routed flows; `sxlong`: two storage
units). The hierarchy makes support, profile and closure data of one kernel.

## 2. The family

### 2.1 Supports

- **Time.** The blocks of the balanced bisection of the cyclic year (`time_blocks`, first half ⌊n/2⌋ steps
  as the observables' `PathHaar`): depth 0 the year, depth d blocks of about T/2^d steps, down to single
  steps. A block with two halves W1, W2 is a *window* (a Haar function in time); a block used whole is a
  *scaling* function in time.
- **Space.** For storage, the cells of each storage class's own tree (`tree_cells` of the partition
  restricted to the class's nodes, as the aggregates `sblkg` use) and every single node; for flows, the
  contrasts of the node tree (`haar_basis` of all nodes: a cell P with children c1, c2).
- **Every pair of levels.** Every cell × every block at every pair (time depth, space level), corners
  included (one node × two steps; the network × the year). A site is a bag of slots (node, step), one per
  node of its cell (and ring, below) and step of its block.

### 2.2 The kinds (data of one kernel)

At a slot the kernel has at most one storage unit (its SoC term over the step, both instants with slopes
of host data), the dispatchable units of the node (the followers), and in the flow layout the lines of the
node listed with the slot as their near end. Every term is the system's own (`soc_c`, `gen_c`, the line
overload, the balance slot); only the slopes differ between kinds.

- **:S, storage in a cell over a window.** The SoC of the class's units in the cell rises by t times a
  tent over the window (0 at both end instants, 1 at the middle instant), so each unit's power changes by
  a constant over each half (+ in W1, − in W2): the Haar function of the power. Energy t·Σk h moves from
  W1 to W2. Units with fewer hours than min(nΔt/4, 24 h) are left out of a window of n steps (they cannot
  carry energy across it).
- **:F, flows between the children of a cell over a block.** The injection pattern φ (+ the dispatchable
  capacity of c1's nodes normalised to 1, − that of c2's to −1) is carried by the angle profile ψ that
  solves the principal submatrix of the susceptance Laplacian on P (lines to the outside ground it; an
  ungrounded part gets the pseudo-inverse with φ made zero-sum on it): the injection change is φ on P and a
  zero-sum leak at the ring (the outside nodes at the far end of a moving line), which are slots too. ψ
  depends on the network and the capacities only and is tabulated per contrast. t is the MW moved from c2
  to c1 in every step of the block. This is the spatial analogue of the Haar function of the power: the
  flux changes throughout the cell, not on its cut (as the Haar angle bump `tcut` does).
- **:SF, storage exported.** The tent of :S on the class's units in one child, with an angle profile
  whose injection cancels their nominal injection exactly at their nodes (φ = −κ_s there) and spreads it
  over the other child's dispatchable nodes: the storage's seasonal shift is carried by the flows to the
  dispatch of the other child. On a part of the cell that no line grounds (an island inside it, joined by
  links only) φ is made zero-sum there and the cancellation is not exact; the followers take the rest.
- **:X, the slack exchange** (§2.4): the storage of a class in a cell exchanges energy between the halves
  of a window against the dispatch of the same nodes, every slot in proportion to its own slack.

### 2.3 Closure and the walls (:S, :F, :SF)

Every slot's requirement change g_j per unit t (the storage's nominal injection κ_s(ae1 − ae) and the
flows listed at it) is taken by the node's followers along a chart chosen per site (`stx_follow`):

- **outputs** (chart 0): the units with ω > 0 keep their shares of the output, P(t) = (Q + g t)₊ + e, the
  share-preserving rule of sampler.md §5.2 with one change: units at or below 0 do not move (a unit the
  soft box lets sit slightly below 0 is not pushed further down);
- **headroom** (chart 1): the units with ω < 1 keep their shares of the headroom H = Σκ(1 − ω), the
  headroom left is H(t) = H + Q₊ − (Q + g t)₊; units at or above capacity do not move.

Q = r + Σκ clamp(ω) (+ the nominal storage correction `soc_qadj4`) over the moving units changes by
exactly g t; beyond the kink of (Q + g t)₊ the residual takes the change. The Jacobian is
(P(t)/P)^(n−1) or (H(t)/H)^(n−1) per slot, written as kink data (P' = −H, e' = −(H + Q₊) for the
headroom chart). The line is restricted to the interval where every active slot's chart lives
(P(t) > 0, or H(t) > 0; `stx_bounds`), on which a unit's membership does not change. Every site is
generated once per chart, so each direction of each line is free of the followers' walls in one of them.

### 2.4 The slack exchange (:X)

For a storage unit u in a window, every slot j (step of the window) has a storage slack R_j (its output
down to zero in the half where the output falls, up to its rating where it rises; MW) and a follower
slack F_j (their headroom where they rise, their output where they fall), and m_j = min(R_j, F_j). For
t > 0 the unit moves E = t w_u MWh (w_u its energy capacity at plan time): in each half its output changes
by ∓E m_j/(M Δt) at slot j (M = Σ m over the half), the followers by the opposite, split by headroom or
output. Every slot's residual stays, and every slot's slack falls in proportion, m_j(t) = m_j(1 −
E/(MΔt)): the line reaches all walls of a half together at E = MΔt, not the nearest one. The SoC follows
as the prefix sum of the release changes over the unit's window (0 at both ends; a unit moves only if both
halves have an active slot). The direction depends on the state, but only through quantities constant
along the line (the shares m_j/M, the differences R_j − F_j, the followers' shares), so the curve is a
coordinate line with the Jacobian Π_halves (1 − E/(MΔt))^(n_h−1) Π_slots (1 − ΔP_j/F_j)^(g_j−1). The
line is restricted to the region where the chart and the memberships live: E < MΔt in every half (t > 0),
the storage's slack in the other direction (t < 0), and every instant of a moving unit inside [0, 1]
(where the release is linear in t). The two orientations (which half's output falls for t > 0) are the
two charts.

### 2.5 Why each move keeps π(v | x, k) invariant

- **:S, :F, :SF.** The direction (SoC slopes of the tent, angle profile, line slopes) is host data that
  depends on the network, the partition, the storage data and the capacities at plan time: construction
  1 of sampler.md §5.1. The followers' charts are coordinate lines (construction 2) with the Jacobian
  step; their membership (ω > 0 or ω < 1) and the chart's life (P or H > 0) are properties of the set of
  states on the line inside the hard bounds, so the restricted draw is the Gibbs draw of the line target on
  a line-invariant set and keeps it invariant (the argument of the first-exit region, storage.md).
- **:X.** A coordinate line of the chart of §2.4, the Jacobian step with the product of the share and the
  follower factors, restricted to the region where every membership used to build the direction is
  constant (hard bounds). Outside it the direction would be another one; the kernel never leaves it.
- **Guards.** Eight roots per secondary quantity (`nroots`): the balance residual of a slot bends at
  every clamp of its followers on both pieces of their kink and at the storage injection's kinks, and
  with hundreds of slots per site one slot with five sign changes held every coarse site at K = 4. The
  root and cap guards are properties of the line, as for every family.
- **Rounds.** Two sites of a round share no (node, step) slot; a site reads and writes only its slots
  (their residual, dispatch, angles, the SoC instants of its units inside its window; a window's end
  instants are read only), so a round is a product of invariant site kernels (`check_conflicts`).
- **Two changes to shared code** made this possible: a hard bound may be infinite on one side (a chart
  that never dies in that direction): it is no point of either form, and the side's ray decides whether
  the line is improper (`bounded_mass`); the first-exit families have finite bounds and are unchanged.

## 3. Theory: what a coarse line move can and cannot do

**The quadratic idealisation.** For a Gaussian target, line Gibbs along a basis is Gauss–Seidel for the
precision in that basis (Roberts and Sahu 1997); with a hierarchical basis of a path or a planar graph
the condition number is O(1) in one dimension and O(log² N) in two (Yserentant 1986), so the slowest
mode relaxes in O(1)–O(log²) sweeps. A coarse line move in direction d has a conditional spread
1/√(dᵀQd), large for a smooth d when Q is stiff only in differences (a Laplacian): the coarse move then
moves the coarse coordinate by its own equilibrium spread in one draw. That is the multigrid argument
behind R2 and R3.

**Walls change it.** Each slot of a support has walls of its own: a follower at 0 or at capacity, a
reservoir at zero release, an instant at the box. Within its walls a slot has a slack s_j, distributed
continuously from 0 up. Then for any line move over m slots:

- with an *additive* split (every slot moves by a fixed fraction), the line stops at the nearest wall,
  min_j s_j/a_j: the minimum of m slacks is O(s̄/m) per slot, so the total moved is O(s̄), one slot's slack,
  whatever m;
- with a *multiplicative* split (a chart that scales the slacks, so all walls are reached together, R4's
  candidate), the line is free up to Σ s_j, but the Jacobian (1 − E/M)^(m−1) of a chart over m
  coordinates concentrates the draw at E ≈ M/m = s̄: again one slot's mean slack per draw.

This is the volume argument of hit-and-run on a polytope: in a box of m coordinates the segment through a
point along any fixed direction, or the ray of any scaling chart, carries a share of order 1/m of the
segment's length near its far end. A single line draw moves a collective coordinate over m wall-bounded
slots by O(one slot's slack); what the chart buys over the additive split is the mean slack instead of
the minimum, and the minimum over thousands of slots is a slot sitting at its wall. The frame's R3 ("the
energy it can move grows with its support") holds in the quadratic regime and fails at walls. Where the
coarse coordinate is coupled (the slots confined relative to each other, as the gas of a node follows its
hydro), the coarse move is still the only move that changes it without breaking the coupling; its value is
then the mean slack per draw, against the nearest wall for the hand-built moves, and the number of coarse
draws per sweep.

**What remains empirical**: whether the walls the line meets are physical (a reservoir at zero release
for weeks, gas at its capacity in the peak hours) or the thermal penetration of soft walls (a follower
sitting 10⁻⁴ below 0); how wide the equilibrium distribution of the coarse coordinate is (a flat landscape
with walls relaxes by diffusion, (gap/step)² draws; a confining cost by drift, gap/step draws); and how
the slacks scale with T and N. §7 measures the first and the step sizes on the 40-node daily states.

## 4. Relation to the existing families (R8)

| existing | in the hierarchy | |
|---|---|---|
| `tsoc` | :S / :X, one unit × a window of 2 steps (the tent of one instant), with the charted followers | contained |
| `sblk{L}` (plateau), `slong` | :S / :X, one unit × any window: the tent moves power over every step of the window, the plateau at two | replaced by a different profile |
| `sblkg{L}u{U}` | :S / :X, a class in a tree cell × a window | replaced |
| `slevel` | not contained (the level is the scaling function in time and space; a level kind would be uniform on R as now) | stays |
| `tcut`, `tcutw` | :F, the same tree contrasts, flux spread over the cell instead of the cut | replaced |
| `cell{q}`, `cellpair{q}` | :F moves dispatch between children with flows; the carrier exchange within one cell at one step is not an :F site | `cellpair` stays until a carrier kind exists |
| `xloc`, `xlocc`, `xpair` | :F at the finest contrast (two nodes) × one step; `xpair` (global re-routing) dropped | replaced |
| `sxpair`, `sxlong(n)` | :SF moves storage against dispatch elsewhere; storage against storage (a kind "SS") is not built | stay or become a kind |
| `gen0`, `pair0`, `soc`, `link`, `theta*`, `spair0`, `tpot` | the fine smoother | stay |

## 5. Cost per sweep

A complete tiling of one kind at one pair of levels covers every slot once: O(TN) slots. With about
log₂T time depths and log₂N space levels a full pass is O(TN log T log N); a budget per level pair
(1/(A + B) of the pairs per sweep, A, B the level counts) brings it to O(TN log TN) at the price of each
pair being visited every A + B sweeps. Per slot a site holds one SoC term, G follower columns, one kink
and (flow layout) up to D listed lines; the slope-jump entries are about 20–60 per slot (with eight roots
per residual). Sites are padded to powers of 4 (`STX_BUCKETS`, padding below 4×). At 40 × 24 h the
complete tilings hold (both charts): :S 2.3·10⁶ slots in 85 thousand sites, :F 3.3·10⁶ in 57 thousand,
:SF 10.8·10⁶ in 95 thousand, :X 2.3·10⁶ in 85 thousand; 8 size buckets per layout (`:stxs2` …
`:stxs32768`, `:stxf8` … `:stxf32768`, `:stxx2` …). For comparison the one-unit block set `sblk2…32` is
about 2·10⁵ slot-steps per sweep at this size.

Memory of the largest site (the network × the year): 40 × 24 h 14 600 slots, about 0.5–0.9·10⁶ entries,
30 MB for 4 chains; 256 × 24 h 93 000 slots, about 200 MB; 40 × 1 h 350 000 slots, about 0.7 GB;
4 000 × 8 760 3.5·10⁷ slots, about 10–17 GB per chain: the top levels at full Europe cannot be one site
and must be split (windows bounded in slots at the coarse space levels, or the potential evaluated in
chunks of slots), an open item.

## 6. Device plan

- **One kernel, levels as data.** One builder per layout (`build_stx` with or without lines,
  `build_stxx`), families only per padded slot count. Level, cell, window, kind, profile, chart and the
  follower and line tables are table data. At 40 × 24 h 8 buckets × 3 layouts = 24 programs; with buckets
  of powers of 16 it would be 12.
- **Static tiling.** All sites are made once at plan time (`stx_sites`), packed first-fit into rounds
  without a shared slot (`stx_pack`); nothing is redrawn between device calls. Phase 2: a random cyclic
  offset of the time blocks per call (a host redraw of O(sites)), and the refresh of ψ and the :X weights
  when the capacities move (stale ones keep the move exact).
- **Sampler form.** The slope-jump form for every bucket above 32 slots; eight roots.
- **Constructs.** Gathers by index tables (`G4`, `S4`), one scatter-add per state array, the prefix sums
  of :X by the two-level traced `cumsum1` and gathers into the flattened prefix (`slot_prefix`,
  `prefix_at`). Not compiled yet.

## 7. The predictor and what it says

`device/scripts/stx_predict.jl` (`predict`, `compare_present`; plain arrays, login01, 4 threads): from a
device state with chains 1–2 of start A and 3–4 of start B, per kind, storage class, time depth ta of the
window (0 the year) and space level sb of the cell (1 the network, 2 between countries, 3 a country, 4
inside a country, 5 one node), a sample of sites (2–4 per group) and 8 draws per site and chain (the
slope-jump form, the Jacobian step): the energy moved per draw (|t| × the site's MWh per unit t), the
conditional mean and sd of t, the walls (the potential from its minimum to the first point 5 nats above it
on each side, split by term: dispatch running cost, dispatch box, storage running cost, SoC box, storage
power wall (rating, a reservoir storing more than its inflow), line overload, shed, dump, Jacobian; the
term with the largest rise names the wall), the null draws, and the gap between the starts projected on the
site's direction (stored energy per unit and instant; nodal export for flow sites): t_gap and draw/gap. The
same for `:slong` and `:sblkg2/32` sites of the present plan. State: the H17 snapshot at sweep 4 000
(`/p/tmp/hellmann/esm/runs/H17/H17-t40_24h-3314375_1/snapshot.h5`, read only), 40 × 24 h, heuristic
capacities, weather 2013. Its slow seasonal classes have not met (gap/s 3–18 in H15 at that sweep count).

### 7.1 Energy per draw (hydro, medians over the sampled sites; MWh)

| kind | single node (sb 5) | country (sb 3) | between countries / network (sb 1–2) | draw/gap | walls (share of the two sides) |
|---|---|---|---|---|---|
| `:slong` (present) | 131 | | | 1.4·10⁻³ | storage power 47 %, dispatch box 32 %, shed 13 % |
| `:sblkg2`, `:sblkg32` (present) | | 63–603 | 392 | 10⁻⁴–7·10⁻² | dispatch box, shed |
| :S, followers pro rata (K = 4) | 0–340 | | | — | root guard held 50–100 % of the coarse sites |
| :S, pro rata, K = 8 | 130–590 | 110–590 | 270–1 080 | 10⁻⁴–8·10⁻³ | dispatch box 25–100 %, storage power 6–75 % |
| :S, follower charts | 70–1 290 | 400–1 300 | 380–1 330 | 3·10⁻⁵–0.1 (median 10⁻³) | storage power 40–90 %, shed up to 88 %, dispatch box (the blocked side) |
| :SF (exported to the other child, pro rata) | | 70–270 | 80–840 | 2·10⁻⁴–2·10⁻² | storage power 50–100 %, dispatch box |
| :X slack exchange | 0–440 | 14–310 | 120–730 | 2·10⁻⁵–1.6·10⁻² (median 4·10⁻⁴) | dispatch box (the blocked side) ~45 %, dispatch running cost 17–50 %, Jacobian 8–50 %; null draws 20–90 % |

PHS behaves like hydro (100–800 MWh per draw at every level, the SoC box and the dispatch box); H₂ moves
10–200 MWh. The flow kind :F (gas moved between the children of a cell, the export following) moves
130–20 000 MWh per draw; its draw/gap is 10⁻³–10⁻² at the coarse levels (sb 1–2, ta ≤ 6) and reaches
0.1–0.6 only for blocks of 2–8 days at the country levels; its walls are the dispatch box and the
dispatch running cost.

### 7.2 What stops the lines

- **Thermally penetrated soft walls** (the coarse sites; the two-slot `slong` is stopped by physical
  walls, §10.1). At equilibrium every soft wall is entered a little (a gas unit at
  −10⁻⁴ of its output, a reservoir storing a few MW more than its inflow on 1–27 days a year, an instant
  beyond its box): the share-preserving rule pushes a unit at −10⁻⁴ further down when its node's output
  rises, an additive tent pushes a reservoir further below zero release. Over hundreds of slots one of them
  sits there, and the line stops within 10⁻⁴–10⁻³ of the tent (the root guard, the first wall found:
  with four roots per quantity, one slot with five sign changes of its residual held whole sites).
- **With charts** the free side is stopped by the reservoirs' zero-release wall on another slot, by shed
  at a node-step whose followers have no headroom (the peak days), and with the slack exchange by the
  followers' running cost: the two halves are covered by different units (∝ headroom where the dispatch
  rises: much cheap nuclear and run-of-river; ∝ output where it falls: mostly gas), so the exchange has a
  cost slope of tens of €/MWh, 5 nats per few hundred MWh, and the Jacobian of the chart (§3).
- **Drift.** The mean displacement toward the other start is ≲ 10⁻³ of the gap per draw at every level
  pair, of either sign: along each coarse line both starts sit at the line's own conditional optimum, the
  gap lies across these lines.

### 7.3 The estimate

Per sweep a complete tiling draws every site once. For the system-wide seasonal hydro coefficient the
aligned sites are the hydro :S/:X sites of the network and the between-country cells at time depths 0–2,
about 10–45 draws per sweep that each move it by about 10⁻³ of the gap in a random direction. As a random
walk: (1/(√45 · 10⁻³))² ≈ 2·10⁴ sweeps; as a drift: none measurable. The gas classes (through :F and the
followers) give the same order. Today's e-folding of these gaps is about 10⁵ sweeps (H15, extrapolated).
The cost of a sweep of the complete tilings is several times today's (§5). The acceptance test (the
starts meeting within a few thousand sweeps) is not reached by a factor of about 10, and the uncertainty
of these numbers (8 draws per site, 2–4 sites per group, one state) is smaller than that factor.

The per-site rows and the summaries are in `results/stx_predict/` of the clone on login01 (ignored by
git; `stx_predict.csv`, `stx_predict_summary.csv` per kind, the comparison rows in the text summaries); a
rerun takes 2–10 minutes per kind on 4 threads (`predict(…; kinds, nsite, ndraw, maxslots)`).

## 8. Tests

`device/test/test_stx.jl` (40 nodes × 6 h, `setup40`, no losses, no commitment; 3 chains): the geometry (blocks, tent,
ψ: the injection on the parts of P a line grounds and the zero-sum leak, the line listings sum to zero
per step and those of :SF cancel the storage at its slots on grounded parts, the :S and :X cells of a
level nested or disjoint, the buckets, both charts); the rounds of
every family conflict-free; per family and chart and kind, `check_exact!` (device/test/exact_lib.jl, now
shared with test_sblkg.jl) on the line's region: incremental = global with the residual cache,
reversibility (the same kinks at s(t), the shifted potential, inverse Jacobians, −t returns), linearity
between the slope-jump points, the exact draw in both forms against an independent integration (rays on
an unbounded side); a `do_round` with given uniforms inside the bounds with a consistent cache. Phase 2:
compiled = arrays (Reactant CPU backend).

## 9. Departures from the frame, rejected alternatives, open questions

**Departures from the frame.**
- R3 does not hold at walls (§3): spreading the flux over the support does not make the energy per draw
  grow with the support, neither for the additive tent nor for the charts. The kernel follows R3 (the
  Haar function of the power in time; in space the injection spread over the cell through a tabulated
  grounded Laplacian solve, not the angle bump of `tcut`), but the predictor shows it buys nothing on these
  states.
- R4: both candidates were built and measured: the two follower charts (outputs, free toward zero;
  headroom, free toward capacity; each site in both) and a joint slack chart (:X) that reaches every wall
  together. They remove the nearest-wall limit; the Jacobian and the running-cost asymmetry of the
  followers take its place at the same energy scale.
- R5: the closure is node-local (followers of the same node, the residual beyond their kink) in every
  kind; the regional and the exported kinds put the spatial transport into the direction (ψ), so that
  "storage against dispatch elsewhere" (:SF) and "dispatch against dispatch across a cut" (:F) are the same
  construction as "storage against local dispatch" (:S).
- R7: the levels are data, but the slot counts span 2–14 600 at 40 × 24 h, so the families are size
  buckets × layouts (24 programs); fewer with coarser buckets.
- Two changes to shared kernel code, both only active with infinite hard bounds: an infinite bound is no
  point of either form of the line sampler (it was sorted into the slope-jump entries and broke them), and
  the side of an infinite bound keeps its ray's improperness test (`bounded_mass`).

**Alternatives considered and rejected.**
- A first-exit region over the window's instants (as `slong`): the interior steps change power, and
  with 1 % of the instants outside the box almost every coarse site would be held.
- Masked additive directions (only slots away from their walls move): line-invariant only on the region
  where the mask holds, so the line stops at the first slot to reach the threshold: the same nearest-wall
  limit.
- Proportional (window-energy) chart of the storage alone: the Jacobian (E(t)/E)^(n−1) of a half of n
  steps gives one step's release per draw, and the followers' walls remain; the slack exchange contains it.
- Capacity-independent weights for φ: valid (the followers take the mismatch) but the spread then hits
  the walls of small units; the weights are the capacities at plan time (refreshed in phase 2 if built).

**Open questions and what could change the verdict** (each needs its own predictor run first):
- **Moves that are not single exact line draws.** A lifted (persistent-direction) version of the coarse
  lines, so that the coarse coordinate drifts across successive draws instead of diffusing ((gap/step)²
  → gap/step, 10⁶ → 10³ draws per site): exact as a non-reversible lifting of each line kernel; or a
  coarse proposal of a large exchange followed by fine re-equilibration of the slots inside the support
  and a Metropolis decision (multilevel delayed acceptance), which moves past the slot walls because the
  fine moves re-open them. Both are outside the frame's "exact line move" (R1 as stated) and were not built.
- **Follower response by merit order** (the unit that is marginal in both halves takes the change): the
  slack exchange's cost slope comes from covering the two halves with different units; the learned linear
  rule (`β` per proxy class) is a step toward a cost-neutral split.
- **Whether the gap is an equilibrium question.** The predictor says the states sit at their conditional
  optimum along every coarse line; the H15 within-start spread may be far below the equilibrium spread of
  the seasonal coordinate. A run from an LP state (both starts relaxed toward the LP's seasonal pattern)
  would separate a slow drift from a broad equilibrium.
- **The scaling question itself.** The theory of §3 says the number of sweeps of a wall-bounded collective
  coordinate is set by (gap/mean slot slack)²/(coarse draws per sweep); the slack per slot falls as Δt at
  finer steps (a step's headroom in energy), so the hourly rungs would be worse by (24)² unless the gap is
  narrower there. This is the most important number to measure before any further move design.

**What phase 2 would need** (only if the user decides to pursue the line construction anyway): the
families scheduled with a budget per level pair, the compiled form (Reactant CPU = arrays; the prefix sums
of :X are the untested construct), the refresh of ψ and the weights when the capacities move, splitting of
the top-level sites beyond about 10⁶ slots, and the opmix driver with `FAMILIES` including the `:stx`
buckets.

## 10. Phase 1b: the closure rule or the support?

**Question** (the main session, after phase 1): is the 0.1–1 GWh per draw of §7 the thermal scale of the
followers' cost slopes (1/(β_v Δc) ≈ 0.8 GWh at 30 €/MWh) rather than a property of the support, so that
a two-slot exchange closed by *one named unit per slot* of the same carrier at both slots (the UNIT rule:
a fixed direction, no chart, no Jacobian; cost-neutral when the two units have the same marginal cost)
would move of the order of the slots' slack, GWh to tens of GWh?

**Instrument.** `device/scripts/exchange_predict.jl` (plain arrays, the H17 state of §7, 4 chains, 8 draws
per site and chain). Per site and side of t = 0: the *wall chord*, the first point where the wall terms
together (dispatch box, SoC box, storage power, shed, line) rise 1 nat above t = 0, or the line's hard
bound, interpolated between the slope-jump points (the potential is linear between them); the *cost
half-width*, the first point where the running-cost terms alone (dispatch, storage, dump, Jacobian) rise
5 nats above their running minimum; the wall's name; energy per draw, null and one-sided shares (one
side's chord below 2 % of the other's), draw/gap and the drift (mean draw toward the other start, in units
of the gap along the site's direction). The time instance is `:slong` (followers pro rata) and `:slongL`
with the learned coefficients set to the UNIT rule (β = ηout for the gas unit of the node, 0 for every other
unit: all 16 hydro nodes have one gas unit), at separations 2, 4, …, 128 and 182 days, one site per hydro
unit and separation; the space instance is `:xpair` (a gas unit up at node a, the gas unit of node b down,
the flows by the global re-routing template), 64 random pairs at random days per group. Gas has one
marginal cost (120.5 €/MWh) at every node, nuclear 11.4, run-of-river 0, so gas–gas is exactly
cost-neutral. The rows are in `results/stx_predict/exchange/` (ignored by git).

### 10.1 What confines today's two-slot move (`slong`)

Medians over the 64 rows (16 units × 4 chains) of each separation, MWh:

| separation (days) | energy/draw | chord | chord q25 | cost half-width | cost limits a side | one-sided | walls (share of sides) |
|---|---|---|---|---|---|---|---|
| 2–182 (8 groups) | 112–163 | 150–244 | 47–84 | 3 200–15 200 | 1–8 % | 0–5 % | storage power 37–55 %, dispatch box 34–44 %, shed 11–20 % |

The energy per draw equals the wall chord; the followers' running cost alone would allow 3–15 GWh and
limits a side first in at most 8 % of the cases. **The 131 MWh of §7 are set by physical walls of the
slots, not by the thermal scale of the cost slopes**: the reservoir's zero-release wall (storing more than
the inflow; 15.5 % of the hydro unit-days of this state release less than 1 % of the rating), a follower
of the node at its bound (the pro rata rule moves every follower of the node; nuclear runs at ≥ 98.5 % of
its capacity on three quarters of the days, gas below 0.4 % of its capacity on a quarter of the
unit-days), and shed on the days without headroom.

### 10.2 The cost-neutral exchange

| instance | energy/draw | chord (q25) | cost half-width | one-sided | null | draw/gap q25/q50/q75 | drift: median, share closing | walls |
|---|---|---|---|---|---|---|---|---|
| time, hydro, `slong` pro rata, 2–182 d | 112–163 | 150–244 (47–84) | 3–15 GWh | 0–5 % | 0–3 % | 5·10⁻⁴ / 1.1·10⁻³ / 3·10⁻³ | 10⁻⁶, 50 % | storage power, dispatch box, shed |
| time, hydro, UNIT rule (gas at the node), 2–182 d | 146–778 | 141–826 (47–114) | 1.5–28 GWh | 0 | 0–5 % | 7·10⁻⁴ / 4·10⁻³ / 1.9·10⁻² | 3·10⁻⁵, 52 % | storage power 54–72 %, dispatch box 20–36 %, shed 2–16 % |
| space, gas–gas, same country, one day | 10 500 | 9 620 (613) | 14.6 GWh | 0 | 5 % | 0.58 / 1.2 / 2.0 | 0.30, 63 % | dispatch box 99 % |
| space, gas–gas, other country, one day | 9 260 | 10 500 (587) | 14.8 GWh | 0 | 4 % | 0.46 / 0.84 / 1.9 | 0.27, 68 % | dispatch box 95 %, line 5 % |
| space, gas up – nuclear down, one day | 186 | 694 (149) | 4.4 GWh; limits 46 % of sides | 80 % | 0 | 0.012 / 0.034 / 0.41 | −2·10⁻⁴, 50 % | dispatch box 96 % |

The per-separation medians of the time rows scatter by a factor of 5 (16 sites per separation, one state)
without a trend in the separation. **The slot-slack ceiling** of the time exchange, from the state alone
(per side the smallest of the reservoir's release slack at the two slots, the SoC room over the plateau
and, for the UNIT rule, the gas unit's output and headroom at the node; 200 random sites × 4 chains per
separation): hydro alone 430–610 MWh median per side (q25 90–120, q75 4.7–6.1 GWh; 16–19 % of the sides
below 50 MWh), with the gas unit 240–430 MWh median, at every separation from 2 to 182 days. No closure
rule of a two-slot hydro exchange at daily slots can exceed the first number.

**Reading.**
- The hypothesis holds in its form and fails in its numbers. A UNIT-rule exchange moves of the order of
  its slots' slack: gas against gas in space 9–10 GWh per draw, about the gap along the pair (draw/gap
  ≈ 1) and with a drift toward the other start (median 0.3 of the gap per draw, 63–68 % of the draws
  closing); the UNIT rule in time lifts `slong` by 1–5× to the ceiling of the slots. But the slack of a
  hydro slot is the reservoir's release on one day, median about 0.5 GWh, and that is what confines the
  time exchange, with any closure: the support, not the rule.
- Thermal confinement appears where the two units differ in marginal cost: gas against nuclear moves
  186 MWh per draw (1/(β_v Δc) = 230 MWh at Δc = 109 €/MWh), the cost limits half of the sides, and 80 %
  of the sites are one-sided (nuclear at its capacity). The present `slong` is not of this kind (§10.1).
- The space exchange is not new: `:xpair` (two units at two nodes, the global re-routing) is a UNIT-rule
  exchange and already relaxes the day-by-day placement of gas in O(1) draws. It keeps the system's gas
  output per day, so it cannot move the system-wide seasonal gas coefficient.
- The time exchanges show no drift with either rule (median 10⁻⁶–3·10⁻⁵ of the gap per draw, 50–52 %
  closing): in both starts each hydro pair line sits at its own conditional optimum, and the gap of
  10²–10³ draws along it is not an imbalance of the pair.

### 10.3 Theory: random exchanges on a simplex (theorems) and what carries over (analogy)

Theorems (as cited by the main session; the statements were not re-checked against the papers here),
for the uniform distribution on the simplex {x ≥ 0, Σ x_i = 1} of n coordinates:
- The Gibbs sampler that picks a random pair (i, j) and redraws x_i uniformly on [0, x_i + x_j] (a Kac-type
  walk) mixes in O(n log n) updates (A. Smith, "A Gibbs sampler on the n-simplex", Ann. Appl. Probab.
  2014): O(log n) sweeps.
- With nearest-neighbour pairs only (i, i+1), the mixing time is of order n³ log n updates (Randall and
  Winkler 2005, mixing of points on an interval): n² sweeps, the diffusive scale.

Analogy (not a theorem for this target, which has per-slot boxes and piecewise linear costs): a UNIT-rule
exchange is a pair update of two slots' contents of a conserved quantity, exact on its line. The theorems
say that pairs at all separations (the dyadic separations of `slong`, random partners in space) beat
neighbour pairs by n², and that a move of one slot's content per draw suffices: the mixing comes from the
contraction of each update (a pair redrawn toward its conditional mean), not from steps of the size of
the collective gap. So the energy per draw ≪ gap of §7.3 is not by itself a disproof of fast mixing; the
measurable condition is the drift per draw toward the other start, which the theorem's contraction
implies on a flat landscape. It is there for gas in space (0.3 of the gap per draw) and absent for hydro
in time with either rule: the hydro slots of each start are confined relative to each other by their
walls (release floor, the nodes' followers), so the seasonal hydro gap does not decompose into pair
imbalances that pair exchanges contract. This corrects the reading of §7.3: the 2·10⁴ sweeps there are
the diffusive estimate; the reason the starts will not meet is the missing drift, which the
simplex analogy turns from a side remark into the criterion.

**What stops it, and what phase 2 would need.** The verdict of §0 stands with this refinement: the
closure rule is a factor 1–5 in time (pro rata → one named unit), the support's slot slack is the
ceiling (median 0.5 GWh per side for a daily hydro slot), and no two-slot exchange in time has drift on
these states. A cost-neutral exchange family (one kernel, separation and partner as data, O(1) slots per
site) would replace `slong`, the `sxlong*`, `spair0` and `xloc*/xpair` pairs only at the same energy and
with the same missing drift; it is not worth a phase 2 on its own. Step 3 of the phase-1b plan (the
direct sweeps on arrays) was not run: step 2 was negative for the time direction, and the space direction
is positive but already built and cannot move the seasonal coefficients. Open: whether the missing drift
means the starts are in a broad equilibrium (both inside the seasonal coordinate's equilibrium spread)
or confined relative to each other by walls that only a coordinated move of many slots opens (§9: a lifted
line, a coarse proposal with fine re-equilibration); a run from an LP state and the slack scaling with
the step length (§9) separate the two.

## 11. Phase 1c: do the capacity scores see the unmet coordinates?

**Question** (the main session): the operation sampler exists to feed the capacity step, whose drift is
−β_k∂K + r s̄ with the sampled capacity score s̄ per unit (system/ensemble.md §4.2, `cap_score`,
r = β_k/β_v = 10⁻³). In H15 the carrier sums of the scores agree between the two starts from the first
sweep on at 40 nodes while the seasonal coordinates stay 8–9 sd apart; at 256 nodes they differ for
thousands of sweeps. Do the *per-unit* scores differ between the two positions in the valley, and by how
much in the units of the lag probe's gap (system/sampler.md §11.4: r ΔŜ/β_k∂K, tolerance 0.1)?

**Instrument.** `device/scripts/score_gap.jl` (plain arrays, login01, 4 threads). From the final snapshot of
an H15 run (read with the current code: the snapshot layout and `opmix_lib.jl` are unchanged since the
campaign's commit c2d6b8c, and the scalars of the read state match the run's summary), sweeps of the fast
families only (`FAMILIES_FAST`: in this model `:gen0`, `:pair0`, `:soc`, `:link`, `:theta3`, `:theta5`,
`:theta`), which average the scores over the fast fluctuations at a fixed position in the valley; after
every sweep the score s and the capex force f = β_k∂K/∂k of every investable unit. Per unit the chain
means after a burn-in, their SEs (per-sweep sd × √(τ/n), τ the integrated autocorrelation time per chain),
the between-start difference D = mean(chains 1–2) − mean(chains 3–4) and the within-start differences
(1 − 2, 3 − 4) as the null, all as r D/f: the difference of the unit's Langevin drift between the two
positions in units of its capex force.

- 40 × 24 h: `H15-t40_24h-3312122_1`, sweep 40 000, heuristic capacities; 100 sweeps (761 s), burn-in 10.
- 256 × 24 h: `H15-n256_24h-3312122_7`, sweep 20 000; 20 sweeps (853 s, 43 s per sweep), burn-in 2.

**The slow coordinates stay in place** under the fast sweeps (tier-B classes at time depths ≤ 2, the
change of the starts' gap over the sweeps in units of the gap, median over the class): at 40 nodes the
unmet seasonal hydro classes (net and first country contrast at depths 1–2, gap 7–21 times the
within-start difference) move by 0.02–0.4 % of their gap, the unmet net gas classes (gap 5–21 times)
by 0.7–3 % (21 % for the annual mean); the regional gas classes have met at this sweep (gap 0.1–1.5
times within). At 256 nodes the unmet classes are mostly regional and long: export of the first country
contrast (gap 59 times within; changes 0.02 %), gas (gap 18; 0.9 %), nuclear (gap 22–94; 2–8 %, one class 77 %).

### 11.1 Per-unit scores at 40 nodes (the seasonal mode unmet, the regional mode met)

| field | units | beyond 3 SE: between / within | mean z²: between / within | median SE of r D/f | largest \|r D/f\| (z) | field: r ΣD/Σf ± SE | H15, last block: r ΔΣs/Σf | r ⟨Σs⟩/Σf | sweeps for SE 0.1 per unit |
|---|---|---|---|---|---|---|---|---|---|
| onwind | 40 | 0 / 0 | 0.66 / 0.85 | 0.078 | 0.14 (1.0) | 0.0005 ± 0.013 | −0.0012 | 1.75 | 67 |
| solar | 40 | 0 / 0 | 1.00 / 0.80 | 0.059 | 0.12 (2.3) | 0.009 ± 0.010 | −0.0006 | 1.45 | 40 |
| offwind | 19 | 0 / 0 | 1.16 / 0.96 | 0.076 | 0.13 (1.7) | −0.007 ± 0.017 | 0.0007 | 1.75 | 59 |
| gas | 40 | 0 / 0 | 0.96 / 0.80 | 0.26 | 0.53 (−2.1) | 0.044 ± 0.041 | −0.0039 | 0.012 | 665 |
| battery | 40 | 0 / 0 | 0.94 / 0.99 | 0.044 | 0.09 (−2.1) | 0.010 ± 0.007 | −0.0009 | 0.74 | 20 |
| H₂ | 40 | 0 / 0 | 0.88 / 0.92 | 0.023 | 0.15 (2.2) | −0.003 ± 0.004 | 0.0000 | 1.44 | 6 |

The per-sweep noise of a unit's score is large (r sd/f 0.2–2.3; the balance subgradient switches
between c_shed and −c_dump at every node and step whose residual crosses zero), its τ is about one sweep
(1.1–1.3). No unit differs between the starts beyond 3 SE, the mean z² of the between-start differences
equals that of the within-start ones (both ≈ 1), and the projection on the first country contrast (the
spatial pattern of the starts, `tilt_sign`) is zero within its SE for every field (|a| ≤ 0.015, z ≤ 1).
What this excludes: a per-unit drift difference above 3 SE (0.07 for H₂, 0.13 battery, 0.18 solar,
0.23 offwind and onwind, 0.8 gas), an rms difference over a field's units above about half its SE
(0.01–0.04; gas 0.13), and a field-level difference above 0.004 (H15's 40 000 sweeps).

### 11.2 Per-unit scores at 256 nodes (the regional mode unmet)

| field | units | beyond 3 SE: between / within | mean z²: between / within | median SE | field: r ΣD/Σf ± SE | H15, last block | projection on the first country contrast: a ± SE (z); within |
|---|---|---|---|---|---|---|---|
| onwind | 256 | 2 / 1 | 0.99 / 1.06 | 0.11 | −0.002 ± 0.008 | −0.007 | 0.020 ± 0.008 (2.4); −0.023, 0.010 |
| solar | 256 | 0 / 3 | 1.19 / 1.04 | 0.14 | −0.024 ± 0.009 | −0.027 | **0.067 ± 0.009 (7.5)**; −0.014, 0.009 |
| offwind | 64 | 0 / 0 | 1.12 / 1.10 | 0.079 | −0.002 ± 0.011 | 0.003 | 0.000 ± 0.011 |
| gas | 256 | 0 / 1 | 0.95 / 1.00 | 0.26 | −0.000 ± 0.020 | −0.001 | 0.020 ± 0.020 (1.0) |
| battery | 256 | 1 / 4 | 0.98 / 0.99 | 0.097 | 0.002 ± 0.006 | 0.000 | 0.004 ± 0.006 |
| H₂ | 256 | 3 / 5 | 1.28 / 1.12 | 0.11 | −0.001 ± 0.007 | 0.005 | −0.017 ± 0.007 (−2.3) |

(Within: 2 × units tests. τ from 18 samples is floored at 1, so the SEs are a little optimistic.) Unit by
unit nothing stands out of the noise, but the solar scores carry the starts' spatial pattern: per unit
+0.067 of the capex force in one half of the first country contrast and −0.067 in the other (correlation
0.42 over 256 nodes; the finer contrasts give nothing, the within-start projections are zero). That is
the regional mode (A raises the dispatchable output of one half and lowers the other's, so the balance
subgradient that a solar unit sees differs by half), not the seasonal storage. The carrier sums hide it
because the halves cancel; the summed difference −0.024 is the remainder. Onwind (+0.020, 2.4 SE) and
H₂ (−0.017, −2.3 SE) may carry it weakly.

### 11.3 What follows for the acceptance criterion

- **At 40 nodes the scores do not see the unmet seasonal coordinate** to within 0.07–0.23 per unit for
  the renewables and storage (3 SE; gas 0.8), 0.01–0.04 rms per field and 0.004 per carrier sum: the
  per-unit Langevin drift is the same at the two positions in the seasonal valley to within the probe
  tolerance (0.1) except for gas, whose per-unit score is not resolved in 100 sweeps (665 needed) and
  whose mean score is 1 % of its capex force at these capacities. Mixing along the seasonal hydro/gas
  coordinate is then not required for the capacity marginal at this size, at this precision.
- **At 256 nodes the regional mode is seen** by the solar scores at 0.067 ± 0.009 per unit: below the
  tolerance of 0.1 but resolved, and at a position (sweep 20 000) where the regional gaps have already
  shrunk; earlier in the relaxation, or at larger N, it may exceed it. The regional (first country
  contrast) dispatch/export coordinate is the one that has to mix for the capacity marginal.
- **Proposed criterion**: not the meeting of every slow operation coordinate, but the relaxation of the
  per-unit scores (r s̄/β_k∂K per unit, and their projections on the coarse spatial contrasts) from
  far-apart starts and after a capacity or weather change, to within the probe tolerance; with the
  coarse contrasts as the sensitive statistic, since the noise of a single unit's score needs 6–670 sweeps
  (fast families, 40 nodes) for an SE of 0.1, while a contrast over many units resolves 0.01 in tens of
  sweeps.
- Not verified: one state per size (heuristic capacities, not stationary: r⟨s⟩/f 1.4–1.8 for the
  renewables, 0.01–0.08 for gas), 100 and 20 sweeps, the fast families only (a score that depends on a
  coordinate only the slow families move is seen here only through its value at the frozen position,
  which is the intent), and no LP-capacity state.
