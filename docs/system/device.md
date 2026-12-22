# The device implementation (ESMDevice)

This document describes the device implementation of the fine-level sampler in `device/`
(package `ESMDevice`, Reactant.jl/XLA): its scope, state layout, move representation and exact
line sampler, the round schedule, the capacity pass, the host loop, and what is done and what
remains. **Its array form is the ground truth implementation of the sampler's kernels**
(decided 2026-11-07, the user: "Device/array form is now the ground truth implementation."):
`device/src` run on plain Julia arrays defines them, the compiled form must equal it, and
production runs are device runs. The CPU sampler of [sampler.md](sampler.md) (`src/`), from
which the port started and against which it was verified, is frozen and no longer the
reference ([roadmap.md](roadmap.md) §5); where the two differ, this document states the
definition. The verification rules are in [testing.md](testing.md).

## 1. Scope

The device runs the finest, spatially complete level with many chains as a batch dimension,
in the formulation of the system: state-of-charge storage, renewables as load, all
constraints priced, with every model-completion term (losses and soft limits as hinge
sums, lossy links, merged vintages, fleet unit commitment, the CO₂ price through the
marginal costs). The measure enters only the Jacobians of the capacity moves.

Two capacity samplers exist (`device_sampler`): the replica–Langevin sampler
([../replica_sampler.md](../replica_sampler.md); §5.2, §6.2), which replaces the learned bias,
and the Metropolis capacity pass with the bias (§5.1, §6.1), which is retired with the bias.

Everything else stays on the CPU host: setup, the weather model and the replicas' weather
process, the reference LP and the heuristic start, the level-0 warmup that learns the bias,
adaptation and bias refits, snapshots and I/O. Coarse levels are not ported.

## 2. State

Node values only, in the module's float type (FP64; Float32 in `ESMDevice.F32`), laid out `[chain, step, item]` with the chain index fastest
(`DeviceState`): angles $(C,T,N)$, dispatch utilizations and commitment $(C,T,U_g)$, states
of charge $(C,T,U_s)$, link utilizations $(C,T,U_l)$, raw capacities $(C,U_g)$ and $(C,U_s)$.
The weather enters as the net load `dnet` (load minus renewable output $Ak$, from the host)
with the renewable running cost and capex. The device loop works on flattened
$(C, T\cdot X)$ matrices plus one residual cache $r$ (`FlatState`); there is no
mode-coefficient vector. `pack` builds the static model (`DeviceModel`) of a complete level,
`to_device`/`to_host!` convert between `State`s and the device state (exact at the complete
level, where every basis is orthonormal), and `cost_parts` evaluates the cost of every chain
($=$ `energy_cost` to round-off).

**Float32 build.** `ESMDevice.F32` is the whole device program in Float32: state, caches, terms,
line sampler, capacity pass and uniforms. It is the same source (`device/src/core.jl` and the files
it includes) read a second time with every Float64 literal, `Float64`, `Inf`, `NaN` and the default
element type of `zeros`/`ones` mapped to Float32 (`ft32`), and every device input converted at the
upload (`ftconv`; in both drivers, also the per-step uploads and the scalar parameters of the replica
driver's programs). Its programs are compiled under `dot_general_precision = HIGHEST` (`ftcompile`),
so that the one-hot contractions (`tmul`, `tmulT`: residual, scores, dispatch following) run in full
Float32 and not in TF32 on GPUs. The host-side bookkeeping of the drivers (records, probes) stays
Float64 (`HostFloat`, a name the map leaves alone). FP64 (`ESMDevice`) stays the default and the
reference of the tests; the Float32 build is checked to upload Float32 only, to compile at HIGHEST
precision and to run (`FLOAT=32` in the device scripts), not for exactness.

**Residual cache.** Every commit updates the cache $r$ by a scatter-add of its injection change, and
the capacity and weather programs shift it, so it drifts from the residual of the node arrays: in
FP64 by about $10^{-11}$ MW per host checkpoint at 40 nodes daily, in Float32 by about
$10^{-2}$ MW after one to three sweeps (a scatter-add at $|r|\approx10^5$ MW rounds at that size),
which moves the balance potential and the shed/dump roots of the line draws. Both drivers therefore
rebuild $r$ on the device from the node arrays at every host checkpoint (`rebuild_flat`,
`device/src/residual.jl`: `cost_parts` of the loop state) and record the drift
$\max|r_{\rm cache}-r_{\rm rebuilt}|$ per chain or replica before the rebuild ([data.md](data.md) §3).

## 3. Moves and the exact line sampler

A move is a set of **sites**, one per chain and site index, each a line move
$t\mapsto s + t\,d$ whose cost change is a sum of piecewise-linear **terms** of a few linear
arguments (`TermBatch`: generator box terms with the vintage kink, commitment terms, link
terms, line terms with hinge knots, SoC terms, balance slots). A compensation site expands a
requirement change by one rule: none, unit, linear (learned coefficients) or share-preserving
(kinked arguments $x_0 + at + a_k\varphi_k(t)$ plus the Jacobian step).

**Term axis.** Every field of a term type is one $(C, B, 1, n)$ array. The compensated, block,
cell and dense angle families build them directly (`device/src/stack.jl`): one gather of a
$(B, n)$ index table per field (`G4`, `S4`), and one scatter-add per state array in the commit
(`scadd4`). The plain families list their few terms and the `TermBatch` constructor stacks them
(`stack_terms`). Evaluation then works on $(C, B, K, n)$ for $K$ points and reduces over $n$, so
neither the trace nor the compiled program grows with the term count.

Static per-column metadata is recorded at trace time:
* the balance slot of every injection;
* the kink id of every kinked argument;
* whether an argument moves: a slope that is the literal `0.0` of the builder (or `nothing` in a
  stacked builder) is static;
* which unit columns can hold a unit with fleet commitment (`uc` of the family's static data,
  from the schedule; below): the commitment terms of the other columns are identically zero and
  are left out.

The balance slots sum their columns with a static padded column table (an appended zero column,
one gather and one sum; no 0/1 matmul, so a padded term cannot turn an infinity into NaN).

The line sampler has two forms, both exact without truncation, with the same points, the same
uniforms and the same draw up to round-off. `plan` chooses one per family (`line_draw`).

**Points.** Both forms use the same breakpoints of $\beta\Delta C(t)$:
* the primary points: the clamp points of moving arguments only, the kinks, and the clamp points
  on both pieces of every kinked argument;
* the sign changes of every secondary quantity, vectorized over the quantity axis (`rootsK`).
  K of them are kept per quantity:
  - 1 for a quantity of exactly one moving argument: it is monotone in $t$. This covers the
    SoC quantities with one moving end, and the commitment quantities with one moving
    argument;
  - none for a quantity of static arguments only;
  - the family's K otherwise (`nroots`): 2 for the plain families, where at most two are proven
    per term type, and 4 for the compensated, cell and block families.

**Round-off and the sign tests.** The roots are sign changes and their count enters the guards, so
the sign tests must not see round-off (`zsnap`, `flat_tol`, `raytol` in `device/src/terms.jl`, used
by both forms):
* an argument at its own clamp point is the bound only to round-off (two roundings on arrays, one
  fused multiply-add in the compiled program), so a quantity that vanishes identically beyond a clamp
  (a SoC step with both ends clamped, a commitment at its bound) is $\pm$ulp there and would count a
  crossing to the exact 0 of the ray. The SoC and commitment quantities are set to exactly 0 within
  32 ulp of their scale ($h/\Delta t$ and $q_t$; 1 for the clamped fractions) before the tests;
* beyond the clamps the change of a quantity over a ray's extension segment is pure round-off, and a
  root placed from it lands at $10^9$–$10^{12}$ extension lengths, inside `RAYMAX`, in one program and
  not in the other. A segment whose change is below $10^{-9}$ of the quantity's magnitude is flat; for
  the balance residual, whose round-off is that of its injections (far above the ulp of its value), a
  ray is flat below `RAY_ULP` = 256 ulp of $|r_0| + \sum(|\text{injection}| + |\text{injection at }0|)$
  at the ray points (`eval_terms(…; absv = true)`). A genuine root with a slope below these lies far
  beyond `RAYMAX` and is irrelevant for the draw.

Without this the real-candidate count of a storage-pair site differed by up to 6 % between the
arrays and the compiled program, and a site within that of its cap was guarded in one and drawn in
the other (the same site in most rows).

A term's own secondary quantities are linear between its primary points. A balance-slot residual
is not: it also bends where a SoC injection kinks ($d = 0$ and $-d\,\eta_{out} = 1$), which are
roots of the SoC quantities. Its roots are therefore searched on the grid refined by those roots.
Before this two-stage search the dense form (and the CPU walk, `walk!`) interpolated the residual
across such a kink and missed it; the test of linearity between consecutive points
(`test/test_jump.jl`) catches this.

**Dense form** (`sample_dense`). Every term column is evaluated at every point, the segment
masses are inverted: anchored at each segment's lower end, offsets of decreasing segments at the
right end (`sample_core`). The cost per site is points × columns.

**Slope-jump form** (`sample_jump`, `device/src/jump.jl`). Every column is evaluated only at its
own points:
1. per column: 0, its primary points and the roots of its secondary quantities (searched on its
   own points), sorted;
2. per column: the cost change at these points (and one beyond each end), the slope of every
   local segment, the slope jump at every point and the slope just right of 0;
3. per balance slot: the points of every column injecting into it and 0, and the residual $r$
   there (one evaluation). $r$ is linear between them, so the balance cost
   $\Delta t\,(c_{shed} r_+ + c_{dump} r_-)$ bends only at those points and where $r$ crosses 0.
   At a column's point $p$ its jump is $\Delta t\,w(r(p))$ × that column's injection jump,
   $w = c_{shed}$ for $r \ge 0$ and $-c_{dump}$ below: it is added to the column's own entry. The
   crossings are found on the slot's points sorted with $r$ as payload (a change of the side
   $r \ge 0$ between the ends of a segment, or between a ray's end and infinity) and become
   entries with the jump $\Delta t\,(w_{after} - w_{before})\,r'$ (`slot_cross`). The same side
   convention in both makes the jumps add up to the cost's slopes also where $r$ vanishes at a
   point. Slot points are therefore no entries of their own;
4. the (point, jump) entries of a site: every entry at exactly 0 is folded into one, the rest
   sorted with the jumps as payload (one stable sort), and only the first `cap` kept
   (`cap` of the family's static data, set by `plan` from the sites of three rounds:
   `JUMP_MARGIN` = 1.5 × the largest count + 16);

   > **Status: deviation.** The cap is fixed from the initial state; the count is state-dependent
   > (later states of a run exceeded the initial counts by up to 27 %), so a site can exceed it
   > later in a run and then stays at t = 0 (the exact guard: invariant, a lost move). The drivers
   > count these sites per family (guard counters below); a cap that follows the state is open;
5. the segment slopes from the slope right of 0 outwards, the potential integrated outwards from
   $c(0) = 0$; every partial sum accumulates from 0 outwards, so no value near 0 carries the
   round-off of far, large terms, and a slope within the round-off of its sum is 0 (a flat stretch
   stays exactly flat). Then the dense form's inverse CDF (`sample_core1`).

Steps 4 and 5 work with the entry axis first, $(N, C, B)$ (`jump_points1`, `jump_values1`,
`sample_core1`): the entry axis is then the fastest in memory, so the payload sort and the scans
need no transposes. Reactant lowers `cumsum` to a reduce-window over the whole axis ($N^2$ work);
the scans of traced arrays run in two levels instead (`cumsum1`: blocks of `SCANBLK` = 32, then the
block totals, joined by a shift, so a prefix of exact zeros stays exactly zero). Point lists of at
most `SMALLSORT` = 8 entries per column are sorted by a compare-exchange network (`sort3`, min/max
pairs that fuse into their producers) instead of a sort op.

The cost per site is the sum of the columns' local points plus a sort of the entries.

**Form choice.** The plain families use the dense form. A compensated, cell, block or dense
angle family uses the slope-jump form if its dense points × columns are at least `JUMP_RATIO` ×
its slope-jump entries (`plan(...; jump=:auto, backend)`; `:none`, `:all` or a list of families
override). The ratio is per backend (`JUMP_RATIO`: 4 on the CPU, 10 on the GPU, where the payload
sort costs relatively more; measured in [performance.md](performance.md) §7). At 40 nodes × 6 h
on the GPU: slope-jump for `:tpot`, `:sblk4` … `:sblk32`, `:cell1`, `:cell2`, `:cellpair1`,
`:cellpair2`, `:tdir`, `:tdir0`; dense for `:spair0`, `:tsoc`, `:sblk2`, `:cell3`, `:cellpair3`.

**Guards.** A site stays at $t = 0$:
* if some secondary quantity has more sign changes than kept;
* in the slope-jump form, if its count of real candidates reaches the cap. Padded candidates
  sit at exactly 0. The count includes every entry $\neq 0$ and every real candidate at 0
  (denominator $\neq 0$).

Both counts are properties of the whole line, so the guards keep the target invariant.

**Hard bounds of the line.** A builder may restrict the line to an interval $[lo, hi] \ni 0$ per
site (`TermBatchS(…; lim)`, `linelim`): the long-range storage families draw in their first-exit
region, the set of $t$ where every raised instant stays in its box
([moves/storage.md](moves/storage.md), "Device: the first-exit region"). Both bounds are points of
both forms (primaries of the dense form; two entries without a jump in the slope-jump form, counted
as real candidates also at 0, so the count stays line-invariant). The inverse CDF then gives no
mass to the segments outside $[lo, hi]$ (the rays included: log-mass $-\infty$, `bounded_mass`),
normalises over the segments inside, and clamps the drawn $t$ into $[lo, hi]$ (only the
measure-zero draw $u_1 = 0$ could select an outside segment). A bound may be infinite (a line restricted
on one side only, as the follower charts of the development kernel `stx.jl`): it is no point of either
form, its ray keeps its mass, and the line is improper when that ray is (`bounded_mass`). A line bounded
on both sides is never improper: its mass is finite; the largest log-mass is finite whenever $hi > lo$, and $hi \le lo$ gives $t = 0$
(no overflow, no NaN: an all-masked site has its maximum set to 0 before the exponentials). The
restriction keeps the line target invariant when the interval is a property of the line (the same
set of states from every point on it) and the kernel is the identity at the line's other states;
a builder marks the real sites it holds at $t = 0$ that way in `lim.box`, the **box guard**.

The tests report how often the guards act, and the drivers count them: `do_round` returns the
guard masks (root, cap, box; a site held by the box guard is counted there only), and the device
loop of the drivers (`run_sweeps_g`, `run_rounds_g`) carries a counter (row × family × guard,
`guard_zeros`) that the host reads and resets at every checkpoint (outputs `device/guard_*` and
`replicas/<c>/guard_*`, [data.md](data.md); the `guards` table of `summary_device.toml`).

**Static data of a family.** Everything a compiled program bakes in besides its argument shapes is
held by the plan and carried by the family's device tables as the type parameter of the field
`meta` (`device_table(pl, f, ht)`, `fammeta`): the committable unit columns `uc` (as 64-bit words),
the line-sampler form `jump`, its cap `cap`, and the line slots of the dense angle families. The
schedule's context (the family list, the cell structure, the host sources of the drawn sites, the
profile and dispatch-shape tables, `slong_moves`, `slong_hours`, the `sxlong` rounds, the packing
of the sparse families) is the field `ctx` of the plan's topology (`sched_ctx`). The module-level
defaults (`set_sources!`, `set_profiles!`, …) are read only when a plan is made, so two plans in one
process do not interfere (`test_redraw.jl`).

An improper ray gives $t = 0$, as on the CPU. The share-preserving families apply the Jacobian
step (`jac_accept`, with the site's third uniform). The commit is a scatter-add into the state
and $r$.

| device family | CPU family | rule |
|---|---|---|
| `:gen` | finest dispatch atoms, `unit` (commitment follows) | none |
| `:gen0` | the same for units without fleet commitment: no UC terms, all steps in one round | none |
| `:uc` | commitment atoms | none |
| `:pair` | `pair` | balanced |
| `:pair0` | `pair` of two units without fleet commitment (no UC terms, all steps in one round) | balanced |
| `:soc` | finest SoC atoms | none |
| `:link` | link atoms | none |
| `:theta` | `potential` | none |
| `:theta3`, `:theta5` | `potential` at nodes of degree ≤ 3 and 4–5, padded to their own degree (`:theta` then keeps degree ≥ 6) | none |
| `:spair` | `spair` (with `:spair0` in the list: pairs with a committable unit) | unit |
| `:spair0` | `spair` of two units without fleet commitment (no UC terms) | unit |
| `:tsoc`, `:tsocL` | `tsoc`, `tsocL` | share-preserving, linear |
| `:tpot`, `:tpotL` | `tpot`, `tpotL` | share-preserving, linear |
| `:cell{q}`, `:cellu{q}` | `cell` at partition level q (`u`: committable carriers) | additive |
| `:cellpair{q}`, `:cellpairu{q}` | `cellpair` at level q | balanced |
| `:sblk{L}`, `:sblkL{L}` ($L$ = 2, 4, 8, 16, 32) | storage plateau and shapes (`prep_storage_ms!`), one unit; learned shapes per season class | share-preserving, linear |
| `:tdir`, `:tdirL`, `:tdir0` | `tmode`, `tline`, `amode` and their `…L` and `…0` variants (`prep_tdir!`, `prep_tline!`, `prep_amode!`): one dense angle direction per step | share-preserving, linear, none |
| `:tcut`, `:tcutw`, `:tcutL`, `:tcutLw` | `tcut`, `acut`, `tcutL`, `acutL` (`prep_tsparse!`): one Haar atom, small (≤ `SPARSE_NS` node slots) or wide | share-preserving, linear |
| `:xloc`, `:xlocc`, `:xpair` | `xloc`, `xlocc` (`prep_xloc!`), `xpair` (global re-routing): a generator pair at two nodes with re-routed flows | none, share-preserving (leak), none |
| `:sblkg{L}u{U}`, `:sblkgL{L}u{U}` | storage blocks of a cell–class group (`prep_storage_ms!` with the group's units): the units of one class in one cell of the partition tree, every level, padded to the bucket width U (a power of two), thinned to a budget | share-preserving, linear |
| `:dshp{L}` | learned dispatch shapes of a generator pair at one node (`prep_adshape!`) | none (balanced) |
| `:slong`, `:slongL` | `slong`, `slevel` (`prep_slong!`): a cyclic plateau of one unit, or its level | share-preserving, linear |
| `:sxpair`, `:sxpairn` | `sxpair` (`sxpair_move!`): two storage units at one instant, across nodes on the ball template or at one node | share-preserving (leak, `sx_qloss`) |
| `:sxlong`, `:sxlongn` | `sxlong` (`prep_sxlong_random!`): the same over a cyclic interval | share-preserving (leak, `sx_qloss`) |

**Choices made on the host.** Choices that do not depend on the state are drawn when the
schedule is built: the unit pair of `:spair`, the carriers of the cell moves, and the block
offset and profile. The directions of the dense angle families are drawn per site and chain by a
host source (`tdir_source`, held by the plan's context: `host_sources`), as the CPU families of the rule with the CPU's relative
rates: a transport mode projected onto the face of the step's predicted binding lines (`tmode`,
the chain's frames; flow basis), the re-routed injection pair of a predicted binding line
(`tline`), a learned mode projected onto the face (`amode`, once the host has learned modes). The
table holds per site and chain the node direction $d$ and the requirement change $g$ of the nodes
that compensate (`tdir_g`: $g = L_b d$, kept where $|g_n| > 10^{-9}\max|g|$, as `prep_tdir!`;
`tline`: $\pm 1$ at the line's ends). They are refreshed between device calls with the same table
shapes (`tdir_refresh`), so the program is not recompiled.

**Host sources and redraws** (`device/src/sources.jl`). The sparse angle sites (`SPARSE_SOURCE`:
the Haar pieces of the flow basis's transport modes and, with the host adaptation, the learned
pieces), the cell–class groups of the partition tree (`BLOCK_GROUPS`, `block_groups`) and the
storage pairs (`SX_SOURCE`) are set by
`set_sources!` in `device_setup` and `replica_device_setup`. Between device calls `redraw_tables` draws the sites of every
family with random sites again (sparse angle, storage pairs, `:slong` instants and lengths, block
offsets and profiles, the thinned aggregate block sites, dispatch shapes, `:spair` partners, cell carriers) into tables of the plan's
shapes (both drivers, at every host checkpoint; the replica driver in `replica_redraw!`): every drawn round cut to
the plan's B sites, the rest into spare rounds, sites beyond the shape dropped (well below 1 % at
40 nodes); a redraw that does not fit keeps the old table. The commitment columns of these
families are flagged by generator index (`uc_cols_any`), so a redraw never needs a column the
plan left out.

**Sites per step of the sparse families** (`sparse_pack`, `plan(…; sparse_pack)`, `Config.sparse_pack`,
[config.md](config.md)). `:xloc`, `:xlocc`, `:tcut`, `:tcutL` and `:sxpair`, `:sxpairn` draw `sparse_pack`
candidate sites per time step from the host source (state-independent: atoms ∝ c², partners, units). With the
default 8 they go into one round per time class, a draw that meets the node slots of an earlier one of its step
dropped (the original packer; every plan before the setting). Above 8 the packer opens further rounds per class
instead: each draw goes into the first round of its class in which its node slots (for `:sxpair` its node–step
window τ−2…τ+1) are free, so the sites per step grow with the count up to what the nodes can hold, and so do the
rounds and the moves per sweep (cost per move unchanged: the cost per sweep follows the count). The disjoint
rounds keep every kernel π-invariant as before (`check_conflicts`); the plan fixes rounds × sites once, the redraws
fill that shape (some sites dropped: 0.2 % at 40 nodes with 24 per step). The wide families (`:tcutw`, `:tcutLw`,
`:xpair`: every node a slot) keep one site per step and round. `resolve_sparse_pack` turns a fraction of N into a
count. Measured: [moves/README.md](moves/README.md), campaign H22.

**Dense angle families.** A site carries every line (static bus slots, so the balance sums stay
static), every node's balance slot, G unit columns per node and one kink per node (share-preserving
rule); one site per step and time class, one round per class: each step gets one dense move per
family and sweep (the CPU draws about six `tmode` moves per step and sweep at 40 nodes, but at
$O(N + n_{lines})$ per move the families run at a low rate in the design).

**Cell families.** They are bucketed by level and padded to the level's largest cell. Level q
gets rounds ∝ (cells)^(cell_power−1), which reproduces the CPU's level probabilities.

**Aggregate block families** (`device/src/blocks.jl`, `device/src/hier.jl`;
[moves/storage.md](moves/storage.md), "Device: cell–class aggregates on the partition tree"). The
groups are the cells of every storage class's tree at every level (pairs of nodes inside a country
up to the class's whole network), bucketed by size: one family per block length and bucket width U
(the smallest power of two at or above the group size), each site padded to U units. Per length
the families together hold `group_budget` × S × (blocks of L) padded unit-blocks per sweep
(`plan(…; group_budget)`, the configuration's `storage_group_budget`, default 2: about twice the
one-unit blocks), split equally among the buckets (`group_sites`). The sites are (group, block)
pairs drawn uniformly on the host and packed first-fit into rounds without a shared node in the same
or adjacent blocks (`pack_thinned`); the round shape (R, B) of a family is fixed at plan time by trial
packings with fixed seeds and a 10 % headroom (`thinned_shape`, kept in the plan's context
`tp.ctx.gshape`), so the redraws keep it. 6 buckets at 40 nodes (30 families per form), 7 at 76, 8
at 256; 2–5 rounds per family, 82–98 per sweep for the whole set (the former five country families:
40 at 40 nodes daily, 90 at 256).

**Sparse angle families** (`device/src/sparse.jl`). A site is one step with a sparse angle
direction: its node slots (the nodes whose angle moves and the far ends of the lines that move; a
pair's two nodes first), the angle change and the requirement change per slot, and the pair units.
Every moving line is listed at both its ends (injection at the near end, half its overload cost at
each, `sline(…; wc)`), so the balance slots are static. The sites come from a host source
(`SPARSE_SOURCE`, `sparse_source`: atoms ∝ c² of the frames' and the learned pieces, `xloc`
partners and units, `xpair` pairs) and are packed per step into rounds of disjoint node slots.

**Long-range storage moves** (`device/src/slong.jl`). The draw is restricted to the first-exit
region $R$ (hard bounds of the line, above; [moves/storage.md](moves/storage.md)), so a site holds
the two end steps only: their SoC terms, the node's balance slot at each, and the G compensation
columns with the nominal requirement (`soc_qadj4`), plus the bounds of $R$ from two masked
reductions over the raised instants (the start instant of every step of the cycle with the site's
0/1 profile, host data; read for the reductions, written by the commit). A site with a raised
instant outside its box stays at $t = 0$ (box guard). The level move is a family of its own,
`:slevel` (any model): every instant raised, no term (inside $R$ no step changes), a uniform draw on
$R$. The storage pairs `:sxlong`, `:sxlongn` draw in the same region of their two units
(`device/src/storagepair.jl`). Per unit and sweep `slong_moves` plateaus (the CPU's
`storage_long_moves`, 32 by default) and one level move, for the units with at least
`storage_long_hours` hours of storage; with the redraw between device calls every call gets new
instants and lengths. The trajectory move `:traj` (off by default, `storage_traj`; [moves/storage.md](moves/storage.md))
is not a line move: its round is its own `do_round` method (an embedded-HMM draw of each site's whole cycle
of states of charge with the node's follower, forward filtering and backward sampling as device loops over
the instants), reads $2T + 2$ uniforms per site and chain instead of three (`udims`, `traj_udim`), has a
static site table (the cut and the lattice step come from the uniforms) and no guard. Its loops pass every per-instant input
through an optimization barrier with the carried messages (`obarrier`): Reactant's loop passes otherwise move the instant's
K × K work, or only its broadcasts, out of the loop and batch it over all instants (C·B·K²·(T−1) floats; H23 line 3).

**Block profiles.** The profile table holds the plateau and optional shapes with zero ends
(`set_profiles!`), each with a season class (0: any). A site draws its profile among those of its
block's season class and those of any season. With the host adaptation the table holds the
plateau and per season class two learned state-of-charge shapes (`learned_profile_table`, from
`AdaptiveModes.shapes`; the plateau stands in until they are learned), so it keeps its shape when
the shapes are relearned; the adaptation updates the plan's tables in place (`tp.ctx.profiles`,
and the dispatch shapes `tp.ctx.dshapes`) and rebuilds the device tables of the block and
dispatch-shape families.

**Requirement tracking.** The share-preserving families refuse models with line losses or lossy
links, whose compensation needs requirement tracking on the CPU (an event walk). With those
terms the device uses the linear rule.

**Linear rule.** Its coefficients are host tables (`StaticParams.β1`, `β2`, equal split by
default), with the proxy class `ChainParams.cls` from `proxy_class`.

The cell pair at the coarsest level (`:cellpairu1`, two carriers over the whole 40-node network:
80 generator and 160 commitment terms) compiles in about 25 s (125 s with the first Julia
compilation of the process, 3.8 GB peak) since the stacked builders. It is verified on arrays
(`test_jump.jl`) and compiled against arrays; the dense diagnostics of the CPU comparison
(`test_comp.jl`) exceed 10 GB for it, so case C leaves it out.

## 4. Schedule

A **round** is a set of conditionally independent sites: two sites can share a round if the
terms they touch are disjoint. Time classes (odd and even steps, three when $T$ is odd)
separate the steps a SoC or commitment term couples; per node one unit slot (or pair) per
round; a distance-2 colouring of the node graph for angle moves; an edge colouring of the
links on their buses. Large rounds are split into chunks (`bmax`, and the memory cap below).
`check_conflicts` verifies every round on the host. A sweep runs every family's rounds in a fixed order; each round leaves the
target invariant, so the sweep does. All rounds of `ns` sweeps run in one compiled program
(`run_sweeps`: device loops `@trace for` over sweeps and rounds, the sweep count traced) with
Reactant's RNG; for comparisons the uniforms can be passed in as arrays.

### 4.1 The sweep as several compiled programs

Reactant 0.2.304 names the functions of an MLIR module by a lookup that tries a name and its
10 000 numbered variants (`__lookup_unique_name_in_module`); a program that traces more than that
many functions of one name (`+_broadcast_scalar`, `ifelse_broadcast_scalar`) fails with `Could not
find unique name`, and the lookup is a linear scan per new function, so the trace time grows
quadratically with the count. The count is the sum over the families of the plan: every family's
round body is traced once (the rounds are a device loop), 40 to 280 functions of the most
frequent name each (`NAME_COUNTS` in `device/src/groups.jl`; the tree and one-unit storage blocks,
41 families, 160-175 each; independent of $N$ and $T$, which enter the shapes only). At 40 nodes × 24 h
the 60 families of `FAMILIES=all` give 8 916 `+_broadcast_scalar` in one module, the 70 families of
the 256-node plan more than 10 000.

The drivers therefore split the operation sweep into **groups**: contiguous parts of the plan's
families in the schedule's order, one compiled program each (`sweep_programs`, `SweepPrograms`;
`run_group_g` runs one sweep over a group's families, with the guard counter indexed by the place in the whole
plan). A call of $n$ sweeps runs, for every sweep, the group programs one after another; the state, the
guard counter and the device random stream (Reactant's RNG state, updated in place) pass from program to
program, so the draws, the order of the rounds and the guard counts are those of the single program: on
plain arrays the grouped run is bitwise equal to `run_sweeps_g`, compiled it equals the single program
and the arrays to round-off (`test_groups.jl`). The sweep count is a host loop in the grouped path (the
programs run one sweep each); with one group the single program with the traced count is compiled as
before.

The grouping is the Config key `device_group_families` ([config.md](config.md)): `0` one program, `k > 0` at most
`k` families per program, `-1` (default) automatic: the fewest greedy groups whose estimated name counts
(`family_names`, an upper bound per family, `NAME_DEFAULT` for a family not measured) sum to at most
`NAME_BUDGET` = 2 500, a quarter of the limit. A plan below the budget (the plain families, 7-30
families) is the single program, unchanged. `count_names` traces (does not compile) a group and counts the
functions per name in the module, which checks a table entry or a plan's grouping before a compile.
`opmix_device.jl` reads `SWEEP_GROUP` (overriding the key) and writes the number of programs, their
families and compile seconds and the host seconds per call spent launching them to `summary_opmix.toml`
(`sweep_*`); the replica driver keeps the `SweepPrograms` as `dev[:sw]` (compile seconds of the
operation programs summed in `RD.tc["operation"]`), the Metropolis driver compiles its sweep as groups the same way
(not with `merged = true`).

The split costs nothing per sweep. On an H100 (campaign H20) the 60 families at 40 nodes × 24 h
in 4 programs run 0.31 s per sweep in steady state (the single program: 0.32–0.34, H17, H18) and the 70
families at 256 nodes in 5 programs 1.48 s; a 7-family test on an A40 with 1, 3 and 7 programs gives
0.075 s per sweep in all three. What a split costs is a one-time first-execution cost per program on
the GPU (the first call: 54–59 s for the single program, 210 s for 4 programs at 40 nodes, 477 s for 5 at 256
nodes), which `opmix_device.jl` reports apart (`first_call_s`, `device_s_per_sweep_steady`; the average
over a run of a few hundred sweeps otherwise shows it as a threefold slower sweep). The compile time falls
(848 s against 1 580 s at 40 nodes; 1 197 s at 256 nodes, which did not compile as one program). On a GPU a
call of a program blocks until its device work is done (the while loops are driven from the host), so
`launch_s` is the device time of the program.

**Family sets.** `FAMILIES` (`:gen`, `:uc`, `:pair`, `:soc`, `:link`, `:theta`) is the
reference set the tests use. Device runs use `FAMILIES_FAST`, the same moves split by term
structure: `:gen0`/`:pair0` for units without fleet commitment (no UC terms, which are
identically zero for them, and no coupling of $\tau-1$ and $\tau$, so one round takes all
steps; `:gen`/`:pair` then keep the committable units and pairs), and the angle moves
bucketed by node degree (`THETA_BUCKETS`), each padded to its own largest degree. The cost of
a site is roughly points × terms, so padding to the global maximum degree costs about the
square of the ratio. `families = :all` (`device_families`) is every device family the model
admits (LINEAR variants with requirement tracking, i.e. line losses or lossy links):
* `:spair0`, `:spair`;
* `:tsoc`, `:tpot` (`:tsocL`, `:tpotL` with requirement tracking);
* the storage blocks of `BLOCK_SCHED` ($L$ = 2, 4, 8, 16, 32; `:sblk…`, or `:sblkL…` with tracking)
  and their cell–class aggregates per bucket width (`:sblkg{L}u{U}`, `:sblkgL{L}u{U}`; the buckets
  of the group table, `group_families`);
* the cell families of the partition;
* the dense angle directions `:tdir` (`:tdirL`) and `:tdir0` (sites only with the host
  adaptation, which provides their source);
* the sparse angle directions and local re-routings `:tcut`, `:tcutw` (`:tcutL`, `:tcutLw`),
  `:xloc`, `:xlocc` (not with tracking), `:xpair`;
* the dispatch shapes `:dshp{L}`, only with the host adaptation (which learns them);
* the long-range storage moves `:slong` (`:slongL`) and the level move `:slevel`;
* the storage pairs `:sxpair`, `:sxpairn`, `:sxlong`, `:sxlongn` (not with tracking).
A family without sites (no source, no long-range units, …) is dropped by `plan`.

**Memory cap.** The largest tensor of a round has $C \cdot B \cdot e$ elements. Here $e$ is
points × columns in the dense form (`dense_size`). In the slope-jump form it is the larger of
the entries and the columns × local points of a term type (`jump_size`). Both are static per
family (`round_elements`).

`plan` splits the rounds of a compensated, cell or block family into even chunks, so that this
tensor stays within `DENSE_BUDGET`. The budget is 256 MB by default; it is the keyword `budget` of
`plan` and `device_setup`, and `BUDGET_MB` in `profile_families.jl`. A compiled dense round holds
about six such tensors (CPU backend: about 1.4 GB above the base at the default).

At 40 nodes daily with 4 chains, per site:

| family | dense points × columns | slope-jump entries (cap) | sites per round |
|---|---|---|---|
| `:tsoc` | 101 × 16 | 218 (106) | 7 280 |
| `:tpot` | 520 × 87 | 1 478 (360) | 1 274 |
| `:sblk2`, `:sblk4`, `:sblk8`, `:sblk16`, `:sblk32` | 227 × 27, 395 × 43, 731 × 75, 1 403 × 139, 2 747 × 267 | 473, 743, 1 283, 2 363, 4 523 (123, 143, 183, 263, 423) | 3 640, 1 800, 920, 440, 200 |
| `:cellpair1` | 403 × 80 | 842 (395) | 182 |
| `:slong` (every T: two end steps and the bounds of R) | 65 × 10 | 75 (dense form) | 40 |
| `:sxlong`, `:sxlongn` (every T) | 1 277 × 356, 167 × 26 | 1 663 (690), 193 (75) | 2, 15 |

The slope-jump families are not split at this size. The plain families stay below 40 points ×
7 columns.

> **Status: deviation.** Parallel lines are not supported by the angle family (none exist in
> the 40- and 256-node networks).

## 5. Capacity moves

### 5.1 Metropolis capacity pass (`device_sampler = "mh"`)

After every `device_sweeps` operation sweeps, one compiled capacity pass runs, in order:
renewable scaling moves (`kren_mh_loop`), the peak sets recomputed from the net load
(`peak_sets_dev`), scaling moves of the dispatchable and storage units (`kscale_mh_loop`) and
peak-set moves of the dispatchable units (`kpeak_mh_loop`, absorb variant). All are Metropolis
with fixed-scale proposals (`kmove_sigma` for the log-scale, `kpeak_sigma` times the unit's
start capacity, at least 100 MW, for $\delta$), `kmove_nprop` proposals per unit, units in
sequence, chains in parallel; proposal normals and uniforms are drawn on the host. At
$\alpha = 1$ the bias, lifted to the chains' level ([../archive/learned_bias.md](../archive/learned_bias.md) §4.4), changes
incrementally from per-chain aggregates (`pack_bias` from the CPU bias cache; `BiasDev`,
`BiasState`): the features $u_1,u_2$ per finest step $(C,T_L)$ of the chain's weather and per
sample step of $\bar{\mathbb E}$, their sums of $F_1+F_2$, the raw node capacities of the
investable units whose capacity enters $\hat b$, and the clamped coefficients of $\hat h$. A
proposal of one unit changes its node capacity only (the level is spatially complete): $R_t$ by
$A_t\Delta$ at every step for a non-gas generator (the chain's availability and the sample
steps'), the firm capacity for gas and storage, and the clamped coefficients of its node.
$F_1$, $F_2$ come from the CPU's tables, evaluated by a gather of two table entries per point
(`tab_dev`, the arithmetic of the CPU's `tabval`). After an online refit the aggregates and
tables are re-packed and uploaded (same shapes, no recompile). The capacity-dependent chain
parameters are then recomputed on the device.

### 5.2 Replica–Langevin step (`device_sampler = "replicas"`)

The sampler of [sampler.md](sampler.md) §11 (CPU: `src/replicas.jl`): M weather replicas per chain
share the capacities; the capacities take a Langevin step on the replica-averaged sampled score.
Code: `device/src/score.jl`, `device/src/langevin_dev.jl`, the renewable units in `device/src/ren.jl`.

**Replica batch.** The batch dimension is $C$ = chains × $M_p$, per chain its M replicas and, with
probes (`replica_probe_every > 0`), one probe slot ($M_p = M + 1$; §6.2), contiguous
($c = j + (\text{chain}-1)M_p$). Every row has its own net load, dispatch, states of charge and
residual; the capacities `kg`, `ks`, `RS.kr` are stored per row and equal within a chain's
replicas. Reductions over a chain's rows are reshapes $(C,U)\to(M_p,C/M_p,U)$ and sums (`rep_sum`,
the probe slot with weight 0); a chain's new capacities go back to its rows by a broadcast
(`rep_bcast`), except in the probe slot, which `lgv_pass` keeps frozen (capacities, utilizations,
residual, net load and the renewable costs unchanged; the last `dims[8]` slots of every chain).

**Score** (`cap_score`). Per replica and investable unit, at fixed utilizations,
$s_k = -\beta_v\,\partial_k C(k,v) + \partial_k\log J(k)$ in node coordinates, and the capex force
$\beta_k\,\partial_k K$ (with the box penalty $\gamma_k$). The terms are those of the CPU's capacity
gradient (`energy_cost(…; grad=true)`: `gen_grad` with the vintage kink, `uc_grad`, `soc_grad`,
renewables at $y = 1$; the balance through its subgradient
$\Delta t\,(c_{\rm shed}[r>0] - c_{\rm dump}[r<0])$ at the unit's node, from the residual cache)
plus `log_measure_grad`; a unit outside its box gets a zero operation score. Elementwise maps, sums
over the steps and one-hot contractions only. `score_acc` takes the score of every replica after
the last operation sweep of a step (as `replica_operation`). In the Langevin coordinates
the score is $(k+\kappa_s)\,s_k$ (`wscore`).

**Step** (`lgv_w`, `lgv_pass`). Per chain and unit, $w = \log(k+\kappa_s)$ ($\kappa_s$ per carrier,
$\eta_w$ per chain and carrier, `LgvParams`):
$$
w' = w + \mathrm{clip}\big(\eta_w((k+\kappa_s)g + 1)\big) + \sqrt{2\eta_w}\,\xi,\qquad
g = -\beta_k\partial K + r\,\bar s_k,\quad r = \beta_k/\beta_v,
$$
$\bar s_k = \sum_j \omega_j s_k^{(j)}$ with the replica weights $\omega$ (`W`, uploaded per step: the
CPU's `drift_weights` over the replicas active by their gate, with the tilt). Reflection at
$k = \kappa_{\min}$ and, with `langevin_box`, at the upper bound of the box (`langevin_update`);
$\eta_w = 0$ freezes a unit (fixed capacities always). The clip is `langevin_clip_sd`$\cdot\sqrt{2\eta_w}$
per chain and unit (`step_clip`), or `langevin_clip` when `langevin_clip_sd` = 0; $\eta_w = \varepsilon/\Gamma$
comes from the host's adaptation (sampler.md §11.4). The noise $\xi$ is drawn
by Reactant's RNG in runs (`lgv_pass_rng`) and passed in for the tests.

**Pair-exchange step** (`pair_step`, `device/src/pairstep.jl`; sampler.md §11.2 item 5b), with
`langevin_pair_eta` > 0 only (a trace-time choice: off, the program and its RNG stream are the plain
step's): per unit class on the step's result $k'$, the same $g$, before `lgv_commit`. A static
`PairPlan` per class (`pair_plans`) gives every unit the slot of its k field and every sorted
position its partner; per chain a sort by slot + uniform (`Ops.sort` with the payloads $k'$, $g$,
the bound and the unit index) makes the random matching, the update runs on the sorted rows with
static column gathers for the partners, and a second sort by the unit index returns the result.
`diag.npclip` counts the clipped pair drifts per chain. Verification: `device/test/test_pairstep.jl`
and the CPU comparison in `test_langevin_dev.jl`.

**Dispatch following** (`lgv_commit`), in every replica, in the order of `follow_capacities!`:
1. dispatchable units at fixed output: utilizations and commitment scaled by $c(k_0)/c(k_1)$ (the
   commit map of `kscale`); the residual takes the output lost where the scaled utilization
   leaves $[0,1]$;
2. renewables (one carrier at a time; its units sit at distinct nodes, so a carrier is one
   vectorized update) and then storage, at fixed utilization (output $A k$; the state-of-charge
   fractions), the node's dispatchable generators following on the kop curve
   ([moves/capacity.md](moves/capacity.md)): with $P$, $Q$ the compensators' output and
   requirement and $e = P - Q_+$, the new output $P_1 = (Q-\Delta\mathrm{inj})_+ + e$ is shared as
   $y_i = \sigma_i P_1/\kappa_i$, $\sigma_i = \kappa_i y_i/P$, for the compensators with
   $|Ak|\ge\kappa_{\min}$ (`kop_follow`); a unit with $k_0 < \kappa_{\min}$ moves alone. The renewable
   output change moves the net load, the renewable running cost and its capex.

The chain parameters are then recomputed with the proxy class of the new net load.

**Weather upload** (`weather_arrays`, `weather_rows`, `weather_update`). After the host's weather
step of some replicas, the load less the fixed renewables' output $D_0$ $(B,T,N)$, its running cost
and the clamped availability $A$ $(B,T,U_r)$ of the moved replicas only are computed and uploaded,
with the uploaded row of every device row and a 0/1 mask of the changed rows; the device gathers the
rows (bitwise the upload of the full arrays). $B$ is the most replicas the schedule moves in one
step (chains × the most replicas of a chain bursting together; all of them with a continuous angle
or without bursts); more moved replicas are uploaded in several calls. The device
sets the net load $D_0 - H(A\,c(k_r))$ and the renewable running cost from the current renewable
capacities, shifts the residual by the change of the net load and (`comp`) re-initialises the
dispatch compensated (`compensate_weather!`: at every node and step the dispatchable
generators take up the change, increases in proportion to headroom, decreases in proportion to
output).

**Verification** (`device/test/test_langevin_dev.jl`, 40 nodes × 6 h, all model terms, 2 chains ×
2 replicas): on arrays against the CPU, the scores to $7\cdot10^{-13}$ (relative) and the forces to
$10^{-15}$; the step with the same normals against `langevin_capacities`/`follow_capacities!`
(capacities to $2\cdot10^{-14}$, utilizations $2\cdot10^{-14}$, residual $4\cdot10^{-11}$ MW, net load,
running cost and capex to round-off); the weather upload against `compensate_weather!` (utilizations
$2\cdot10^{-15}$, residual $2\cdot10^{-11}$ MW, proxy classes equal). Compiled by Reactant on the CPU
backend, the same comparisons hold, and compiled and array outputs agree to round-off.

A capacity exactly on its box bound (the clamped chain starts) can be inside the box for the
device's node values and outside for the CPU's coefficients (one round trip apart), so the
scores of such a unit differ in the first step; the Langevin step moves the capacity off the
bound.

## 6. Host loop

### 6.1 Metropolis driver (`device_sampler = "mh"`)

`run_device(cfg)` (script `device/scripts/run_device.jl`, configuration e.g.
`configs/device40.toml`; `run_device(cfg; merged=false, families=…)`):

1. `setup` on the CPU, and at $\alpha = 1$ the level-0 warmup that learns the bias and its lift to
   the chains' level (`lift_bias!`, as the CPU driver);
2. `nchains` chain starts as in the CPU driver, all with the weather of the set-up state;
3. `pack`, `to_device`, `plan` (schedule and index tables), upload, and two compiles on the
   backend `device_backend` (config key, default `"gpu"`; `run_device.jl` sets `"cpu"` when `ESM_REACTANT_VARIANT=cpu`, i.e. in a checkout prepared with the CPU-only Reactant, [hpc.md](hpc.md) §3; tests and `compile_probe.jl` set the CPU backend themselves): the operation sweeps (traced count; several programs for a large plan, §4.1) and the capacity pass.
   `merged = true` compiles them as one program per checkpoint (`sweep_program`, bitwise equal).
   It takes about 5× longer to compile for one dispatch saved per checkpoint, so it is not the
   default;
4. `mlda_warmup + nsamples` checkpoints: sweeps and capacity pass, the residual rebuild (§2), download, conversion to
   `State`s, online bias refits during the warmup (pooled over chains, frozen afterwards, the
   bias aggregates re-packed after a refit), monitored quantities, post-correction records;
   with `adapt = true` the host adaptation (`HostAdapt`, `adapt_step!`): the chains are observed
   by one `AdaptiveModes` (pooled over chains: transport modes, storage shapes per length and
   season, response coefficients per node and proxy class, updated at observation counts $2^j$),
   the chains' frames are refreshed (flow basis), and the static parameters (β1, β2), the tables
   of the dense angle families and the block profiles are uploaded anew (same shapes); then the
   sites of the families with random sites are redrawn (`redraw_tables`, §3) and uploaded;
5. `chains_report`: the same diagnostics and HDF5 output as the CPU driver (without the
   additional outputs of `write_run_outputs`).

The loop times every part per call (operation sweeps, capacity pass, residual rebuild, host
draws, download, host work) and writes them to `device_profile/*` in the output file, with the
compile times, and the drift of every chain and checkpoint to `device/residual_drift`.
### 6.2 Replica driver (`device_sampler = "replicas"`)

`run_device(cfg)` with `device_sampler = "replicas"` calls `run_replicas_device`
(`device/src/replica_run.jl`, configuration e.g. `configs/device40_replica.toml`): the driver of
`run_replicas` (src/replicas.jl, [sampler.md](sampler.md) §11) with the replica batch on the device,
and its settings (`replicas`, `replica_*`, `langevin_*`, `tilt_*`; [config.md](config.md)):

1. `replica_device_setup`: `setup` (the bias is not used); per chain its start and `init_replicas`
   without its sweeps (fresh weather draws from the replicas' own streams, the compensated
   initialisation, `ReplicaSet`), or with `replica_start_from` the planted states (`planted_sets`,
   [sampler.md](sampler.md) §11.1: a snapshot chain's replicas bitwise (`k:` entries: a new chain at its capacities),
   fresh adaptation, a start at step 0;
   host only, the programs are unchanged), or the replicas of the snapshot; `pack`, `plan` (with `jump` and
   `backend = device_backend`, as `device_setup`), the device arrays in the module's float type
   (`ftconv`; the probe slot of every chain a copy of its replica 1, idle until its first probe) and
   six programs (operation sweeps, score accumulation, Langevin step with the dispatch following,
   weather upload, row copy, residual rebuild; the operation sweeps as several programs for a large
   plan, §4.1), compiled (`ftcompile`), or with `compile = false` the same functions on Julia arrays; then `replica_init_sweeps` operation sweeps on the device;
2. per step (`replica_device_step!`):
   - `replica_device_weather!`: per replica the CPU's `replica_weather!` without its compensation
     (the schedule, the window and FFBS, the gate reset at a burst; `weather_process_step`), the
     upload of the moved replicas' rows and the compensation on the device (§5.2). The host
     `State`s then hold the new weather with the uncompensated operation: they are marked stale
     until the next download;
   - `replica_device_operation!`: the operation sweeps on the device, as many as the largest
     sweeps per step of the chains (`device_inner`: `R.inner`, adapted per chain on the host;
     the other chains get more sweeps than their own), then the scores after the last, from a
     resident zero (no upload per step); the sweeps per row of the interval are recorded at the
     host checkpoints (`replicas/<c>/row_sweeps`, the guard rates' denominator);
   - `replica_device_capacity!`: the scores downloaded into the CPU's per-field layout
     (`unit_map`), the gates (`update_gate!`), the probe windows and `drift_weights` on the host,
     the Langevin step on the device (the probe slots frozen, weight 0), then the device probes
     (below); the number of clipped drifts is read at the host checkpoints only;
3. a host checkpoint every `device_sweeps` steps: the residual rebuild (§2), download, `State`s,
   the upload of the redrawn random sites (`replica_redraw!`: computed on a host thread during the
   steps before, started again after the upload; the checkpoint waits only for what is not done:
   `device_profile/redraw` and `redraw_wait`), `replica_monitor` and `replica_record` (with the
   drift of every replica), the snapshot boundary (§6.3);
4. `chains_report` over the chains, `write_replica_outputs`, `write_replica_summary`, the timings.

**Device probe** (`replica_device_probes!`). Every `replica_probe_every` steps a probe is due per
chain. When the chain's probe slot is free, `probe_candidate` picks the replica (none: the probe
is skipped, as on the CPU, and in the warmup counted by the missed-probe rule of sampler.md §11.4), and after the Langevin step of that step (where the CPU probes) the
replica's rows are copied into the slot on the device (`copy_rows`, exact gathers), together with,
on the host, its in-flight window, the interior nodes and $\beta_k\partial K$ at the frozen $k$ and
its cost. The slot then runs the run's operation families at frozen $(k, x)$ with weight 0 in the
drift; its scores are downloaded with the others. After $n = \lceil$`replica_probe_len`/inner$\rceil$
steps (inner the current sweeps per step) the probe ends: the equilibrated score is the mean of
the slot's scores over the last $\lceil$`replica_probe_tail`/inner$\rceil$ steps, and the gap, the
dispatch relaxation $\tilde D$, the tail's settledness, the record (`probe/it` = step of the copy,
replica, adapted) and the costs are those of `lag_probe`; in the warmup (the end step at most
`mlda_warmup`) `adapt_step!` adapts the chain's steps (Γ from the host forces at the chain's
current capacities) and sweeps per step; the steps are uploaded. The probe thus
measures the lag of the kernel in use: the device's own families, whatever `families` is. The
default family set stays `FAMILIES_FAST`; production runs should use `families = :all`
(`FAMILIES=all`: transport in time, blocks, cells), which the probe then measures. The slot costs
$1/M$ of the batch (12.5 % at $M = 8$) instead of `replica_probe_len` CPU sweeps per chain and probe.

The random streams are those of `run_replicas` for the weather (bitwise the same weather paths
from the same configuration); the operation sweeps (also those of the probe slots) and the
Langevin noise use two device streams. With `sync = true` (the default) the driver synchronizes
after every program, so that `device_profile/*` splits the time by part; `sync = false`
(`SYNC=0` in `run_device.jl`) lets the host's weather step overlap the device's Langevin step and
the sweeps queue without waits (the device time then shows in the parts that download).

> **Status: deviation.** The monitored quantities and the replica records are taken at the host
> checkpoints only (every `device_sweeps` steps), not every step as on the CPU. The device probe
> differs from the CPU's `lag_probe` in three ways: its sweeps are the device's (stream and
> families); its gap and the adaptation come $n$ steps after the copy (the CPU's at once); and one
> slot per chain gives at most one probe every $\max(\texttt{replica\_probe\_every}, n)$ steps (a due
> probe waits for the slot). A probe in flight at a snapshot is not saved: a resumed run starts with
> idle slots.
>
**Repair pass** (`replica_device_repair!`, the definition of the ground truth): after the
Langevin step with the dispatch following, and after a weather upload when replicas moved,
`replica_repair_rounds` sweeps of the plan's fast families (`repair_families`: those of
`FAMILIES_FAST`, one time step per site) on every row (`rp`, `run_sweeps` with the operation
stream; no guard counts; the probe slots get them too). It changes only the dispatch and takes
the shedding and box excess that the following and the weather upload inject back toward the
dispatch equilibrium at the new capacities (experiment E32). It differs from the CPU form
(`repair_dispatch!`: sweeps restricted to the time steps whose cost rose, with a stopping rule):
on the device a sweep costs the same whatever the subset (every round is one batch), the CPU
selected nearly every step anyway (E32, E6), and a stopping rule would need a host
synchronisation per step; `replica_repair_tol` and `replica_repair_rel` are CPU only. Its
arithmetic is that of the operation sweeps, whose compiled form is checked against the arrays
(test_replica_compiled.jl). All rows run the largest sweeps per step of the chains.

**Verification.** `device/test/test_replica_driver.jl` (arrays, against the CPU): the weather paths
and gate schedules of a run equal those of `run_replicas` bitwise, and the residual drift of its
checkpoints is round-off ($10^{-11}$ MW); per step after the operation sweeps, the downloaded scores
equal `capacity_scores` ($10^{-12}$), the gates and weights those of `update_gate!` and
`drift_weights`, and the Langevin step with the same normals plus the dispatch following those of
`langevin_capacities` and `follow_capacities!` (node capacities $10^{-14}$, coefficient vectors
$6\cdot10^{-16}$ of their scale, utilizations $3\cdot10^{-10}$, residual $5\cdot10^{-10}$ MW); the
device probe: the candidate copied into the slot exactly, the slot frozen in $(k, x)$ while the
chain's $k$ moves, its scores per step equal to `capacity_scores` of its state ($4\cdot10^{-15}$), the
record (gap, equilibrated and in-flight scores, $\beta_k\partial K$, costs) equal to `lag_probe`'s
formulas on these scores ($3\cdot10^{-12}$), the adaptation and the uploaded steps; the rebuild equal
to `cost_parts` of the downloaded state (bitwise); the row-wise weather upload equal to the full one
(bitwise); stop (exit 75) and resume in the CPU layout, the snapshot from downloaded states; the
Float32 build uploads Float32 only and runs a step (its drift after one step: $2\cdot10^{-2}$ MW).
`device/test/test_replica_compiled.jl` (`ESM_DEVICE_COMPILE=1`) compares the six programs compiled
by Reactant (CPU backend) with the arrays ($4\cdot10^{-11}$ relative or better; the probe slots
frozen bitwise), checks the HIGHEST precision of the Float32 contractions, and runs the compiled
driver with probes and `sync = false` (and its Float32 build with `ESM_DEVICE_F32=1`).
`device/test/test_replica_groups.jl` checks the driver with the operation sweep in several programs
(§4.1): its steps on arrays with groups of 1 and 2 families equal the single program bitwise (the
state of every row, the capacities, the guard counter, the replicas' k and v), the compiled grouped
operation programs equal the single compiled program from the same input, and a short compiled
driver run with a grouped sweep equals the single-program run.

### 6.3 Snapshots and resume

Both drivers follow the CPU driver's contract ([hpc.md](hpc.md) §7): at a host checkpoint, every
`checkpoint_minutes` and when `stop_file` exists, a snapshot is written atomically. The Metropolis
driver writes the chains layout ([data.md](data.md) §5) plus a group `device/` (the driver and the
residual drift so far; `device/src/snapshot_dev.jl`); the replica driver writes the layout of the CPU
replica driver (`write_replica_snapshot`, `boundary!`; also once after the initialisation), so each
replica driver resumes from the other's snapshots. A replica snapshot is written from downloaded
`State`s: the driver downloads first if the device moved since the last download (the host
`State`s are stale after a weather step, §6.2). With the stop file the driver
removes it and returns exit code 75 (`device/scripts/run_device.jl` exits with it and ignores
SIGTERM with `ESM_IGNORE_SIGTERM=1`). If
the snapshot exists at start, the driver resumes from its states: the device arrays, plan and
programs are rebuilt from them (the residual cache recomputed), the counters continue, Reactant's
RNG and the host streams (proposal draws, the directions of the dense angle families, every
replica's weather) are re-seeded from `seed` and the restart count, never a replay of the old
streams; the output records `run/restarts` and `run/resumed_at_checkpoint`
(Metropolis) or `run/resumed_at_sweep` (replicas, the step). A
resumed Metropolis run with the bias lifts the set-up bias (as the CPU driver). The host
adaptation of the Metropolis driver (`adapt = true`: `HostAdapt` with the learned modes, shapes and
response coefficients, the learned β of the static parameters, the block profiles) restarts from
scratch on resume, as the adaptive kernel of the CPU driver ([hpc.md](hpc.md) §7); the replica
driver restores the adapted Langevin steps and the gates, but not the probes in flight (§6.2).
The grace time of a preemption must cover one host checkpoint interval (`device_sweeps` sweeps
with the capacity pass and the host adaptation, or `device_sweeps` replica steps, the device
probes included) plus the write.
The device driver builds no caches of its own: `setup` uses `cache_dir` and `cache_mirror` as on
the CPU.

### 6.4 Setup and profilers

`device_setup(cfg)` builds everything up to the compile and is shared with the profilers:
`device/scripts/profile_device.jl` (Reactant's profiler on both programs: compile time split
into tracing, MLIR passes and XLA; run time; kernel and framework-op statistics; xplane traces
for xprof/Perfetto in `results/profiles/`) and `device/scripts/profile_families.jl` (every
operation family alone: rounds, sites, time per sweep and per move, its five most expensive
kernels with occupancy). The profiler needs programs compiled with `sync = true` and
`donated_args = :none`.

**Operation mixing at fixed (k, x)** (ledger E34, campaign H15; [../mixing_ladder.md](../mixing_ladder.md)).
`device/scripts/opmix_device.jl <config> <heuristic|lp> <sweeps>` runs the operation sweeps of a
device program (`run_sweeps_g` over `device_families` or `FAMILIES_FAST`, no capacity or weather
moves, no host adaptation; the random sites redrawn every `REDRAW_EVERY` sweeps, on a host thread)
from two far-apart dispatch starts in one batch (chains 1…C/2 and C/2+1…C; `make_starts!` in
`device/scripts/opmix_lib.jl`: the seasonal state of charge of the long storage in opposite phase,
and the dispatchable units of the two halves of the partition's first country contrast
redispatched against each other with the flows that carry it), with the historical weather year `weather_year` at every resolution and the capacities of that year
at the configuration's daily reference level (`opmix_problem`, `scripts/mixing/opmix_problem.jl`:
one physical year and the same k at every time step of one network). After every call it downloads the state and records, on the host, the cost parts, the
capacity scores per k field (`cap_score` on the arrays) and per observed field (stored energy per
storage class, generation per dispatchable class, nodal line export, shed, dump) the two-way Haar
coefficients: the bisection of the year (`PathHaar`, any T) times the field's own spatial basis
(`haar_basis` of the partition on its support), per scale class the mean square and a seeded
subsample. `COMPILE=0` runs the plain-array form. Snapshots in its own layout (the node arrays and
the counters; [data.md](data.md) §7), the stop file and exit 75 as the drivers; the plan is rebuilt
from the starts on resume, so the slope-jump caps are those of the first attempt.
`scripts/mixing/opmix_scales.jl` (root project) analyses a run's record (`run`) and fits the
ladder exponents across runs (`ladder`); `scripts/mixing/opmix_lp.jl` (root project) solves the
reference LP of the "lp" capacities into the cache (a CPU stage before the runs); `device/scripts/plan_counts.jl` prints the plan counts
of every family per shape (check C1 of [../move_scaling.md](../move_scaling.md) §4.2).

## 7. Status

| part | state |
|---|---|
| device model, exact cost, round trip | done |
| term batch, exact dense sampler, plain families, rounds, compiled multi-sweep program | done |
| compensated families `:spair`, `:spair0`, `:tsoc(L)`, `:tpot(L)` | verified on arrays and compiled (CPU backend); scheduled with `families = :all` |
| cell templates (all partition levels) | verified on arrays and compiled; scheduled with `families = :all` |
| storage blocks, one unit (plateau, shapes) | verified on arrays ($L$ = 2–32) and compiled; scheduled with `families = :all` |
| nominal storage requirement of the share-preserving `:tsoc`, `:sblk{L}` (CPU `soc_qadj`, [moves/storage.md](moves/storage.md)) | done (`soc_qadj4`); verified on arrays against the CPU |
| long-range storage moves `slong`, `slevel` (`:slong`, `:slongL`, `:slevel`) in the first-exit region (two end steps and the hard bounds of the line, box guard) | verified on arrays by checks of their own (`test_firstexit.jl`, 40 nodes × 24 h and × 6 h: incremental = global cost, reversibility, the restricted draw in both forms, the box guard, equal to the former full-cycle sites on R) and compiled (CPU backend) against arrays (8–168 s per family); no CPU comparison (the frozen CPU kernel draws on the whole line); L drawn on 2 … T−1 (the CPU includes L = 1, the `tsoc` move); `slong_moves` plateaus per unit and sweep as the CPU |
| guard counters (sites held at t = 0 per row, family and guard: root, cap, box; both drivers, snapshots) | the counter of `run_rounds_g` checked for the box guard (arrays and compiled, `test_firstexit.jl`); the drivers' records not yet tested |
| static data of the families held by the plan (`meta`, `tp.ctx`; no trace-time module globals) | in code, not yet tested (`test_redraw.jl`: two plans in one process) |
| storage pairs `sxpair`, `sxlong` (`:sxpair`, `:sxpairn`, `:sxlong`, `:sxlongn`: ball templates, leak and `sx_qloss` compensation, footprint rounds; the interval form in the first-exit region) | `:sxpair`, `:sxpairn` verified on arrays against the CPU (`test_comp.jl` O, with the CPU walk extended to 2000 nats: its 40-nat stop truncates 11 % of these lines, whose potential falls again further out); `:sxlong`, `:sxlongn` by `test_firstexit.jl` (as the long-range moves); B uniform among the partner slot's units (the CPU: ∝ min(k_A, k_B)); share-preserving only; compiled (CPU backend) against arrays |
| trajectory move `:traj` (embedded HMM over a long storage unit's whole cycle with the node's follower; its own round, 2T + 2 uniforms per site) | verified on arrays against the ground truth `ehmm_apply!` and its exactness checks (`test_ehmm.jl`), compiled (CPU backend) against arrays, alone and in grouped programs with other families (`test_traj.jl`); the memory-lean form (one instant's K × K potentials live; the largest array of the optimised program checked); in both drivers with `storage_traj` (`test_replica_traj.jl`: replica steps grouped = single on arrays, compiled = arrays with given uniforms); off by default, with the setting off the plan and a sweep of every family bit for bit those of the code before it; on the GPU at 40 × 24 h in operation sweeps (H23: 0.039 s per sweep); in the replica sampler and at 6 h not run yet (campaign H24) |
| host sources and redraw of the random sites between device calls (`set_sources!`, `redraw_tables`) | done (`test_redraw.jl`: plan shapes, conflict-free, new and reproducible draws, under 0.01 % of the sites dropped); the plan's own draw and the redraws come from restart-seeded streams |
| one compile pass over every family (Reactant CPU backend against arrays, `test_reactant_fams.jl` A and B, 2 rounds × 60 sites) | done: every family equal to the arrays to ≤ 1e-13 relative; 4–52 s per family once the process has compiled the traced code (the first compile in a process adds 100–150 s of Julia compilation); peak 4.8–8.3 GB per test process; `:cellpairu1` 125 s with the first Julia compilation. The replica programs (`test_replica_compiled.jl`, 40 nodes daily, 6 device rows) equal the arrays, the operation sweep per family (the state after every family's loop of the one program) with the plain families and `:spair`, `:tsoc`, `:sblkg2` (the former country aggregates; the tree aggregates `:sblkg2u2`, `:sblkg8u16`, `:sblkg32u64` with `:sblk2` in a later run), `:xloc`, `:dshp4`, `:slong`, `:sxpair`, `:sxlong`, `:cell2` in one sweep; the guard inputs (real-candidate counts, root guards) of every family agree exactly on the same input since the sign tests ignore round-off (§3) |
| memory cap of a round (`DENSE_BUDGET`) | done |
| slope-jump form of the line sampler, per-family choice (`JUMP_RATIO`) | done; verified on arrays against the CPU and the dense form, Reactant (CPU backend) against arrays |
| term axis (program size independent of the term count); stacked builders (one gather per field) for the compensated, block, cell and dense angle families | done |
| commitment columns of non-committable units left out (`uc` of the static data); balance jumps on the column entries; entry-axis-first global part; two-level scans; sort networks for short lists | done; verified on arrays against the CPU and the dense form |
| the operation sweep as several compiled programs (§4.1: the compiler's limit of 10 000 functions of one name per module; the grouping by an estimated name count; arrays bitwise equal to the single program, compiled equal to round-off) | done; arrays and CPU backend tested (`test_groups.jl`, `test_replica_groups.jl`); on the H100 the 256-node every-family program compiles (5 programs, 1 197 s) and the sweep costs the same as the single program per sweep (H20) |
| one program per checkpoint (operation sweeps + capacity pass) | done (`sweep_program`, `merged = true`); not the default (compile time) |
| capacity pass (`kren`, `kscale`, `kpeak` absorb) with the bias, host loop | done (retired with the bias) |
| replica–Langevin capacity step: score, step in $w$, dispatch following (fixed output, kop curve), replica batch, weather upload with compensation | done; verified on arrays against the CPU and the prototype, compiled (CPU backend) against arrays |
| replica driver on the CPU sampler (`replicas`, `replica_*`, `langevin_*`, `tilt_*`; weather process, gate, probe and adaptation, weights, snapshot layout) | done; verified on arrays against `run_replicas`; its programs compiled (CPU backend) against arrays, short compiled runs (FP64, Float32) |
| lag probe on the device (a frozen probe slot per chain, weight 0; §6.2) | done; verified on arrays against `capacity_scores` and `lag_probe`'s formulas, compiled (CPU backend) |
| row-wise weather upload (the moved replicas only) | done; bitwise the full upload |
| residual cache rebuilt at every host checkpoint, drift recorded (both drivers; §2) | done; verified on arrays against `cost_parts` (bitwise), compiled (CPU backend) |
| snapshots and resume of both drivers, exit code 75 | done; smoke-tested through `hpc/run.sh` (device mode, CPU backend) |
| sparse angle templates: Haar atoms of the proxy and learned modes (`:tcut`, `:tcutw`, `:tcutL`, `:tcutLw` for `tcut`, `acut`, `tcutL`, `acutL`) | verified on arrays against the CPU (`test_comp.jl` H, I) and compiled |
| local re-routing templates (`:xloc`, `:xlocc`, `:xpair`; `tline` as `:tdir`) | verified on arrays against the CPU (`test_comp.jl` H, I); generator units only (the CPU draws any unit of `LM.units`, which are the generators); compiled |
| block aggregates on the partition tree (`:sblkg{L}u{U}`, `:sblkgL{L}u{U}`: cell–class groups of every tree level, size buckets, thinned to `storage_group_budget`) | verified on arrays by checks of their own (`test_sblkg.jl`: group tree, buckets, thinning and rounds, redraws; incremental = global cost, reversibility and the exact draw for every bucket at 40 nodes × 24 h and × 6 h, 76 and 256 nodes × 24 h; equal to the former country sites), against the CPU (`test_comp.jl` K, L, buckets 2–64) and compiled (CPU backend) against arrays (L = 2 of every bucket, 11–20 s per family; `test_reactant_fams.jl`; the replica operation sweep of `test_replica_compiled.jl` with `:sblkg2u2`, `:sblkg8u16`, `:sblkg32u64`); the GPU cost per sweep not yet measured |
| learned storage shapes (profile columns per season class) | done |
| learned dispatch shapes (`adshape`: `:dshp{L}`) | verified on arrays against the CPU (`test_comp.jl` J) and compiled |
| dense angle directions `:tdir`, `:tdirL`, `:tdir0` (`tmode`, `tline`, `amode` and variants) | verified on arrays against the CPU (`test_comp.jl` cases F, G) and compiled; scheduled with `families = :all` and `adapt = true` |
| adaptation on the host with table uploads (modes, shapes, response coefficients) | done (`adapt = true`); the learned `kpeak` variant missing |
| weather moves with compensation as a device family | not planned: the weather moves to a prior-reversible pCN process on the host, the capacities to a Langevin step ([../worklog.md](../worklog.md)); `kop` and the device bias (`bias_dev.jl`, kept as it is until it is retired) are not extended |
| Float32 build of the whole program (`ESMDevice.F32`) | done: every upload converted (both drivers), contractions at HIGHEST precision (`ftcompile`); uploads Float32 only, compiles and runs (no exactness tests by design) |
| fused kernels (planned option, below), tiling, multi-GPU, full-Europe memory plan | missing |

**Fused kernels (planned option, not built).** XLA materializes the intermediates of a round
(points × columns of every site, the sorted jump lists) in device memory, and the restructuring
(§3) only shrinks them. Reactant can embed hand-written kernels: KernelAbstractions and CUDA.jl
kernels run inside traced programs, and its `raise = true` pass turns them into HLO for the other
backends. A per-round kernel (one thread block per site: gather, terms, the site's line in
registers or shared memory, the draw, the scatter) would therefore fit into the same program; the
sites of a round are disjoint by construction (footprint rounds), so no synchronisation between
blocks is needed. On the test path, step 2 would compare the raised kernel on the CPU backend with
the array reference, to round-off rather than bitwise (the summation order changes). The cost is a
second implementation of the term builders, kept equal to the array code by that test.

**Debugging compile time.** Put every compile under a time limit (`timeout --signal=KILL`;
SIGTERM does not stop a Julia process inside the MLIR passes). Then:
- *Where the time goes:* `Reactant.Profiler.@timed_compile f(args...)` (the options of
  `@compile`) returns the program and the times of tracing, MLIR passes and XLA compile; plain
  `@time` does not separate them. The first trace in a process is mostly Julia compilation of
  the traced code (about 140 s for a template family at 40 nodes, independent of the sizes); a
  second trace of the same program takes seconds. For the replica driver at 40 nodes daily
  (4 chains × 8 replicas, the fast families; the six programs) the first compiles take 297 s on
  the CPU backend and 321 s on an A40, of which tracing is 264–270 s, MLIR passes 20 s and XLA
  3 s (CPU) or 17 s (GPU, with autotuning); compiled again in the same process they take 29 s
  and 40 s (tracing 2.5 s). The host side of the start (data, weather model, start state, first
  steps) carries another ~160 s of Julia compilation.
- *Unrolling:* `@code_hlo optimize = false f(args...)` prints the raw module. Its op count should
  not grow with T or the number of sites; a program with traced loops has `stablehlo.while`.
  Plain Julia `for`/`if` over traced data is unrolled or takes the trace-time branch; `@trace for`
  takes only integer or float ranges, both branches of `@trace if` must have the same types.
  Reactant also takes `all(f, v)` and `any(f, v)` over a `Vector` of traced arrays as traced
  reductions (a `TracedRNumber{Bool}` in an `if`): use a plain loop (`allnothing`, `stk`).
- *Constants:* untracked arrays and scalars become compile-time constants. Index tables go in as
  `Reactant.to_rarray` arguments (the device tables are), scalars with `track_numbers = true`;
  the compile option `max_constant_threshold` errors on a large embedded constant. Grep the
  printout for large `dense<` constants and the sizes of gathers and scatters.
- *Which pass:* compile with `optimize = :none` to see whether the passes are the cost; the
  private options `disable_slice_to_batch_passes`, `disable_scatter_gather_optimization_passes`,
  `disable_loop_raising_passes`, `disable_licm_optimization_passes`, `excluded_passes = […]` and
  `inline` narrow it down (diagnosis only, not for production).
- *Dumps:* `Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true` with `DUMP_MLIR_DIR[]`,
  `JULIA_DEBUG=Reactant`, `XLA_FLAGS=--xla_dump_to=<dir>`.
- *Kernels:* a KernelAbstractions `@kernel` launched inside the compiled function (CUDA.jl
  loaded, also on the CPU) and `raise = true` lower it to HLO for the CPU backend; not every kernel
  is raisable.

`device/scripts/compile_probe.jl` does the first two for one family, with a site count and a
coarser year (`setup40(; levels = [(10, h), (40, h)])`, T = 8760/h), so a size dependence shows
between two values of T. `device/scripts/compile_split.jl` splits every compile of a short
driver run (each `ftcompile`) into tracing, MLIR and XLA, runs the driver twice in one process
(the second run has the Julia side warm) and, given a second configuration, shows how much of
the Julia compilation one shape serves for another.

**Precompile workload.** The Julia side of a run's start (Reactant's tracing of the programs and
the host setup) can live in a package image; XLA's compilation cannot (Reactant keeps only GPU
kernels and autotuning results, roadmap §5). The extension `ESMDeviceWorkload`
(`device/ext/`, triggered by PrecompileTools, which Reactant loads, so it is always present)
runs `replica_device_setup` on `hpc/configs/device_smoke.toml` on the CPU backend while it
precompiles, once per variant listed in `ESM_DEVICE_WORKLOAD` (`fast`: `FAMILIES_FAST`; `all`:
every family; `f32`: the Float32 build); unset, it is empty. Tracing depends on neither the
backend nor, beyond a few seconds, the shapes, so the 2 × 2-replica setup serves every run of a
variant. With it, the start of a 4 × 8-replica run on an A40 takes 110 s instead of 501 s
(tracing 16 s instead of 270 s; ledger E31); it costs about 10 minutes of precompilation per
variant and about 500 MB of image per worktree, so it is set for GPU campaigns only
([hpc.md](hpc.md) §3). It is an extension and not part of ESMDevice because the setup fills
ESMDevice's module caches (`PROFILES`, `DSHAPES`, the `*_SOURCE` refs), which ESMDevice's own
image would then keep with the workload model's data. The workload executes no program
(Reactant 0.2.304 fails to execute one while precompiling), so the host code of the steps
(~40 s) is compiled at run time.

**Reactant constraints met so far.** A varargs `cat(xs...)` of traced arrays is inferred by
Reactant's interpreter at a cost about quadratic in the operand count (minutes at a few hundred
operands; the first `:slong` compile at T = 1460 ran for more than 40 minutes at 15 GB): stack
with `catn` (one `Ops.concatenate` of a vector) or a broadcast, and keep per-slot results stacked
(`SlotChanges`). `all(f, v)` and `any(f, v)` over a `Vector` of traced arrays are traced
reductions: use plain loops. Inside `@trace for`, every captured scalar becomes
traced, so structs captured by a loop are type-parametric in their scalars and static flags
are passed as `Val`; a traced loop writes its results back into the traced arrays it carries
(`set_mlir_data!`), so a value kept from before a later loop (the state after one family of a
multi-family program) must be copied first (`copy`) or it comes back as the final one; a traced
loop index used for indexing needs `@allowscalar`; traced
ranges (`v[q:q]`) fail on Reactant 0.2.304; `abs(a*b)` of two distinct block arguments is
miscompiled to `a*b` (use `max(x,-x)`); FMA contraction makes exact zeros of padded sites
inexact.

**Throughput** (development GPU, an RTX 3050 Ti laptop part with slow FP64; details and
estimates in [performance.md](performance.md) §7): about
$4.8\cdot10^5$ line moves per second at 40 nodes × 6 h with 4 chains against
$1.8\cdot10^5$ for the CPU plain kernel on 8 threads; $4.0\cdot10^5$ at 256 nodes daily with
one chain against $8.6\cdot10^4$. Four chains at 256 nodes exceed its 4 GB.

**The CPU backend** (Reactant's CPU build, the production path on CPU nodes, [hpc.md](hpc.md) §5) runs
the same programs at a small fraction of the GPU's speed: at 40 nodes × 24 h, 4 chains × 9 rows, every
family, one operation sweep (4 programs) costs about 260 s on 4 cores and the repair pass 62 s, against
about 1.9 s for a whole step on an H100; the host parts of a step (weather, gate, Langevin step, host
checkpoint) take about 6 s. XLA keeps only a few cores busy (2–3.4 of 4 locally; about 10 of 48 and
12 of 75 cores in 7-day runs at 76 and 256 nodes): the sweep is a long sequence of small gathers,
sorts and scatters, latency-bound rather than compute-bound. The plain array form is slower still
(169 s per sweep for 6 rows on one thread, allocation-bound) and not a production path. Ledger E46.
