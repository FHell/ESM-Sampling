# Move families

This directory describes every move family of the sampler, grouped by what the moves do. Each
family is an exact line move ([../sampler.md](../sampler.md) §3) along a direction whose
selection depends only on the capacities $k$, the weather $x$, the network and tables that are
frozen between adaptation updates, which is why it leaves the target invariant
([../sampler.md](../sampler.md) §5). Each document gives, per family, the direction, the
selection rule, the compensation and Jacobian, the cost of one move, where it helps, its
family name and whether the device port has it.

| document | families | role |
|---|---|---|
| [coordinates.md](coordinates.md) | `atom`, `unit`, `potential`; commitment atoms | single coordinates: the irreducible core of the move set |
| [pairs.md](pairs.md) | `pair`, `xpair`, `gpair`, `rupair`, `gnear`, `gcell`, `gloop`, `xloc`, `xlocc`, `spair` | injection-balanced shifts between two units, at one node, across nodes, or across two steps |
| [cells.md](cells.md) | `cell`, `cellpair` | coarse spatial directions embedded at the fine level (multigrid atoms) |
| [transport.md](transport.md) | `tpot`, `tmode`, `tline`, `tcut`, `tmode0`, `tline0`, and `tpotL`, `tmodeL`, `tlineL`, `tcutL` | transport in space with share-preserving, learned or no compensation |
| [storage.md](storage.md) | `tsoc`, `tsocL`, storage plateau and shape moves, `slong`, `slevel`, `traj`, `upair`, `sxpair`, `sxlong` | transport in time: states of charge over one instant, a dyadic block, any cyclic interval, or the whole trajectory (a level shift, or a draw of the whole cycle with the node's follower); and between two storage units across nodes with the flows re-routed |
| [learned.md](learned.md) | `amode`, `amode0`, `amodeL`, `acut`, `acutL`, learned storage and dispatch shapes | directions learned from the chain's own fluctuations |
| [capacity.md](capacity.md) | `kscale`, `kpeak`, `kop`; level-0 carrier scaling and capacity slice updates | capacities |
| [weather.md](weather.md) | regime FFBS, weather coordinate moves, joint $z_0$ blocks, weather shear; the prior-reversible weather process of the replica sampler (pCN, regime windows) | weather |

How to add a family, with its tests and its device port: [adding_a_move.md](adding_a_move.md).

## Scaling rule

One sweep of every family costs at most $O(TN\log(TN))$ in the time steps $T$ times the nodes $N$
(per chain): a cost per move bounded independently of $N$ and $T$ up to logarithmic factors, and
$O(TN)$ moves per sweep; a dense move ($O(N)$ per move) only at $O(T)$ moves per sweep (CLAUDE.md,
design rules; the user, 2026-11-07). Each family's document states its cost per sweep.
A family at $O(N^2T\log(NT))$ is not ruled out if its measured coefficient is good at the target
sizes ($N$, $T$ up to about 10 000, typically $T>N$; CLAUDE.md), memory included; it keeps its
"Status: deviation" note with the coefficient. The
nested bases are within it: the Haar atoms and the cell levels touch $O(N\log N)$ nodes per
step over all their coordinates, the dyadic storage blocks $O(T\log T)$ steps per unit.

> **Status: deviation** (the classification of [../../move_scaling.md](../../move_scaling.md),
> experiment E33). **Outside the rule:** only CPU forms, none of which runs on the device: the
> dense transport families `xpair`, `tmode`, `tline`, `tmode0`, `tline0`, `amode*`, `tmodeL`,
> `tlineL` (0.12–1.2·NT moves of O(N) per sweep: O(TN²)) and the fine-level weather coordinate
> moves (retired in favour of the pCN process). **Within the rule's letter, with a per-move
> cost that grows with a size that grows with N or T:** none on the device since the two former
> items were redesigned. The long-range storage families `:slong`, `:slongL`, `:slevel`, `:sxlong`,
> `:sxlongn` draw in their first-exit region (a site holds its two end steps and the two ends of
> the region from masked reductions over its instants), and the aggregate blocks
> `:sblkg{L}u{U}`, `:sblkgL{L}u{U}` run on the cells of the partition tree in size buckets at a
> budget of about twice the one-unit blocks per sweep, the widest bucket (a class's whole network)
> at O(T) sites per sweep ([storage.md](storage.md)). The trajectory move `:traj` is within the rule for a fixed pool size K
> (O(T N K²) per sweep); keeping its window at finer steps needs K ∝ 1/Δt or the hierarchy of block
> instants ([storage.md](storage.md), status note). **Within, by design one dense move
> per step:** `:tdir*`, `:xpair`, `:tcutw`, `:cell1`, `:cellpair1` (large sites, memory). The
> growth factors measured in H5 (40 × 6 h against 256 × daily) mix these with count effects: the
> odd T = 365 gives three time classes, one of a single step; H5's `tdir`/`tdir0` rows timed null
> directions (cap 16: no flow basis or learned modes at plan time); `tpot`'s 1.8× per move is
> not in its site (entries +7 %) and is not explained yet. **A mixing deficit, not a cost:** the
> local sparse families `:tcut`, `:xloc`, `:xlocc`, `:sxpair` run 8 sites per step by default,
> O(T) per sweep, where the rule allows O(TN) (the CPU's rates are about 300 times higher at
> 4000 nodes). The count is now a setting (`sparse_pack`, [../config.md](../config.md): a number or a
> fraction of N; above 8 the packer opens further rounds); whether a larger count becomes the default
> is decided after campaign H22 (E39, 256 nodes: count 8 against N/4). Redesigns and priorities:
> [../roadmap.md](../roadmap.md) §6.

## Where each family runs

| family | CPU kernel (`fine_kernel`) | device |
|---|---|---|
| atoms of every field | all | finest coordinates: `:gen`, `:uc`, `:soc`, `:link`; coarse atoms missing |
| `unit` | all | as `:gen` |
| `potential` | all | `:theta` |
| `pair` | all | `:pair` |
| `xpair`, `xloc`, `xlocc` | all | `:xpair`, `:xloc`, `:xlocc` (re-routing templates, generator units) |
| `spair` | all (SoC form) | `:spair` |
| `cell`, `cellpair` | all | `:cell{q}`, `:cellpair{q}` (level-bucketed cell templates) |
| `tpot`, `tmode`, `tline`, `tcut`, `tmode0`, `tline0`, `tsoc` | flow, adaptive | `:tpot`, `:tsoc` (no requirement tracking); `tmode`, `tline` as `:tdir` and `tmode0`, `tline0` as `:tdir0` (dense angle directions drawn on the host); `tcut` as `:tcut`, `:tcutw` (Haar atoms) |
| `tpotL`, `tmodeL`, `tlineL`, `tcutL`, `tsocL` | adaptive | `:tpotL`, `:tsocL`; `tmodeL`, `tlineL` as `:tdirL`; coefficients learned on the host (`run_device(…; adapt=true)`); `tcutL` as `:tcutL`, `:tcutLw` |
| storage plateau and shape | all | `:sblk{L}`, `:sblkL{L}` (one unit), `:sblkg{L}u{U}`, `:sblkgL{L}u{U}` (cell–class groups on every level of the partition tree, bucket width U; the CPU: countries only) |
| `slong`, `slevel` | all, with `storage_long > 0` (SoC form, complete level) | `:slong`, `:slongL` (L ≥ 2), `:slevel`; in the first-exit region |
| `traj` | none (device only) | `:traj` with `storage_traj = true` (off by default): the whole cycle of a long storage unit with its node's follower, embedded HMM on lattice pools; O(T N K²) per sweep |
| `upair` | none (device only) | array form only (`device/src/upair.jl`), not scheduled or compiled |
| `gpair`, `rupair` | none (device only) | array form only (`device/src/gpair.jl`), not scheduled or compiled |
| `gcell` | none (device only) | array form only (`device/src/gcell.jl`), not scheduled or compiled |
| `gnear` | none (device only) | array form only (`device/src/gnear.jl`), not scheduled or compiled |
| `gloop` | none (device only) | array form only (`device/src/gloop.jl`), not scheduled or compiled |
| `sxpair` | all, with `storage_xpair > 0` (SoC form, complete level) | `:sxpair` (cross-node), `:sxpairn` (same node); no requirement tracking |
| `sxlong` | all, in the long-range storage sweep with `storage_xlong > 0` | `:sxlong`, `:sxlongn`; no requirement tracking; in the first-exit region |
| `amode`, `amode0`, `amodeL` | adaptive | as `:tdir`, `:tdir0`, `:tdirL` (modes learned on the host) |
| `acut`, `acutL` | adaptive | atoms of the learned pieces in `:tcut…` |
| learned storage shapes | adaptive | profile columns of `:sblk{L}` per season class, learned on the host |
| learned dispatch shapes | adaptive | `:dshp{L}` |
| `kscale`, `kpeak` | all, at the complete level | Metropolis forms, renewables included (`kren`); the learned `kpeak` variant missing |
| `kop` | all, at the complete level, with `kop = true` | not planned: the capacity moves are replaced by a Langevin step on the sampled scores (its device form comes later; [../../worklog.md](../../worklog.md)) |
| fine-level weather moves | all, with `fine_weather > 0` | not planned: the weather moves to a prior-reversible pCN process on the host ([../../worklog.md](../../worklog.md)) |
| replica weather process (pCN, regime windows; not a line move) | replica sampler (`sampler = "replicas"`) | missing |
| joint $z_0$ blocks | all, with `fine_weather > 0` and `fine_weather_blocks > 0` | not planned (as above) |
| level-0 moves (weather slice and shear, FFBS, capacity slice, carrier scaling) | level-0 warmup chain | not ported (host side) |

The device driver schedules every family the model admits with `families = :all`
(`device_families`); the default is the plain families. The dense angle families have sites only
with the host adaptation (`adapt = true`), which draws their directions, and the dispatch shapes
are scheduled only with it (it learns them). The driver sets the host sources of the sparse angle,
aggregate block and storage-pair families and redraws their sites between device calls
([../device.md](../device.md) §3, §6).

## Common vocabulary

- **Injection scale** $\kappa$ of a unit: injection per unit utilization, $Ak$ for a
  generator, $-k$ for storage charging, $+k$ for discharging (`κunit`). Moves skip units with
  $|\kappa| < \kappa_{\min} = 1$ MW.
- **Requirement** $Q$ at a node: residual plus the clamped output of its dispatchable units,
  the demand those units face.
- **Compensation rules**: none, additive, unit, share-preserving pro-rata (with Jacobian),
  learned linear ([../sampler.md](../sampler.md) §5.2).
- **Rates** are the relative weights of the random moves in a step; every step also gets every
  basis atom once per sweep ([../sampler.md](../sampler.md) §4.2).
