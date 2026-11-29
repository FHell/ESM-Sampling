# Operation mixing on a ladder of T and N: the instrument (E34) and campaign H15

> Development note of experiment E34 ([experiments.md](experiments.md)), 2026-11-18: the
> instrument that measures how the operation's mixing at fixed (k, x) scales with the time steps T
> and the nodes N, built by the implementation subagent on login01 for the main session (the
> question: [system/roadmap.md](system/roadmap.md) "Current focus", item 1), and the campaign H15
> that runs it on the ladder. The cost side of the question is [move_scaling.md](move_scaling.md);
> its check C1 (plan counts) is §5 here. Numbers marked "estimate" are not measurements.

## 0. What is measured

At fixed capacities k and weather x, the operation (dispatch, states of charge, angles, links) is a
target of its own; its mixing under the device's operation families is what every capacity step
consumes (the scores). The instrument runs the operation sweeps of a device program from two
far-apart starts and records, per sweep, observables ordered by scale: dyadic blocks in time ×
the levels of the partition's Haar basis in space, per field. Per (field, time scale, space level)
it reports the integrated autocorrelation time τ in sweeps, the lag-1 decorrelation, the sweep at
which the two starts meet, and the stationary spread; across runs, the exponent of the slowest τ
against T and against N. A τ that the run cannot resolve is reported as unresolved (a lower
bound), never as a number to fit.

## 1. Protocol (`device/scripts/opmix_device.jl`)

- **Kernel.** The plan's families (`FAMILIES=all`: `device_families` without host adaptation, 35
  families at every rung of the ladder at H15's commit, 60 at 40 × 24 h since the tree aggregates
  (H17) — the plain, compensated, block, aggregate, cell, sparse, long-storage and storage-pair
  families; `:tdir*` and `:dshp*` have no source without the adaptation, and `:tcut`, `:tcutw` have
  sites only with the transport modes of `basis = "flow"` (`host_sources`; the ladder's configs use
  `basis = "haar"`, campaign H18 adds them), so `plan` drops them; `FAMILIES=fast`:
  `FAMILIES_FAST`, 7 families), run by
  `run_sweeps_g` exactly as in the drivers. No capacity or weather moves, no host adaptation: the
  kernel is fixed during a run. The random sites of the sparse, aggregate, storage-pair, long-storage,
  `:spair` and cell families are redrawn every `REDRAW_EVERY` = 10 sweeps (the drivers redraw at
  every host checkpoint, `device_sweeps` = 10), each redraw computed on a host thread during the
  device calls before it; the kernel is then a fixed mixture over the draws.
- **Chains.** One batch of `nchains` = 4: chains 1–2 from start A, 3–4 from start B, the same k and x
  in all four, independent device streams (Reactant's RNG draws a uniform per chain and site).
- **Weather** (`opmix_problem`, `scripts/mixing/opmix_problem.jl`). The historical year
  `weather_year` (2013 in H15) of the data file at every rung (`historical_weather_state`: the model
  coordinates of that year's training data at the run's finest level). A rung of step h sees that
  year's hourly series aggregated to h, so every rung of a T ladder sees the same physical year:
  the daily means of a finer rung's net load are the daily rung's net load to round-off (measured:
  max 3.3·10⁻¹⁵ relative at 6 h, 3.8·10⁻¹⁵ at 1 h; the renewable availabilities to 6·10⁻¹⁶), and a
  finer rung adds the intra-day detail of the same year, nothing else. The set-up's own random draw
  would not do this: its regime path and z0 are drawn from the weather model fitted for the run's
  level set (the transition matrices of the 24 h and 6 h fits differ by up to 0.06, the scales by up
  to 29), so with the same seed the level-1 anomalies differed by 0.61 rms (against an rms of 0.99)
  and the daily means of the 6 h draw differed from the daily draw by 3 % (load), 12 % (solar),
  27 % (offwind) and 36 % (onwind) on average. (The first version of this note used the set-up draw;
  checked and replaced on the review, 2026-11-18.)
- **Capacities** (`opmix_reference`). "heuristic" or "lp", H10's two kinds, at the network's
  *reference level* (the first spatially complete level: the daily level in every ladder config)
  and the same historical year aggregated to it: "heuristic" is `heuristic_start` at that weather
  (proxy renewables, gas at the nodal peak load, batteries at 5 % of it, no H₂), "lp" the
  zero-temperature LP at that weather (`solve_lp_cached`, cached under a key of the data, the
  reference level, the year and the cost and model keys; stage 1 of H15,
  `scripts/mixing/opmix_lp.jl`, fills the shared cache). The run's own `setup` takes `init =
  "heuristic"` (no LP at the fine levels) and its capacities are replaced: the same k at every T of
  one network (tested). The 40-node, 2013 LP solved locally: objective 9.7555·10¹⁰ €/a, capex
  7.9219·10¹⁰ €/a (H10's LP was at the set-up draw, not this one).
- **Base dispatch.** The reference solution's dispatch (0.98 × the solution + 0.02 × the interior
  centre, as `setup`) refined in time: utilizations, angles and links constant within a reference
  step, states of charge interpolated linearly (cyclic), so the reference powers are kept — and a
  finer rung's base has no intra-day cycle. For "heuristic" that is the interior centre
  (utilizations and states of charge ½, angles 0), for "lp" the LP's daily dispatch.
- **Record** (§3) after every device call of `A_EVERY` sweeps (default 1): the state downloaded, the
  residual cache rebuilt on the device (as the drivers at their checkpoints), the observables
  computed on the host from the plain arrays (`cost_parts`, `cap_score`: the ground truth). The
  record is written in segments at every snapshot.
- **Preemption.** As the other device runs through `hpc/run.sh`: the stop file is checked after
  every call; a snapshot (its own layout: the node arrays of every chain and the counters, data.md
  §7) is written every `checkpoint_minutes` and at the stop file, which then ends the run with exit
  75. A resumed run rebuilds the problem, the starts and the plan from the config (the plan from the
  *starts*, so the slope-jump caps — probed from the initial sites — are those of the first attempt),
  replaces the node arrays from the snapshot and rebuilds the residual cache. Restored: the states,
  the sweep counter, the record, the timing and guard totals. Not restored: Reactant's stream and
  the redraw stream (re-seeded from seed and restart count, as the drivers), the pending redraw,
  the records after the last snapshot (recomputed). Segments written after the snapshot (a crash
  between the two writes) are removed.
- **Cost.** Device seconds per sweep (the operation program, the rebuild and the download sync),
  host seconds per record, the compile time, `stages.csv`; with `FAMTIME=1` every family compiled
  and timed alone after the run (`family_cost.csv`, as `profile_families.jl` without the profiler).
  The guard counts per family (root guard, slope-jump cap) and the cap rate per line move are in
  the summary: a cap rate of more than a per cent means the kernel measured is not the intended one.

## 2. The two starts (`make_starts!`)

The coordinates expected to be slow are the seasonal pattern of the long storage and the regional
dispatch shares with the long-range flows that carry them. Both starts differ from the base only
there, as mirror images, so their distance is in exactly those coordinates; everything else (the
fast coordinates) starts from the same base. Deterministic (no random numbers), at every shape,
without an LP at that shape.

- **Seasonal storage.** For every unit with at least `storage_long_hours` = 24 h (hydro, PHS ≥ 24 h,
  H₂; the units of `:slong`): e(τ) = ½ ± a cos(2π(τ − ½)/T − π/4), A full in mid-February and empty
  in mid-August, B the reverse. The phase π/4 gives the halves and the quarters of the year nonzero
  contrasts (a plain cosine has none at the first bisection). The amplitude
  a = min(0.45, ½ · TΔt/(2πh)) keeps the charging power of the swing within half the rating; a unit
  that cannot charge (ηin ≤ 0: reservoir hydro) rises only with its inflow, so ½ × inflow instead
  of ½. At 40 nodes: H₂ and the long PHS 0.45; the 16 hydro reservoirs (805–105 263 h) 0.002–0.26.
  The battery keeps the base. The swing is the largest one the units can follow at their rating:
  for a reservoir of 10⁵ h the seasonal swing is physically a few per mille of its energy.
- **Regional redispatch and flows.** The first country contrast of the node basis (`tilt_sign`:
  the Haar vector that splits the network's countries into two halves along the Fiedler order of
  their quotient graph) splits the nodes into "+" and "−". In every step and AC component, start A
  raises the dispatchable units of the "+" half by a common fraction of their headroom and lowers
  those of the "−" half by the same power (B the reverse), X = 0.8 · min(headroom raised, output
  lowered); the angles take Δθ = L⁺Δp (L the susceptance Laplacian of the component), so the flows
  carry the change and the nodal residuals stay those of the base. Per step the change is scaled
  down so that no line exceeds max(0.9 × rating, its base loading). Commitment is raised to cover
  the output where a unit is committable (none in the ladder's model).
- **Validity** (40 nodes daily, heuristic, 2013): both starts have finite cost and no box penalty;
  they inherit the base's imbalance (the interior centre is far from equilibrium in the fast
  coordinates): operation cost 6.47·10¹¹ (A) and 6.31·10¹¹ € (B), shed 1.67·10⁸ and 1.64·10⁸ MWh,
  dump 8.23·10⁸ and 8.20·10⁸ MWh, penalty 0. The redispatch is 44 GW per step on average; the line
  limits scale it down in every step (mean scale 0.90). The seasonal swing is not compensated: its
  storage power changes the nodal residuals (by up to 1.4 GW at a node); the test checks that the
  redispatch leaves the residual of the base with the starts' states of charge unchanged.
- **With the LP capacities** (2013 weather): the daily base is the LP dispatch (shed 9.0·10⁶ MWh,
  dump 1.5·10⁸ MWh, operation cost 4.7·10¹⁰ €). At a finer step the same daily dispatch, flat within
  the day, meets the intra-day cycle of load and solar of the same year: at 6 h shed 4.0·10⁸ MWh and
  dump 5.4·10⁸ MWh (operation cost 1.23·10¹² €), the shed in the night and evening steps (141 and
  159 TWh in the first and fourth 6 h step of the day against 59 and 42 TWh at midday) and the dump at
  midday (225 and 161 TWh against 84 and 69); at 1 h shed 4.6·10⁸ MWh, 26–29 TWh per hour of the day
  from 18 h to 3 h against 7.4 TWh at 14 h, dump 66 TWh at 11 h against 7.7 at 17 h. With the storage
  held at its daily values the 6 h shed is 4.4·10⁸ MWh: the linear interpolation of the states of
  charge is not the cause; the missing intra-day cycle of the dispatch is. The fast families take
  this out within the first sweeps (the meeting and drift rules see it as transient). The LP's flows
  sit near their limits, so the line limits scale the redispatch of the starts to 0.36 on average
  (3.0 GW per step against 44 GW with the heuristic capacities; 40 × 6 h, the starts' operation cost
  1.26·10¹² and 1.25·10¹² €, shed 4.1·10⁸ MWh each, penalty 0):
  the two LP starts are far apart in the seasonal storage, less so in the regional shares.
- **What they do not cover.** The battery and the intra-day storage pattern, the links, and spatial
  patterns other than the first country contrast start equal in A and B; their mixing is still
  measured (τ, 1 − ρ₁), but their meeting sweep is trivially early.

## 3. Observables

- **Fields** (node values T × support): the stored energy (MWh) of every storage class (battery, H₂,
  PHS, hydro); the generation (MW) of every dispatchable class (nuclear, ror, gas: the classes with a
  utilization field); the nodal export over the AC lines (MW, Σ_e D_ne b(θ_a − θ_b): what the flows
  transport); the shed and dump (MW, from the residual). 10 fields at every rung.
- **Time scales.** The Haar basis of the path of T steps by balanced bisection, the bisection of
  `haar_basis` with singleton cells (`PathHaar`): the annual mean, then per depth d the contrasts of
  the two halves of every block of depth d (first half ⌊n/2⌋ steps). It is orthonormal and complete
  for any T — T not a power of two is handled by uneven halves, never by padding. Depth d has
  block lengths ≈ T/2^(d+1) steps, i.e. the same length in hours at every T (8760/2^(d+1) h):
  depth 0 the half-years, 1 the quarters, …, 8 the days (at T = 365 the deepest, with blocks of 1–2
  days), 13 the hours (T = 8760). The coefficients are computed by prefix sums, O(T) per column.
- **Space levels.** Per field the model's own basis of its support, `haar_basis(E.parts, support;
  edges)` (equal to the field bases of the model, tested): the field total ("net"), the contrasts
  between countries in their balanced binary tree ("c0" the first split, "c1", …), the contrasts
  between nodes inside a country ("n0", …). The depth of a vector is the number of vectors of its
  partition level whose support strictly contains its own. At 40 nodes c0–c4 and n0–n3; at 256
  nodes n0–n6.
- **Scale classes and the stored subsample.** Two-way coefficients C = U_tᵀ X U_s per field and
  chain. A class is (field, time depth, space level), with n = (time vectors at that depth) × (space
  vectors at that level) coefficients. Stored per sweep (tier A): per class the mean square of all
  its n coefficients (the power, a complete aggregate) and its first subsample coefficient; every
  `B_EVERY` sweeps (tier B, default sweeps/2000): the subsample, all coefficients of a class with at
  most 16, else 16 drawn by MersenneTwister(seed · 1 000 003 + 7919 field + 97(depth + 2) + level
  index) — fixed by the configuration. The coarse classes are thus stored whole, the fine ones as a
  fixed seeded sample. Float32.
- **Scalars** per sweep: operation cost and its parts (generation, storage, shed and dump in MWh,
  box penalty, CO₂), the capacity score summed over the units of every k field (`cap_score` at the
  state: what the capacity step consumes), the residual cache drift.
- **Per-unit capacity scores** (tier A, every record; from campaign H22 on; records made before lack them). The capacity
  step's drift is −β_k ∂K/∂k + r s̄ with r = β_k/β_v and s the unit's sampled score (`cap_score`: the quantity the
  Langevin step averages); per unit u of a k field x_u = r s_u / f_u, f_u = β_k ∂K/∂k_u its capex force (0 for a unit with
  no force): the difference of the drift between two states in units of the capex force, the units of the lag probe's
  gap and its tolerance (|gap| < 0.1, [system/sampler.md](system/sampler.md) §11.4), as `score_gap.jl` computes them
  (`unit_scores`: r D/f; checked equal on a state in `test_opmix.jl`). Per k field, on the nodes that hold a unit of it
  (`unit_map`), x is projected on the field's Haar basis of the partition (`score_bases`: net, country contrasts c*,
  node contrasts n*; all coefficients, at 256 nodes about 1 000–1 500 in all fields): `score` (coefficients × chains ×
  records, Float32) with `score_knames`, `score_field`, `score_level`, `score_nodes` in `meta.h5`. At a stationary,
  well-mixed state the starts' means of every coefficient agree; a coefficient whose difference stays above the
  tolerance is a regional or per-unit mode the Langevin step would still see.
- **Sizes** (4 chains): 890 classes at 40 × 24 h, 1068 at 6 h, 1157 at 3 h, 1335 at 1 h, 1040 at 76
  nodes, 1180 at 256 nodes; a tier-A record 29–43 kB, a tier-B record 166–280 kB. A 40-node daily run of 40 000
  sweeps: 1.2 GB tier A + 0.3 GB tier B; an hourly run of 8000 sweeps about 0.9 GB (estimate).
  Host time of a record with 4 threads on login01: 0.09 s (40 × 24 h), 0.33 s (6 h), 0.46 s (3 h),
  0.94 s (1 h), 0.10 s (76 nodes), 0.37 s (256 nodes).

## 4. Estimators and their limits (`scripts/mixing/scale_lib.jl`)

- **τ_int**: Sokal's automatic window (c = 5) on the autocovariance pooled over the four chains
  around their common mean (FFT, radix 2), in sweeps (records × lag). The common mean makes chains
  that have not met keep ρ(t) high. **Unresolved** when the window does not close before n/3 lags,
  when the starts have not met, when the analysed segment is shorter than 50 τ, or when the segment
  drifts (below). Checked on seeded
  AR(1) series (4 chains × 2·10⁵): τ = 3.02 and 18.1 against 3 and 19 (within 7 %), 1 − ρ₁ within
  0.01; a random walk comes out unresolved.
- **1 − ρ₁**: from tier A, at the tier-A lag (1 sweep, or `A_EVERY`); how much one sweep moves a
  coefficient relative to its stationary spread.
- **Meeting sweep**: blocks of max(5, n/100) records; a block agrees when the two starts' means
  differ by at most the within-start spread (the pooled sd of the values of each start in the
  block); the meeting block is the first agreeing block from which ≥ 90 % of the blocks agree, and
  "not met" when that tail is shorter than 10 % of the run. On a synthetic pair with an offset
  D e^{−t/λ} (D = 40 sd, λ = 300) it meets near λ ln(D/s) ≈ 1100, a constant offset of 3 sd never
  meets, equal starts meet in the first block.
- **Segment and sd**: the records after max(meeting, n/10) (the second half when not met); the
  stationary sd is the pooled sd there.
- **Drift** (`drifting`, part of `unresolved`): d = mean of the last third − mean of the first third
  of the segment, all chains pooled, against its standard error with the estimated τ (records),
  SE = σ √(6τ/(C m)) (each third holds C m/(3τ) effective samples; the two thirds taken as
  independent), σ² the pooled variance; drifting when |d| > 3 SE. It catches what the meeting rule
  cannot: in a coordinate where A and B start equal, the starts meet at once and then drift together
  through the transient of the common base (the operation cost starts at 4.8·10¹¹ € against about
  5·10¹⁰ € after the transient). Checked: four chains with one common linear trend of 0.3 sd over
  2·10⁴ records plus AR(1) noise (τ = 3) meet at once, close the window (τ = 3.2) and are long enough
  (m ≫ 50 τ), but give z = −10.6 and come out drifting; the same noise without the trend gives
  z = 0.29.
- **Per class** (`summary_scales.csv`): the worst τ over the tier-B subsample, its median, the
  number unresolved and the number drifting, the smallest and median 1 − ρ₁ (tier A), the latest meeting sweep and the
  number not met, the median sd; the same statistics of the class power.
- **Gap readout** (`summary_gaps.csv`; `gap_blocks`, `gap_summary`, `write_gaps`): how far apart
  the two starts still are, and how fast the gap closes, for coordinates that have not met (where
  τ is not reported). The records are cut into 10 equal blocks; per tier-B coefficient and block the
  gap |m_A − m_B| of the starts' means, the within-start spread s (as the meeting rule) and gap/s;
  the e-folding of the gap in sweeps, −1/slope of a least-squares fit of log gap on the block-centre
  sweep over blocks 2–10 (the first holds the start's own transient), NaN ("no decay") when gap/s < 1
  in block 2, or when the slope is not negative at two standard errors (a constant offset; a gap that
  does not decay within the run). Per class over its unmet coefficients (meeting rule as above; over
  all of them when every one met): per block the median and maximum of gap/s, the median of
  gap(block 10)/gap(block 1) and the median of the finite e-foldings with their number; the same
  pooled per field and space kind (net, country, node) over the seasonal classes (time depths −1…2),
  and per global scalar on tier A. Checked on seeded pairs (offset D e^{−t/λ} on AR(1) noise: λ within
  20 %; a constant offset: no decay; equal starts: gap/s < 1 in every block). On H15's 40 × 24 h record
  (`opmix_scales.jl gaps`, 2 s from the tier-B record): stored_hydro, net, seasonal: 8 of 8
  coefficients unmet, median gap/s 3.9, 12.1, 18.4, 10.9, 11.6, 14.7, 10.2, 9.3, 7.4, 9.4 in blocks
  1–10, gap(10)/gap(1) 0.63, e-folding 1.0·10⁵ sweeps (7 finite); gen_gas, net: 7 of 8, 3.1, 13.8,
  11.8, 7.0, 7.8, 7.0, 7.5, 6.9, 7.8, 7.7, 0.54, 6.3·10⁴ (6); export, country: 69 of 72, gap/s
  2.1–2.5 throughout, 0.63, 3.8·10⁴ (17); gen_gas, country: 59 of 72 unmet by the meeting rule but
  gap/s 0.4–0.75 after block 1 (slow within each start, no persistent offset), no finite e-folding.
  The e-foldings are longer than the run (4·10⁴ sweeps): extrapolations from a decay of 0.5–0.6 over
  the run, to be read as "of the order of 10⁵ sweeps", not as resolved times.
- **Ladder** (`opmix_scales.jl ladder`): per ladder (T ladder at fixed N, capacities and family set;
  N ladder at fixed T) and scale key — every (field, depth, level) present at every rung, and per
  field the slowest class, the slowest per depth and per space kind — the least-squares slope of
  log τ on log T (log N) over the resolved rungs, with its standard error; τ also in device seconds
  (τ × device seconds per sweep). Unresolved rungs are listed as lower bounds and stay out of the fit.
- **Limits.** The subsample can miss the slowest coefficient of a fine class (the class power
  covers all of them, as one nonlinear statistic). τ_int of linear coefficients misses modes that
  are slow only in nonlinear functionals (a variance, a wall occupancy) except through the power.
  The meeting rule depends on the block length and the 1-sd threshold; with the stationary spread
  of a fine coefficient large against the starts' difference, the starts "meet" at once. A class
  whose sd is 0 in both starts (a unit with k = 0, shed at equilibrium) has τ NaN. τ of a run that
  has not met is not reported as a number. The sd is pooled over chains and so includes the
  between-chain spread of an unmet coordinate.

## 5. Plan counts (check C1 of move_scaling.md §4.2)

`device/scripts/plan_counts.jl` on plain arrays (no compile), `families = :all` without adaptation
(so no `:tdir*`, `:dshp*`: their sources come from the host adaptation; no `:tcut*`: their atoms
come from the flow basis's transport modes, and the configs use `basis = "haar"`), heuristic
capacities, the starts of §2, 4 chains, 256 MB budget, the GPU's jump-form choice. Full tables:
`campaigns/H15/plan_counts/plan_counts_<config>.csv`, made by
`FAMILIES=all nice -n 19 julia --project=device -t 4 device/scripts/plan_counts.jl <out dir> campaigns/H15/t40_24h.toml …`.

Shapes: 40 nodes (79 lines, 8 links, 70 dispatchable and 117 storage units), 76 nodes (130 lines,
27 links, 141 and 243 units, 27 countries), 256 nodes (480 lines, 4 links, 390 and 632 units).
`gmax` = 3 at every shape (nuclear, ror and gas at some nodes; the note's table §0 says 2 — ror has a
utilization field), `family_degree` 7 (40, 76) and 8 (256), `block_umax` 14 (40, 76) and 83 (256),
cells per level [1, 10, 40], [1, 27, 76], [1, 10, 256] with largest cells [N, 14, 1] and
[256, 83, 1], distance-2 colours 9 (40, 76) and 10 (256), time classes [182, 182, 1] at T = 365 and
two even classes otherwise. Plan time (host, login01, 4 threads, after the first): 62 s (40 × 24 h),
120 s (12 h), 184 s (6 h), 281 s (3 h), 625 s (1 h; 12.7 GB resident in the session), 130 s (76), 387 s (256): every
shape of the ladder builds on the login node, the hourly one in about 10 minutes (each hourly run
builds it again at its start).

Moves per chain and sweep over T·N, slope-jump cap and entries per site (before the cap) of the
families that carry the scaling questions:

| family | 40 × 24 h | 40 × 6 h | 40 × 3 h | 40 × 1 h | 76 × 24 h | 256 × 24 h | prediction (note §4.2) | verdict |
|---|---|---|---|---|---|---|---|---|
| `gen0`, `soc`, `tsoc`, `spair0` (moves/TN) | 1.75, 2.93, 2.93, 2.93 | same | same | same | –, 3.20, 3.20, – | –, 2.47, 2.47, – | sites ∝ NT | holds (∝ units per node) |
| `tpot` moves/TN; cap; entries | 0.975; 141; 181 | 0.975; 141; 181 | 0.975; 141; 181 | 0.975; 141; 181 | 0.961; 156; 181 | 1.000; 151; 204 | entries +7 % from 40 to 256 | cap +7 %, entries +13 % |
| `xpair` entries | 1369 | 1369 | 1369 | 1369 | 2593 | 9737 | ∝ N | 7.1× for 6.4× N |
| `cell1` entries | 321 | 321 | 321 | 321 | 609 | 2049 | ∝ N | 6.4× |
| `sblkg2` / `sblkg32` entries | 1513 / 16 633 | same | same | same | same | 8965 / 98 605 | ∝ U_max (14 → 83) | 5.9× |
| `slong` cap; entries; cap/T | 2185; 7696; 6.0 | 8658; 30 691; 5.9 | 17 445; 61 351; 6.0 | 51 907; 183 991; 5.9 | 2230; 7696; 6.1 | 2299; 7696; 6.3 | ≈ 5.7 T | holds (raw entries 21 T) |
| `slong` sites per sweep | 1888 | 1888 | 1888 | 1888 | 4448 | 10 944 | 32 S_long | holds |
| `sxlong` cap; entries | 4087; 22 715 | 17 449; 86 225 | 33 436; 170 905 | 105 388; 509 625 | 4636; 22 715 | 4915; 22 843 | ∝ T | holds |
| `xloc` moves per sweep | 978 (2.7 T) | 3972 (2.7 T) | 7925 (2.7 T) | 23 684 (2.7 T) | 1586 (4.3 T) | 2273 (6.2 T) | 3–8 T, independent of N | ∝ T; grows slowly with N within `sparse_pack` |
| `sxpair` moves per sweep | 326 | 1314 | 2646 | 7886 | 668 | 817 | ≤ 8 T | 0.9–2.2 T |

Rounds per sweep: the plain and compensated families 3–12 at 40 × 24 h and up to 24–28 at 3 h
(`tsoc`, `sblk2`, `sblkg2/4` split by the 256 MB budget), `tpot` 27 (365, odd T), 18 (730, 1460),
26 (2920), 60 (8760), 40 (256 nodes), `slong` 96 at every shape (32 plateaus × 3 storage slots per
node), not split up to 3 h at 40 nodes (40 sites per round) and split at 1 h into 128 rounds of 20
sites (2.9·10⁵ elements per site); at 1 h `sxlongn` 28 rounds of 5 sites (1.6·10⁶ elements per site),
`tsoc` 64, `sblk2` and `sblkg2` 76 rounds. The record at 1 h: 1335 classes, a tier-A record 43 kB, a
tier-B record 280 kB, 0.94 s of host time per record with 4 threads. The predictions of the note's §4.2 C1 hold;
`tpot`'s entries grow 13 % from 40 to 256 nodes (the note: +7 %, its cap), so its measured 1.8× per
move between H5's shapes stays unexplained by the site size, as the note says.

## 6. Smoke tests (local, login01)

The arrays and compiled smokes below ran before the review's changes (the weather was then the
set-up draw, `unresolved` did not include the drift); after them, `test_opmix.jl` A, B and C (the
driver on arrays, stopped by the stop file and resumed, in fresh processes) were run again (§4, and
the commit of the change). The plan counts of §5 were made with the set-up draw too: the counts and
entries do not depend on the weather, the slope-jump caps (probed from the start state) may move a
little.

- **Arrays** (`COMPILE=0`, 40 × 24 h, heuristic): fast families 7.1 s per sweep, every family
  275 s per sweep (the array form is the reference, not fast); a run of 8 sweeps resumed to 12 from
  its final snapshot continued the record in a second segment. Operation cost after 3 sweeps of
  every family: A 1.05·10¹¹, B 5.7·10¹⁰ €; after 12 fast sweeps A 9.6·10¹⁰, B 5.7·10¹⁰ (the two
  starts' redispatch costs differ: the "+" half's gas is the dearer to raise).
- **Compiled** (Reactant CPU backend, fast families, through `hpc/run.sh` in script mode from a
  local campaign directory with a worktree at the final commit 7bed7f2,
  `campaigns/H15/smoke_cpu.toml`, 120 sweeps): set-up 111 s, compile 156 s (operation sweeps) + 55 s
  (rebuild); the stop file at sweep 26 gave the snapshot, exit 75 and the run status `checkpointed`;
  the second attempt resumed at sweep 26 (restart 1), finished the 120 sweeps (0.74 s device and
  0.42 s host per sweep; 5·10⁻⁵ s in all spent waiting for a redraw; the XLA CPU backend used about
  8 cores) and wrote the summaries (`finished`, archived without the snapshot). The device's
  residual rebuild and the host's `cost_parts` of the same downloaded states agree to 1.0·10⁻¹⁴
  (relative, operation cost): the compiled cost evaluation equals the array form. 120 sweeps
  resolve nothing: every class and scalar is flagged unresolved, as it must be. A and B have not
  met in the operation cost (6.96·10¹⁰ against 4.84·10¹⁰ €) nor in the seasonal storage and
  regional gas classes; the classes in which the starts are equal by construction (the annual mean
  of the country contrast of stored energy) "meet" at once. The analysis re-run from the archived
  record in the root project (`opmix_scales.jl run`) reproduces the driver's table exactly.
- **Not done locally**: a compiled run of every family (its program is the one the replica driver
  compiled and ran on the H100 in H14 lines 1 and 3, `run_sweeps_g` over `device_families`; on the
  CPU backend it compiles for 30–60 minutes, H5); a GPU run (login01's A40 was busy).

## 7. Campaign H15

**Gate: the GPU smoke** (`campaigns/H15/list_smoke.txt`, two lines: 40 × 24 h every family with
`FAMTIME=1`, 300 sweeps; 40 × 1 h every family, 30 sweeps; `sbatch --time=02:00:00 --array=1-2
hpc/jobs/gpu_array.sbatch H15 campaigns/H15/list_smoke.txt`). It measures what the estimates below
assume: `device_s_per_sweep`, `compile_s`, `plan_s`, `redraw_s_per_call`,
`host_download_s_per_record`, `host_observe_s_per_record`, `peak_host_memory_GB`,
`family_s_per_sweep` (summary_opmix.toml) and the GPU memory (`gpu_mem.csv`). The sweep counts of
`list.txt` and `list_lp.txt` are re-set from it before the main arrays go in. Stage 1 (the 2013
reference LP into the shared cache): `sbatch --time=02:00:00 hpc/jobs/build.sbatch H15
campaigns/H15/t40_24h.toml script scripts/mixing/opmix_lp.jl`.

Configurations `campaigns/H15/t40_{24,12,6,3,1}h.toml`, `n76_24h.toml`, `n256_24h.toml` (the model
keys of `configs/chains40.toml`), lines in `list.txt` (14: every family and the fast families,
heuristic capacities, on both ladders) and `list_lp.txt` (5: every family, LP capacities, T ladder);
`campaign.toml` holds the question, the design, the predictions and how each would be falsified,
and the commands. Per-line estimates (H100, 4 chains; estimates from H5's per-family costs scaled
∝ T, and the host times of §3 at 16 threads taken as half the 4-thread times):

| line | sweeps | device s/sweep | host s/record | estimate |
|---|---|---|---|---|
| all, 40 × 24 h | 40 000 | 0.5 | 0.05 | 6 h |
| all, 40 × 12 h | 40 000 | 1.0 | 0.1 | 12 h |
| all, 40 × 6 h | 30 000 | 1.9 (H5: 1.89) | 0.17 | 17 h |
| all, 40 × 3 h | 20 000 | 3.8 | 0.25 | 23 h |
| all, 40 × 1 h | 8 000 | 11.5 | 0.7 | 27 h |
| all, 76 × 24 h | 40 000 | 0.9 | 0.05 | 11 h |
| all, 256 × 24 h | 20 000 | 3.2 (H5: 3.18) | 0.2 | 19 h |
| fast (A_EVERY = 4), 40 × 24 h … 1 h | 160 000, 160 000, 120 000, 80 000, 32 000 | 0.008–0.15 | as above, per 4 sweeps | 1–3 h each |
| fast, 76 and 256 × 24 h | 160 000, 80 000 | 0.012, 0.035 | 0.05, 0.2 | 1, 2 h |
| all, LP capacities, the five T rungs | as the heuristic lines | | | 85 h together |

About 210 GPU-hours; `--time=3-00:00:00` per task. What the campaign shows: per rung and class the
relaxation of the present families (resolved or a lower bound), the exponents in T and N of the
slowest seasonal, long-range and dispatch-share classes, the meeting sweeps of the two starts, and
the cost per sweep and per family at every rung (`family_cost.csv`); the comparison of every
family against the fast ones in GPU seconds. Expected outcome (estimate, from the note's §3): the
daily rungs resolve, the seasonal storage classes stop resolving at 6 h or below (lower bounds
16–600× the daily τ), the long-range classes grow with N.

**Outcome** (collected 2026-11-28; campaigns.md, row H15): the expectation was wrong at its first
step. The daily rungs do not resolve either: after 40 000 sweeps at 40 nodes the starts have not
met in most seasonal classes of hydro, PHS, gas and export, and the same holds at every other rung
that finished. The ladder's exponents are therefore fits to the classes that happen to resolve
(battery, shed, some fine classes), not to the slow ones; `opmix_scales.jl ladder` should be read
through its unresolved counts. Two things the instrument lacked for the next round: a relaxation
estimate for unmet classes (built 2026-11-28: the gap readout of §4, `summary_gaps.csv`), and
the ladder's refusal to mix the smoke runs with the main runs of the same shape (still missing: pass
the main run directories explicitly). The measured costs: device 0.52 s per sweep at 40 × 24 h, 0.89 (12 h), 4.31
(3 h), 1.09 (76 nodes), 3.19 (256 nodes); the per-family timing at the end takes 34–35 minutes.

## 8. Not verified

- The fast-family lines (`A_EVERY=4`) never ran: the driver requires `REDRAW_EVERY` to be a
  multiple of `A_EVERY`, and the list lines did not set `REDRAW_EVERY` (default 10).
- A resume of this driver from a snapshot on the GPU: first done for H15 lines 3 and 5 on
  2026-11-28 (result in campaigns.md when they finish).
- The LP-capacity lines at 3 h and 1 h (held).

## 9. Campaign H18 (E35): the Haar angle atoms

H15 and H17 ran with `basis = "haar"`, so `host_sources` had no transport modes and `plan` dropped
`:tcut`, `:tcutw` (§1). H18 (`campaigns/H18/campaign.toml`: question, design, verdict rules, commands)
runs the daily 40-node line twice at the present code, 40 000 sweeps each: arm A `basis = "haar"`,
arm B `basis = "flow"` (the transport modes of the proxy PCA, K = 4 at 40 nodes; built in each run's
setup in under 3 s, no cache entry). Checked on plain arrays (login01, 2026-11-28):
- **Same problem.** The device model, the index, the four chains' states after `make_starts!` (the
  weather, the capacities, both starts: op 6.4689042793·10¹¹ and 6.3064467981·10¹¹ €), the cell
  info, the proxy classes, the cell–class groups, the observable spec (890 classes, tier A 890,
  tier B 10 372) and β are equal between the arms to 10⁻¹⁰ relative. The flow basis also changes
  the angle basis of the coarse level [10, 24] (4 modes instead of 9 Haar country contrasts), which
  the device run does not use.
- **Move set.** Arm A 60 families (as H17), arm B 62: `:tcut` 3 rounds of at most 235 sites, 461
  moves per chain and sweep; `:tcutw` 3 rounds of at most 108 sites, 213 moves. The atoms take their
  sites from the plan's site stream, so the draws of the families after them (`xloc`, `xlocc`,
  `xpair`, `sxpair`, `sxpairn`, `sxlongn`: moves per sweep within 2 %; the `sxlong` cap 606 → 586)
  and every redraw differ; arm A planned with the next site seed moves the same quantities by as
  much (xloc 1010 → 979, the sxlong cap 606 → 688, 33 other caps by 1–8 %).
- **Smoke** (`COMPILE=0`, every family, 10 sweeps, `B_EVERY=1`): both arms through the summaries
  (`summary_gaps.csv` included), a snapshot, a redraw; arm B stopped by the stop file after sweep 1
  (exit 75) and resumed to 10, with the per-family timing (on arrays `:tcut` 1.4 s and `:tcutw`
  1.7 s per sweep of 140 s for all 62; no root or cap guard hits). Plan 361–381 s and setup 490–513 s
  in a fresh process on login01 (4 threads).

## 10. Campaign H22 (E39): the count of the local sparse moves at 256 nodes

H22 (`campaigns/H22/campaign.toml`: question, design, verdict rules, commands) asks whether the count of the local sparse
families, 8 sites per step whatever N, is what holds the regional mode at 256 nodes × 24 h. Two arms of H15's
instrument, `basis = "flow"`, every family, 20 000 sweeps: `sparse_pack` = 8 and N/4 = 64 (`Config.sparse_pack`,
[system/config.md](system/config.md); above 8 the packer opens further rounds per time class,
[system/device.md](system/device.md) §3). Instrument changes for it:
- **The score table** `summary_scores.csv` (`scale_lib.jl` `write_scores`, `score_coef_stats`; [system/data.md](system/data.md)).
  Per k field and space level (`kind = class`) and per net and country coefficient (`kind = coef`): the two starts' means
  over the analysed segment (records after max(meeting, n/10); the second half when not met), their difference D in drift
  units and its standard error se = σ √(2τ / (C/2 · m)) with σ and τ (records) of the pooled within-chain series (each
  chain around its own mean: the sampling noise, not a gap between the starts; m the records of the segment, C/2 chains
  per start), z = D/se; per class the largest |D| and |z| over its coefficients, `below_tol` (max |D| < 0.1) and
  `below_3se` (max |z| < 3), `tol_sweep` (the centre of the first of 10 blocks from which the gap of every coefficient
  of the class stays below 0.1; −1 never), the largest block gap per block, and the columns of `summary_gaps.csv`
  (meeting, e-folding, gap over within-start spread per block). A record without scores is analysed as before and gets no table.
- **Same problem apart from the count** (checked on plain arrays, login01, 2026-11-29; `campaigns/H22/`): the device model, its
  index, the device state of the four chains after `make_starts!`, both starts' costs, the observable spec (classes, tiers A and B, the
  score bases), β_v and β_k are equal between the arms, and the two configs differ in `sparse_pack` and `out`.
  The default count reproduces, bit for bit, the tables and redraws of the plan made before the setting existed.
