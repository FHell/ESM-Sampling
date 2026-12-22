# The sampler

This document describes how the ensemble of [ensemble.md](ensemble.md) is sampled: the
fine-level transition as a mixture of exact line moves, the exact sampler of a line
conditional, why each move leaves the target invariant, the compensation rules, adaptation,
the capacity and weather moves, multi-chain runs with their convergence diagnostics, and the
system's sampler, the replica–Langevin sampler (§11), whose operation sweeps are the sweeps of
§4. §1–§10 describe the chains driver (`sampler = "chains"`), whose learned bias (§7.1) and
joint capacity moves (§6) are retired as part of the target ([ensemble.md](ensemble.md) §4.6)
and remain until their code is removed. The individual move families are in
[moves/README.md](moves/README.md); the code structure in
[architecture.md](architecture.md); the GPU version in [device.md](device.md).

## 1. Structure of a run

The chains driver (`run_chains`; the replica driver: §11.1):

1. **Setup** (`setup`): read the data, build the energy model, fit or load the weather model,
   draw an initial weather year, and build a start state at the finest level, either from the
   reference LP at the first spatially complete level (`init = "lp"`, small models) or from a
   heuristic (`init = "heuristic"`: renewables at a proxy share of their potential, gas at the
   nodal peak load, batteries at 5 % of it, interior dispatch).
2. **Level-0 warmup** (only at $\alpha = 1$): a chain on the coarsest level learns the bias
   $\hat b$ from its scores, which is then lifted to the finest level (§7.1).
3. **Finest-level chains**: `mlda_warmup` sweeps of warmup, in which the adaptive modes,
   the online bias and the optional CO₂ price adapt, then `nsamples` production sweeps with
   the bias and the CO₂ price frozen. `nchains` chains in the CPU driver (`run`, §9), many
   chains as a batch on the device ([device.md](device.md)).
4. **Outputs**: traces of monitored quantities, sampled prices, the learned quantities,
   diagnostics and the bias post-correction ([data.md](data.md)).

The finest level is spatially complete, and the coarser levels enter the fine chain only
through the move set: coarse spatial and temporal directions are moves of the fine state.

## 2. The fine-level transition

One transition (`fine_local_step`) of a finest-level state is the composition of

- an **operation sweep** with capacities and weather fixed (§4),
- a pass of **capacity moves**, `kscale` then `kpeak`, one move per investable unit, then with
  `kop = true` the `kop` moves (§6),

in random order (probability 1/2 each), followed by a **weather sweep** if
`fine_weather > 0` (§7). The operation sweep is one of three kernels (`fine_kernel`):

| `fine_kernel` | operation sweep | families |
|---|---|---|
| `"local"` | `local_sweep!` | atoms and the plain local families, then with probability 1/2 the storage multiscale sweep, then the long-range storage sweep |
| `"flow"` (the `"auto"` choice with `basis = "flow"`) | `flow_sweep!` | plain plus transport families, then (SoC form) with probability 1/2 the storage multiscale sweep, then the long-range storage sweep |
| `"adaptive"` | `adaptive_sweep!` | plain, transport and learned families, storage multiscale, long-range storage, learned temporal shapes; then observation and adaptation |

Each component leaves the target invariant, so their composition does.

## 3. Exact line moves

### 3.1 The line conditional

Every move is a one-dimensional curve through the current state, $s(t)$ with $s(0)$ the
current state, and $t$ is drawn from the target restricted to the curve:
$$
p(t)\ \propto\ \exp\!\big(-\beta_v\,\Delta C(t) - q(t)\big)\,J_{\rm curve}(t),
$$
with $\Delta C(t) = C(s(t)) - C(s(0))$, $q(t)$ the change of the weather prior (weather
moves only, a quadratic $\tfrac12\kappa t^2 + bt$), and $J_{\rm curve}$ the Jacobian of the
curve's parametrization (compensated moves only). For capacity moves $\beta_k\Delta K$, the
bias change and the measure term are part of the exponent.

Every cost term is convex and piecewise linear in its arguments, and the arguments are
piecewise linear in $t$, so $\Delta C(t)$ is piecewise linear and $e^{-\beta_v\Delta C}$ is
piecewise exponential. No step width is involved: the same sampler serves a single-unit
move and a network-wide cell move, whose natural scales differ by orders of magnitude.

### 3.2 Breakpoints

- **Primary breakpoints** are known from the prepared move before any evaluation: the clamp
  points of every moved node value (0 and 1, $-1$ for links, the merit-order kink of two
  vintages, zero flow of a lossy link), the knots of every moved line flow ($\pm U_j s_e$
  of the loss and overload interpolants, and $f = 0$ with losses), the kink $t^\ast=-Q/g$ of
  every share-preserving compensation together with the clamp points on both sides of it,
  and the data-map kinks of moved weather values.
- **Secondary breakpoints** are the zeros of the secondary quantities: the storage dynamics
  quantities (the charge/discharge switch $d = 0$ and the power limits) and the
  unit-commitment wall arguments, which are linear between consecutive primary breakpoints, and
  the balance residuals of the touched nodes (cell sums at coarse levels), which are linear
  only between consecutive kinks of the storage injections: a storage term's injection kinks
  at the zeros of its own dynamics quantities and bends the residual it feeds inside a primary
  segment. Within a primary segment the walk therefore first places the zeros of the storage
  quantities (exact by linear interpolation), then interpolates the zeros of the residuals on
  the pieces between them, where every secondary quantity is linear (`walk!`,
  `storage_mask!`, `piece_roots!`).

### 3.3 The walk

`sample_line!` walks outward from $t = 0$ in both directions over the primary breakpoints in
order (short lists sorted, long ones popped from a heap), evaluating $\Delta C$ at each and
inserting the secondary zeros in between. A walk stops when the potential exceeds its
running minimum by `maxnats` = 40, so the neglected mass is below $e^{-40}$. Beyond the last
breakpoint it steps outward with a step length derived from a probe of the outgoing slope;
a line that does not rise within 80 such steps is improper and the move returns $t = 0$.
Then the segment masses $\log\int e^{-g s}ds$ are computed stably (`logseg`), a segment is
chosen by inversion, and $t$ is drawn inside it from the truncated exponential
(`trexp_offset`). With a Gaussian prior on the line (weather moves) each segment is a
truncated Gaussian (`sample_segments_gauss`, exact `trnorm`).

**Requirement-tracking compensation.** With line losses or lossy links the requirement that
a share-preserving compensation follows is itself piecewise linear in $t$, so the kinks are
not known in advance and a kink of one secondary quantity bends others. For these moves the
walk proceeds event by event: at the current point a probe step gives the one-sided slopes
of all secondary quantities, which are extrapolated up to the earliest root; the root is
corrected by the secant through the current point and the extrapolated one (the probe slope
carries the round-off of a difference over a step of $10^{-7}$ of the segment), evaluated, and
becomes the new current point (`walk!`, the `nonlin` branch).

> **Status: deviation.** The secant is exact only if the event's quantity is linear between
> the current point and the extrapolated one; where it, or a quantity it depends on, bends at
> the root, the point lands about $10^{-7}$ of the segment off the kink, and the potential is up
> to about $10^{-5}$ nats off its linear interpolation there (weather moves with many events,
> `test/test_moves.jl`; [testing.md](testing.md) §5). Repeating the secant from the new point
> made it worse on other lines (up to 9e-4 nats; not analysed).

### 3.4 The Jacobian step

For curves whose parametrization has a non-constant Jacobian (share-preserving
compensation, §5), $t$ is first drawn from the piecewise-exponential conditional without the
Jacobian, then accepted with probability $\min(1, J_{\rm curve}(t)/J_{\rm curve}(0))$; on
rejection $t = 0$. This is an independence Metropolis step on the line with the exact
conditional as proposal, so it leaves the line target with the Jacobian invariant.

## 4. Operation sweeps

### 4.1 One sweep

`local_sweep!` updates the operation with $(k,x)$ fixed. For every step $\tau$ the move list
contains every basis atom of every operation field at $\tau$ plus `local_extra`$\cdot N$
random moves (default $4N$), each drawn from the family list with fixed probabilities; the
list is shuffled and each move is drawn exactly along its line. In the state-of-charge form
a move at $\tau$ is a linked two-step move over $\tau-1$ and $\tau$, because a state of
charge enters the storage terms of both steps.

Steps are updated in parallel by parity class (odd and even steps, three classes when $T$ is
odd): a move at $\tau$ reads and writes only steps $\tau-1$ and $\tau$, so moves at steps of
one class are conditionally independent. The classes run in random order, every step has its
own random stream seeded from the chain's generator, and per-thread workspaces (`MoveWS`)
hold only scratch.

### 4.2 Move families and rates

The family list and its rates depend on the kernel (§2):

| kernel | families (rate) |
|---|---|
| plain | `unit` 0.3, `pair` 0.25, `xpair` 0.03, `xlocc` 0.08, `xloc` 0.04, `potential` 0.1, `cellpair` 0.1, `cell` 0.1, and `spair` 0.3 in the SoC form; `sxpair` at `storage_xpair` (0.1) on top, in every kernel |
| flow | plain, plus `tpot` 0.1, `tmode` 0.05, `tcut` 0.15, `tline` 0.05, `tmode0` 0.05, `tline0` 0.05, `tsoc` 0.1 (SoC form) |
| adaptive | flow, plus `amode` 0.03, `acut` 0.1, `amode0` 0.03 and the learned-compensation variants `tmodeL` 0.03, `tcutL` 0.1, `tlineL` 0.05, `tpotL` 0.05, `amodeL` 0.02, `acutL` 0.08, `tsocL` 0.05 |

The number of random moves is scaled so that the plain families keep their absolute rates;
`sxpair` is added on top of each list with the number scaled again, so that it leaves every other
rate unchanged.
A new family is added by the checklist in [moves/adding_a_move.md](moves/adding_a_move.md).
All three kernels add the **storage multiscale sweep** (`storage_ms_sweep!`,
probability 1/2 per sweep: plateau and shape moves over dyadic blocks), the **long-range
storage sweep** (`storage_long_sweep!`, probability `storage_long` per sweep: `slong` plateaus
over any cyclic interval and the level move `slevel`, per storage unit, cells in parallel; then
the interval storage pairs `sxlong` in rounds of disjoint footprints;
[moves/storage.md](moves/storage.md)) and, in the adaptive kernel, the **learned temporal
shapes** (`adaptive_block_sweep!`). Blocks of one length are updated in parallel by parity of
the block index.

### 4.3 Locality

Every cost term of a step is local: a unit term, a line term, a balance term per node. A move
is a sparse direction given both as node-value entries and as coefficient changes; its cost
change is evaluated in time proportional to its size from the caches of `LocalCost` (node
values, residuals, line flows, cell sums), and its commit updates coefficients and caches
together. For the plain model, the terms touched by a move are recorded at $t = 0$ and
reused for every evaluation of the walk (`eval_cached!`); moves with the model-completion
terms (losses, soft limits, lossy links, vintages, commitment, weather entries) use the plain
evaluation. Measured costs per move are in [performance.md](performance.md).

## 5. Invariance and compensation

### 5.1 Why each move is invariant

A line draw is a Gibbs update along a curve, valid when the curve and its parametrization are
the same from every point on it. Three constructions guarantee this:

1. **Fixed directions.** The direction depends only on quantities that the move does not
   change: the capacities and the weather (fixed during an operation sweep), the network,
   fixed family probabilities, and tables that are frozen between adaptation updates (modes,
   shapes, response coefficients, flow frames computed from $(x,k)$). Selection rules such
   as "skip if the unit's injection scale $|\kappa| = |A k| < \kappa_{\min}$" also depend on
   $(k,x)$ only.
2. **Coordinate lines of a reparametrization.** The share-preserving compensation (§5.2)
   uses the current dispatch, but only through quantities that stay constant along the
   curve. The curve is a coordinate line in coordinates $(\sigma, e, t, \dots)$, and the
   Jacobian of that coordinate change enters through §3.4.
3. **Group moves.** The capacity moves act by a one-parameter group on the state and draw
   the group parameter from the generalized Gibbs conditional, which carries the group's
   Jacobian (Liu and Sabatti, 2000).

Within a step the moves run in a random order drawn independently of the state, and the
number and families of the random moves are drawn independently of the state, so a sweep is
a composition and mixture of invariant updates.

### 5.2 Compensation rules

A transport move (an angle, a transport mode, a state of charge in time) changes the
requirement at the nodes it touches. What the other units do is the compensation rule:

- **None.** The residuals absorb the change: the move exports from surplus into shortage.
  Plain angle moves (`potential`) and the families with suffix `0`.
- **Additive.** A coarse move adds the same change to every unit of a cell or block, and the
  finer structure is kept as an offset (`cell`, Haar atoms, storage plateaus).
- **Unit.** A named unit at the node takes the change (`spair`; the device's UNIT rule).
- **Share-preserving pro-rata** (`prorata!`). At node $n$ and step $\tau$, let $S_n$ be the
  dispatchable generators with $|\kappa_i|\ge\kappa_{\min}$, $p_i = \kappa_i\omega_i$ their
  unclamped outputs, $P = \sum p_i$, and $Q = r_{n,\tau} + \sum\kappa_i\,\mathrm{cl}(\omega_i)$
  the requirement they face, which changes by exactly $g\,t$ along the move. The move keeps
  the shares $\sigma_i = p_i/P$ and the excess $e = P - Q_+$ fixed and sets
  $$P(t) = (Q + g t)_+ + e,\qquad p_i(t) = \sigma_i P(t).$$
  At deficit nodes ($Q>0$) the dispatch follows the requirement and the residual stays; once
  the node is in surplus the dispatch stays at $e$ and the change goes into the residual.
  The entries are kinked at $t^\ast = -Q/g$, a primary breakpoint. $(\sigma, e)\leftrightarrow p$
  is a bijection at fixed $Q$, so the curve is a coordinate line, with Jacobian
  $$J_{\rm curve}(t) = \prod_{n}\Big|\frac{P_n(t)}{P_n(0)}\Big|^{|S_n|-1}.$$
  With losses or lossy links $Q(t)$ is the actual requirement along the move
  (requirement-tracking variant, §3.3), and the Jacobian is evaluated from the move at the
  drawn $t$. Without them $Q$ must change by exactly $g\,t$; for storage moves, whose actual
  injection is bent by efficiencies, power limits and the box, $Q$ carries the nominal
  injection of the moved units (`soc_qadj`, [moves/storage.md](moves/storage.md)).
- **Learned linear** (`compensate_learned!`, families with suffix `L`). Unit $i$ at node $n$
  changes its output by $\beta_{n,c,i}\,g$ and the residual takes $(1-\sum_i\beta_{n,c,i})g$,
  with coefficients learned by regressing each unit's output on the node requirement over the
  chain's own states, separately for the proxy classes $c$ (deficit or surplus, from the
  flow frames at $(x,k)$). The coefficients are fixed between updates and independent of $v$,
  so the direction is constant along the line and no Jacobian enters. They capture merit
  order (one unit taking most of a change), which pro-rata cannot.

## 6. Capacity moves

> **Status: deviation.** As moves of a joint density these belong to the chains driver; the
> replica sampler moves the capacities by its Langevin step (§11.2) and uses only the maps of
> `kscale` (fixed output) and `kop` (fixed utilization, pro-rata following).

At the complete level, one `kscale` and one `kpeak` move per investable unit, in random
order (`kscale_sweep!`, `kpeak_sweep!`; [moves/capacity.md](moves/capacity.md)):

- **`kscale`**: the scaling group $(k,\omega)\mapsto(e^u k, \omega\,c(k)/c(e^uk))$ of one
  unit ($c$ the clamp to the capacity box; $(e^uk, e^{-u}\omega)$ inside it), which keeps its
  dispatch fixed, also for a raw capacity above its box; $u$ from the generalized Gibbs
  conditional with factor $e^{u}(c(k)/c(e^uk))^{n}$ by slice sampling.
- **`kpeak`**: $k\to k+\delta$ for a dispatchable unit together with its dispatch on the
  node's peak steps (top 5 % of the proxy requirement, the output there changes by
  $A(c(k+\delta)-c(k))$), the residual or the other units absorbing the change; $\delta$ from
  the generalized Gibbs conditional with $(c(k)/c(k+\delta))^{T}$ by slice sampling.

- **`kop`** (`kop_sweep!`, with `kop = true`): $k\to e^u k$ for one renewable or storage unit,
  or for all units of such a carrier with a common $u$, at fixed utilizations, so that the
  unit's operation scales with its capacity; the dispatchable generators at its node follow
  share-preservingly (the pro-rata rule of §5.2 at every step), with the group Jacobian and
  the pro-rata Jacobian in the line density; $u$ by slice sampling. One move per unit and one
  per carrier per pass.

All include capex, the bias change and the measure term. At $\alpha = 1$ a capacity is held
within about $1/(\beta_v c)$ of its peak dispatch, so moves of $k$ at fixed dispatch move it
little; `kpeak` moves capacity and peak dispatch together. A renewable capacity at fixed
dispatch is held by its node balance to a few MW; `kop` moves it with the dispatchable
generation of its node following.

**Incremental bias.** The bias is evaluated at the finest level, so a capacity proposal changes
$\hat g$ and $\bar{\mathbb E}\hat g$ at every step and sample step. A per-state cache
(`BiasCache`, built once per fine step and shared by the capacity and weather moves, since the
operation sweep changes neither $k$ nor $x$) holds the features $D_t$, $R_t$, $u_{1,t}$ and the
table values $F_1$, $F_2$ per step for the chain's weather and per sample step, the firm
capacity, the raw and clamped node capacities, the clamped coefficients of $\hat h$ and the
three sums. A proposal of one unit (`bias_delta_k`) changes $R_t$ by $A_{i,t}\Delta$ at every
step for a non-gas generator (steps with $A_{i,t}=0$ are skipped), the firm capacity for gas and
storage, and the clamped coefficients of its node for $\hat h$; the commit updates the cache and
recomputes the sums from the per-step values. The measure term of `kpeak` is the unit's term
of $\log J$ alone. A `kop` carrier move changes several units at once; its bias change is the
sum of the unit changes applied in sequence to a copy of the cache (exact, since each unit
change is evaluated from the updated cache), and the commit applies the same sequence to the
cache itself. The global `evaluate!` equals the incremental sums to round-off.

## 7. Weather and bias

### 7.1 Learning the bias

> **Status: deviation.** The learned bias is retired as part of the target
> ([ensemble.md](ensemble.md) §4.6); this section describes the code that remains for the chains
> driver at $\alpha = 1$. The replica sampler does not use it.

- **Level-0 warmup** (`run_level0!` with `learn = true`, `warmup0` iterations). A chain on
  level 0 with the level-0 kernel: in random order, a local operation sweep, slice updates of
  the level-0 weather coordinates at fixed operation (five colour classes of steps), the
  weather move with pro-rata shear, slice updates of the level-0 capacity coefficients, FFBS of
  the regimes, and the carrier scaling move ([moves/weather.md](moves/weather.md),
  [moves/capacity.md](moves/capacity.md)). The bias is evaluated at level 0 ($\ell_b = 0$;
  the per-step part of $\hat g$ enters the step terms of the slice updates). From iteration
  `bias_start` its scores enter the bias regression every iteration, with a refit every
  `bias_every` iterations. With `init = "lp"` the zero-temperature scores of the reference LP
  (its duals) enter first as pseudo-observations of weight `bias_warmstart`. An optional
  reflective descent of the operation (`descent_iters`) precedes the warmup.
- **Lift** (`lift_bias!`, both drivers, [../archive/learned_bias.md](../archive/learned_bias.md) §4.4). Before the finest
  chains start, the bias is lifted to their level: $\theta$ and $\bar D$ kept, $a$ and $c$
  prolongated (new detail coefficients zero), the regression sums reset, the sample steps of
  $\bar{\mathbb E}$ redrawn at the finest level from a stream of their own (seed + 4243), so
  that both drivers get the same ones.
- **Online refits** (`bias_online`, default on). In the finest chains the scores
  $s_x = -\beta_v\nabla C$ in the weather state coordinates of the finest level ($z_0$ and all
  detail coordinates) and $s_k = -\beta_v\partial_k C + \partial_k\log J$ on all capacity
  coordinates of the level enter the regression every `bias_online_every` steps during the
  finest-level warmup. The coefficients are refitted (monotone QP) only when the observation
  count reaches $2^j\ge$ `bias_online_min` (default 16): the sums are reset at the lift, and a
  refit from a few cold-start states would replace the lifted level-0 fit by an extrapolation of
  them, so the lifted fit stays until enough fine data exist. Both drivers pool the scores of
  all chains and freeze the bias at the end of the warmup, so production samples one fixed
  target. After a refit every chain's state is re-evaluated.
- **Trust region** (`bias_trust` $=\tau$, default 1; 0 turns it off). A refit replaces the
  coefficients $(\theta, a, c)$ by the convex combination $(1-\lambda)$ old $+\ \lambda$ new with
  the largest $\lambda\le1$ for which the change of $\hat b$ minus its mean over the
  last 32 observed states stays below $\tau\max(S, n_k)$, $S$ the spread (max − min) of the old
  $\hat b$ over those states and $n_k$ the number of capacity coordinates (a floor for an unfitted
  bias). $\hat g$, $\bar{\mathbb E}\hat g$ and $\log J$ are linear in the coefficients and
  $\hat h$ nearly so, so $\lambda$ is the bound over the deviation of the full step, halved until
  it holds (`trust_step!`). A convex combination of two fits satisfies the linear constraints of
  the monotone fit. The bias stays a fixed function between refits and is frozen after the
  warmup. With $\tau = 1$ a refit can at most double the spread of $\hat b$ over the recent
  states; a full refit from a few states far from equilibrium would change it by 10 to 50 times
  that, and with the wide capacity move `kop` such a step lets a capacity run away (gas to tens
  of TW in a test run).
- **Post-correction** (`bias_post`, default on). Every production sample records what is
  needed to evaluate $\hat b$ and to refit it at the finest level, not the raw weather: the
  features $u_{1,t}$ per step, the clamped node capacities and clamped capacity coefficients,
  the bias in use, and the sufficient statistics of its scores (its contribution to the normal
  equations). After the run, $\tilde b$ is refitted from the warmup's sums plus the production
  statistics and every sample gets the self-normalized weight
  $w_i\propto\exp(\hat b_{\rm used}(x_i,k_i)-\tilde b(x_i,k_i))$. The weight ESS measures how
  far the bias in use was from the final one; weighted quantities and weather diagnostics
  are written next to the unweighted ones. Weights cannot repair regions the chain did not
  visit.

> **Status: open.** With the confined $\hat h$, the exact measure term, $\theta_{u_2}\le0$, the
> refit floor and the trust region, short $\alpha = 1$ runs of `complete40` (2 chains, 400
> level-0 iterations, 16 + 10 fine sweeps) stay bounded: the level-0 chain no longer blows up
> after its refits, capacities, costs and storage settle, and the frozen $\hat b$ does not drift
> in production. With `kop` one chain's gas still drifts outward slowly (1.2 to 1.4 TW over 18
> sweeps): inside its data range a linear $\hat h$ cannot follow the convex
> $\log Z^u\sim -n_{\rm conf}\log k$, so it pushes toward the upper edge of the range, which the
> next refit extends. The bias is far from converged in such runs: refits still change it by
> $10^6$ nats over the visited states, and the post-correction weight ESS is 1.

### 7.2 Weather moves at the fine level

With `fine_weather` $= f > 0$, every fine step ends with `fine_weather_sweep!`: the centered
regime update (FFBS given the anomalies of all levels), then a fraction $f$ of the innovation
coordinates of every level and of the level-0 coordinates, each moved by an exact line draw
with its Gaussian prior and share-preserving compensation of the dispatchable units at every
node whose requirement changes. At $\alpha = 1$ every weather coordinate moves $\hat b$ (it is
evaluated at the finest level): the exact draw of the bias-free line conditional is followed by
a Metropolis correction with $e^{-\Delta\hat b}$ together with the Jacobian (an independence
Metropolis step with the exact conditional as proposal), and on rejection $t = 0$. The bias
change comes from the bias cache: $D_t$ and $R_t$ change at the steps of the move's window,
$\bar{\mathbb E}\hat g$ and $\hat h$ do not change (`bias_delta_weather`); an accepted move
updates the cache at those steps. Because the change is local to the window, moves in coarse
blocks far enough apart run in parallel at every level, $z_0$ included; the sums of the cache
are recomputed after the sweep. Then `fine_weather_blocks` joint block moves of $z_0$ per sweep
(in expectation) shift $z_0$ along a fixed joint direction over 16, 64 or 365 level-0 steps,
with the exact VAR quadratic of the block and the same compensation and bias correction, in
sequence ([moves/weather.md](moves/weather.md)); they mix the annual and seasonal means, which
the coordinate moves barely move. With `fine_weather = 0` the weather stays at its initial draw
at the fine level.

### 7.3 Canonical CO₂ price

With `co2_cap > 0` the CPU driver tunes $\mu$ during the finest-level warmup by
$\mu\leftarrow\mu\exp(0.5\,n^{-0.6}\,\mathrm{clamp}(E_n/\Gamma - 1,\pm1))$ after sweep $n$
($E_n$ the current annual emissions averaged over the chains, $\Gamma$ the cap), re-evaluates
every chain, and freezes $\mu$ for production.

> **Status: deviation.** The device driver ignores `co2_cap`.

## 8. Adaptation

Adaptation follows diminishing adaptation (Roberts and Rosenthal, 2007). The adaptive kernel
(`AdaptiveModes`) observes its own state after every sweep: the angle fluctuation covariance
(running mean per node and step, weight $1/n$), the intra-block fluctuation profiles of
dispatch and state of charge per dyadic block length and meteorological season, and the moments of
(node requirement, unit output) per node and proxy class. At observation counts $2^j\ge4$ it
recomputes the transport directions (leading eigenvectors of the angle covariance), their
localized Haar pieces, the temporal shapes and the response coefficients $\beta$. Every
kernel in the sequence is invariant for the target, the fixed families always stay in the
mixture, and the change between updates vanishes as the estimates converge. The online bias
uses the same geometric schedule. Both stop at the end of the finest-level warmup
(`mlda_warmup`): the production sweeps use one fixed kernel and one fixed target. Slice widths
of the level-0 kernel adapt during the level-0 warmup only.

## 9. Multi-chain runs and convergence

The CPU driver `run` (`run_chains`) runs `nchains` $= K$ finest-level chains for `mlda_warmup` +
`nsamples` sweeps each (one after another per sweep on the CPU, each sweep threaded
internally; as the batch dimension on the device). Starts are cycled from `chain_starts`:
`"low"` and `"high"` scale the start capacities by 0.5 and 2 (clamped to the boxes), the others
use the set-up start. With fine weather moves every chain also draws its own weather year;
otherwise all chains share the weather of the set-up state. Every chain has its own sampler
and random stream; the bias is shared (§7.1).

The monitored quantities are the capacity totals per carrier and per country, capex, opex,
total cost, shed, penalty, regime frequencies, the annual means of the level-0 weather,
emissions, the mean line loading, the mean H₂ state of charge, and the mean and load-weighted
sampled price. The diagnostics (`src/convergence.jl`, Vehtari et al. 2021) are the
rank-normalized split-$\hat R$ (maximum of the bulk and the folded version), bulk and tail
ESS, and the MCSE of the mean relative to the posterior standard deviation, computed on the
window after the warmup. The warmup end is detected as the first checkpoint from which the
sliding-window $\hat R$ stays below `rhat_screen`. A run converges when every quantity has
$\hat R <$ `rhat_max` (1.01), bulk and tail ESS $\ge$ `ess_min` (400) and MCSE/sd $\le$
`mcse_max` (0.05). The criteria and their use are in [validation.md](validation.md).

## 10. Sampled prices

By the score identity, the marginal price at node $n$ and step $\tau$ is
$\partial F/\partial d_{n,\tau} = \Delta t\,\mathbb E_\pi[c_{\rm shed}\mathbb 1(r>0) -
c_{\rm dump}\mathbb 1(r<0)]$: the sampled price is the imbalance probability weighted by the
shed and dump prices. `PriceAcc` accumulates it per node and step and `RegionPriceAcc` per
country, system and meteorological season, over the production sweeps of all chains of the
CPU driver. At finite $\beta_v$ the sampled prices have a
heavier upper tail than LP duals, because near-optimal states shed occasionally where the LP
sits at the margin.

## 11. The replica–Langevin sampler

The system's sampler ([ensemble.md](ensemble.md) §4), `sampler = "replicas"`: the CPU driver
`run_replicas` in `src/replicas.jl`. Each chain holds the capacities $k$ and $M$ = `replicas`
weather replicas sharing them; the weather of every replica follows its prior, its operation
follows its weather and $k$, and $k$ takes one Langevin step per step on the replica-averaged
sampled score. It uses neither the learned bias nor the capacity moves `kscale`, `kpeak`, `kop`
as moves (it uses their maps).

The kernels of a step (operation sweeps, the Langevin capacity step, the dispatch following and
its repair, the probes) are defined by the device driver (`device_sampler = "replicas"`,
`device/scripts/run_device.jl`; [device.md](device.md) §5.2, §6.2), which shares this section's
host loop (weather process, gate, probe rules, adaptation, snapshots). It is the one production
path on both kinds of nodes: the GPU, and the CPU nodes through Reactant's CPU-only build
(`device_backend = "cpu"`, a cpu checkout, [hpc.md](hpc.md) §3). The CPU driver `run_replicas`
(`scripts/run.jl` with `sampler = "replicas"`) is a frozen regression reference for the host
loop; its runs are not measurements of the sampler.

> **Status: deviation.** The CPU driver `run_replicas` does not run the device's step: its
> operation sweeps are the frozen CPU kernel of §4 (one fine sweep with the CPU families, not the
> device's families and rounds), and its repair pass (`repair_dispatch!`: sweeps restricted to the
> time steps whose cost rose, with a stopping rule) is not the device's (`replica_repair_rounds`
> sweeps of the fast families on every row, [device.md](device.md) §6.2). Its sweeps relax the
> dispatch more slowly, which changes what the shared gate and probe rules do with it (fewer active
> replicas and probes; ledger E44). Results of the two drivers are therefore not comparable, and `scripts/run.jl`
> warns when it starts it. To be resolved by retiring the CPU driver's step or replacing it by the
> device's array form.

### 11.1 A run

1. `setup` as for the chains driver (the bias is set up but not used: `with_bias(P, false)`);
   the tilt functional $\Phi$ from `tilt_samples` exact draws (stream seed + 5151).
2. Per chain (`nchains`, starts cycled from `chain_starts`: `low` ×0.5, `high` ×2, or as set up):
   `init_replicas` draws a fresh exact weather year per replica from its own stream, compensates
   the start dispatch to it (`compensate_weather!`) and runs `replica_init_sweeps` operation
   sweeps at fixed $k$. With `weather_year` > 0 every replica gets the weather of that
   historical year instead (`historical_weather_state`: z0 and the detail innovations of the
   weather model's training data of the year, through the inverse of the detail map, and the
   regime path of its largest responsibilities; at a spatially complete level the LP's weather
   of the year to round-off), and no weather step moves it (the schedule is off): the sampler at
   fixed weather, for the comparison with the LP and MGA ([validation.md](validation.md) §2.7).
   The replicas then differ only in their dispatch, whose noise they average in the drift.
   **Planted starts** (device driver; `replica_start_from`, entries `"[<group>=][k:]<snapshot>#<chain>"` cycled over
   the chains): chain c starts instead from the replica states of the named chain of a replica snapshot
   (`planted_sets`, `read_replica_snapshot`): every replica's capacities, dispatch and weather (`m`, `z0`, the
   innovations) bitwise as written. The snapshot must come from a run with the same `seed` (the weather model's
   fit and the temperatures depend on it; checked), `levels` (checked), data and `K`; the runs that share it differ
   in `stream_seed`. It is a start, not a resume: the step counter is 0 (full warm-up and production), the
   adaptation state is that of a new chain ($\varepsilon$ = `langevin_eps`, the sweeps per step `replica_inner`, no
   guard state, $\Gamma$ from the planted state, of replica 1, as `init_replicas` takes it from the start state), the
   gates are fresh (every replica active), the streams are this run's, and the `replica_init_sweeps` sweeps at fixed
   $k$ follow as at any start. The group names the chain's start kind (the start-pair test groups chains by it,
   [data.md](data.md) §8). A run whose own snapshot exists resumes from it and is not planted again. The purpose: the
   start-pair mixing test (campaigns H28, H30), chains planted on both sides of a known slow coordinate.
   **Capacity-only planted starts** (`k:` entries) take from the snapshot chain only the capacity vector its
   replicas share (`read_snapshot_capacities`). The chain is a new chain: the set-up state with that $k$ in place
   of the start kind's, then `init_replicas` as above (fresh weather from this run's streams, the compensated
   initialisation, `replica_init_sweeps`), with a new chain's adaptation, gates and $\Gamma$. The snapshot's run
   may differ in `seed`, time levels and number of replicas. Checked, else refused: the number of space modes of
   the finest level, the length of $k$, and that this problem's $k$ basis gives for the vector the node
   capacities the snapshot's run recorded last (1e-8), i.e. the same nodes, $k$ fields and basis. $k$ has no time
   axis, so it carries over between time levels exactly. The purpose: a start pair where no snapshot at the rung
   holds one.
3. `mlda_warmup` + `nsamples` steps of `replica_step!` per chain, with a lag probe every
   `replica_probe_every` steps. The Langevin step adapts from the probes during the warmup and is
   frozen in production; the probes continue in production as diagnostics.
4. Outputs: `chains_report` on the replica mean of the monitored quantities (§9; the capacities
   are shared, costs, prices and weather quantities are replica means), the replica and probe
   records, and `summary_replicas.txt` ([data.md](data.md) §3).

Streams (re-seeded after every resume, as in §9): per chain one for the operation sweeps and the
Langevin noise, one for the probes, and one per replica for its weather (initial draw and
process), so that a replica's weather path depends on nothing but its stream.

### 11.2 One step (`replica_step!`)

For every replica $j$ in order:

1. **Weather** (`replica_weather!`). The schedule `weather_schedule` is state-independent: a pCN
   burst of angle $\varphi$ (`replica_burst_angle`) when $(it + (j-1)\lfloor n_b/M\rfloor) \bmod n_b = 0$,
   $n_b$ = `replica_burst_every` (the replicas staggered; the first burst of every replica), then
   per replica a step `next_burst`: $n_b$ steps after a burst, and after a burst **with a window move**
   $\max(n_b, g_w + n_p)$ steps, $g_w$ = `replica_gate_max_window`, $n_p$ = `replica_probe_win`
   (`replica_window_hold`, default true; false: the fixed formula at every burst, bitwise). `next_burst`
   depends only on the step and the replica's own window draws (the uniform of its stream), never on
   the gate or the dispatch; it is part of the replica snapshot (an old snapshot rebuilds it from the
   formula at the resume step; a planted start (`replica_start_from`) starts it as a normal start,
   from the formula at step 1). With the hold a replica bursts about once in 55 steps instead of 40 (window
   probability 1/2). Both drivers use the same host function (the device draws the weather on the
   host). The continuous angle
   `replica_theta` at every step (composed with a burst: $\cos\theta_{\rm eff} = \cos\theta\cos\varphi$).
   With a burst, a regime window move of $B$ = `replica_window` level-0 steps with probability
   `replica_window_prob` (one uniform of the replica's stream), and with `replica_ffbs` the centred
   FFBS. `weather_process_step` applies them in that order ([moves/weather.md](moves/weather.md)),
   then `compensate_weather!` initialises the dispatch: at every node and step the
   weather-independent dispatchable generators take up the change of the node residual (an
   increase in proportion to their headroom, a decrease in proportion to their output), and the
   repair pass of item 6 follows on the time steps whose cost rose.
2. **Operation** (`replica_operation`): the chain's current number of operation sweeps
   (`R.inner`, starting at `replica_inner`, adapted in §11.4; `operation_sweep!`, the sweep of the
   fine kernel `fine_kernel`, §2) and the capacity scores (`capacity_scores`) of the state after
   the last: per k field the node vectors of $\hat s_k$ and of $\beta_k\partial_kK$. (An average
   over the sweeps would carry the earlier, less relaxed states; experiment E32.)
3. **Gate** (`update_gate!`, §11.3) and, if the replica is active, its scores $r\hat s_k$ into its
   in-flight window (the last `replica_probe_win` active steps).

Then:

4. **Weights** (`drift_weights`): `tilt_weights`$(\lambda, \Phi(x_j), {\rm active})$ with a declared
   $\Phi$, `uniform_weights`(active) without one; all replicas if none is active.
5. **Langevin step** (`langevin_capacities`): per investable k field in field order, one standard
   normal per node (scalar draws from the chain stream), `langevin_update` with drift
   $-\beta_k\partial_kK + r\bar s_k$, $\bar s_k = \sum_j\omega_j\hat s_k^{(j)}$:
   $w = \log(k+\kappa_s)$, $w' = w + {\rm clamp}(\eta_w((k+\kappa_s)g+1), \pm c) + \sqrt{2\eta_w}\,\xi$
   ($c = c_{\rm sd}\sqrt{2\eta_w}$ per field, $c_{\rm sd}$ = `langevin_clip_sd`, or $c$ =
   `langevin_clip` when $c_{\rm sd} = 0$: `step_clip`), reflected at
   $w_{\min} = \log(\kappa_{\min}+\kappa_s)$ and, with `langevin_box`, at
   $w_{\max} = \log(\max(\bar k,\kappa_{\min}+1)+\kappa_s)$ when the step crosses it from below.
   $\kappa_s$ per carrier from `langevin_kappa` (defaults onwind 500, solar 1000, offwind 200, gas
   300, battery 100, H₂ 100 MW, else `langevin_kappa_default`). The step per k field is
   $\eta_w = \varepsilon_f/\Gamma_f$: $\varepsilon_f$ the step in units of the field's **capex
   stiffness** $\Gamma_f$ = the mean over its interior nodes of $(k+\kappa_s)\beta_k\partial_kK$
   (`capex_stiffness`; without interior nodes $\kappa_s$ times the mean box-free force
   $\beta_k\,\mathrm{capex}'$), so that one
   $\varepsilon$ means the same drift per step relative to the capex force for every carrier.
   $\varepsilon_f$ starts at `langevin_eps`, $\Gamma_f$ at its value at the chain's start; both are
   adapted in the warmup (§11.4).
5b. **Pair-exchange step** (`langevin_pair_eta` = $\eta_p > 0$; off by default, and then the
   sampler is bitwise the plain step): on the result of item 5, before the one dispatch following,
   the nodes of every investable k field with $\eta_w > 0$ are paired by a random perfect matching
   (an odd one out stays), and every pair $(a, b)$ moves along its exchange direction at a fixed
   total. With $u_i = k_i + \kappa_s$, $S = u_a + u_b$ (held), $\varphi = u_a/S$ and
   $\theta = {\rm logit}\,\varphi = \log u_a - \log u_b$, the map
   $(k_a, k_b) \mapsto (S, \varphi)$ has the constant Jacobian $S$, so the target in $\theta$ at
   fixed $S$ is $\rho(k(\theta))\,\varphi(1-\varphi)$, with
   $$\frac{d\log}{d\theta} = \varphi(1-\varphi)\,S\,(g_a - g_b) + (1 - 2\varphi),$$
   $g$ the gradient of item 5 ($-\beta_k\partial_kK + r\bar s_k$ per node, evaluated where item 5
   evaluated it, at the capacities before the step). The update is
   $\theta' = \theta + {\rm clamp}(\eta_p\,d\log/d\theta, \pm c_p) + \sqrt{2\eta_p}\,\xi$, $c_p$ =
   `langevin_pair_clip`$\cdot\sqrt{2\eta_p}$ (the clip in noise units, as in item 5), reflected once
   at the floors of both units ($u \ge \kappa_{\min} + \kappa_s$, always) and, with `langevin_box`,
   at their upper bounds $\max(\bar k, \kappa_{\min}+1)$ when the step crosses them from inside; a
   step longer than the interval is then held at the bound it passed. Then
   $u_a' = S\sigma(\theta')$, $u_b' = S\sigma(-\theta')$: the pair total is kept to round-off. A pair
   without room above both floors ($S \le 2(\kappa_{\min}+\kappa_s)$) stays. On a flat stretch of the
   simplex such random pair exchanges at all distances mix in $O(\log n)$ sweeps (the motivation:
   a capacity block that sits at one of two far-apart nodes crosses only by diffusion in item 5,
   [../st_hierarchy.md](../st_hierarchy.md) §10.3). The step is unadjusted, like item 5.
   Draws: on the device per unit class (dispatchable, storage, renewable) one uniform per chain
   and unit for the matching and one normal per chain and sorted position, from Reactant's RNG
   after item 5's normals; the units are sorted by key = (slot of their k field) + uniform, so
   that every field's units form a contiguous block in a uniformly random order, positions
   $2m-1$, $2m$ of a block are a pair (its normal the one at $2m-1$), and a second sort by the unit
   index returns the result (`pair_step`, device/src/pairstep.jl). On the CPU
   (`langevin_pair_update` in `langevin_capacities`) per field, after all of item 5's normals, one
   `rand` per node (pairs of `sortperm`) and one `randn` per pair. **Cost**: per field and step
   $O(n\log n)$ for the two sorts of the matching and $O(n)$ for the update, $n$ its nodes
   ($O(N\log N)$ per chain and step, independent of $T$), within the scaling rule.
6. **Dispatch following** (`follow_capacities!`) on every replica: dispatchable generators at
   fixed output (`set_dispatchable_capacity!`: utilizations and commitment scaled by
   $c(k)/c(k')$), then every renewable and storage unit along its kop curve at
   $u = \log(k'/k)$ (`kop_prepare`, `kop_commit!`): fixed utilizations, the node's dispatchable
   generators following share-preservingly. All replicas get bitwise the same $k$. Where the
   node's dispatchables have no headroom, the change of the renewables' output becomes shedding
   and box excess (in H4 about 1e6 MWh per step at 40 nodes daily, E32), so with
   `replica_repair_rounds` > 0 the **repair pass** (`repair_dispatch!`) follows: the time steps
   whose level cost (`step_costs`, from the local caches) rose by more than `replica_repair_tol`
   MW of shedding over the step get an operation sweep restricted to them (`local_sweep!` with
   `steps`, the plain families), repeated on the steps still above the tolerance until their
   excess is at most `replica_repair_rel` of the first or `replica_repair_rounds` passes are done.
   It changes only the dispatch. The steps are chosen from the state, so the pass belongs to the
   following map (a map toward the equilibrium at $k'$), not to the π-invariant operation kernel. This
   is the CPU form; the device form, which is the ground truth (device.md §6.2), sweeps the fast
   families on every time step a fixed number of times.

### 11.3 The gate

A replica whose weather has just moved has a dispatch far from equilibrium, and its scores are
wrong by up to 50 times the capex force during the relaxation (ledger E20, E23). Its scores get
weight 0 from its burst until it is **active** again: from `replica_gate_min` steps after the burst
on (`replica_gate_min_window` after a burst with a regime window), once the **relaxation
indicator** is below `replica_gate_tol`, and in any case from `replica_gate_max`
(`replica_gate_max_window`) steps on. The indicator (`relaxation_indicator`) is the largest
difference over the k fields between the mean normalised carrier score
$\langle r\hat s_k\rangle/\langle\beta_k\partial_kK\rangle$ (interior nodes: above 50 MW and strictly inside the box, more than 1 MW above the floor, the
brownfield existing capacity, and below the upper bound; at a bound $\beta_k\partial_kK$ carries the
box penalty, of either sign at a node on its floor) of
the last `replica_gate_win`/2 steps and of the half before. Active stays active until the next
burst. With bursts every $n_b$ steps and relaxations of $n_r$ steps about $M(1 - n_r/n_b)$ replicas
are active, so $M$ is chosen larger than the number that should enter the drift (8 replicas for
about 4 active at $n_b = 40$).

The indicator is computed from the replica's state and therefore depends on its weather: this is
a declared deviation ([ensemble.md](ensemble.md) §4.4), bounded by `replica_gate_max`
(`replica_gate_max_window`). The schedule of the weather steps does not depend on the gate.

The bound holds for every burst: the next burst comes `replica_burst_every` steps after an ordinary burst
(`replica_gate_max` < `replica_burst_every` required) and, with `replica_window_hold`, at least
`replica_gate_max_window` + `replica_probe_win` steps after a burst with a window move (§11.2 item 1), so the
bound releases the replica and it is active for at least the probe window before it is burst again.
`ReplicaCtl` warns when a bound is not below its interval (`replica_gate_max` at or above `replica_burst_every`,
`replica_gate_max_window` at or above `replica_burst_every` with the hold off).

### 11.4 The lag probe and the step adaptation

Every `replica_probe_every` steps, `probe_candidate` picks among the replicas with a full
in-flight window (`replica_probe_win` steps active since their last burst, so their weather has
relaxed) the one longest after its burst; `lag_probe` freezes $(k, x)$ on a copy of it, runs
`replica_probe_len` operation sweeps from the probe stream and compares the mean score of the
last `replica_probe_tail` sweeps (the equilibrated score) with the replica's in-flight window, per
k field on the interior nodes:
$$
{\rm gap}_f = \big(\langle r\hat s_{\rm in}\rangle - \langle r\hat s_{\rm eq}\rangle\big)/\langle\beta_k\partial_kK\rangle .
$$
Because the probed replica has been active over its whole window, the gap is not its
relaxation after the weather burst. It is the bias of the in-flight scores from the dispatch's
distance to its equilibrium, and that distance is mostly shared by all fields: the following map
and the weather steps inject it, the sweeps per step and the repair pass remove it (campaign H4,
experiment E32: with one sweep per step and no repair, the renewables' moves left every replica
about 1e6 MWh of shedding from equilibrium, the battery's in-flight score was −0.7 against 0.87
equilibrated whatever the battery's own step, and the former rule, which shrank each field's
step on its own gap, froze the battery and gas; [../replica_adaptation.md](../replica_adaptation.md)).
`lag_probe` also returns the probe's **dispatch relaxation**
$\tilde D = \beta_v(C_{\rm op,in} - C_{\rm op,eq})/n_v$ (nats per operation coordinate,
`dispatch_relaxation`) and per field whether its tail settled (the means of the tail's two halves
within `langevin_gap_hi`).

During the warmup (`langevin_adapt`) `adapt_step!` buffers the probes and, once it holds
`replica_probe_avg` of them:

1. $\Gamma_f$ is re-estimated at the current state.
2. **Guard per k field**, from the gaps of the buffered probes whose tail settled for it (at
   least two), $a = |\bar g|$ with its standard error SE: if $a >$ `langevin_gap_hi` and $a > 2\,$SE,
   $\varepsilon_f$ shrinks (×0.7, at least `langevin_eps_min`), unless `langevin_stall_max`
   consecutive shrinks went unanswered ($a$ did not fall by an SE after them): then $\varepsilon_f$
   holds and the sweeps per step rise instead, because the gap is not driven by this field's step;
   if $a + 2\,$SE $<$ `langevin_gap_lo`, $\varepsilon_f$ grows (×1.2, at most `langevin_eps_max`); a
   gap below `langevin_gap_hi` resets the stall count. An unresolved gap (large SE) holds.
3. **Sweep budget**: one more operation sweep per step (at most `replica_inner_max`) when the
   mean $\tilde D$ exceeds `replica_d_hi` or a stalled field asks for it, one fewer (at least 1)
   when it is below `replica_d_lo`.
4. $\eta_w = \varepsilon/\Gamma$. The buffers are then emptied.

$\varepsilon$, $\Gamma$ and the sweeps per step are frozen in production. The equilibrated scores
of all probes are the **equilibrated-score diagnostics** of the run: at the stationary
capacities $\langle r\hat s_{\rm eq}\rangle/\langle\beta_k\partial_kK\rangle\approx1$ for every
carrier whose capacity is interior; the production probes' $\tilde D$ and gaps (with SE) say
whether the dispatch kept up. The summary lists them per chain.

> **Status: deviation** (to be validated): the rule above replaced a per-field step control
> that failed in H4 (E32); it is checked deterministically (`test/test_replicas.jl`). In H13 (CPU)
> and H14 (device; [../campaigns.md](../campaigns.md)) chains from far-apart starts reach the same
> capacity levels for every carrier with the repair pass, which is the default: it keeps the
> dispatch relaxation at $\tilde D\approx0.6$ with one sweep per step (H14). Without it the sweep
> budget alone also brings the chains together where it rises (H13 `norep` high, H14 line 3), but
> it saturates at `replica_inner_max` with $\tilde D$ = 11–20 and costs about 6.5 times as much per
> step; `replica_repair_rounds = 0` is a diagnostic setting, not one for production. Gas lags its
> dispatch: its probe gap is +0.5 to +1.0 β_k∂K with the repair and one sweep, +0.24 to +0.47 at ten
> sweeps, and its level falls as the dispatch is equilibrated better (161 → 138 → 130 GW over H14's
> three lines), so the level still carries an operation-mixing bias. On the CPU the battery's drift
> ratio stays at −6 to −9. Not built: the noise ceiling of the step from the drift records, and a
> gate on the replicas' dispatch level (it would select replicas by their weather beyond
> `replica_gate_max`).
**Missed-probe rule.** The adaptation runs only on probes, and a probe needs a replica active for
`replica_probe_win` steps. When the dispatch relaxes too slowly for that, no probe runs, the
adaptation never sees the lag and the sweeps per step would never rise. In the warmup
(`langevin_adapt` and the step at most `mlda_warmup`), `probe_missed!` counts consecutive probe
opportunities at which `probe_candidate` returned nothing; a probe that runs resets the count, and
`replica_probe_miss_max` misses in a row (default 8; 0: off) raise `R.inner` by one (up to
`replica_inner_max`), reset the count and are logged. Both drivers apply the rule at the place of
the candidate query (on the device only when the probe slot is free); the count is chain state in
the snapshot (`probe_miss`; older snapshots read 0).

### 11.5 Snapshots and resume

The contract of `run_chains` (§9, [hpc.md](hpc.md) §7): with `checkpoint` set, `boundary!` writes a
snapshot (`write_replica_snapshot`) once after the initialisation, every `checkpoint_minutes` and
when the stop file exists (then exit code 75). A resumed run (`read_replica_snapshot`) restores
per chain every replica's state, the Langevin steps ($\eta_w$, $\varepsilon$, $\Gamma$), the sweeps per
step and the guard state (`restore_set`), the gates (steps since the burst, its kind, the active
flags), the monitored trace and the replica and probe records (a snapshot without $\varepsilon$
takes $\Gamma$ from the state and $\varepsilon = \eta_w\Gamma$); it re-seeds every
stream from the seed and the restart count and rebuilds the kernels. Not restored: the in-flight
windows, the gate's indicator buffers and the probe buffer (a resumed replica that was relaxing
waits for its indicator again).

### 11.6 Status

> **Status: deviation.** Measured only as the prototype (`scripts/replicas/`, ledger E22–E25,
> [../replica_sampler.md](../replica_sampler.md); its gate was a fixed step count and its probe
> did not separate the weather lag): onwind and solar meet from starts 4× apart in 330 steps,
> offwind, gas and batteries not yet, gas stays overbuilt (equilibrated marginal value ≈ 0 against
> its capex). These carrier results were obtained on a `model.h5` with a wind-calibration defect
> (9 of 19 offwind nodes and 1 onwind node calibrated into turbine cut-out,
> [data_sources.md](data_sources.md) §2) and are to be rechecked on the rebuilt data; the
> statements about the sampler itself (prior invariance, lag, relaxation, cost per step) stand. The `src/` sampler with the relaxation gate, the separated probe and 8 replicas is
> campaign H4 ([../campaigns.md](../campaigns.md)). Open: a Rao–Blackwellised score, a gas step of
> its own, the relaxation of seasonal storage after a burst. The device form of the whole step is
> built (`device_sampler = "replicas"`, [device.md](device.md) §5.2, §6.2), verified on arrays and
> run compiled on the H100 (campaign H14, [../campaigns.md](../campaigns.md)).
