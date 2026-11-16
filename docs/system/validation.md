# Validation strategy

This document states how results are validated: when a run counts as converged without a
reference LP, and how the sampled ensembles are compared with PyPSA-Eur's own optimization,
including the averaging over weather. Since the decisions have no exact target density
([ensemble.md](ensemble.md) §3.1), the reference is LP-based: the optimum (zero-temperature
limits, §2) and the near-optimal alternatives that LP methods generate (MGA envelopes,
§2.1). Statistical tests of the sampler against an exact density are not part of the
validation. The tests of the code itself are in
[testing.md](testing.md); the ensemble and its limits in [ensemble.md](ensemble.md) §9; the
diagnostics' implementation in [sampler.md](sampler.md) §9.

## 1. Convergence without a reference

**Several chains from dispersed starts.** A single chain cannot show convergence. Every
validation run uses $K\ge4$ chains of the finest-level kernel whose starts are spread wider
than the target: capacities at 0.5 and 2 times the heuristic start (clamped to the boxes), the
heuristic start itself, and on small models the LP optimum; the operation at the interior
centre; with fine-level weather moves, a separate exact weather draw per chain. On the CPU
the chains run one after another (`nchains`); on the GPU they are the chain dimension, which
makes 64–512 chains cheap.

**Monitored quantities.** System totals (total cost, capex, opex, shed, emissions, penalty);
capacities per carrier and per country; operation (mean line loading, mean H₂ state of
charge); prices (mean and load-weighted sampled price; per node, country and season in the
CPU driver's outputs); weather (annual means of the level-0 fields, regime frequencies),
whose reference is known exactly from draws of the weather model (at $\alpha = 1$, after the
post-correction).

**Statistics and criterion.** Per quantity, over the chains after the warmup (Vehtari et al.
2021): rank-normalized split-$\hat R$ (bulk and folded), bulk ESS, tail ESS (indicators of the
5 % and 95 % quantiles), and the MCSE of the mean relative to the posterior standard
deviation.

| verdict | $\hat R$ | bulk and tail ESS (total) | MCSE/sd |
|---|---|---|---|
| converged | < 1.01 | ≥ 400 | ≤ 0.05 |
| screening (short runs) | < 1.05 | ≥ 100 | — |

The warmup ends at the first checkpoint from which the $\hat R$ over a sliding window (the
second half of the sweeps so far) stays below the screening threshold. **Sweeps to
equilibrium**, the measure of sampler efficiency against network size, is that first sweep.

**Adaptation and the bias.** Diminishing adaptation guarantees the limit, not a fixed target
during adaptation, so at $\alpha = 1$ the online bias and the adaptive modes must be frozen
before the measurement window starts. The post-correction weights enter the weighted
estimates; their ESS is reported next to the chain ESS, and a weight ESS below 30 % of the
samples counts as not converged (`convergence/post_weight_ess_ok`). The weights compare the
bias in use with a refit of it, not with the exact $b$, so a high weight ESS does not show
that the bias is right. Since the decisions have no exact target density
([ensemble.md](ensemble.md) §3.1), the criteria that matter are that the sampled density
decreases with cost, concentrates near the optimum, agrees between chains from different
starts, and leaves the weather at its prior. The CPU driver freezes the
bias, the canonical CO₂ price and the adaptive modes at the end of the warmup; the device
driver has no adaptive modes and freezes the bias.

**A necessary check for the operation.** The excess operating cost over its running minimum,
against the equipartition prediction $n_{\rm conf}/\beta_v$ (one $1/\beta_v$ per coordinate
confined by a piecewise-linear cost), is cheap and needs no LP. It is necessary for
stationarity, not sufficient.

## 2. Comparison with PyPSA-Eur

### 2.1 Principles

**Data flow one way**, from PyPSA-Eur into our model, through the extractor
(`scripts/prepare_data.py`). PyPSA-Eur never consumes our results; every comparison solves
PyPSA's problem on its side and ours on the imported data.

**What corresponds to what.** PyPSA-Eur solves LPs: zero-temperature optima on historical
years. Our runs are near-optimal ensembles at finite temperature on weather drawn from a
fitted model. The objects that should agree:

| ours | PyPSA-Eur counterpart | relation |
|---|---|---|
| dispatch at fixed $(x,k)$, $\beta_v\to\infty$ | dispatch LP of that year at fixed capacities | sampled means converge to the LP optimum, differences $O(1/\beta_v)$; sampled prices to the duals |
| $(k,v)$ at fixed $x$, single temperature $\beta_k=\beta_v\to\infty$, $\alpha = 0$ | single-year capacity-expansion LP | the same limit; with $\beta_k\ne\beta_v$ the sampled $k$ minimizes $K + (\beta_v/\beta_k)F_x$ instead |
| $k$ over the weather at a single temperature, $\alpha = 0$ | distribution of the single-year optima $k^\ast$(year) over the historical years | distribution against distribution |
| $\alpha = 1$, $\beta_v\to\infty$ then $\beta_k\to\infty$ | multi-year stacked LP: shared capacities, dispatch per year, equal year weights | the two-stage stochastic program, with the historical years in place of the weather model |
| spread of the $\alpha = 1$ ensemble at finite $\beta$ | MGA envelopes (`optimize_mga`) at a cost slack $\varepsilon$ | at matched mean excess cost ($\varepsilon\approx\mathbb E[\text{excess}]/C^\ast$) the sampled capacity ranges lie inside the envelope |

The weather enters in two ways that must be kept apart: our runs draw it from the fitted
model, PyPSA uses the historical years. §2.4 separates the weather-model error from the rest.

### 2.2 Same network, PyPSA-Eur as the source: the import and the formulation

PyPSA-Eur solves its own network configured to our scope (electricity only, the same cluster
count, no line expansion, matched CO₂ treatment: an emission price, or its cap against our
`co2_cap`). The extractor imports that network together with its own time series for the
snapshot year (the generators' `p_max_pu` and the loads) instead of the NASA POWER weather.
On the imported data we solve our LP and run our sampler cold. Our LP optimum is compared with
PyPSA's objective, capacities per carrier and country, dispatch, and duals against prices.
Every difference must be explained by an aggregation of the import (one unit per node and
carrier, fixed energy-to-power ratios, merged vintages); each is switched off on one side
where possible, so that its size is measured. The import with the network's own series is
`prepare_data.py --network composed_2050.nc --pypsa-series` (`model256_pypsa.h5`, §2.7).

### 2.3 Low-temperature limit: the sampler's landscape

At a fixed weather year, our sampler at $\beta$, $10\beta$ and $100\beta$ (single temperature
for the capacity comparison, §2.1) should approach PyPSA's single-year optimum with
differences shrinking like $1/\beta$, and the sampled nodal prices should approach the LP
duals (the CPU driver writes `prices/lp` when the reference LP is at the finest
level). Line losses and soft limits can be switched on in both models (PyPSA's
`transmission_losses` is a piecewise-linear loss model, close to our interpolant). This
connects the regularized, priced target to the hard-constrained LP. Size: 40 nodes × 6 h,
locally.

### 2.4 Averaging over the weather

1. PyPSA single-year optima, one composed network per weather year (ERA5 cutouts), each
   imported as in §2.2: the distribution of $k^\ast$(year), system cost and prices.
2. PyPSA stacked optimum over 5, 10 and more years, at a rung of the resolution ladder where
   PyPSA solves: how fast the stochastic-program solution settles with the number of years.
3. Ours at $\alpha = 0$, single temperature, cold: the capacity distribution over the weather
   against step 1.
4. Ours at $\alpha = 1$, cold, after the bias is stabilized and post-corrected: mean $k$
   against the stacked optimum; the opex distribution over the weather against the per-year
   opex of the stacked solution; regional and seasonal prices against the stacked duals
   averaged over the years.
5. Attribution: the stacked solution $k^\ast$ evaluated on weather drawn from our model
   (dispatch LPs or our sampler at fixed $k^\ast$, cold) and on the historical years. If the
   annual cost and shortage distributions agree, differences in steps 3–4 come from the
   sampler and the temperature; otherwise from the weather model.
6. Finite temperature: MGA envelopes at $\varepsilon$ = 0.5, 1, 2 and 5 % around the stacked
   optimum, minimum and maximum per carrier and country, against our $\alpha = 1$ ensemble at
   the matched mean excess.

### 2.5 The resolution ladder

PyPSA-Eur does not converge at full resolution, even on the HPC. The comparison therefore runs
on a ladder of resolutions PyPSA can solve: spatial (e.g. 37, 64, 128 clusters), temporal
(PyPSA-Eur's own aggregation, 3 h or segmentation), and years (single years, and stacked
multi-year where feasible). On every rung both sides use the same imported network and the
metrics of §2.6. Our full-resolution run has no PyPSA counterpart; it is checked for
consistency with the trends along the ladder (capacities, costs and prices against
resolution), and it is the case the sampler is built for.

Settings matched on every rung: the CO₂ treatment (PyPSA-Eur's cap against our price or
`co2_cap`), line expansion off, the brownfield fleets, and load shedding (PyPSA-Eur's option
against our $c_{\rm shed}$). Our weather model is fitted to the imported years, so both sides
use the same weather source.

### 2.6 Metrics

Per country and season where meaningful: total system cost with the capex/opex split;
capacities per carrier and country, including storage power and energy; emissions and the
realized CO₂ price; mean and load-weighted prices and price duration curves; shortage and
curtailment; line loading distributions and cross-border flows; the seasonal H₂ state of
charge. Our uncertainties are the MCSE of §1 plus the ensemble spread; PyPSA's are the
year-to-year spread and the MGA envelope.

### 2.7 The LP baselines as built

**Ours** (`src/lp_baseline.jl`, `scripts/lp_baseline.jl`, campaign H2). The capacity-expansion
LP of `solve_lp` (`src/lp.jl`), built by `lp_build` from one operation block per weather year
(`lp_operation!`) on shared capacities:

- **Weather.** A historical year of the model file (`historical_weather`): the hourly fields
  `weather/<field>/data` averaged over the steps of the level (`aggregate`, as in the
  weather-model fit), then the data map (load ≥ 0, availabilities in [0, 1]). At a spatially
  complete level this is the weather model's training data of that year at that level, to
  round-off (`test/test_lp_baseline.jl`). The LP's level is the configuration's reference
  level, the first spatially complete level of `levels`: a 6 h LP is a configuration with
  `levels = [[10, 24], [40, 6]]` (the coarse level only makes the configuration valid).
- **Stacked optimum** (`solve_lp_years`): capacities shared, dispatch per year, objective
  capex + Σ_y w_y opex_y with equal weights $w_y = 1/Y$ (an annual cost). Storage and fleet
  commitment are cyclic within each year: every year starts and ends at the same state of
  charge, with no carry-over between years, as in a single-year LP and in the sampler's
  annual weather draws; the years are exchangeable scenarios of the two-stage problem, not a
  chronological sequence. The per-year duals are reported per unit weight (the year's own
  prices). One year is the single-year LP; the same year twice gives the same optimum.
- **MGA** (`mga_sweep!`): on the solved model, the bound capex + Σ w opex ≤ (1 + ε) C* is
  added and, for each ε and carrier (k field), the total capacity Σ_i k_f[i] is minimised and
  maximised; the model is reused (only the bound and the objective change). The capacity per
  country is recorded at every extreme. The bound is written in units of
  $S = 10^{\lfloor\log_{10}C^\ast\rfloor-4}$ €/a, so that its right-hand side is 1e4–1e5 like the
  other rows': unscaled (right-hand side 1e11), HiGHS's interior-point solvers HiPO and IPX
  stall on the maximisations at 40 nodes daily ("no progress", an infeasible point). A solve
  that does not end `OPTIMAL` is repeated with IPX without presolve; a primal-feasible point
  within the bound (relative 1e-6) is kept with the status `feasible:<status>` (HiPO often
  ends a capacity objective with `OTHER_ERROR` at such a point: dual residuals after
  postsolve), anything else is recorded as failed.

> **Status: held.** PyPSA's `optimize_mga` on the network we import from (H2b) is the
> reference envelope; ours is a secondary check and its campaign lines (`list_mga.txt`) are
> held. On the 5-node test problem every MGA solve ends optimal. At 40 nodes daily (2013,
> ε = 5 %) the minimisation ends optimal (onwind −45 %, 8–9 min), the maximisation is not
> reliable: in an interactive session onwind max (+50 %) and gas max (+117 %) ended at feasible
> points exactly on the bound (HiPO `OTHER_ERROR`, 5–7 min each), in the smoke run of
> `scripts/lp_baseline.jl` onwind max did not finish in 17 min. Unscaled, every maximisation
> failed. Untried: IPX with crossover, a dual-simplex re-solve warm-started from a crossed-over
> optimum, tighter capacity boxes.

- **Not in the LP:** line losses and soft thermal limits (hard limits; a configuration with
  them is solved without them and the summary lists them as ignored). The LP follows the
  sampler's energy model where it can: renewables produce $A\cdot k$ exactly (their excess is
  nodal dump at $c_{\rm dump}$, not free curtailment), and the storage balance is an equality
  (stored energy and reservoir inflow are not spilled for free; the sampler's SoC form spills only
  beyond the power limit). One loophole remains: simultaneous charge and discharge disposes of
  energy in the round-trip losses (and, with `link_losses`, two-way link flows would do the
  same), which the sampler cannot; excluding it needs binaries. So the LP objective is a lower
  bound of the sampler's minimum, and the sampler's cost at the LP solution is the objective
  plus `cycling_cost_eur` ($c_{\rm dump}$ × the energy lost), an upper bound; at 40 nodes the
  two differ by about 0.02 % (the test checks the identity to 1e-4). PyPSA curtails and spills
  for free, so H2b and our LP differ by these prices.
- **Comparison runs:** until the LP has line losses and soft thermal limits, the sampler runs
  compared with the LP use `losses = false`, `thermal = "hard"` and `link_losses = false`
  (user, 2026-11-04). The common weather source of H2 and H2b is the network's own series
  (`model256_pypsa.h5`, below). The CO₂ treatment is matched by a price on both sides at the
  dual of the build's cap: PyPSA solves with the cap, and our LP, PyPSA's price run and the
  sampler use that dual as `co2_price` (user, 2026-11-05). `pypsa_baseline.py` with
  `co2 = "dual"` solves with the cap, then at its dual as a price, and runs the MGA there: PyPSA's
  near-optimal space at the price our side uses. The sampler is first compared at fixed weather
  on this one year (`weather_year`, [config.md](config.md)), at 40 nodes on the network esm40
  (40 clusters of the esm256 region and configuration, `model40_pypsa.h5`: campaigns H11c, the
  PyPSA side with PyPSA-Eur's battery constraint, and H11, ours: our LP, the sampler on the device, and `scripts/h11_compare.jl`,
  which prices every thinned sample by our LP at its fixed capacities, $C(k)$, and places the
  samples within each budget against PyPSA's envelope; PyPSA's slack ε is relative to its total
  cost $T$, the same absolute slack is $\varepsilon T/C^\ast$ of ours); then at 256 nodes;
  several PyPSA-Eur weather years follow (§2.4).

  > **Status: deviation.** H2's and H2b's price runs at 256 nodes are configured at the file's
  > 150 €/t (our LP, H2b's `pypsa256_co2price.toml`), not at the cap's dual (49.4 €/t at 24 h).

**PyPSA-Eur's** (`scripts/pypsa_baseline.py`, campaign H2b). PyPSA is upstream: our model files
are imported from PyPSA networks (and, once built, their time series), and the PyPSA reference is
PyPSA's own implementation solving the network we import from; our model is never exported to
PyPSA (user, 2026-11-04). PyPSA solves the composed network
of the build (`resources/esm256/networks/composed_2050.nc`, 2013) with HiGHS, configured to our
scope (§2.2): lines and DC links at their current ratings, a load-shedding generator at every
bus at our $c_{\rm shed}$, the build's CO₂ cap (or none, or a price), the time series averaged
over blocks of 24, 6, 3 or 1 h (PyPSA-Eur's `average_every_nhours`). Every model carries
PyPSA-Eur's charger–discharger ratio of the batteries (its `solve_network.py`
`add_battery_constraints`: charger power = efficiency × discharger power; plain `n.optimize`
lacks it, and since the discharger has no capital cost in PyPSA-Eur its capacity, and the
battery maximum of an MGA, are otherwise unbounded). MGA follows PyPSA's own
`n.optimize.optimize_mga` step by step (the cost model, the budget on capex + opex including the
fixed cost of the existing fleet, taken from the statistics of the network's current solution,
the alternative objective), with the battery constraint added to its model, for every extreme on
a copy of the solved optimum, with our HiGHS options, then IPX without presolve, then the
interior point with crossover (a solve that stops just short of the tolerances, "unknown") as its
solver attempts; carrier groups
mapped to our k fields (onwind; solar and solar-hsat; the three offwind kinds; CCGT and OCGT
as gas; the battery discharger and the H₂ fuel cell as the storage powers). PyPSA sizes a
battery's store freely (a battery without energy costs only its charger, about 11.9 k€/MW/a at
esm40), ours has a fixed 6 h of energy per MW (about 60.6 k€/MW/a): PyPSA's battery maximum
bounds our samples (each of them is a PyPSA configuration of the same cost), but loosely. PyPSA's budget includes the fixed cost of the existing fleet (`total_cost_eur_per_a`), ours does not (greenfield objective), so an ε of H2b corresponds to about ε · total/objective of H2; both numbers are in `summary_pypsa.toml`. The local smoke (14 daily snapshots) ends every MGA solve optimal (PyPSA's unscaled budget), 13–18 s each.

**MGA with open solvers: what others report.** PyPSA's `optimize_mga` adds the same kind of
budget, on `n.statistics` capex + opex with the fixed costs on both sides, and recommends
slacks of 2–20 % ([PyPSA docs, MGA](https://docs.pypsa.org/latest/user-guide/optimization/modelling-to-generate-alternatives/));
its `optimize_mga_in_direction` explores the near-optimal space along weighted directions.
Neumann & Brown ([2021, EPSR 190](https://arxiv.org/abs/1910.01891)) bound carrier and region
groups with an ε-constraint method on a PyPSA-Eur model; they
report no open-solver settings. PyPSA's troubleshooting guide notes that HiGHS can struggle on
large problems and recommends the interior-point method without crossover and clipping tiny
`p_max_pu` values ([PyPSA troubleshooting](https://docs.pypsa.org/stable/user-guide/troubleshooting/)).
Bröchin, Pickering, Tröndle & Pfenninger ([2022, arXiv:2211.12299](https://arxiv.org/abs/2211.12299))
name the numerical range, sparsity and degeneracy as what makes energy-system LPs hard, and
improve tractability with an automatic rescaling of the model; barrier without crossover is
fast but changes the structure of the optimal solution. Funplex
([2024, arXiv:2406.19809](https://arxiv.org/abs/2406.19809)) explores near-optimal spaces with
a multi-objective simplex to avoid the independent re-solves of standard MGA. We found no
report of HiGHS-specific MGA failures or fixes (searches of the PyPSA docs and issues, Calliope
SPORES, HiGHS); the budget-row scaling above is our own fix, in line with the rescaling
advice.

**The same weather on both sides: the time-series import.** `model256_pypsa.h5` carries the
network's own series as one weather year (2013): per renewable generator row the
`p_nom_max`-weighted mean `p_max_pu` of the PyPSA generators it merges, per node the sum of its
loads; nodes, lines, links and unit rows are those of `model256.h5`. The build checks the written
tensors against the network (max |difference| 3e-8). With it our LP (H2, `lp256_pypsa_*`) and
PyPSA (H2b) solve the same network on the same weather. A local check at 730 h steps (12
snapshots, both sides; ours brownfield with the file's CO₂ price of 150 €/t, PyPSA with the
cap replaced by the same price, `co2 = 150`): capacities onwind 170.3 against 171.0 GW, offwind
25.7 and 25.7 GW, gas 82.3 and 82.2 GW (the existing fleet), solar 322 against 369 GW, no
battery or H₂ in either; opex 1.255e10 against 1.283e10 €/a (2 %); new capex plus opex (PyPSA's
total minus the fixed cost of its existing fleet) 2.83e10 against 2.96e10 €/a (4.6 %). The
differences are the documented ones: solar and solar-hsat merged into one unit per node (PyPSA
chooses between them), nuclear at a constant availability of 0.9 (368 against 321 TWh), fixed
energy-to-power ratios of storage, dump of surplus at $c_{\rm dump}$ against free curtailment,
and PyPSA's existing capacities of extendable carriers priced in its objective (ours: sunk).
At 120 h steps (73 snapshots) PyPSA's interior-point solve did not finish in 10 min locally;
the full-size comparison runs on the cluster (H2 `lp256_pypsa_24h`, H2b `pypsa256_co2price`).

Outputs: [data.md](data.md) §6. The two campaigns are independent; the comparison of their
results is a separate step.

> **Status: partial.** Built: the historical-year, stacked and MGA LPs of our model (H2) and
> PyPSA's optimum and MGA on its network (H2b), prepared as cluster campaigns
> ([campaigns.md](../campaigns.md)); not yet run on the cluster. Built too: the time-series
> import (`model256_pypsa.h5`), so that our LP runs on PyPSA's own series; the other H2 lines
> use the NASA POWER weather of our model files. Missing: PyPSA solves of several weather years (one composed network per year), the
> stacked PyPSA optimum, ERA5 cutouts for many years (HPC), the comparison step itself, and the
> stabilization of the $\alpha = 1$ bias. What exists besides: the convergence diagnostics and
> the multi-chain CPU driver, the LP-dual output for §2.3, and the ERA5 weather import
> (`prepare_era5.py`).
