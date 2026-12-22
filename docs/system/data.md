# Data and outputs

This document gives the layout of the model input files (`data/processed/*.h5`), the
available input files, and the layout of the HDF5 outputs of each driver. The pipeline that
builds the inputs is in [model.md](model.md) §5, the provenance of the sources in
[data_sources.md](data_sources.md), the run configuration in [config.md](config.md).

## 1. Input files

| file | network | built by |
|---|---|---|
| `model.h5` | 40 nodes, 79 lines, 8 DC links: the default 10-country region of the PyPSA example network `carbon_management` (2050 net zero, electricity layer); NASA POWER weather 2001–2022; no brownfield fleets | `prepare_data.py` |
| `model76.h5` | 76 nodes, 130 lines, 27 DC links: 27 countries of the same example network | `prepare_data.py --countries …` |
| `model256.h5` | 256 nodes, 480 lines, 4 DC links: the PyPSA-Eur workflow (`external/pypsa-eur`, OSM base network clustered to 256 nodes, electricity only) for the 10-country region; brownfield fleets; NASA POWER weather | `prepare_data.py --network …` |
| `model256_era5.h5` | the 256-node network with ERA5 weather for selected years | `prepare_era5.py` |
| `model256_pypsa.h5` | the 256-node network with the network's own time series as the weather: one year (2013), the renewable `p_max_pu` per generator row and the nodal loads of `composed_2050.nc`; the same nodes, lines, links, generator and storage rows as `model256.h5` (the dispatchable boxes `kbar` follow its own peak load) | `prepare_data.py --network … --pypsa-series` |
| `backup/` | backups of the input files without the model-completion datasets | — |

## 2. Input layout

Written by h5py in row-major order; Julia reads the axes reversed. Node and unit indices are
0-based in the file (`load_system` adds 1).

| path | content |
|---|---|
| attributes | `source_network`, `countries`, `years` (weather years), `co2_price` (€/t contained in the marginal costs), `weather_source` (`NASA POWER and the OPSD load model` or `network time series`) |
| `network/nodes`, `country`, `x`, `y`, `mean_load` | buses |
| `network/line_bus0`, `line_bus1`, `line_b`, `line_s` | merged AC lines: ends, susceptance (normalized to mean 1), rating (MW) |
| `network/line_alpha`, `line_length` | quadratic loss coefficient (1/MW) and length |
| `network/link_bus0`, `link_bus1`, `link_cap`, `link_eta`, `link_length` | DC links |
| `generators/carrier`, `bus`, `invest`, `kbar`, `k`, `capex`, `mc`, `avail` | one unit per (node, carrier): investable flag, potential, fixed capacity, annualized capex (€/MW/a), marginal cost (€/MWh, including CO₂), constant availability |
| `generators/k0`, `mc0`, `ef`, `ef0` | existing capacity, old-vintage marginal cost, emission factors (t/MWh) of new and old vintage |
| `storage/carrier`, `bus`, `invest`, `kbar`, `k`, `capex`, `mc`, `hours`, `eta_in`, `eta_out`, `inflow` | one unit per (node, carrier); capex includes the energy part; `inflow` per unit power |
| `brownfield/generators/…` | fixed brownfield fleets (same columns as `generators`), used with `brownfield = true` |
| `weather/<field>/nodes`, `weather/<field>/data` | per field (`load`, `onwind`, `offwind`, `solar`): node indices and a Float32 tensor (year, hour, node) in the file, i.e. `data[node, hour, year]` in Julia, 8760 hours per year |

## 3. Outputs

Matrices of traces are stored quantity × sample in Julia (sample × quantity when read with
h5py). `quantity_names` names the rows.

The monitored quantities end with four seasonal storage quantities (`stored_hydro_level`, `stored_PHS_level`,
`stored_hydro_contrast`, `stored_PHS_contrast`, in this order, after `price_mean`), in **TWh**. For a storage group (`hydro`,
`PHS`) with state-of-charge fractions y_u(t) over the cycle (the `T` steps of the finest level, clamped to [0, 1]), hours of
storage h_u and power k_u (MW, clamped to its box), e(t) = Σ_u y_u(t) h_u k_u is the group's stored energy; the *level* is the
cycle mean of e and the *contrast* the mean of e over the first ⌊T/2⌋ steps minus its mean over the remaining steps (the
half-year contrast of the mixing records, [valley.md](../valley.md) §4.1, the same units: H23's plateau at 40 × 24 h is −10.15 TWh).
Computed on the host from the downloaded state at every record (`stored_energy_stats`, `src/chains.jl`); `NaN` for a group the
model does not hold. Records written before these names existed lack the rows: read `Q` by name through `quantity_names`.

**CPU driver and device runs** (`chains_report`):

| path | content |
|---|---|
| `quantity_names` | monitored quantities ([sampler.md](sampler.md) §9) |
| `chains/<c>/Q`, `chains/<c>/start` | trace and start kind of chain `c` |
| `convergence/rhat`, `ess_bulk`, `ess_tail`, `mcse_rel`, `mean`, `sd`, `pass` | per quantity |
| `convergence/warmup_detected`, `window_start`, `converged`, `thresholds` | run-level verdict and the thresholds used |
| `convergence/post_weight_ess_ok` | 1 if the post-correction weight ESS is at least 30 % of the samples (or there is no post-correction) |
| `post/weights`, `post/ess`, `post/Q_weighted` | bias post-correction ($\alpha = 1$) |
| `post/bias_used`, `post/bias_refit` | $\hat b$ in use and the refitted $\tilde b$ at every production sample (the log weights are their difference) |

**Device runs** (appended by `run_device`): `device_profile/<part>` (seconds per host
checkpoint (`mh`) or per step (`replicas`) of every timed part, `rebuild` the residual rebuild) and
`device_profile/compile_<program>` (compile seconds); Metropolis driver: `run/restarts`,
`run/resumed_at_checkpoint` (host checkpoint of the last resume, −1: none) and
`device/residual_drift` (chain × host checkpoint: max |r_cache − r_rebuilt| in MW before the rebuild,
[device.md](device.md) §2); replica driver: the outputs of the CPU replica driver (`replicas/*`,
`run/*`; the replica records at the host checkpoints only; the probes those of the device probe,
`replicas/<c>/probe/it` with the step of the copy, [device.md](device.md) §6.2),
`replicas/<c>/residual_drift` (replica × host checkpoint, as above), `replicas/<c>/guard_root`,
`replicas/<c>/guard_cap`, `replicas/<c>/guard_box` (host checkpoint × family: the chain's guarded
sites in the interval, as below), `replicas/<c>/row_sweeps` (host checkpoint: the operation sweeps per device row in the
interval; the sweeps per step adapt), `replicas/record_every` (= `device_sweeps`) and `replicas/probe_slots` (probe slots per
chain on the device, 0 or 1). Both drivers: the guard counts of the operation sweeps
([device.md](device.md) §3), `device/guard_families`, `device/guard_sites` (real sites per row and
sweep of each family), `device/guard_root`, `device/guard_cap` and `device/guard_box` (family ×
chain × host checkpoint: sites held at $t = 0$ by the root guard, by the slope-jump cap and by the
box guard of the long-range storage families, a raised instant outside its box, in the interval up
to that checkpoint, summed over the chain's rows) and `device/guard_row_sweeps` (rows × sweeps the
counts cover; the rate of a guard is its count / (`guard_row_sweeps` × `guard_sites`)).
`device/scripts/run_device.jl` writes these per family into the `guards` table of
`summary_device.toml` (totals, the largest count of one checkpoint, the cap and box rates per line
move).

**CPU driver only** (`write_run_outputs`, appended to the same file):

| path | content |
|---|---|
| `prices/sampled`, `prices/lp` | sampled prices per node and finest step over all chains (€/MWh); LP duals when the reference LP (`init = "lp"`) is at the finest level |
| `prices/regions/<country\|system>/{mean,load_weighted,p_shed,p_dump}/{mean,se,trace}`, `regions`, `seasons` | sampled prices and shortage/surplus frequencies per region and meteorological season |
| `bias/theta`, `bias/a`, `bias/c`, `bias/online_updates` | bias coefficients (after the post-correction refit when `bias_post`; `a`, `c` per capacity coefficient of the bias level) and the observation counts of the online refits |
| `bias/level`, `bias/Dbar`, `bias/sample_steps` | level of the bias (0-based; the finest after the lift), the load normalization $\bar D$, the number of sample steps of $\bar{\mathbb E}$ |
| `co2/price`, `co2/price_trace` | tuned CO₂ price and its warmup trace (`co2_cap > 0`) |
| `adaptive/chain<c>/level<ℓ>/updates`, `transport_modes`, `shapes/<kind>_L<L>_season<s>`, `response/{nodes,beta_deficit,beta_surplus,units_per_node}` | learned quantities of the adaptive kernel per chain (season `s`: DJF, MAM, JJA, SON) |
| `weather/transition`, `weather/em_loglik` | fitted regime transition matrix and EM trace |
| `calibration/beta`, `lp_objective`, `lp_capacity` | temperatures $(\beta_k,\beta_v)$ and the reference LP |
| `config/levels` | the levels |
| `run/restarts`, `run/resumed_at_sweep` | resumes from a snapshot (0 for a straight run) and the fine sweep counter of the last one (−1: none, or resumed in the level-0 warmup) |

**Replica driver** (`sampler = "replicas"`, `run_replicas`): `chains_report` as above on the
replica mean of the monitored quantities per step (no `post/*`), then (`write_replica_outputs`):

| path | content |
|---|---|
| `replicas/carriers`, `replicas/feature_names`, `replicas/M`, `replicas/kappa_s` | carrier names of the k fields, names of the replica weather features, replicas per chain, $\kappa_s$ per k field |
| `replicas/tilt` | $(\lambda, \mu_\Phi, \sigma_\Phi)$ (NaN without a declared $\Phi$) |
| `replicas/<c>/ktot` | carrier totals of the shared capacities per step (MW; k field × step) |
| `replicas/<c>/knodes` | the shared capacities per node and step (MW; the k fields' support nodes stacked field by field × step: the input of a fixed-capacity LP, `solve_lp(...; kfixed)`) |
| `replicas/<c>/capex`, `op`, `shed`, `penalty`, `pfcost` | capex per step; per replica (replica × step) opex, shed (MWh), penalty and penalty-free cost (capex + generation + storage) |
| `replicas/<c>/weights`, `active`, `since`, `phi`, `moved` | per replica and step: drift weight $\omega_j$, active flag, steps since its last burst, $\Phi(x_j)$, whether its weather moved |
| `replicas/<c>/rs`, `fk` | per k field and step: interior-node means of the drift score $r\bar s_k$ and of $\beta_k\partial_kK$ |
| `replicas/<c>/eta_w`, `eps`, `inner`, `nclip`, `npclip`, `time` | Langevin step η per k field, the step ε in units of the capex stiffness, the operation sweeps per step, clipped drifts, clipped pair-exchange drifts (`langevin_pair_eta` > 0; 0 otherwise) (wall time, time of the replica loop) per step. In the device driver a record is a host checkpoint (every `device_sweeps` steps): `nclip` is that of the checkpoint's last step, `npclip` the sum over the steps of the interval (`replica_take_npclip!`); the clip rate per pair drift is `npclip` / (`device_sweeps` x pairs per step) |
| `replicas/<c>/features` | replica weather features per step, stacked replica by replica (feature × replica, step): annual mean load, capacity factors, residual load at the start capacities (mean, peak step, worst 7-step mean; GW), regime frequencies, regime switches |
| `replicas/<c>/probe/it` | per probe: (step, replica, adapted 0/1) |
| `replicas/<c>/probe/gap`, `rs_eq`, `rs_in`, `fk` | per k field and probe: gap/$\beta_k\partial K$, equilibrated and in-flight $r\hat s_k$, $\beta_k\partial K$ (interior means) |
| `replicas/<c>/probe/cost`, `eta_before`, `eta_after` | (opex, opex at equilibrium, shed, shed at equilibrium) of the probed replica; the step before and after the probe |
| `replicas/<c>/probe/dtilde`, `settled` | the probe's dispatch relaxation D̃ (nats per operation coordinate); per k field whether its tail settled (1/0) |
| `replicas/<c>/probe/eps`, `gamma`, `inner` | after the probe: ε and the capex stiffness Γ per k field, the sweeps per step |
| `weather/transition`, `calibration/beta`, `config/levels`, `run/restarts`, `run/resumed_at_sweep` | as for the chains driver (the step counter of the last resume) |

`summary_replicas.txt` next to `out` (collected by `hpc/collect.sh`): over the production
steps per chain the carrier totals (mean, sd, last), the last Langevin steps, the drift and the
probes' equilibrated scores and gaps in units of $\beta_k\partial K$, capex, penalty-free cost,
opex, shed, the mean number of active replicas and the replica weather features (mean, sd).

## 4. Caches

`<cache>/weather_<hash>.jls` (fitted weather model, Julia Serialization) and
`<cache>/lp_<hash>.h5` (reference LP solution), where `<cache>` is `ESM_CACHE_DIR`, else
`cache_dir`, else `<dirname(out)>/cache` ([config.md](config.md)); see
[architecture.md](architecture.md) §5 for the keys. Deleting them forces a refit or re-solve.
A miss is first looked up in the mirror (`ESM_CACHE_MIRROR`, `cache_mirror`) and copied in.
Entries are written as `.<name>.tmp-<pid>-<random>` in the same directory and renamed into
place; leftover temporary files are from killed writers and can be deleted.

## 5. State snapshots

The file `checkpoint` of the CPU and device drivers ([hpc.md](hpc.md) §7), HDF5, replaced atomically at
every write. Vectors are the coefficient vectors of the state at its level (the layouts of
[model.md](model.md) §2).

| path | content |
|---|---|
| `version` | layout version (1) |
| `phase`, `it`, `where` | `"level0"` or `"fine"`; sweeps completed in the phase (fine: above `mlda_warmup` is production); a readable description |
| `restarts`, `written` | resumes before the run that wrote it; Unix time of the write |
| `co2_price` | the CO₂ price μ at the time (tuned during the fine warmup with `co2_cap > 0`) |
| `config/seed`, `config/levels` | checked on resume |
| `nchains` | number of saved chain states (1 in the level-0 warmup) |
| `chains/<c>/level`, `m`, `z0`, `w/<j>`, `k`, `v` | the state: level ℓ, regimes, level-0 weather, innovations of levels 1…ℓ, capacity and operation coefficients |
| `chains/<c>/logtarget` | its log target at the time (for checks; recomputed on resume) |
| `chains/<c>/start`, `chains/<c>/Q` | fine phase: start kind and the monitored trace so far (quantity × sweep) |
| `co2/price_trace` | the CO₂ price trace of the fine warmup so far |
| `sampler/sigma_scale`, `sampler/gibbs/{wv,wz,wk}` | level-0 phase: carrier-scaling step sizes and slice widths |
| `device/driver` | device runs of the Metropolis driver (`device_sampler = "mh"`): `"mh"`; `it` counts host checkpoints |
| `device/residual_drift` | the same runs: the residual drift so far (chain × host checkpoint), continued after a resume |
| `device/guard_root`, `device/guard_cap`, `device/guard_box` | the same runs: the guard counts so far (family × chain × host checkpoint), continued after a resume (dropped if the family count changed) |

**Replica driver** (`write_replica_snapshot`, also of the device replica driver, so either
driver resumes from the other's snapshots; `read_snapshot` of the chains driver refuses it):

| path | content |
|---|---|
| `version`, `driver` | layout version (1), `"replicas"` |
| `phase`, `it`, `where`, `restarts`, `written`, `co2_price`, `config/seed`, `config/levels`, `nchains` | as above; `phase = "replicas"`, `it` the replica steps completed (above `mlda_warmup` is production; 0: after the initialisation) |
| `chains/<c>/start`, `replicas`, `Q` | start kind, number of replicas, the monitored trace so far |
| `chains/<c>/next_burst` | per replica the step of its next weather burst (`replica_window_hold`; absent with the hold off or before the first step) |
| `chains/<c>/eta_w`, `since`, `window`, `active` | Langevin step per k field; per replica steps since its last burst, whether it had a regime window, active flag |
| `chains/<c>/eps`, `gamma`, `inner`, `stall`, `gprev`, `shrunk` | the step in units of the capex stiffness and Γ per k field, the sweeps per step, the guard state per k field (unanswered shrinks, last \|mean gap\|, whether the last adaptation shrank); absent in older snapshots |
| `chains/<c>/trace/<key>`, `chains/<c>/probe/<key>` | the replica and probe records so far (the keys of `replicas/<c>/...` above) |
| `chains/<c>/replica/<j>/level`, `m`, `z0`, `w/<i>`, `k`, `v` | the state of replica j |

## 6. LP baselines (campaigns H2, H2b)

Small text files in the run directory (`dirname(out)`), collected by `hpc/collect.sh`
([validation.md](validation.md) §2.7). Costs in €/a, capacities in MW (storage: power), energies
in MWh/a.

**`scripts/lp_baseline.jl`** (our LP on historical years; `scripts/lp_reference.jl` writes the
older single-LP `summary_lp.toml` of the sampled-weather reference LP in the same place):

| file | content |
|---|---|
| `summary_lp.toml` | `years`, `weights`, `status`; `objective_eur_per_a` (capex + Σ w opex), `capex_eur_per_a`, `opex_eur_per_a`, `opex_by_year_eur`; `sampler_cost_eur_per_a` (objective + the cycling cost: about the sampler's cost at the LP solution, validation.md §2.7); `mean_stats` (weighted means of the per-year statistics); `capacity.<k field>.total_MW` and `.by_country_MW`; free-coordinate counts; LP size (`lp_variables`, `lp_constraints`), `seconds_setup`, `seconds_optimum`, `maxrss_MB`, threads; `ignored_model_terms`; commit, run id, data hash |
| `years.csv` | per year: `year, weight, opex_eur, co2_t, curtail_MWh, curtail_cost_eur, storage_cycling_MWh, cycling_loss_MWh, cycling_cost_eur, dump_MWh, energy_MWh_<carrier>…, shed_MWh` (storage energy: discharge) |
| `capacity.csv` | `carrier, country, MW` at the optimum |
| `mga.csv` | one row per MGA solve: `eps, target, sense, status, attempts, cost_eur, cost_rel_excess, total_MW, seconds` (status `OPTIMAL`, `feasible:<status>` for a primal-feasible point within the bound, or a failure with NaN values) |
| `mga_capacity.csv` | `eps, target, sense, carrier, country, MW`: every carrier's capacity per country at each extreme |
| `summary_mga.toml` | `envelope.eps_<ε>.<k field>`: `min_MW`, `optimum_MW`, `max_MW`, `status`; total time and memory |

**`scripts/pypsa_baseline.py`** (PyPSA on its network): `summary_pypsa.toml` (resolution,
snapshots, `total_cost_eur_per_a` = capex + opex in PyPSA's statistics, `objective_eur_per_a`,
`fixed_capex_eur_per_a` of the existing fleet, `co2_price_eur_per_t` = the cap's dual (with
`co2 = "dual"` the price the optimum and the MGA were solved at; then also `co2_dual_eur_per_t`,
`cap_total_cost_eur_per_a`, `cap_objective_eur_per_a`, `seconds_cap_optimum` of the cap solution),
`shed_MWh`, `energy_MWh` per carrier, `capacity.<group>.total_MW`, `.by_country_MW`, LP size,
times, memory), `capacity_pypsa.csv`, and with ε `mga_pypsa.csv`
(`eps, target, sense, status, cost_eur, cost_rel_excess, total_MW, seconds`),
`mga_capacity_pypsa.csv`, `summary_mga_pypsa.toml`. Groups: `onwind`, `solar`, `offwind`,
`gas`, `battery`, `H2` as in [validation.md](validation.md) §2.7.

## 7. Operation-mixing records (campaigns H15–H18)

`device/scripts/opmix_device.jl` ([device.md](device.md) §6.4, [../mixing_ladder.md](../mixing_ladder.md))
writes next to `out` (`dirname(out)`):

| file | content |
|---|---|
| `opmix/meta.h5` | `fields`, `field_support`, `scalar_names`; per scale class (field × time depth × space level) `class_field`, `class_tdepth` (−1 the annual mean, d ≥ 0 the bisection depth: block length ≈ T/2^(d+1) steps), `class_slevel` (`net`, `c<d>` between countries, `n<d>` between nodes of a country), `class_count` (coefficients in the class), `class_hours` (mean block length), `class_nodes` (median support of its spatial vectors), `class_offA`, `class_nA`, `class_offB`, `class_nB` (its rows in `coefA`, `coefB`); `coef_time`, `coef_space` (the basis indices of every tier-B coefficient); attributes `T`, `N`, `dt_hours`, the config, capacities, families, `A_EVERY`, `B_EVERY`, `KA`, `KB` |
| `opmix/seg_<k>.h5` | the records since the previous segment (written at every snapshot and at the end): `sweep` (the sweep after which a tier-A record was taken), `scalars` (scalar × chain × record: `op`, `gen`, `storage`, `shed` and `dump` in MWh, `penalty`, `co2`, `score_<k field>` (the capacity score summed over the field's units), `drift` (residual cache drift, MW)), `power` (class × chain × record, Float32: the mean square of all the class's coefficients), `coefA` (the first `KA` subsample coefficients of every class), `dt`, `ns` (device seconds and sweeps per call); `bsweep`, `coefB` (every `B_EVERY` sweeps: the whole subsample, at most `KB` per class) |
| `summary_opmix.toml` | the run (config, `sparse_pack`, capacities and their source, `weather_year`, `reference_level`, families, T, N, chains, sweeps, restarts, the record settings), the starts (`starts.A`, `starts.B`: operation cost, shed, dump, box penalty, generation and storage cost; the redispatched power and how often the line limits scaled it), `device_s_per_sweep`, `host_s_per_record` (this attempt's records split into `host_download_s_per_record` and `host_observe_s_per_record`), `compile_s` (the sum of the operation programs' compile seconds), `sweep_programs`, `sweep_program_families`, `sweep_program_compile_s` (the operation sweep as several compiled programs, device.md §4.1) and `sweep_launch_s_per_call` (host seconds per call spent launching them), `plan_s`, `redraw_s_per_call` (host seconds of a redraw, overlapped with the device calls), `redraws`, `redraw_wait_s`, `peak_host_memory_GB` (`Sys.maxrss`), `op_device_vs_host_rel_max` (device residual rebuild against `cost_parts` on the downloaded state), `moves_per_chain_sweep`, `guards` (root, cap and box counts per family, the cap and box rates per line move), `jump_caps`, `family_s_per_sweep` (with `FAMTIME=1`), `analysis` (records, lags, the slowest class per field, per scalar τ, meeting sweep, sd; `gaps`: the block-centre sweeps of the gap readout per tier) |
| `opmix/seg_<k>.h5` `score`, `opmix/meta.h5` `score_*` | per tier-A record the per-unit capacity scores in drift units (r s_u/f_u, f_u = β_k ∂K/∂k_u the unit's capex force, r = β_k/β_v: the drift difference in units of the capex force, the units of the probe gap) of every k field projected on its Haar basis of the partition (`score`: coefficients × chains × records, Float32; meta `score_knames`, `score_field`, `score_level` (net, c*, n*), `score_nodes`, `score_support`). Records made before them lack both: `read_record` returns `score = nothing` and the analysis skips the table |
| `summary_scores.csv` | per k field and space level (`kind = class`) and per net and country coefficient (`kind = coef`): the starts' means over the analysed segment, their difference D in drift units with its standard error (σ and τ of the within-chain series), `max_absD`, `max_z`, `below_tol` (max \|D\| < 0.1, the probe's gap tolerance), `below_3se`, `tol_sweep` (from which sweep on every coefficient of the class stays below 0.1), the largest block gap per block (`gapmax_b`) and `summary_gaps.csv`'s columns (meeting, e-folding, `rmed_b`, `rmax_b`) |
| `summary_scales.csv` | per scale class: `field, tdepth, block_hours, slevel, nodes, ncoef, nsub`, over the tier-B subsample `tau_max, tau_med` (sweeps), `n_unresolved` (drifting ones included), `n_drifting`, from tier A `dec1_min, dec1_med` (1 − ρ at the tier-A lag), `meet_max` (the latest meeting sweep of the subsample, −1 none), `n_notmet`, `sd_med`; the class power's `pow_tau, pow_unresolved, pow_drifting, pow_dec1, pow_meet`; `tierA_tau_max, tierA_unresolved` |
| `summary_scalars.csv` | per scalar: `tau, unresolved, drifting, zdrift` (the drift over its standard error), `dec1, meet_sweep, sd, drift`, the two starts' means over the last tenth |
| `summary_gaps.csv` | the gap between the two starts over the run (`write_gaps`, [../mixing_ladder.md](../mixing_ladder.md) §4): rows `kind` = `class` (per scale class, its tier-B subsample), `pooled` (per field and space kind `net`, `country`, `node`: the tier-B coefficients of the seasonal classes, time depths −1…2, `tdepth` = `-1..2`) and `scalar` (per global scalar, every tier-A record); columns `field, tdepth, block_hours, slevel, ncoef, n_notmet` (meeting rule as in `summary_scales.csv`), `over` (`unmet`: the block statistics over the unmet coefficients; `all` when every one met), `last_first` (median over the unmet coefficients of gap(last tenth)/gap(first tenth)), `efold_med` (median e-folding of the gap in sweeps, over the unmet coefficients with a finite one), `n_efold`, `rmed_1 … rmed_10` and `rmax_1 … rmax_10` (median and maximum of gap/within-start spread in each tenth of the run) |
| `family_cost.csv` | (`FAMTIME=1`) per family alone: rounds, sites per round, moves per chain and sweep, compile seconds, seconds per sweep, µs per move |
| `snapshot.h5` | (`checkpoint`, not archived) `theta`, `omega`, `uc`, `e`, `u` (chain × step × item) and `counters/` (`sweep`, `nseg`, `restarts`, `device_s`, `host_s`, `guards`) |

`scripts/mixing/opmix_scales.jl run` writes the three summaries again from a record, `gaps <run dir> <out dir>`
`summary_gaps.csv` alone from the tier-B record and the scalars (an archived record is only read);
`scripts/mixing/opmix_scales.jl ladder` writes `ladder.csv` (per ladder, scale key and run: x,
τ in sweeps and device seconds, unresolved, the fitted exponent and its standard error) and
`ladder.toml` (per ladder the slowest class per field).

## 8. Replica criterion (campaigns H21, H28)

`scripts/replicas/criterion.jl <out dir> <run dir> ...` ([testing.md](testing.md) `test_replica_criterion.jl`;
estimators and their exact rules in the header of `scripts/replicas/criterion_lib.jl`) reads the
replica records of a run (`out.h5`: `replicas/<c>/ktot`, `knodes`, `inner`, `time`, `probe/*`,
`chains/<c>/start`, with `config.toml` and `summary_device.toml` next to it; for a run without
`knodes`, the country totals among the monitored quantities `chains/<c>/Q`, which give the net and
country contrasts) and writes per run `<out dir>/<run>/`:

| file | content |
|---|---|
| `carriers.csv` | per carrier: the production means of the low and high starts, the pooled spread `s_pool`, `z` = \|gap\| / `s_pool`, `met_prod` (z ≤ 1: the rule of H13, H14), the meeting step (blocks of about 10 records agreeing within 2 `s_pool`, from which 90 % of the later blocks agree; −1 not met), its wall seconds and GPU-hours |
| `contrasts.csv` | per k field and space level of its Haar basis of the partition (`net`, `c<d>` between countries, `n<d>` between nodes of a country): coefficients, not met, latest and median meeting step, largest production z, rms gap relative to the field's total, GPU-hours, `source` (`knodes`, or `country totals (Q)`: no node level) |
| `lag.csv` | per chain and carrier: production mean and SE of the probes' gap/β_k∂K, mean D̃, probes, sweeps per step at the end and over production |
| `cost.csv`, `criterion.toml` | device and host seconds per step by part (`device_profile_seconds`), the wall seconds per step of the production records, the host share, compile seconds, meeting steps and GPU-hours of the slowest carrier and of the slowest coarse contrast, N, T, rows |

and across the runs `ladder.csv` (per run: N, T, rows, seconds per step, host share, sweeps per
step, the meeting steps and GPU-hours) and `ladder_fits.csv` (per column and axis, N at equal T
and T at equal N: the points and the exponent of the log–log fit where three rungs exist).

A device run stopped before its end (the job's time limit, exit 75) has no `out.h5`, only its snapshot.
`scripts/replicas/snapshot_out.jl <run dir> <out dir>` writes from `snapshot.h5` an `out.h5` in the layout
above (the records so far; no `convergence/`, `device/`, `device_profile/`), a `config.toml` whose
`nsamples` is the production steps recorded (criterion.jl takes the production length from it) and
`partial.toml` (the original `nsamples`, the recorded warm-up and production steps, the snapshot's place).
`scripts/replicas/sep_tau.jl` (environment `SEP_RUNS`, `SEP_ARCH`, `SEP_CRIT`, `SEP_OUT`) gives the sweeps
per independent capacity sample per carrier (level median of the largest integrated autocorrelation time of the
Haar coefficients in production, times the production sweeps per step; `tau_table.txt`).

**Start-pair test** (campaigns H28, H30; [sampler.md](sampler.md) §11.1, planted starts). Chains planted on the two sides of
a known slow coordinate (`replica_start_from`; the group of an entry is the chain's start kind, `chains/<c>/start`)
are judged by the decay of the gap between the two groups. `scripts/replicas/gap_relax.jl [--pool] [--window prod|all]
[--groups A,B] [--key <observable>]... <out dir> <run dir> ...` ([testing.md](testing.md) `test_gap_relax.jl`; the rules in the header of
`scripts/replicas/gap_relax_lib.jl`) reads `replicas/<c>/knodes`, `ktot`, `row_sweeps`, `chains/<c>/start` and
`config.toml`; a group is a start kind or a union `A1+A2` of start kinds. Observables: the solar placement
x = (k_NL1 1 − k_DE1 9)/(k_NL1 1 + k_DE1 9) (only where the system has both nodes), every net and
country-level Haar coefficient of every k field (the solar one separating NL1 1 from DE1 9 marked `nlde`), the
carrier totals. The **key observables** (verdict lines and series) are x, the `nlde` contrast and the solar total,
and those named by `--key` (a name with or without the `nlde` mark). Per observable the gap g(t) = mean_A − mean_B over the chains; on the window (production by default)
g0 (head) and g_end (last third); **met** when \|g_end\| < 2 s_pool (s_pool the within-group spread over the last
third); **informative** when the start gap is resolved (z0 = \|g0\|/s_pool ≥ 2); the rate λ of a log-linear fit on the
stretch above the noise (2 se(t) from the chain spread), τ_fit = 1/λ; the decay bound τ_pt = Δt/ln(g0/g_end) and the
lower bound τ_lb with g0 and g_end moved by 2 bootstrap sd against the decay; errors from a bootstrap over the chains
within each group; the chains that crossed (position past half-way between the groups' starts). Writes per run (or
`pool`) `<out dir>/<name>/`:

| file | content |
|---|---|
| `gap_relax.csv` | per observable: `g0, g_end, s_pool, z0, informative, z_end, met`, `lambda_per_step` with its bootstrap sd and 95 % interval, `tau_fit_steps` and its interval, `n_fit` (records fitted), `tau_pt_steps`, `tau_lb_steps`, `dt_steps`, `sweeps_per_step` (production row sweeps per step, what the program ran; with `--pool` the mean over the runs), `tau_fit_sweeps`, `tau_lb_sweeps`, `crossed` (chain indices), `chain_sweeps_per_step` (mean over the chains of their own production sweeps per step, `inner`), `tau_fit_chain_sweeps`, `tau_lb_chain_sweeps` |
| `gap_series.csv` | per record (step) g(t) and se(t) of the key observables |
| `gap_relax.toml` | groups and their chains, window, records, both sweeps per step, the verdict lines of the key observables, the observables not met and the informative ones |

**Start-memory estimator** (campaign H30; the pooled readout of planted starts). `scripts/replicas/start_memory.jl
[--key <contrast>] [--horizon <steps>] [--ref <steps>] [--base <out dir> --ratio <F_log>,<F_prop>] <out dir> <run dir>
...` (definitions: the header of `start_memory_lib.jl`; [testing.md](testing.md) `test_start_memory.jl`). All run dirs
are pooled (one rung). A chain's source is its `replica_start_from` entry (snapshot path and chain), its planted value
the node capacities of that snapshot chain, so the snapshots must be readable (`read_snapshot_capacities`). A(t) is the
regression of the chains' state at step t on the planted values, pooled over the net and country Haar coefficients of a
set (`solar`, `solar-key` without the `--key` contrast, `onwind`, `all`), each in units of its spread over the chains in
the last third. B(t) = A(t)/A_ref with A_ref the mean over the records up to `--ref` steps (default 100; 0: from the
planted state). Ā is the mean of B over the horizon H, τ the single exponential with the same mean; errors from a
delete-one-chain jackknife stratified by source (at least 2 chains a source). With `--base` (this script's out dir of
the baseline) each set is tested against the baseline for two ratios F of the relaxation times, Ā of the rung over
h_r = H min(F, 1) against the baseline's over H min(1/F, 1): verdict `grows` (slower than F_log times), `flat` (not that,
and faster than F_prop times) or `undecided`, in steps and in per-chain sweeps. Writes:

| file | content |
|---|---|
| `start_memory.toml` | runs, chains, sources, horizon, reference, sweeps per step (per chain: `inner`; program: `row_sweeps`); per set: `coefficients`, `mean_memory`, `se`, `df`, `reference_memory`, `tau_steps`, `tau_chain_sweeps`, `tau_program_sweeps` with 95 % intervals, `late_memory` (mean B over the last third), alternative estimators (`alt_tau_planted`, `alt_tau_exp`, `alt_tau_exp_production_free_amplitude`, `alt_tau_late`); with `--base`: `tau_over_base_*`, `t_log_steps`, `t_prop_steps`, `verdict_*`, `proportional_rejected_*` |
| `start_memory.csv` | A(t) and its error per set and record |
| `start_memory_terms.csv` | per set and chain: its source and its term of A(t); what `--base` reads |

`scripts/replicas/planted_check.jl [--key <contrast>]... <config> [k:]<snapshot> ...` prints, per chain of a replica
snapshot, the start kind, where the system has the two nodes x with its basin (NL x > 0.5, DE x < −0.5) and their
solar capacities, the coefficient of every `--key` contrast (GW; `"<carrier> c<d>#<j>"`), the carrier totals and the
adaptation state: the check of the states a planted start would take. A `k:` argument is read as a capacity-only
start reads it (capacities only; the snapshot's time levels may differ from the configuration's).

## Run records of the cluster runs

| file | content |
|---|---|
| `stages.csv` (run directory) | `attempt, stage, wall_s, cpu_s, cpus, threads, start, end`: wall and CPU seconds per stage and attempt ([hpc.md](hpc.md) §6) |
| `campaigns/<id>/cost.csv` | `level` (campaign, run, stage, device), `run_id`, `stage`, `attempts`, `wall_h`, `alloc_core_h`, `cpu_h`, `gpu_h`, `energy_kwh`, `status`, `note` (`hpc/cost_table.jl`) |
