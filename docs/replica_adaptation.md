# Adapting the Langevin step of the replica sampler: diagnosis and proposal

Development note (not a system description). Status: analysis by a subagent (Fable), 2026-11-07,
from experiment E32 (docs/experiments.md); a proposal, nothing of it is implemented. Data and
scripts of the experiments: `results/e32_replica_lag/` on the cluster clone (not in git); the
`scratchpad/` paths below refer to that directory. "H5" below means a new validation campaign
(the id H5 is taken by the device campaign); not prepared. Inputs: `docs/system/sampler.md` §11,
`docs/system/ensemble.md` §3–4, `src/replicas.jl`, campaign H4 (summaries, run logs), the
per-probe records extracted by the main session (`scratchpad/h4_probes/*.csv`) and its long
probes from the daily-low end snapshot (`scratchpad/longprobe/d_low.csv`). Experiment 3
(arms A/B/C, weather vs capacity follow) was running when this was written; §7 says what it
should settle.

## 0. Summary

**Diagnosis.** The probe gap of a carrier is not the lag of its dispatch behind its own
capacity step. It is the carrier's *sensitivity* to a dispatch non-equilibrium that is shared by
all carriers and re-created every step: `follow_capacities!` (and the weather bursts) inject
about 1.3e6 MWh of shedding per step into every replica (one-sided: capacity decreases in
deficit hours at nodes whose dispatchables have no headroom), one operation sweep removes
about 90 % of it, and the remainder compounds to a steady-state residual 20–100× the
equilibrium shedding, at 3000 €/MWh. The scores that enter the drift are taken from that state.
A battery schedule that charges in such an hour, or a gas unit at capacity in it, has a
score off by a capex unit; the renewables' scores barely notice. So gap_battery ≈ −1 and
gap_gas ≈ +0.5 at *any* η_battery, η_gas; they depend on the renewables' per-step noise
(√(2η) ≈ 4–5 % per node), on the bursts, on the sweep budget and on the system's flexibility
(the 6-hourly chain with 71 GW of batteries is the one clean case). The per-carrier loop has the
wrong coupling matrix: it grew the renewables' steps (small own gaps) and killed the battery's
and gas's (ε = η Γ down to 2e-5, relaxation time ~50 000 steps). On top of that the thresholds
0.05/0.10 on a 3-probe mean are below the noise floor of the battery and gas gaps (sd 0.4–0.9
per probe), so the rule would have shrunk them with probability ≈ 1 even with zero bias.
The same non-equilibrium biases the *stationary* capacities (an η-independent score offset δ
multiplies a carrier's effective capex by 1 − δ: gas at half its capex, batteries at double),
which no step size cures.

**Proposal** (§4): separate the two concerns the present rule conflates.
(i) The step: per carrier ε_f = η_f Γ_f with Γ_f = (k̄_f + κ_f) β_k c_f (the capex stiffness in
w), one common ε₀ = 0.02, bounds [2e-3, 0.1], clip in units of the noise sd. In H4 terms this
is the renewables' step as found, gas ×100, battery ×500–1000.
(ii) The dispatch budget: adapt the number of operation sweeps per step (`replica_inner`, or a
repair pass inside the following map) to the probe's cost relaxation D̃ = β_v(op_in − op_eq)/n_v
(H4 daily ≈ 10 per operation coordinate; the clean 6 h case ≈ 1), warmup only, frozen in
production.
(iii) The per-carrier gaps become a significance-gated guard (t-ratio and threshold, n = 6
probes) with a stall detector (two shrinks without a response ⇒ stop and flag), not the
controller.

**Evidence** (§2): experiments 3 and 4 settle the mechanism: weather frozen = the run (B = A);
capacities frozen → the shedding decays to equilibrium in 10–16 steps and the battery score
to its equilibrated value (C); renewables frozen → clean drift (D); renewables alone → the full
injection and the full battery/gas bias (E); three sweeps per step repair the shedding but
not the battery score averaged over the sweeps (F): the storage score relaxes over ~10 sweeps,
so the drift must use the last sweep's scores and needs 5–10 sweeps per step at the present
injection, or a following map that does not inject (§4.3).

Experiment 5 confirms the compounding prediction (last-sweep battery score 0.34 at inner 3,
0.77 at inner 5 against 0.87 equilibrated; cost 0.9 s per replica sweep) and identifies the
in-flight excess as the `penalty` term of CostParts (1.5–3e10 € in every replica, ≈ 0 at
equilibrium; 1e12 in one stuck replica of the daily-low run), which is available per replica
and step and so gives a probe-free non-equilibrium indicator for the gate and the sweep budget.

**Experiments still open** (§7): a repair-pass prototype (E6), the stuck replica's term, E5
(η-independence at fixed state, optional now), then a 6-run validation campaign (§6) to validate by
mixing from far-apart starts.

## 1. The step as a two-timescale, stale/noisy-gradient Langevin scheme

### 1.1 Dimensionless form

Per node of k field f, with k + κ = e^w, Γ := (k + κ) β_k c_f (c_f the annuity, `fk` in the
records) and σ := r ŝ/(β_k c_f) (the normalised sampled score, `rs/fk`), the step
w' = w + η[(k+κ)(−β_k c + r ŝ) + 1] + √(2η) ξ reads

    Δw = ε (σ − 1) + ε/Γ + √(2ε/Γ) ξ,      ε := η Γ.

ε is the step in units of the capex stiffness. The log-density in w has, at a stationary
point (Γ(σ_eq − 1) = −1), the curvature H = 1 + Γ e_f with e_f = −∂σ_eq/∂w the elasticity of
the marginal value (≈ 1 where the value falls as 1/k). So the ULA relaxation time is
≈ 1/(ε e_f) steps and the stationary spread in w is 1/√H.

Γ in H4 (interior-node means, production): onwind 29.5, solar 29.7, offwind 27.9, gas 8.7,
battery 0.86 (10 GW) / 2.0 (29 GW), H₂ 3.8 (6 h: battery 1.1 / 4.5, H₂ 5.2). The final H4 steps
in ε: onwind 0.044, solar 0.026, offwind 0.012, H₂ 0.008, gas 1.7e-4, battery 1.7e-5 — relaxation
times 23, 38, 83, 130, 5 800 and 58 000 steps against 3 000 production steps. The initial
η = 5e-4 was already 0.015 for the renewables but 4e-4 for the battery: the common η is a
30× mis-preconditioning before any adaptation. The floor η_min = 2e-5 protects nothing physical;
a floor should bound the relaxation time (ε_min), not η.

### 1.2 What a wrong score does to the stationary measure and the mixing

Write the score the step sees as σ = σ_eq(k) + δ + n_t with δ an η-independent offset and n_t
noise (variance V, integrated autocorrelation time τ_n steps), and let the dispatch respond to
the capacity motion with a delay τ_v steps.

- **Offset δ_f**: the drift Γ(σ_eq − 1 + δ) + 1 is the gradient of log ρ_K + β_k c_f δ_f k_f,
  i.e. the carrier's capex is multiplied by (1 − δ_f). H4: gas δ ≈ +0.5 (half capex, overbuilt),
  battery δ ≈ −1 (double capex, underbuilt). This is a bias of the stationary measure, first
  order, and independent of η; no step rule can remove it, only hide its rate of approach.
- **Noise** (SGLD without correction): extra diffusion ε²V τ_n per step against the Langevin
  noise 2ε/Γ, so the temperature is inflated by 1 + ε Γ V τ_n/2. Renewables in H4
  (V τ_n ≈ 0.1, Γ 30, ε 0.04): +6 %. Battery with the present dispatch noise (V τ_n ≈ 30–70 in
  drift units): at ε = 0.02 about +30–60 %, at ε = 0.005 about +10 %; with an equilibrated
  dispatch V drops ~100× and the ceiling disappears. This gives an honest *noise ceiling*
  ε_f ≤ δ_n/(Γ_f V_f τ_n) (δ_n ≈ 0.3), estimable online from the per-step drift records.
- **Stale score** (delay τ_v, the dispatch following the capacity with a lag): for
  dx = −a x(t − τ) dt + √2 dB the stationary variance is (1 + sin aτ)/(a cos aτ) ≈ (1 + aτ)/a, so
  the spread is inflated by 1 + ε e_f τ_v. The lag criterion is ε τ_v ≪ 1 — the delay counts in
  units of the capacity's own relaxation time. The *mean* of the lag-induced gap in stationarity
  is second order (E[σ(w_{t−τ}) − σ(w_t)] = ½ σ'' Var(Δw) = O(ε τ_v/Γ)); the first-order term
  ∝ τ_v ⟨dw/dt⟩ is nonzero only while the chain drifts (the approach phase). This is why a
  per-carrier gap can be small for a carrier that is stationary and still lagging.
- **Discretisation**: O(ε) bias of ULA; ε ≤ 0.1–0.2 is the usual range; the drift clip must
  scale with the noise (|clip| = c √(2η)), otherwise a strongly forced carrier gets a
  truncated drift and full noise and its density widens (the fixed 0.02 equals the noise sd at
  η = 2e-4 and is a third of it at η_max).

### 1.3 What the gap actually measures, and why it is cross-coupled

gap_f = ⟨σ_in⟩ − ⟨σ_eq⟩ with σ_in from the state one sweep after the last perturbation. Let a
perturbation leave an excess r(n) after n sweeps (shedding, overloads: one-sided penalties at
c_shed = c_viol = 3000 €/MWh). With a fresh perturbation every step and n_s sweeps per step the
in-flight excess at the moment the scores are taken is the compounded residual

    R(n_s) = Σ_{m ≥ 1} r(m n_s).

The injection r(0) of a capacity change Δk at a node is Σ_t c_shed (|Δk| cf_t − headroom_t)_+
over deficit hours: linear in |Δk| once the headroom is small, so its expectation over the
Langevin noise scales as E|Δw| ∝ √(2η): quartering η halves the injection while the mixing slows
fourfold; n_s sweeps cut R by the decay curve, which is faster than 1/n_s (§2.3), at a cost
linear in n_s. The gap of carrier f is then

    gap_f ≈ S_f · R + (own lag of f) + (burst transient),

with S_f the sensitivity of carrier f's score to residual shedding/overload hours: large for
storage schedules and for gas at capacity (one residual shedding node-day is worth
24 h × 2880 €/MWh ≈ 1.6 capex units of gas at that node), small for renewables (the residual
sits in calm, dark hours). R is driven by the carriers with the largest √η and the softest
following map, i.e. the renewables; it is not a function of η_f. A per-carrier loop on gap_f
with η_f therefore acts on the wrong variable, and in H4 it acted in the wrong direction on
every carrier.

## 2. The H4 evidence

### 2.1 Per-probe statistics (production, from the extracted records)

| | battery daily (4 runs) | battery 6 h high / low | gas (6 runs) | renewables | H₂ |
|---|---|---|---|---|---|
| gap mean | −0.94 … −1.42 | −0.04 / −0.29 | +0.43 … +0.60 | −0.075 … +0.066 | ≈ 0 (outliers) |
| gap sd per probe | 0.44–0.90 | 0.18 / 0.56 | 0.40–0.71 | 0.04–0.13 | 0.08–1.6 |
| SE of the mean (n 73–129) | 0.05–0.09 | 0.02 / 0.06 | 0.04–0.08 | 0.005–0.014 | |
| P(3-probe mean > 0.10) | 0.98–1.00 | 0.20 / 0.96 | 0.79–0.96 | 0–0.45 | |
| in/fk, eq/fk | ≈ −1, ≈ 0 (see 2.2) | 1.17/1.21, 1.69/1.98 | 0.55–0.78 / 0.05–0.26 | 0.91–1.01 / 0.88–1.05 | 0.1–0.6 / 0.2–0.6 |
| r(in, eq) per probe | 0.80–0.99 | 0.94 / 0.96 | 0.63–0.80 | 0.3–0.9 | |
| η at the floor | yes | no / yes | yes | no | no |

- The battery and gas gaps are many standard errors from zero *and* their per-probe sd is
  4–10× the renewables'. The thresholds 0.05/0.10 on a 3-probe mean (SE 0.25–0.5 for the
  battery, 0.23–0.41 for gas) fire with probability ≈ 1 even at zero mean: from 5e-4 the floor
  is reached after 9 shrinks = 540 steps; the logs show ≈ 700. Candidate (a) holds by itself.
- The gaps do not fall as η → η_min; the warmup "gap vs log η" correlation for the battery is
  *positive* (r = 0.47–0.58: |gap| grew from 0.1–0.4 at η = 5e-4 to 1–3 at 2e-5), but
  corr(log η, step) = −0.82 … −0.95, so this is time, not η: shedding grew over the warmup
  (corr(shed_in, step) = +0.23 … +0.53) as gas came down from 233 GW. The gas gap is flat in η
  across the warmup bins (+0.2 … +0.7). Candidate (b), η-independent, holds — but with the
  mechanism of §1.3, not a short probe (2.3) and not continuous weather moves
  (`replica_theta` = 0 in H4; the Config default).
- r(in, eq) ≈ 0.96–0.99 for the battery: the 30 probe sweeps move its score by far less than
  the probe-to-probe spread (sd_in ≈ sd_eq ≈ 2–5). The daily-low M8 run has the largest spread
  (5.0) because one of its replicas is stuck (2.4).
- (c) is minor: `fk` is the constant annuity per MW inside the box (no node of gas or battery
  sits at a bound; the box is 1.5× the nodal peak, 9.6 GW median, against 4.5 GW gas and
  0.25–0.7 GW battery per node); the interior mask only drops nodes below 50 MW. (d): gas is
  genuinely overbuilt (eq/fk 0.05–0.26 at 155–185 GW with 72 GW of firm hydro/nuclear/PHS), its
  positive gap is the mirror image of the battery's (§1.3), not a bound effect.

### 2.2 The in-flight dispatch is never near its equilibrium

From the probe records (production means): op_in − op_eq = 3.0–3.7e10 € per daily probe
(op_in 6e10–1e11), 1.2–1.5e10 € at 6 h; shed_in 2.1–2.5e6 MWh against shed_eq 2–4e3 MWh
(daily), 6.7e5–1.0e6 against 2e4 (6 h). In nats, β_v Δop ≈ 1.2–1.5e6 per daily replica and
5–6e5 per 6-hourly replica; against the operation coordinate count at the level (very roughly
1.2e5 daily, 4.7e5 six-hourly) that is D̃ ≈ 10 and ≈ 1.1–1.3 excess nats per coordinate. The
one clean case (6 h high: battery gap −0.04, in = eq = 1.2) is the one at D̃ ≈ 1.

Consequence for the ensemble: the capacity drift of every carrier is evaluated on a dispatch
that carries 10–100× the equilibrium shedding, and the production means of H4 are stationary
points of the *in-flight* scores, i.e. where σ_in = 1: gas where σ_eq ≈ 0.5, batteries where
σ_eq ≈ 2 (the daily-low end snapshot shows σ_eq,battery = 0.87 with σ_in ≈ −0.2 … +0.7).

### 2.3 The relaxation curve (long probes, daily-low end snapshot, 4 replicas, frozen (k, x))

| sweeps after the follow | 0 | 1 | 2 | 3 | 5 | 7 | 10 | ≥ 15 |
|---|---|---|---|---|---|---|---|---|
| shed, MWh | 1.2–1.4e6 | 0.4–1.7e5 | 1–9e4 | 0.4–7e4 | 0.5–5e4 | 0.3–2e4 | 3–7e3 | 2.5–4e3 |
| σ_gas | +3.5 … +5.3 | −0.55 … +0.23 | ±0.8 | | | | ≈ 0 ± 0.3 | 0.05 ± 0.3 |
| σ_battery | 0.2 … 1.1 | −0.2 … +0.7 | 0.3–0.8 | 0.5–0.7 | 0.5–0.95 | 0.65–0.9 | 0.74–0.96 | 0.8–0.98 |
| σ_onwind | 2.6–2.8 | 0.7–0.94 | 0.65–0.9 | | | | 0.83–1.0 | 0.9–1.25 (creeping up) |

- The probe length is not the problem: the battery score is settled by ~15 sweeps; the probe's
  "eq" is a fair equilibrium (the renewables creep up by 0.05–0.1 over 100 sweeps: a slow
  transport mode, a 5–10 % underestimate of their marginal value in flight, tolerable).
- The follow alone injects 1.3e6 MWh of shedding per step; one sweep removes 90 %. With one
  sweep per step the compounded residual is R(1) ≈ 2.5–3e5 MWh (100× equilibrium; the run's
  pre-follow trace, ≈ 5e5 with the bursts, agrees), R(2) ≈ 8e4, R(3) ≈ 4.5e4, R(5) ≈ 2.7e4
  (10×), R(10) ≈ 7e3 (2–3×). The scores at sweep 0 (what the drift would see without any
  sweep) are off by 2–5 capex units for gas and the renewables.
- The sweep-1 battery score (mean ≈ +0.4 against eq 0.87) reproduces about half of the run's
  gap; the rest is the compounding and the bursts (exp. 3 arm C).

### 2.3b Instrumented steps (experiment 3: 20 steps from the same snapshot, 8 replicas)

Shedding per replica recorded after the weather move (_w), after the one operation sweep
(_s, where the scores are taken) and after `follow_capacities!` (_f); medians over replicas:

| arm | shed_f (post-follow) | shed_s (post-sweep) | battery σ_in, steps 1 → 10–20 | gas σ_in | weather moves |
|---|---|---|---|---|---|
| A, the run's dynamics | 5.8e5–5.9e6 every step | 2.8e4–2.3e5 | +0.4 → −0.5 … −3.7 | −0.9 … +1.0, erratic | 4 bursts in 160 replica-steps |
| B, weather frozen (θ = 0, no bursts) | 3.6e5–5.6e6, same as A | 2.2e4–2.2e5 | +0.55 → −0.6 … −3.4 | −0.35 … +1.65 | none |
| C, capacities frozen (η = 0) | = shed_s | 8.6e4 (1) → 2.1e4 (3) → 7e3 (8) → 4–9e3 (13–20) | 0.41 → 0.75 (4) → 0.86 (8) → 0.88–0.90 (16–20) | → 0 ± 0.3 | as A |

- B = A: the weather is not the source (bursts are rare and inject little: in C the four burst
  steps bump the median shedding by ~1e4 MWh, against ~2e6 per step from the follow).
- C: once k stops, the shedding decays monotonically to its equilibrium (~4e3) in 10–16
  steps, the battery score converges to its equilibrated 0.87, gas to ≈ 0, op from 4.47e10 to
  3.7e10. The in-flight state of A/B is a steady state of injection and partial repair.
- A/B: the post-follow shedding varies 16-fold between steps (3.6e5–5.9e6): the injection is
  one-sided in the sign of the per-node capacity noise, as §1.3 assumes. The post-sweep
  residual (8e4 median, 20× equilibrium) and the battery's in-flight score build up over the
  first ~10 steps: the compounding R(1) = Σ_m r(m) of §1.3, with r decaying over ~10 sweeps.
- The renewables' own in-flight scores stay at 0.7–1.3 (equilibrium ≈ 1): S_f small, as §1.3
  needs; the battery's and gas's swing by ±1–3: S_f large.

**Attribution (experiment 4, 20 steps; medians over replicas, steps ≥ 6).**

| arm | post-follow shed | post-sweep shed | battery σ_in | gas σ_in | onwind / solar σ_in |
|---|---|---|---|---|---|
| D: renewables' η = 0 (gas, battery 2e-5, H₂ 2e-3) | 3.5e4 | 1.5e4 | 0.88 (= eq 0.87) | 0.29 | 0.93 / 0.80 |
| E: only the renewables move (run's η) | 1.8e6 | 7.5e4 | 0.25 | 0.51 | 0.96 / 0.95 |
| F: run's η, inner = 3, scores *averaged* over the sweeps | 2.9e6 | 1.3e4 | 0.10 | −0.08 | 0.91 / 0.88 |

- The renewables' follow is ≈ 97 % of the injection (1.8e6 against 3.5e4 per step); with them
  frozen the drift is clean (battery at its equilibrium, gas within noise of ≈ 0). The
  battery's −0.6 and gas's +0.4 in E are the cross effect of §1.3 alone; the battery's and
  gas's own steps at the floor inject nothing (yet still move their capacities visibly:
  gas 181.4 → 180 GW, battery 10.8 → 11.0 GW in 20 steps of D).
- F: three sweeps per step bring the post-sweep shedding to D's level, but the battery score
  averaged over the three sweeps is still biased by −0.8. The battery score relaxes more
  slowly than the shedding: from the long probe (2.3) its deficit below equilibrium after
  n sweeps is d(n) ≈ 0.47, 0.27, 0.24, 0.15, 0.11, 0.11, 0.08, 0.05, 0.02 (n = 1 … 10; the
  storage schedule re-optimises after the shedding is gone). Compounding as in §1.3 with the
  *last* sweep's score gives a steady bias ≈ Σ_m d(m n_s): −1.6 (n_s = 1; measured −1 … −1.4),
  −0.4 (3), −0.15 (5), −0.03 (10); averaging over the sweeps adds the mean of the fresh
  deficits (0.33 at n_s = 3), which reproduces F's −0.8. Hence: last-sweep scores are
  essential, and the battery needs n_s ≈ 5–10 at the H4 injection; shedding alone is a lagging
  indicator of the battery's equilibration.

**Experiment 5 (inner 3 and 5, last-sweep scores, 10 steps, medians over replicas).**

| | shed after the last sweep | battery σ_in last / averaged | gas σ_in last / averaged | onwind last | cost, 8 replicas, 4 threads |
|---|---|---|---|---|---|
| inner 3 | 1.25e4 (4× eq) | 0.34 / 0.12 | −0.40 / 0.04 | 0.87 | 23 s per step |
| inner 5 | 4.2e3 (1.4× eq) | 0.77 / 0.65 | −0.09 / −0.01 | 0.94 | 35 s per step |
| equilibrium | ≈ 3e3 | 0.87 | ≈ 0 | 1.0–1.1 | (0.9 s per replica sweep) |

The compounding prediction (last-sweep battery 0.47 at inner 3, 0.72 at inner 5) holds within
0.1; averaging over the sweeps costs 0.1–0.2 at inner 5 and 0.2 at inner 3. Inner 5 brings
the battery within 0.1 of its equilibrium, i.e. to the renewables' level of lag.

**The excess is the penalty term.** CostParts at the snapshot: every replica carries
`penalty` = 1.5–3.0e10 € (≈ 28 % of op; `gen` 2.8–3.9e10, `storage` 1.4e6, shed 1.2–2.2e6 MWh),
and op_eq after the probe ≈ gen, so the penalty (the c_viol terms: utilizations and states of
charge outside their boxes, storage power beyond the rating, line overloads, commitment walls)
is ≈ 0 at equilibrium. The in-flight excess of 2.2 is therefore ≈ penalty + c_shed·shed, and
`s.parts.penalty`, `s.parts.shed` are available per replica and step without a probe: a
probe-free, per-replica non-equilibrium indicator (used in §4.1 items 1 and 4).

**The bursts (arm C, the four replicas that burst within the 20 steps).** A burst injects
2.5–8.4e6 MWh (shedding after the weather move), decaying by a factor 0.6–0.85 per sweep: the
smaller bursts are at ~1e4 after 7–8 single-sweep steps, the largest (8.4e6) is still at 2.9e5
(100× equilibrium) with σ_gas ≈ 1.9 after 11 steps. The gate's relaxation indicator (half-window
difference < 0.3 in capex units) passes such a slowly decaying transient (σ_gas 2.7 → 2.7 →
2.7 → 1.9 over four steps), so a replica can enter the drift at `gate_min` = 10 with 100×
the equilibrium shedding. This is the second, smaller injection into the drift; the probe
candidate (since ≈ 34) is clean of its own burst, the drift average over the 3–4 active
replicas is not.

### 2.4 A stuck replica

Replica 6 of the daily-low snapshot carries op ≈ 1.04e12 € that 120 sweeps do not touch, with
normal shedding, normal `gen` and `storage` and normal scores: CostParts puts the whole excess
in `penalty` (1.0084e12 against 1.5–3e10 for the other replicas), i.e. a trapped box or limit
violation (a unit, link or line with its whole trajectory outside its box; `slevel` would lift
a ≥ 24 h store, batteries and the small PHS units have no level move; a link or line overload
would need the transport moves). It inflates the daily-low run's opex mean (2.0e11, sd 8.6e11)
and its score spreads, and it pollutes the drift whenever it is active (its scores are normal
only because the trapped term does not depend on the capacities that are probed). Not a
step-size matter and not a priority for this report; it needs its own ledger row. To locate it:
per unit class the sum of the clamped excess of model.md §3 from the state (storage
Σ_τ c_v w h |e − cl(e)|, generators Σ_τ c_v Δt w |ω − cl(ω)| (+ the UC walls), links
Σ_τ c_v Δt cap |u − cl(u)|, lines Σ_τ c_v Δt s_e ψ(u_e)) using `LocalCost`'s per-unit
utilization matrices, ranked; the largest term names the trapped object and the missing move.

### 2.5 Verdict on the candidates

(a) yes, by itself sufficient for the freeze; (b) yes, η_f-independent, mechanism = the
per-step re-injection through the following map, established by experiment 3 (B = A, C
decays): not the probe length (2.3), not continuous weather moves (`replica_theta` = 0), the
bursts a minor contributor; (c) no; (d) no, gas's gap is (b)'s mirror image; plus (e) the
cross-carrier coupling of §1.3, which makes a per-carrier gap controller ill-posed (the
battery's and gas's gaps are driven by the renewables' √η, exp. 4 D/E to confirm), and (f) the
stuck replica.

## 3. What the adaptation should control

Three quantities with three different levers:

1. **How fast capacities move**: ε_f (discretisation and mixing). Its right value is set by
   ULA theory (ε ≈ 0.02–0.1) and by the noise ceiling; it hardly needs a probe. The
   preconditioning by Γ_f is the main fix for the battery and gas.
2. **Whether the dispatch keeps up**: the shared non-equilibrium R, measured per probe as the
   cost relaxation D̃ = β_v (op_in − op_eq)/n_v (and the shedding ratio shed_in/shed_eq as a
   second diagnostic). Its lever is the sweep budget per step (`replica_inner`), or a repair
   pass in the following map, or a following map that does not inject; reducing ε is the
   least efficient lever (√η).
3. **Per-carrier lag**: the gap, significance-gated, as a guard on ε_f once (2) is in hand.

Estimators consistent under the H4 noise and biases: D̃ (positive scalar, sd/mean ≈ 0.45 per
probe, so 6 probes give ±18 %); the t-ratio of the mean gap (SE from the buffer, not a fixed
threshold); the response of |ḡ| to a shrink (the stall detector), which is the cheap form of
"regress the gap on η". A dithered-η regression (alternate η√2, η/√2 per probe interval, fit
gap = a + b log η) is the principled separation of the η-dependent part b from the level a,
but with the present noise it resolves b only for the quiet carriers (SE(b) ≈ 2.9 sd/√n: 0.03
for onwind at n = 24, 0.35 for the battery); it is worth having as an option once (2) is fixed.

Diminishing adaptation: keep the present scheme (adapt in warmup, freeze in production); Γ_f
is recomputed at each adaptation during the warmup from the current interior mean capacity
and frozen at the end of the warmup, so the production chain is homogeneous.

## 4. The proposal

### 4.1 Rule

Per k field f, with interior means k̄_f, fk_f = ⟨β_k ∂_k K⟩_f (already computed each step):

    Γ_f = (k̄_f + κ_f) fk_f,           η_f = ε_f / Γ_f,           clip_f = c_clip √(2 η_f)

Defaults: ε₀ = 0.02 for every field (`langevin_eps`), ε ∈ [2e-3, 0.1] (`langevin_eps_min/max`),
c_clip = 3 (`langevin_clip_sd`). The H4 renewables end up where H4 left them (η ≈ 7e-4), gas
at 2.3e-3, battery at 0.01–0.02, H₂ at 5e-3; relaxation times ≈ 50/e_f steps for every carrier.

Adaptation every `replica_probe_avg` = 6 probes (120 steps), warmup only:

1. **Dispatch budget.** D̄ = mean D̃ over the buffer. If D̄ > D_hi: inner ← min(inner + 1, inner_max);
   if D̄ < D_lo and inner > 1: inner ← inner − 1. Defaults D_hi = 2, D_lo = 0.5 nats per
   operation coordinate (n_v = `P.lv[ℓ+1].n`), inner_max = 10; the cap binding is logged as
   "dispatch cannot follow at ε" (then ε₀ should be lowered or the follow map improved).
   The scores of a step come from the *last* sweep only (not the average over the inner
   sweeps: experiment 4 F shows the average stays biased by −0.8 for the battery at inner = 3
   while the last-sweep bias is ≈ −0.4). Because the storage scores relax more slowly than
   the shedding (2.3b), D̃ should be complemented by the per-field settledness of the probe
   curve (the gap of the slowest field, significance-gated, also raises inner: if a field's
   |ḡ_f| > 2 SE_f and > gap_hi while its stall counter is at stall_max, inner ← inner + 1
   instead of a further shrink of ε_f). Expected at daily 40 nodes and ε₀ = 0.02: inner 5–8
   (experiment 5: inner 5 puts the battery within 0.1 of its equilibrium).
   Cost per step scales with inner (daily M = 8: 7.5 s → 35 s on 4 threads; experiment 5
   measured 0.9 s per replica sweep); the cost-efficient alternative is §4.3.
   The probe-free form of the same control: the mean over the active replicas of
   P̃ = β_v (penalty + c_shed·shed)/n_v after the last sweep, against the probe's equilibrium
   value of the same quantity (≈ 0.01 of the in-flight value in H4); it is available every
   step and lets inner react between probes.
2. **Noise ceiling (no probe).** From the per-step drift records of the last 240 steps,
   V τ_n per field by batch means over blocks of `replica_burst_every` steps:
   ε_f ≤ δ_n/(Γ_f V_f τ_n), δ_n = 0.3. Applied as a cap after step 3.
3. **Per-carrier guard.** With the buffer's mean gap ḡ_f and its standard error SE_f:
   shrink (×0.7) if |ḡ_f| > gap_hi and |ḡ_f| > 2 SE_f, unless the stall counter of f is at
   `stall_max` = 2 (two consecutive shrinks after which |ḡ_f| did not fall by at least SE_f:
   then hold, flag "gap not η-driven", reset the counter only after a probe buffer with
   |ḡ_f| < gap_hi); grow (×1.2) if |ḡ_f| + 2 SE_f < gap_lo. Unresolved (SE_f ≥ gap_hi): hold.
   gap_hi/gap_lo stay 0.10/0.05. A probe whose own tail is not settled (the last two thirds
   of its tail differ by more than gap_hi for that field) does not enter the field's buffer.

4. **Gate on the level, not the slope.** A replica is active when its post-sweep
   `penalty + c_shed·shed` is below `gate_ratio` × the equilibrium level (the latest probe's
   value after its tail, or a running minimum over the replicas), with `gate_min`/`gate_max`
   as now; default `gate_ratio` = 5. The present half-window indicator passes slowly decaying
   burst transients (2.3b) and stationary garbage (2.4: replica 6 with penalty 1e12 would
   never be active under a level gate). The quantities exist per step (`s.parts`), no extra
   cost.

Production: ε_f, Γ_f, inner frozen; probes continue as diagnostics (D̃, shedding ratio, gaps
with SE, Γ, ε, inner in `summary_replicas.txt` and the probe record).

### 4.2 Code changes (names as in `src/replicas.jl`)

- `ReplicaCtl`: `ε::Vector`, `Γ::Vector`, `eps0`, `eps_min`, `eps_max`, `clip_sd`, `D_hi`,
  `D_lo`, `inner_max`, `stall_max`, `stall::Vector{Int}`, `probe_avg` default 6; `ηw` becomes
  derived (`ηw = ε ./ Γ`, kept for the records and the snapshot). `langevin_eta/_min/_max`,
  `langevin_clip` → `langevin_eps/_min/_max`, `langevin_clip_sd` (config.md; old keys mapped
  with a message, or kept as explicit overrides).
- `langevin_capacities`: per field η_f = ε_f/Γ_f, clip = clip_sd √(2η_f).
- `replica_step!`: Γ_f from `Kraw`, `mask`, `fk` (both already there) when
  `ctl.adapt && it ≤ nwarm` at adaptation steps; `replica_operation` returns the last sweep's
  scores.
- `lag_probe`: record the score of every probe sweep (cheap: `capacity_scores` per sweep),
  return D̃ = β_v(op_in − op_eq)/n_v, shed ratio, the tail-settledness flags, and the SE-ready
  per-field tail sd.
- `adapt_step!`: the three parts of §4.1; returns what it changed for the log.
- `probe_record`/`write_replica_summary`/`data.md`: D̃, ratio, Γ, ε, inner, SE, stall flags.
- `sampler.md` §11.2 (last-sweep scores, inner adapted), §11.4 (the new rule, the deviation
  note replaced by the measured mechanism), `config.md`, `data.md`, worklog, the experiments
  ledger.
- Snapshot/resume: ε, Γ, inner, stall counters added to `write_replica_snapshot` (the
  in-flight windows and probe buffers stay unrestored as now).

### 4.3 The better lever: a following map that does not inject

`inner` fixes the symptom at a linear cost (daily 40 nodes: 5–10 sweeps per step for D̃ ≈ 1,
i.e. 20–40 s per step on 8 cores). The injection is localised (a few % of node-hours: the
deficit hours at nodes whose dispatchables lacked headroom), so a **repair pass** inside
`follow_capacities!` (and after `compensate_weather!`) — the local move families applied only
at the node-steps whose residual or overload exceeds a tolerance, repeated until the post-follow
excess is below `follow_tol` × the pre-follow excess — costs a few % of a sweep per repetition.
It belongs to the following map (ensemble.md §4.3 item 4), which is a map toward the
equilibrium at k', not a π-invariant kernel, so a state-dependent selection of steps is
legitimate there (it would not be inside the operation sweep). The cleaner but larger option
is to re-route the renewables' output change through the compensated transport templates
(`xloc`-type, docs/system/moves/pairs.md) instead of share-preserving dispatchables at the node.
Either removes the √η scaling of the injection and lets `inner` stay at 1–2.

### 4.4 Failure modes

- Γ_f from few interior nodes (H₂ at 90 MW per node): fallback Γ_f = κ_f fk_f; Γ_f moving with
  k̄_f during the warmup makes η_f state-dependent (fine in warmup; frozen in production, where
  a state-dependent step would add a missing ∇η drift of relative size 1/N_nodes).
- Carriers whose own follow injects at the new ε (gas at ε = 0.02 has √(2η) ≈ 7 % per node per
  step at fixed output, i.e. overload in its binding hours): caught by D̃ and the inner
  controller, at a cost; exp. 3 arm E measures it, and a per-carrier ε cap from the measured
  injection is the fallback (ε_gas = 0.005 halves it).
- The stall detector can hold ε_f high when a real lag responds slowly; bounded by ε_max and
  by the noise ceiling (safe direction). It can also hold when the gap grew for a state
  reason while η shrank (exactly H4's battery): also the right outcome.
- The noise ceiling estimated over a window that contains the initial transient is too small
  (safe direction); it is recomputed every adaptation.
- With n = 6 and the present noise the battery/gas gaps stay unresolved and ε stays at
  ε₀/Γ: by design; once the dispatch is equilibrated their sd falls to the renewables' level.
- inner_max binding: the run reports it; the capacities then carry the η-independent bias of
  §1.2 and the run is not a valid sample — the summary must say so.

## 5. Behaviour in the H4 cases

- **Battery, daily**: ε₀/Γ gives η ≈ 0.01–0.02 (relaxation 50–100 steps instead of 58 000). The
  first buffer: ḡ ≈ −1 ± 0.25, significant and > gap_hi → one shrink; no response → second
  shrink; stall → hold at 0.5 ε₀ (η ≈ 5e-3–1e-2), flag, and from then on the battery's
  unresolved gap raises inner instead. In parallel D̄ ≈ 10 > D_hi → inner rises one per
  adaptation; with last-sweep scores the battery bias follows the compounding table
  (−0.4 at inner 3, −0.15 at 5, −0.03 at 10), so inner settles at 5–8 within the 1500-step
  warmup (12 adaptations) and the shrinks are undone. Both starts then reach the same battery
  region (σ_eq ≈ 1) in a few hundred steps.
- **Gas**: η ≈ 2.3e-3 (relaxation ≈ 50 steps instead of 5 800); gap +0.5 → the same stall
  path; with inner adequate its in-flight score equals the equilibrated one and gas descends to
  where σ_eq = 1 (well below 180 GW) from both starts.
- **Renewables**: ε 0.02 against 0.012–0.044 in H4; gaps −0.03 ± 0.01 → grow ×1.2 per
  adaptation until the noise ceiling or ε_max; with inner > 1 their small negative gap (the
  slow transport creep) shrinks too.
- **H₂**: Γ 3.8, η ≈ 5e-3 (H4: 2e-3); unaffected otherwise.
- **6 h high**: D̃ ≈ 1 → inner stays 1–2; the battery's ε goes from 2.1e-4 × 4.5 = 1e-3 to
  0.02 (relaxation 50 instead of 1 000 steps), which is what its "still rising" trace needed.

## 6. Validation within the project's rules

No new statistical test suite. `test/test_replicas.jl`-style deterministic checks only:
Γ_f and η_f from a given state; the clip; `adapt_step!` on synthetic buffers (shrink, grow,
hold, stall, unresolved); last-sweep scores; D̃ and the settledness flags from a synthetic probe
curve; snapshot round-trip of the new fields; replicas' k bitwise equal after a step (as now).
If the repair pass is implemented: the post-follow excess decreases and k is untouched.

Judgement by mixing from far-apart starts (a new campaign, 40 nodes daily, M = 8, low/high,
1500 + 3000 steps, 3 variants × 2 starts = 6 standby jobs, ≈ 6–40 h each depending on inner):
(i) the new rule complete; (ii) preconditioning only (inner fixed 1), to see what ε alone
buys; (iii) H4's rule with inner = 5, to see what the sweep budget alone buys. Pass criteria:
battery and gas production means from the two starts within their sd (as the renewables were
in H4); production D̃ < 2 and shedding ratio < 5; |ḡ_f| < 0.1 with SE < 0.05 for every carrier;
σ_eq ≈ 1 for every interior carrier; cost per step reported. Then 6-hourly and 256 nodes as
in the H4 plan.

## 7. Experiments requested

| # | experiment | cost | status / what it showed or would show |
|---|---|---|---|
| 1 | per-probe records of H4 | done | noise floor (a) and η-independent bias (b), r(in, eq) ≈ 0.96–0.99 for the battery |
| 2 | long probes, 120 sweeps, frozen (k, x) | done | probe length fine; the follow injects 1.3e6 MWh/step; relaxation curves (2.3) |
| 3 A/B/C | 20 instrumented steps: run / weather frozen / k frozen | done | B = A, C decays: the capacity follow is the source; burst injection 2.5–8e6, decay 0.6–0.85 per sweep (2.3b) |
| 4 D/E/F | renewables frozen / renewables alone / inner 3 averaged | done | renewables' follow ≈ 97 % of the injection; battery/gas bias is a cross effect; averaged scores stay biased |
| 5 | inner 3 and 5 with last-sweep scores, shed per sweep; CostParts of replica 6 | done | battery last-sweep 0.34 / 0.77 (predicted 0.47 / 0.72, eq 0.87); the excess is the `penalty` term (1.5–3e10 € in every replica, 1e12 in the stuck one) |
| E5 | 200-step continuations from the snapshot with η_battery, η_gas = 2e-5 vs 2e-3 (others as in the run), 10 probes each | 2 × 15 min, cluster; now optional | the η_f-independence at fixed state (expected equal within SE); only needed if someone still reads the battery gap as its own lag |
| E6 | repair-pass prototype: after `follow_capacities!`, moves at the node-steps with residual > tol, measure post-repair shed and the cost per step | half a day of code, minutes to run | whether §4.3 reaches D's level (post-follow ≈ 3e4) at a few % of a sweep |
| validation campaign | §6 | 6 standby jobs, 6–50 h each | the rule, judged by mixing from far-apart starts |

## 8. Open points

- n_v for D̃: the operation coordinate count at the level is a crude normaliser (not every
  coordinate is confined); the tolerances D_hi/D_lo are to be calibrated on the validation campaign's clean
  variant. The shedding ratio is the more readable companion diagnostic but is not universal
  (the 6 h high chain had ratio ≈ 30 and a clean battery gap).
- The slow transport creep of the renewables' scores (0.05–0.1 over 100 sweeps) is a second,
  smaller η-independent bias (under-building renewables by a few %); a longer probe tail or
  `inner` > 1 reduces it; worth a line in the deviation note.
- Underdamped (kinetic) Langevin would move capacities ballistically, with a per-step |Δw|
  linear in the mixing rate instead of √; it attacks the √η scaling of the injection at the
  root but is a larger change than the following-map repair.
- The gate's indicator (half-window difference < 0.3) passes slow or stationary garbage (a
  stuck replica, a slow transient); a gate on the replica's shedding/penalty relative to the
  probe's equilibrium level would be cheap and direct.
