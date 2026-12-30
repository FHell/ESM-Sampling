# 35. New ideas for sampling faster and more robustly
*30 December 2026, 13:41. Fixed weather. "Checked" means: in the model law of the full hourly grid (8 688 capacities, curvature at H109's centre from 224 products; `check_large_law.py`), not in the sampler, unless said otherwise.*

| | idea | state | result |
|---|---|---|---|
| 1 | the upper bound inside the coordinate, no wall (§35.1) | checked | 90 % of the capacities' times within 10.7 steps in place of 20.9 ($\varepsilon=0.15$); sums as before |
| 2 | independent samples by equal forces (§35.3) | checked on a slice | a model 24 spreads off gives samples 0.5 off (hydrogen) |
| 3 | free twin chain (§35.4) | checked on recorded steps, 256 nodes daily | offshore wind's error variance to a tenth, batteries to 0.2–0.5, others little |
| 4 | early end of ways (34 §34.12) | checked on real ways | 43 % fewer Newton steps hourly |
| 5 | a full matrix as metric (§35.2) | checked, **dropped** | nothing at equal step length, no longer steps |
| 6 | the model law as fast force inside long outer steps | checked, **dropped** | the force left over is as large as the force: 120–135 widths along gas, true 16.6 |
| 7 | coarser year as cheap force, difference held (§35.5) | not checked | |
| 8 | thermal state carried to the new centre (§35.5) | not checked | |
| 9 | future centres on several cards (§35.5) | not checked | |

## 35.1 The upper bound inside the coordinate
Today $z=\kappa+w\log(1-e^{-\kappa/w})$ removes the wall at zero; at $\kappa_{hi}$ the way is reflected. Take instead
$$\kappa(z)=w\,[\log(1+e^{z/w})-\log(1+e^{z/w-h})],\qquad h=\kappa_{hi}/w .$$
It maps the line onto $(0,\kappa_{hi})$ and is today's coordinate for $h\to\infty$. With $g=\kappa'(z)$ the force is $g f_\kappa+g'/g$. The density in $\kappa$ stays what it is (flat between the bounds): this is a change of coordinate only. The other direction is $z=w[\kappa/w+\log(1-e^{-\kappa/w})-\log(1-e^{\kappa/w-h})]$.

Same script, same start, 24 chains (`check_full_metric.py`, `upper=wall|smooth`):

| $\varepsilon$ | median, wall | smooth | 90 %, wall | smooth | $v^2$ 99 % / largest, wall | smooth |
|---|---|---|---|---|---|---|
| 0.10 | 10.0 | 8.8 | 31.2 | 16.2 | 1.08 / 1.12 | 1.08 / 1.12 |
| 0.15 | 6.7 | 5.8 | 20.9 | 10.7 | 1.08 / 1.14 | 1.08 / 1.12 |
| 0.20 | 4.9 | 4.3 | 15.6 | 8.0 | 1.09 / 1.68 | 1.12 / 1.87 |
| 0.30 | – | 2.8 | – | 5.2 | – | 2.20 / 6.10, solar's mean 12 GW off |

The means agree within 0.4 GW at 0.10 and 0.15. **Who gains:** capacities near their bound (a tenth of batteries, gas and onshore wind have their centre within 1 % of it). The times of the sums do not change beyond their noise (11 to 28 steps at 0.15). No unit type is named. In the sampler (`place`, `capacity`, `drift!` in `barrier/src/longstep.jl`) the search for hits falls away.

## 35.2 A full matrix as metric: dropped
Linear algebra with 8 688 capacities costs nothing beside a centre, so all correlated directions could move at once: $A$ = mean curvature in $z$, step in $y=L^T z$. **Outcome** ($\varepsilon=0.15$, smooth bound): 90 % of times 10.8 steps against 10.7 with one width per capacity and one stiff direction; at 0.3 the same bias (solar 598 GW for 586) and the same hot capacities; at 0.4 worse. A metric wrong by factors of up to 4 does the same. So one stiff direction is all there is to correct, and the limit on $\varepsilon$ comes from single capacities whose curvature changes along the way.

*A mistake on the way, kept as a warning.* The first version folded $z$ back at the upper bound without turning the velocity round. Capacities then stick to the bound, by an amount that depends on the metric and not on $\varepsilon$; the full matrix looked twice as fast, with batteries 11 GW (five spreads) from the other arm. The sampler and `check_large_law.py` turn the velocity round and are not concerned. Without walls $E[-(z-\bar z)F]=1$ holds for every capacity and shows such errors; the script prints it. At 256 nodes daily no usable model law was found (402 capacities below 0.1 MW); nothing is concluded from it.

## 35.3 Independent samples by equal forces
**The idea.** Draw $z'$ from the model law, which costs nothing, note its force $s=F_{model}(z')$, and solve $F_{true}(z)=s$. The solution is the sample. Every sample is a computation of its own: no burn-in, any number of cards at once.
**When exact:** if the model is right; also for two quadratic laws with the same curvature and different centres. For a wrong curvature the sums of the errors are those of the *map*, not of the model. "Perturb and optimise" (a random linear term, then an optimum) is the known case with a Gaussian $s$; there $z$ is wrong wherever the law is skewed, as at small capacities. Taking $s$ from the model law instead is, as far as a short search showed, not in the literature; the search was short.

**Check** (`check_equal_force.py`, every twelfth capacity, 724; the full law plays the truth; the model is wrong in shared part, own parts and centre; 320 samples; 12 force evaluations each, Anderson steps):

| | model wrong by up to 1.5 | samples | wrong by up to 3 | samples | noise |
|---|---|---|---|---|---|
| hydrogen, error of the mean in spreads | 4.03 | −0.29 | 23.97 | 0.54 | 0.03 |
| gas | 1.34 | 0.10 | 6.42 | −0.08 | 0.02 |
| onshore wind | 0.57 | 0.05 | 1.91 | 0.23 | 0.04 |
| solar | 0.07 | −0.21 | 2.94 | −1.03 | 0.07 |
| single capacities, root mean square | 0.58 | 0.13 | 2.60 | 0.27 | 0.05 |
| ratio of spreads, 5 and 95 % | 0.67, 1.49 | 0.69, 1.32 | 0.39, 2.10 | 0.67, 1.45 | 0.91, 1.07 |

Distance left after 6 evaluations: 0.08 and 0.41 widths. **Limits.** (1) Means are repaired, spreads of single capacities hardly. (2) An evaluation costs about a capacity step, so a sample costs 6 to 12 steps, against 11 to 28 steps between independent values of a sum in the chain: a small gain in cost; the gain is in waiting time. (3) The truth here has a constant shared curvature; the real valley is curved (row 6 of the table: gas), which is the open risk.
**Use:** as *starts*. Every card starts at a sample of its own and then runs the ordinary chain, which removes what is left. Nothing rests on the map being exact.

## 35.4 The free twin
The model law run with the same random numbers as the true chain; its mean is known to any precision, so report (twin's exact mean) + (mean of the difference). The method is known: coupling control variates, [Goodman and Lin 2008](https://arxiv.org/abs/0809.2300). New is only that the twin comes from one centre and that it warns when both part. 256 nodes daily, H105's steps with the recorded noise, twin from a *rough* model law (net force from the bounds; its times are too long): correlation of single capacities 0.83–0.85 (median), of sums offshore 0.93–0.95, batteries 0.75–0.78, hydrogen 0.78–0.82, onshore and solar 0.55–0.60, gas 0.42–0.45. Variance times time of the difference, against the plain mean: 0.08–0.11, 0.20–0.50, 0.44, 0.71–0.98, 0.75–0.81. Free, and it needs no change of the sampler: noise, force and widths have to be recorded.

## 35.5 Not checked
- **Coarser year as cheap force:** 3-hourly, or hard hours kept and easy ones merged, a merged hour with the weight of its hours; the difference to the hourly centre measured now and then and held, as the correction of the rounds is (34 §34.3). Daily steps alone do not see batteries.
- **Thermal state carried over:** each limit's distance relative to the centre's, set again at the new centre with one solve, so that fewer of the 33 rounds after a move are thrown away.
- **Future centres on several cards:** predict the path of the next steps, compute their centres at once, keep the part that agrees. Known for diffusion models. Shortens the wait, not the cost.
- **Other capital costs from the same run:** the cost enters linearly, so the samples can be reweighted to nearby costs.
