# 40. Expensive weather: what it costs, how it is drawn, how it is found

*1 January 2027, 08:51. One place for what stood in [32](32_weather_cost.md) and [38](38_pieces.md) §38.7 to 38.15; proofs are there unless given here. Not refereed. The user's goal: "sample and identify the compound Dunkelflaute type events that drive overall system costs. This includes capacity that is only built to serve intense rare events"; the measure is to come from the results of the energy model, not from wind and sun.*

## 40.1 Setting
$\kappa$: capacities, yearly cost $K_i$ each. $\omega$: the weather of a whole year, law $\rho$. $Q(\kappa,\omega)$: least cost of dispatch, load not served at 3 000 EUR/MWh included. The standard problem is $\min_\kappa K\kappa+\mathbb E_\rho Q(\kappa,\omega)$. Our law of near-optimal systems is $\propto\exp\big(-\beta_kK\kappa+r\,\mathbb E_\rho\log Z(\kappa,\omega)\big)$; its $v=-\frac1\beta\log Z$ takes the place of $Q$.
**Rent** of capacity $i$ in year $\omega$: $r_i(\omega)=-\partial Q/\partial\kappa_i=\sum_ta_{it}\mu_{it}\ge0$, what one more unit would save: its availability times the prices of its limits, over all hours.

## 40.2 Four meanings of "what this weather costs"
| | definition | answers | status |
|---|---|---|---|
| A. cost of dispatch | $Q(\bar\kappa,\omega)$ or $v$ | what the year costs once the system stands | computed for all years |
| **B. payment to capacity** | $R(\omega)=\sum_i\kappa_ir_i(\omega)$, by kind, week, place | **which weather earns the capital cost back** | computed for all years |
| **C. capacity built only for it** | $\kappa_p-\kappa_0$: optimum (or mean of the law) with the events at frequency $p$, less that without them | **what would not be built otherwise** | defined, not computed |
| D. influence on the results | $S_y=\mathrm{sd}(\varphi_y)$, $\varphi_y=r(\log Z_y-\text{mean over years})$ | how far a year can move any result | computed roughly |

**B, the capital cost is split without remainder.** Every capacity that is built and not at its bound has $K_i=\mathbb E_\rho r_i$ at the optimum, so $\sum_iK_i\kappa_i=\mathbb E_\rho R$. Draw one euro of capital cost at random and ask in which hour of which weather it is earned: the law $\propto\rho\,\kappa_ia_{it}\mu_{it}$ is the law of the driving events. In the sampled law one unit of noise per capacity is missing, $\mathbb E\sum_i\kappa_i(K_i-r_i)=n/\beta_k$: for gas about a quarter at today's temperature.

**Lemma 151 (A and B are different parts of one bill).** *At fixed $\kappa$, with prices $p$ of demand $d$,*
$$\sum_{t}p_t\cdot d_t\;=\;Q(\kappa,\omega)\;+\;R(\omega)\;+\;\text{rents of what is not chosen (grid, water, existing plants)}.$$
*Proof.* By duality $Q=y^{\sf T}b$ at the optimal prices, and $b$ is linear in demand, in the chosen and in the fixed capacities; the last two enter with the sign of a limit. $\square$ So a short spell with very high prices pays much to capacity and adds little to the cost of dispatch; a long mild calm does the reverse.

*Measured* (40 nodes, hourly, capital cost 51 bn EUR a year; `scripts/check_cost_or_rent.jl`): rank correlation over the years of A with

| | paid to all | paid to gas | years |
|---|---|---|---|
| ERA5, 1940 to 2025 | 0.80 | 0.67 | 86 |
| NASA POWER, demand's irregularity drawn | 0.84 | 0.53 | 61 draws of 22 |
| synthetic, second version | 0.77 | 0.74 | 46 |

2003 pays most of the 22 years to capacity and is only 9th to 23rd of 61 in the cost of dispatch. 1963 and 1985 pay 105 bn, twice the capital cost of a year. **So the cost of dispatch is not the measure for capacity; B is.**

**C, what an event causes.** Two events that need the same plant share its rent; without one of them nothing might change. With $\rho_p=(1-p)\rho_0+p\,\nu$, $\nu$ the event years, $C(p)$ the least total cost:
$$C(p)-C(0)=\underbrace{p\,[\mathbb E_\nu Q-\mathbb E_{\rho_0}Q](\kappa_p)}_{\text{dearer operation when it happens}}+\underbrace{[K\kappa_p+\mathbb E_{\rho_0}Q(\kappa_p)]-[K\kappa_0+\mathbb E_{\rho_0}Q(\kappa_0)]}_{\text{premium: what the prepared system costs more in ordinary weather}},$$
both $\ge0$ when the event years are the dearer ones. To first order the change of any mean is $J_y(f)=r\,\mathrm{Cov}(f,\log Z_y-\text{mean})$, from one run without a second one; $|J_y(f)|\le S_y\,\mathrm{sd}(f)$. For a large event this is not enough and C needs two runs. Taken from the severest events downwards the parts add up.
*How rare can an event be and still build something?* Capacity with running cost $c$ that earns only in $D$ hours at frequency $p$ is built if $pD(3\,000-c)\ge K$: for gas 15 hours of shortage a year on average, ten days down to about once in 16 years. Beyond that the answer is set by the price of load not served.

## 40.3 Drawing expensive weather without falsifying the averages
1. *Weather model:* weeks in some 30 coordinates $z$, mixture of Gaussians by season, memory from week to week (38 §38.14).
2. *Score:* at the prices of one dispatch the cost of any other weather is linear, $s_j=b_j+\sum_wa_{jw}\cdot z_w$, and a lower bound (Lemmas 110, 150).
3. *Draw* a share $\alpha_0$ of plain years and the others from $\rho\,e^{\lambda_js_j}$, in closed form (Lemmas 144, 145, 149).
4. *Weights* $1/(\alpha_0+(1-\alpha_0)F)$, exact, never above $1/\alpha_0$. A poor score costs accuracy, never correctness.
5. The weighted years are the list of years of the sampler; the law, with its two temperatures, stays what it is.
*The error from having these years and no others* is $\frac1{Y}\big(\sum_yW_y^2J_y^2\big)^{1/2}$, $W_y$ the weights with mean 1 (Lemma 140): for gas 0.9 spreads of the law with 22 years, 0.6 with 86.

## 40.4 Finding new kinds
Whole-year patterns, slow parts of the weather, the loop of drawing, dispatching and taking new price patterns, the distance to real weather: 38 §38.15. **Which score for what** (`scripts/check_weather_cuts.jl`, 43 synthetic years, rank correlation of the best score from the *other* years):

| | with the cost of dispatch | paid to all | paid to gas |
|---|---|---|---|
| prices of whole years | **0.90** | **0.57** | 0.61 |
| prices of the dearest week only | 0.62 | 0.42 | **0.77** |

So the whole year is better for what the weather costs in all, the single week for what backup earns. An event across scales needs both: patterns of whole years *and* of single weeks, each with its share of the draws. New patterns are to be taken from the years that **pay** most (B), not from those with the dearest dispatch.

## 40.5 What is shown, what is not
- *Shown by calculation:* B for 22 and 86 real and 60 synthetic years; the second weather model gives the incomes of real years within 7 % (NEXT_EXPERIMENTS X82). Gas is paid by few years, three of 22 hold 0.7 of it.
- *Not computed:* C. It needs the law with and without the event years, that is, chains with different years, which wait for the verdict on the full grid at fixed weather. Until then only its first order, $J_y$.
- *As built, the draws are steered by the cost of a week at its prices,* not by $R$. Correct all the same, perhaps less efficient.
- *Open:* no dry years (38 §38.15; the slow weather, too narrow there, is right in the third version, §38.16); how much cold winters of the past count; how far beyond the record the model may go; small capacities earn only part of their cost in the law; all of this at 40 nodes.
- *Superseded:* 32 §32.3 (4b) as a way to sample, 38 §38.10 on single weeks with fixed prices at their ends.

## 40.6 The price of load not served is a modelling choice
*1 January 2027. The user: "With an unbounded weather distribution and a tight constraint on serving load, more and more samples of weather would require more and more expensive systems to serve. So the price of load not served turns from a regularizes constraint into a real modelling choice. I want to quantify its price better. For example by saying, at most once every hundred years we get a situation where five percent of load is not served." Not refereed.*

**What the price does.** With a finite price $V$ the optimum does *not* grow without end as weather is added: the last unit of backup is built until it is short $H(V)=K/(V-c)$ hours a year on average, and no further. Only $V=\infty$ follows the worst sample. But then $V$ alone decides the backup.

**Lemma 152 (the price is the marginal cost of security).** *$A$: all costs but the penalty, $U$: expected energy not served, both at the optimum for $V$. (a) $U$ does not grow with $V$, and for $V<V'$: $\;V\,(U-U')\le A'-A\le V'(U-U')$. (b) In the sampled law the mean of $U$ does not grow with $V$ either.*
*Proof.* (a) Compare each optimum with the other one at both prices. (b) $\log Z_y$ is convex in $V$ (logarithm of a Laplace transform), so is $-\beta_kK\kappa+r\sum w_y\log Z_y$ for each $\kappa$; integrals of log-convex functions are log-convex, and the derivative of $\log\int$ is $-r\beta\,\mathbb E[\sum_yw_yU_y]$. $\square$ So "system cost against security of supply" is one convex curve with slope $-V$, and comparing levels is walking along it.

**Why one price cannot say "five percent".** It charges the first and the last MWh alike: 10 % short for one hour and 1 % for ten hours cost the same, so the depth of a shortage is not determined by the problem. Two things repair this:

*(i) Depth as the system can choose it.* $d^*(\kappa,\omega)=\min\{d:\text{ a dispatch exists with shortage}\le d\cdot\text{load at every node and hour}\}$. A year **fails** if $d^*>5\,\%$.

**Lemma 153.** *$d^*$ is the value of a linear program, convex and not growing in $\kappa$. $d^*(\kappa,\omega)>\delta$ exactly if for some price pattern $\lambda\ge0$, feasible for the dual of the dispatch with all running costs zero,*
$$g_\lambda(\omega)=\underbrace{\lambda\cdot\ell(\omega)}_{\text{demand}}-\underbrace{\text{rents of all limits at prices }\lambda}_{\text{linear in the weather at fixed }\kappa}-\;\delta\,\lambda\cdot\ell(\omega)>0 .$$
*So at fixed $\kappa$ the failing weather is a union of half-spaces, one per pattern.*
*Proof.* Duality; the multipliers $\pi$ of shortage $\le d\,\ell$ satisfy $\lambda\le\pi$, $\pi\cdot\ell\le1$; scale. $\square$ Each pattern names hours and places that count, learned from the energy model; $g_\lambda$ is a score as in §40.3, and for Gaussian weather the most likely failing weather of a pattern is $m+\Sigma a\,(h-a\cdot m)/(a^{\sf T}\Sigma a)$.

*(ii) Two prices.* At each node the first 5 % of load at $V_1$ (say 3 000: reduction of demand, agreed or paid), all beyond at $V_2$. One more bounded variable per node and hour; the dispatch stays linear, the law log-concave. For $V_2$ large enough the second step is used exactly in the years that fail. Balance of the last unit of backup, with $H_1$ hours of shortage within the first step, $H_2$ beyond, $p$ the frequency of failing years, $D$ their mean hours beyond:
$$K=(V_1-c)H_1+(V_2-c)H_2,\qquad H_2=pD\quad\Rightarrow\quad V_2=c+\frac{K-(V_1-c)H_1}{p\,D}.$$
So $V_2$ is the multiplier of the requirement "$p\le1/100$", to be searched for in one dimension; "once in 100 years" is what one states, the price is what one computes. The requirement itself is not convex in $\kappa$ (it counts years); the two prices are its convex stand-in, as is a limit on expected energy beyond 5 %.

**Where we are at 3 000 EUR/MWh** (40 nodes, hourly, ERA5 1940 to 2025, 8 systems of the law, one fixed irregularity of demand per year; `scripts/check_load_not_served.jl`, `check_security_levels.jl`): not served 105 GWh a year, 0.0067 % of load; 15 hours a year with more than 0.1 % of the region's load missing (the rule $H=K/(V-c)$ says 15.2), 2.6 hours with more than 5 %. **More than 5 % in some hour: once in 7 to 8 years** (19 % of the years before 2001, none since; the last ones 1997 and, in three of 8 systems, 1998). Largest 23 % of an hour, 10 % of a day.

With $G$ GW more backup, each hour's shortage less by $G$:

| $G$ | passes 5 % in an hour once in | hours short a year | price that pays for the last GW | cost, bn a year | effective number of years that pay for it |
|---|---|---|---|---|---|
| 0 | 8 years | 15 | 3 000 | 0 | 18 |
| 5 | 9 | 6.3 | 7 100 | 0.2 | 11 |
| 10 | 10 | 3.2 | 14 000 | 0.45 | 9 |
| 15 | 12 | 2.0 | 23 000 | 0.7 | 8 |
| 20 | 16 | 1.2 | 37 000 | 0.9 | 7 |
| 30 | 40 | 0.4 | 100 000 | 1.3 | 5 |
| 40 | 98 | 0.14 | 320 000 | 1.8 | 2.6 |

An exponential tail above the ten worst years instead of counting: 50 GW for once in 100 years (sd 9 from drawing the years again; systems 35 to 59). Each doubling of the return period asks for 6 to 13 GW, 0.3 to 0.6 bn a year: this is how fast a strict constraint would grow with the number of sampled years.

**How long the 5 % may last decides more than anything else.** GW needed, by counting, if the limit holds for the mean of

| | 1 h | 3 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|---|
| once in 20 years | 22 | 20 | 14 | 6 | 1 | 0 |
| once in 40 | 30 | 27 | 20 | 9 | 5 | 2 |
| once in 80 | 36 | 34 | 26 | 13 | 8 | 5 |

In today's dispatch nothing rewards spreading a shortage over the day. With two prices batteries and reservoirs would do so, so **the true need probably lies between the column for a day and that for an hour: some 6 to 50 GW, a price between some 8 000 and several 100 000 EUR/MWh.** Only a dispatch with the two prices (or $d^*$ itself) can tell (NEXT_EXPERIMENTS X83). ***Superseded at 09:37 by the first such dispatch, §40.8:*** *spreading goes further than a day, the depth is nearly free to repair, and what has to be fixed is how long 5 % may last.*

*Limits:* more storage instead of gas, or a grid that cannot bring $G$ where it is short, change the numbers; perfect foresight over the year fills the stores before every event (§40.7), so the risk is understated; no outages of plants; 86 years cannot give once in 100 by themselves, and none of the failing years is later than 1998, so climate matters as much as the price.

**How it is handled elsewhere** (searched 1 January; summaries and a few pages read, not the full papers):
- *European Union:* a reliability standard in **hours a year**, set to cost of new entry over value of lost load, the same rule $H=K/(V-c)$ ([ACER decision 23-2020](https://www.acer.europa.eu/sites/default/files/documents/Individual%20Decisions_annex/ACER%20Decision%2023-2020%20on%20VOLL%20CONE%20RS%20-%20Annex%20I_1.pdf)). Values near 1 hour (Sweden) to 3 (Belgium, Poland). Estimates of the value of lost load run from 8 000 (Sweden, older) to 69 000 EUR/MWh (Netherlands) ([comparison](https://aegis.acer.europa.eu/chest/dataitems/646/view)). Hours say nothing about depth.
- *Australia:* **energy** not served, at most 0.002 % of demand; its panel proposed 0.003 % in April 2026 ([final report](https://www.aemc.gov.au/sites/default/files/2026-04/RSSR%202026%20-%20Final%20Report.pdf)). The literature there asks for a measure of the tail beside the mean.
- *North America:* "one day in ten years", criticised for hiding size and duration. **The Northwest's limits have the user's form:** in 39 of 40 years no shortage longer than 8 hours, none above 1 200 MW, none above 9 600 MWh in all, and emergency measures at most once in five years ([2025](https://www.nwcouncil.org/news/2025/04/17/ninth-plan-resource-adequacy-thresholds/)).
- *Expansion models:* a price per MWh, or a limit on expected energy not served per zone with its multiplier found by iteration ([Zampara et al.](https://arxiv.org/html/2501.17484v1); they also say that counting hours makes the problem non-convex). Expected energy is convex in the capacities, hours are not ([Stephen 2026](https://arxiv.org/abs/2611.04896)). PyPSA: a generator at the value of lost load, or demand that answers to the price ([example](https://docs.pypsa.org/stable/examples/demand-elasticity/)).

Read against the table: Europe's 1 to 3 hours correspond to some 10 to 20 GW more than today's price builds, 0.45 to 0.9 bn a year (counted for the region as one; a country's count differs). Measured values of lost load, 8 000 to 69 000, give a failing year about once in 9 to 25. **Once in 100 years at 5 % of an hour is stricter than either**: a precaution against rare deep events, not an average value of energy.

**To be decided by the user:** limit per node, country or whole region (proposed: node, as the two prices do it; otherwise small places carry the shortage: at one price a single node lacks more than half its load in 21 % of the years; *09:37: partly not real, since the variable has no upper limit and a node may "lack" more than its load to cover its neighbours, up to 2.1 times in 1985; sums over the region are not touched*); an hour or longer (proposed: $d^*$, which lets the system spread it, and report the hours); kept by every sampled system or on average over them (proposed: average first, spread reported); the climate (proposed: old winters shifted by the warming since).

**Decided by the user, 1 January, 22:49:** "Both duration and depth matter." So the requirement is the one of §40.8: *at most once in 100 years more than a day's worth of 5 % cuts*, a spell measured by its hours at 5 %. Depth alone is no longer reported as a requirement of its own. The length of a day is my reading, not the user's number; results are given for other lengths beside it.

## 40.7 What the weather of once in 100 years looks like, and how it depends on the level
*The user, the same day: "We can then ask what the typical 'once every hundred year' weather looks like. And we can compare system cost (and marginal weather) at different security of supply levels."*

Three laws, for a system $\kappa(V)$ built for the level:
1. **Failing weather:** $\rho(\omega\mid d^*(\kappa,\omega)>5\,\%)$: what it is like when it happens.
2. **Weather of the level:** $\rho(\omega\mid d^*\approx5\,\%)$: what just can still be served, the "typical once in 100 years". Close to 1 for a thin tail.
3. **Marginal weather:** $\propto\rho(\omega)\,r_i(\omega)$ at that $V$: which weather pays for the last unit (B of §40.2, for one kind). As $V$ grows it narrows to the failing weather.

All three come from the same weighted draws (§40.3) with $g_\lambda$ as score. "Typical" is a *distribution*, several kinds side by side; report the share of each kind, a representative year, and the most likely point of each pattern. The event belongs to the system: another $V$, or storage instead of gas, gives another one. Estimating a frequency of 1/100 within 30 % takes some 10 failing years: 1 000 plain ones, or some tens of weighted ones.

**First look, at the capacities of today's price with backup added.** The marginal weather narrows as in the last column above: at 3 000 EUR/MWh 18 years share the payment (1963 10 %, 1985 9 %, 1968 9 %), at 20 GW more 7 years (1987 24 %, 1941 19 %, 1985 16 %), at 40 GW more 1941 (55 %) and 1987 (27 %). The seven deepest years (one system; anomalies against the 86-year mean of the same dates; wind and solar in GW of this system):

| | shortage | deepest | load | wind | missing in the week | 4 weeks before | 13 weeks before |
|---|---|---|---|---|---|---|---|
| 1941 | 5 to 7 Jan, 52 h | 19 % | +25 | −28 | +50 | −12 | −5 |
| 1987 | 19 to 22 Jan, 91 h | 14 % | +23 | −49 | +70 | 0 | +10 |
| 1963 | mid Dec, 65 h | 13 % | +21 | −38 | +57 | +5 | −3 |
| 1985 | 7 to 11 Jan, 104 h | 11 % | +32 | −37 | +65 | +4 | +6 |
| 1966 | 16 to 18 Jan, 61 h | 9 % | +25 | −30 | +51 | +1 | +9 |
| 1997 | 5 to 10 Jan, 129 h | 7 % | +15 | −53 | +67 | −2 | +3 |
| 1968 | 11 to 12 Dec, 43 h | 6 % | +14 | −30 | +40 | **+29** | **+14** |
| *sd over the years* | | | | | 28 to 35 | 18 to 22 | 7 to 10 |

*(Corrected 10:00: in the first version the calibration of wind and sun was applied twice, which made the wind's part 10 to 20 % too large. The reading below is the same.)*

- **The deep shortages are cold and calm spells of two to five days in December and January.** 1941 has the smallest lack of wind and the deepest hour.
- **The weeks before are ordinary in six of seven.** The stores are fuller than usual when the spell begins (batteries the fullest or second fullest of all years in all seven, hydrogen among the six fullest in six) and empty at its end: with perfect foresight the system prepares. So today a deep hour is an event of days, not one across scales.
- 1968 is the exception: a calm autumn (4 weeks before fifth of 86, 13 weeks third), stores not full, a mild spell on top.
- It may change with the level and with the criterion: with a limit per day, with storage in place of gas, or with limited foresight, the weeks before count more. To be seen, not assumed.

## 40.8 With two prices the depth is repaired and the duration is left
*1 January 2027, 09:37. First dispatches with two prices (implementing session, X83: 1985 and the network's 2013, 8 systems, first 5 % of each node's load at 3 000, beyond at 30 000); own readings with `scripts/check_spread_shortage.jl`. Not refereed.*

**1985, the year that pays most, does not fail.** One price against two:

| | one price | two prices |
|---|---|---|
| highest hour, share of the region's load | 11 to 17 % | **5.0 %** |
| hours above 5 % | 26 to 46 | **0**, nor at any node |
| energy not served, TWh | 0.94 to 1.48 | 0.95 to 1.50 |
| first to last shortage (systems 1 and 5) | 104 h | 104, 105 h |
| cost, less the centre's floor for the new variable ($NT/\beta=0.092$ bn) | | 0.01 to 0.07 bn more |

The same energy is missing, in the same spell, at an even depth. Stores can move a shortage by days, not by hours only, so §40.6's two columns (an hour, a day) did not enclose the truth: **as a limit on depth alone, 5 % asks for almost no backup.** But four days with 5 % cut off is hardly what the requirement means.

**So the requirement needs depth *and* duration, which together are energy.** Measure a spell by the **hours at 5 %** that its missing energy makes, $E/(0.05\,\bar\ell)$: no choice of the dispatch changes it much, unlike the highest hour. With one price (86 years, 8 systems), $G$ GW more backup:

| $G$ | once in 10 years | 20 | 40 | 80 | years with more than 24 such hours | price that pays for it (§40.6) | cost, bn a year |
|---|---|---|---|---|---|---|---|
| 0 | 28 h | 65 h | 79 h | 93 h | 11 % | 3 000 | 0 |
| 10 | 5 | 22 | 36 | 46 | 4.7 % | 14 000 | 0.45 |
| 20 | 0 | 6 | 13 | **22** | 1.0 % | 37 000 | 0.9 |
| 30 | 0 | 1 | 4 | 9 | 0 | 100 000 | 1.3 |
| 40 | 0 | 0 | 0 | 2 | 0 | 320 000 | 1.8 |

Longest today: 1987 103 h, 1985 85, 1941 77, 1997 74, 1969 61. *An example of a complete requirement: "at most once in 100 years more than a day of 5 % cuts" asks for some 20 GW and a price near 40 000 EUR/MWh* (within the measured values of lost load, 8 000 to 69 000). "Not more than about eight hours, once in 40 years", the Northwest's duration, for some 25 GW.

**What each price then does.** $V_1$ decides how much energy is missing, hence backup, duration and frequency, by $H=K/(V-c)$ and Lemma 152; the step at 5 % and $V_2$ only give the shortage an even shape and share it fairly between nodes. **The requirement is to be turned into $V_1$, not $V_2$,** against what §40.6 proposed; $V_2$ needs only be large enough. *(Corrected on 1 January, 11:12: too strong, see "Three years pass the limit" below. Duration goes into $V_1$, depth into $V_2$.)* The second step binds only when the *power* is missing and not the energy, as perhaps in 1941: 77 hours at 5 % within 52 hours, pumped storage two thirds as full at the end as at the start.

*Limits:* as §40.6; the table treats $G$ as a cut of every hour's shortage, while backup that runs before and after would fill stores, so $G$ is rather too large; the incomes hardly change (gas at most 4 % lower in one cell).

**Three years pass the limit, 11:12** (H122: 1941, 1963 and 1987 with two prices, second step at 30 000; 23 of 24 cells, 1987 in system 2 is missing for good: no centre by four ways, each ended at its cap of steps. With one price it is an average case, 1 191 GWh and a filling of 1.11, the others 1 050 to 1 450 and 0.97 to 1.35; cells that do not arrive have been dear ones before). The second step is used in all 8 systems in 1941 (267 to 457 GWh, highest hour 12 to 18 %), in all 7 in 1987 (67 to 392 GWh, 7 to 12 %), in 3 of 8 in 1963 (4 to 72 GWh, at most 6.6 %). "Almost no backup for the depth" was read from 1985 alone and is wrong as a general sentence.

**What decides it: the filling of the spell.** $E$ the energy missing in a spell of $L$ hours with one price, $\bar\ell$ its mean load:
$$\varphi=\frac{E}{0.05\,\bar\ell\,L}.$$
If the shortage cannot leave the spell, the second step takes at least $E-0.05\,\bar\ell L$, so $\varphi>1$ always passes the limit. Over the 50 spells of more than 8 hours at 5 % in these years and 1985 (`check_spread_shortage.jl fill`):

| filling | spells | second step used |
|---|---|---|
| up to 0.85 | 29 | 0 |
| 0.86 to 0.98 | 7 | 4 |
| above 1 | 14 | 14 |

1941 is short (52 hours) and overfull (1.3 to 1.7), 1985 twice as long and just filled (0.7 to 1.0). So one dispatch with *one* price tells whether a year needs two.

**Backup for the depth alone.** $G$ GW running through the whole spell lower $\varphi$ by $G/(0.05\,\bar\ell)$, 0.08 per GW. Share of years that pass 5 % for the region (`depth`; limit at a filling of 1, and of 0.86 on the safe side):

| $G$, GW | 86 unmoved years of ERA5 | climate of 2001 to 2022, 60 weighted years |
|---|---|---|
| 0 | 2.2 ± 1.5 % to 3.1 ± 1.7 % | 0.7 ± 0.4 % to 1.3 ± 0.7 % |
| 2.5 | 1.5 to 2.2 | 0.1 to 0.4 |
| 5 | 0.9 ± 0.9 to 1.3 ± 1.2 | 0.0 |
| 7.5 | 0.1 to 0.4 | 0.0 |

**The same with the real years moved to today's demand, 11:19** (86 years, 8 systems, one price; H121 `era5moved`). Energy not served 41 GWh a year, 7.4 hours short a year.

| $G$, GW | passes 5 % in some hour, one price | passes it with two prices, by the filling | more than 24 hours at 5 % | price that pays for it |
|---|---|---|---|---|
| 0 | 7.0 % | **0.3 ± 0.2 to 0.7 ± 0.5 %** | 5.4 % | 6 000 |
| 5 | 4.8 | 0.0 | 2.9 | 17 000 |
| 10 | 2.9 | 0.0 | **0.7** | 36 000 |
| 15 | 2.2 | 0.0 | 0.1 | 78 000 |

So in today's climate **the depth alone (5 % once in 100 years) is met without any more backup,** only 1941 and 1987 come near it; **a day of it once in 100 years needs some 9 GW,** a price near 32 000 EUR/MWh, 0.4 to 0.5 bn a year. The drawn years of the second model said 0 to 2.5 and 14 GW. None of the years since 2001 passes 5 %, 9.8 % of those before do, *with the trend of demand taken out*; by chance alone that happens once in 13 times.

- **"More than 5 % at most once in 100 years" asks for some 5 to 7.5 GW on the unmoved years (1941 decides) and for 0 to 2.5 GW in the recent climate.** "Not more than about a day of it" asks for 14 to 20 GW (above). So duration is the dear half of the requirement, depth the cheap one.
- With $V_2=30\,000$ these three years pay gas 23 to 27, 9 to 30 and 36 to 46 times its capital cost (implementing session); over the 86 years that lifts its mean income from 1.2 to some 1.9. The law would build more gas until the three fall below the limit, hence some 5 to 10 GW. $V_2=100\,000$ would change little beyond that.
- *Limits:* the threshold was chosen on these 31 cells; single nodes still lack more than 5 %; backup is assumed to run through the whole spell and to reach every node. A direct test is asked for (X83, predictions 35 to 37).

**First estimate with weighted years, 10:00.** The 60 years of the second weather model (30 plain, 30 with an event, exact weights scaled to the mean 1; climate of 2001 to 2022, each with its own irregularity of demand; 8 systems; one price; `check_spread_shortage.jl weighted`):

| $G$ | hours short a year | price that pays for it | hours at 5 %, once in 10, 20, 50, 100 years | years with more than 24 such hours |
|---|---|---|---|---|
| 0 | 7.7 | 5 800 | 1, 29, 68, 85 | 5.9 ± 2.1 % |
| 5 | 2.8 | 16 000 | 0, 11, 40, 52 | 2.9 ± 1.4 |
| 10 | 1.5 | 29 000 | 0, 2, 22, 33 | 1.8 ± 0.9 |
| 15 | 0.8 | 53 000 | 0, 0, 12, **21** | 0.7 ± 0.3 |
| 20 | 0.5 | 94 000 | 0, 0, 5, 12 | 0.2 ± 0.2 |

- More than 5 % in some hour in 5.4 ± 1.9 % of the years (plain years alone 7.5 ± 4.6), more than 10 % in 2.5 ± 1.2 %. *Events more than halve the error, and they show what 30 plain years do not contain at all.*
- **"At most a day of 5 % cuts once in 100 years": some 14 GW, price near 50 000 EUR/MWh, 0.6 bn a year**; the 86 unmoved years said 20 GW and 40 000. The two climates differ in the GW, hardly in the price.
- At $G=0$ the price is 5 800 and not 3 000: these systems belong to 2013, which pays gas more than this climate does.
- *What the rare years are* (one system): 9 days in December with 19 GW more demand and 49 GW less wind, 250 hours at 5 %, about once in 550 years; 7 days in January, 120 hours, once in 500; 3 to 4 days in December or January, 70 to 75 hours, once in 90 to 200. The four weeks before were ordinary or windier than usual in all six looked at, the stores full at the start and empty at the end. As in the real years: days, not seasons. The second model could hardly say otherwise, its events are single weeks; the third can.
- *Limits:* each of these frequencies rests on a handful of years; weather model with the faults of 38 §38.14.

**Third weather model, 11:41** (80 years, 24 plain and 56 with an event, exact weights, demand of 2025, 8 systems, one price; H121 `synthetic3`).

| $G$, GW | passes 5 % with two prices, by the filling | more than 24 hours at 5 % |
|---|---|---|
| 0 | 1.5 ± 0.9 to 2.7 ± 1.2 % | 10.1 ± 3.2 % |
| 2.5 | 0.3 to 1.3 | |
| 5 | 0.0 to 0.1 | 6.1 |
| 10 | 0.0 | 3.4 ± 1.4 |
| 15 | 0.0 | 1.7 |
| 20 | 0.0 | **0.8 ± 0.5** |

Gas earns 1.20 ± 0.25 of its cost, twice what the real years in the same climate pay. Three estimates of one requirement:

| | real years, demand of 2025 | second model | third model |
|---|---|---|---|
| 5 % in some hour, once in 100 years: more backup | 0 GW | 0 to 2.5 | 1 to 3 |
| more than a day of it, once in 100 years: more backup | 9 GW | 14 | 19 |
| price of load not served that pays for the latter, EUR/MWh | 32 000 | 50 000 | 35 000 |

**So the requirement fixes the price better than the backup:** 30 000 to 50 000 against 9 to 19 GW.

***11:51: all GW and prices in this section that come from "G less in every hour" are too high, see "More gas calculated" below.***

**Why so far apart: shortage is steep in the backup.** 5 GW more backup cut the hours short a year 2.7-fold. The worst 60 hours of a year are 3 to 4 GW worse in the model (1 000 drawn years, 90 to 98 % quantile), which alone makes a factor of 1.8 to 2.2. The gap in the income of gas is about two standard errors (0.58 ± 0.30), and the real quantile is itself uncertain by as much as the gap: 86 years cannot say whether the model is too harsh or the record was lucky. **Frequencies of rare shortage are known to a factor of about two, backup to some ± 5 GW, whatever is done on the energy side.**

**Bad season and bad week together do occur, but they are not what typically fails.** In 11 of the 29 event years looked at (one system, above 5 %) the four weeks before were more than one sd short, in 5 the 13 weeks before, in 14 the whole year. Weighted: 20 ± 10 %, 9 ± 6 %, 37 ± 16 % of the failing years looked at. Chance alone gives 16 % for the first two (and more for the year, which holds the bad week itself). So the season before does not select the failing years, as in the real record (one of seven). What it adds is depth:

| drawn year | the event | 4 weeks, 13 weeks, year: short by, sd | stands for once in |
|---|---|---|---|
| 5042 | 14 to 18 January, 104 h, 2.4 TWh missing, deepest 23 % | 1.3, 1.5, 1.5 | 2 600 years |
| 5056 | 298 h from first to last shortage | 1.1, 0.8, 2.2 | 3 100 |
| 5065 | 174 h | 1.4, 0.9, 2.0 | 2 500 |
| 5066, for comparison | late November, 106 h, 1.0 TWh, 13 % | 0.0, −1.5, −0.5 | 87 |

*Limits:* "once in" is the weight of one drawn year, not a measured frequency; fillings with the threshold of 31 cells; no inflow as weather, so a dry year is not among the seasons that could go bad.

**Corrected, 16:57: the drawn years with two prices.** The estimates for the depth above came from a threshold (filling 0.86 to 1) that was chosen on 31 cells of real years. In the drawn years the second step begins earlier, between a filling of 0.49 and 0.70 (58 spells of five years, 8 systems; the order by filling is wrong in 11 of 777 pairs). In long spells the shortage is less even, so 5 % is passed before the spell is full. With a limit of 0.65 in place of 0.86 to 1:

| more gas, GW | real years, demand of 2025: pass 5 %, % of the years | third model |
|---|---|---|
| 0 | 2.3 ± 1.6 | 5.1 ± 2.3 |
| 2.5 | 0.7 ± 0.5 | 2.4 ± 1.1 |
| 5 | 0.0 | 1.1 ± 0.8 |
| 7.5 | 0.0 | 0.1 |

So **the depth alone (5 % in some hour, once in 100 years) needs some 2.5 GW on the real years and 5 GW on the drawn ones**, not 0 and 1 to 3 as in the table "three estimates". That is about as much as the day of it needs on the real years (5 GW, below): the two halves of the requirement are closer together than I wrote.

**More gas calculated, not subtracted, 11:51** (H121 `era5moved` with 10 and 20 GW more gas in the years with shortage, one price; H122 with 5 and 10 GW, two prices).

| energy not served | dispatch with more gas | less $G$ in every hour | the $G$ one would have to take off |
|---|---|---|---|
| moved years, + 10 GW, GWh a year (41.4 today) | **1.0** | 8.3 | 21 in 1941, 25 in 1987 |
| moved years, + 20 GW | 0.0 | 1.8 | |
| unmoved 1941 and 1987, + 5 GW | 690, 790 GWh | 710, 850 | 5 to 6 |
| unmoved 1941 and 1987, + 10 GW | 440, 360 GWh | 540, 590 | 12 to 16, 14 to 19 |

Backup runs before the spell too and fills the stores; 10 GW for a week is 1.7 TWh, more than most spells lack. Taking $G$ off every hour is only one way to use it, so the cost can only be lower than that says. **Where the shortage is small against what the stores can take up, a GW of backup is worth two or more;** where power is missing (unmoved 1941), little more than one.

*What this changes.* In today's climate years with more than a day at 5 % are gone with 10 GW (5.4 % today), so the level of once in 100 years lies between 0 and 10 GW, by my estimate near 5 and not 9. One GW more saves 4.0 GWh a year on average between 0 and 10 GW, so the price that pays for it is nearer to 10 000 to 20 000 EUR/MWh than to 32 000. *Estimates, until 5 GW are calculated;* the 19 GW of the third weather model will shrink as well (predictions 41 to 43). The depth alone needs 5 to 10 GW on the unmoved years, calculated (1941: all systems pass 5 % with 5 GW more, one with 10), where the filling less $G/(0.05\,\bar\ell)$ had said 5 to 7.5.

**With 5 GW calculated, 12:12: some 5 GW and 13 000 EUR/MWh in today's climate.** 86 real years with the demand of 2025, 8 systems, one price:

| more gas, GW | not served, GWh a year | years with more than a day at 5 % | one GW more saves, GWh a year | price that pays for it, EUR/MWh |
|---|---|---|---|---|
| 0 | 41.4 | 5.4 ± 2.3 % | | |
| 0 to 5 | | | 6.3 | 7 000 |
| 5 | 9.8 | **1.2 ± 1.0 %** | 3.3 (mean of the two beside it) | **13 000** |
| 5 to 10 | | | 1.75 | 25 000 |
| 10 | 1.1 | 0.0 | | |
| 10 to 20 | | | 0.1 | 425 000 |

So "at most once in 100 years more than a day of 5 % cuts" costs some 0.2 bn EUR a year of capital (5 GW), and a price of load not served of 13 000 EUR/MWh would make the model build it by itself, four times today's 3 000. It replaces the 9 GW and 32 000 written above, both from subtraction. The price is uncertain by the frequency: two years in 86 decide (1941 and 1987, 22 and 36 hours at 5 % left), and each GW beyond is dearer: 25 000 on the average of 5 to 10 GW, about 100 000 at 10. What remains after 5 GW are only the three deepest events; of the next five a quarter or less of what subtraction leaves (1997: 3 GWh, by subtraction 150), because before and within them the stores fill. *Limit:* the eight systems were sampled for the weather of 2013 at 3 000 EUR/MWh; a system sampled over many years would hold other amounts of gas, so the 5 GW are to be read as "more than these", the price less so.

**The drawn years with more gas, 16:57: some 10 GW and 17 000 EUR/MWh** (third model, 80 years with weights, systems 1 to 4, one price; the 36 years that matter calculated, the rest by subtraction; `check_spread_shortage.jl more … states=4 weights=…`).

| more gas, GW | not served, GWh a year | years with more than a day at 5 % | price that pays for one GW more there, EUR/MWh |
|---|---|---|---|
| 0 | 108 | 10.4 ± 3.2 % | 3 200 (mean of 0 to 5) |
| 5 | 36.5 | 4.8 ± 2.1 % | 8 900 (mean of 5 to 10) |
| 10 | 11.4 | **1.1 ± 0.7 %** | **17 000** (at 10, from the rate of decline) |

**"At most once in 100 years more than a day of 5 % cuts", final table for both climates:**

| | real years, demand of 2025 | third weather model |
|---|---|---|
| more gas than today's systems hold | 5 GW | 10 GW |
| capital for it, a year | 0.2 bn EUR | 0.45 bn EUR |
| price of load not served that makes the model build it | 13 000 EUR/MWh | 17 000 EUR/MWh |

All earlier figures in this section (9, 14, 19 GW; 30 000 to 50 000 EUR/MWh) came from taking $G$ off every hour and are replaced. What stays: **the requirement fixes the price better than the backup,** now within a factor of 1.3 against a factor of 2. Both prices lie inside the measured values of lost load (8 000 to 69 000). *Limits as before:* systems made for 2013 at 3 000 EUR/MWh, perfect foresight, no outages.
