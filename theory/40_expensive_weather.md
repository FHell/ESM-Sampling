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
- *Open:* slow weather too narrow, no dry years (38 §38.15); how much cold winters of the past count; how far beyond the record the model may go; small capacities earn only part of their cost in the law; all of this at 40 nodes.
- *Superseded:* 32 §32.3 (4b) as a way to sample, 38 §38.10 on single weeks with fixed prices at their ends.
