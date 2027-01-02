# 41. Uncertain technology prices: near-optimal systems at many price points
*1 January 2027, 10:20. The user: "Let's think about uncertainty in the price of technology. Could we feasibly sample the product space of near optimal systems at different price points?" An exploration; one table calculated from existing runs, nothing else run. Not refereed.*

## 41.1 The product space and its trap
$K$: yearly capital costs, uncertain with law $\pi(K)$. At given $K$ our law is $\rho(\kappa\mid K)=e^{-\beta_kK\cdot\kappa+\Phi(\kappa)}/N(K)$, $\Phi=r\log Z$ (the dispatch of all years). **$\Phi$ does not contain $K$.** The product space wanted is
$$p(K,\kappa)=\pi(K)\,\rho(\kappa\mid K):\quad\text{first the world with its prices, then a near-optimal system for it.}$$
*The trap:* leaving out $N(K)$ gives a simpler joint law, with $K\mid\kappa$ in closed form, but its prices follow $\pi(K)N(K)$: worlds where everything is cheap win. A world 1 bn EUR a year cheaper would weigh $e^{39}$ times more at 40 nodes.

**Prop. 156.** *(a) $\log N$ is convex, $\nabla\log N=-\beta_k\,m(K)$ with $m(K)=\mathbb E[\kappa\mid K]$, and $\partial m/\partial K=-\beta_k\,\mathrm{Cov}(\kappa\mid K)$. (b) If $K_t$ is a stationary process with law $\pi$ that does not listen to $\kappa$, and $\kappa$ moves by the sampler at the current $K_t$, then $(K_t,\kappa_t)$ has the law $p$ in the limit of a slow $K_t$; for linear response and exponential memories the covariance of $\kappa$ with $K$ is too small by the factor $1/(1+\tau_\kappa/\tau_K)$.* *Proof.* (a) exponential family. (b) averaging principle; the factor from two coupled linear equations. $\square$
So $N$ is never needed: **prices drive, systems follow, nothing flows back.** Or simply separate price points, each started from its neighbour.

## 41.2 What one run already knows
By (a) the fluctuations at *one* set of prices are the elasticities (`scripts/check_price_response.jl`). Change in % of the row when the column gets 1 % dearer, 40 nodes hourly (4 runs, 4 084 steps) | full grid (2 runs, 1 082 steps):

| | onshore wind | solar | gas | batteries | hydrogen |
|---|---|---|---|---|---|
| onshore wind | **−1.14 ± 0.10 \| −0.83 ± 0.08** | +0.35 ± 0.04 \| +0.29 ± 0.04 | 0.0 \| 0.0 | +0.06 ± 0.03 \| +0.08 ± 0.04 | 0.0 \| 0.0 |
| solar | +0.43 ± 0.05 \| +0.31 ± 0.04 | **−0.78 ± 0.05 \| −0.69 ± 0.05** | +0.03 ± 0.01 \| +0.02 ± 0.01 | −0.14 ± 0.02 \| −0.12 ± 0.03 | 0.0 \| 0.0 |
| gas | 0.0 \| 0.0 | +0.14 ± 0.03 \| +0.10 ± 0.05 | **−0.11 ± 0.02 \| −0.12 ± 0.02** | +0.14 ± 0.02 \| +0.07 ± 0.03 | +0.05 ± 0.02 \| +0.07 ± 0.02 |
| batteries | +0.33 ± 0.16 \| +0.30 ± 0.15 | −0.58 ± 0.10 \| −0.42 ± 0.12 | +0.13 ± 0.02 \| +0.05 ± 0.03 | **−0.99 ± 0.09 \| −0.83 ± 0.11** | 0.0 \| 0.0 |
| hydrogen | −0.4 ± 0.3 \| 0.0 ± 0.3 | 0.0 ± 0.2 \| 0.0 ± 0.3 | +0.13 ± 0.05 \| +0.18 ± 0.04 | 0.0 ± 0.1 \| 0.0 ± 0.2 | **−1.26 ± 0.15 \| −0.94 ± 0.17** |

Offshore wind: −6 ± 1 and −11 ± 3, with +3 and +4 from onshore wind: it stands at the edge of being built. Two grids of 40 and 1 730 nodes agree. Solar and batteries go together, solar and wind, gas and batteries replace each other; gas hardly answers to its price, it is there for security.
*Reach:* one spread of a sum corresponds to a cost change of 3 % (onshore), 4 % (solar), 8 % (batteries), 12 % (hydrogen), 25 % (gas) at 40 nodes, and to 0.6, 0.7, 1.2, 2.0, 3.6 % on the full grid. So weights carry one run over a few per cent, not over the 20 to 50 % by which prices are uncertain, and the linear table bends before that.

**What dominates?** $\mathrm{Var}(\kappa)=\mathbb E\,\mathrm{Var}(\kappa\mid K)+\mathrm{Var}\,m(K)$. For solar ± 20 % in its price moves the capacity by some 15 %, its near-optimal spread is 3.3 %: prices win by far. For gas ± 20 % gives 2 %, its spread is 2.7 %: about equal.

## 41.3 Three things that come without a new dispatch
Every step records a system $\kappa_j$, its value $v_j$ (dispatch) and its rents $\varrho_j=-\nabla v$. None depends on $K$.
1. **Regret of every system at every price:** $R_j(K)=K\cdot\kappa_j+v_j-C^*(K)$, $C^*(K)$ the least cost (concave in $K$, known at the price points). So "which systems are near-optimal at *many* price points" is a table product of all sampled systems and all prices. *This is the robust, no-regret system.*
2. **Break-even prices:** $\varrho_j$ are the prices at which $\kappa_j$ itself is optimal ($v$ is convex; for capacities not at a bound). Each sampled system names its world.
3. **All runs add up to one function.** $v$ is convex, and each step gives value and slope, a lower bound everywhere. Fitted over all price points it predicts $\rho(\kappa\mid K)$ for prices never run; a few runs then check it.

## 41.4 Other uncertain numbers
Price of fuel and CO2, and of load not served ($V$, [40](40_expensive_weather.md) §40.6), stand in the dispatch, so $\Phi$ changes with them; but $\log Z$ is convex in them and its slope (fuel burnt, energy not served) comes with every dispatch. They are further axes of the same kind. The interest rate multiplies all $K$ by nearly the same factor: one axis that moves all. Prices are correlated; three to six independent directions will do, and 40 to 60 price points spread evenly over them.

## 41.5 Feasible?
| | a step | one price point (300 steps to arrive from a neighbour, 700 counted) | 60 points |
|---|---|---|---|
| 40 nodes, hourly | 0.85 to 1.1 s | 17 minutes | **17 hours on one card** |
| full grid, hourly | 100 to 120 s | 30 hours | 75 days of one card |

So at 40 nodes at once; on the full grid some five points, to check that the response found at 40 nodes carries over, as the table of §41.2 suggests for small changes. The 300 steps are a guess: a jump of 20 % in solar's price is five spreads at 40 nodes and thirty on the full grid, where the start should be moved along the learned response. Fixed weather throughout, so this does not wait for the weather.

*Open:* the law $\pi$ of the prices (from the spread of published projections); learning by doing, where the price depends on what is built ([39](39_long_time_scales.md)), is not an uncertainty but a feedback and breaks the convexity; decisions taken *before* the price is known need one system for all worlds, $\min_\kappa\mathbb E_KR$, which at fixed $\pi$ is just the optimum at the mean price, as the cost is linear in $K$. **So uncertainty of capital costs matters for the choice only through risk (the worst regret) or through waiting and learning, not through the mean.**

## 41.6 Regret, risk and the option to wait: a cheap uncertain technology against a dear safe one
*10:26. The user: "The underlying question is the regret one. If we have two technologies, of almost comparable expected future price, but one has considerably higher uncertainty, we want to see the trade off between the uncertain but maybe slightly cheaper tech and the slightly more expensive but safer one. Think H2 and methane." Not refereed.*

One system $\kappa$ is chosen, then the prices $K$ show. Cost $X=K\cdot\kappa+v(\kappa)$; $C^*(K)=\min_\kappa X$, concave. Three aims that disagree:

| aim | minimise | pushes towards |
|---|---|---|
| expected cost | $\bar K\cdot\kappa+v$ | the cheaper mean, blind to uncertainty |
| **risk** | mean of the worst share $\alpha$ of $X$ (CVaR) | the safe technology |
| **regret** | worst (or CVaR of) $X-C^*(K)$ | **a mixture:** it also hurts not to have built what became cheap |

**Prop. 157 (every cautious choice is the ordinary optimum at another price).** *Let $\mathcal Q$ be the reweightings of the price law that the risk measure allows (CVaR: at most $1/\alpha$ times the original; worst case: all). Then*
$$\min_\kappa\max_{Q\in\mathcal Q}\mathbb E_QX=\max_{Q\in\mathcal Q}C^*(\mathbb E_QK),\qquad\min_\kappa\max_{Q\in\mathcal Q}\mathbb E_Q[X-C^*(K)]=\max_{Q\in\mathcal Q}\big[C^*(\mathbb E_QK)-\mathbb E_QC^*(K)\big],$$
*and the cautious $\kappa$ is optimal at the price $\tilde K=\mathbb E_QK$ of the maximising $Q$.* *Proof.* $X$ is linear in $Q$ and convex in $\kappa$; exchange min and max (Sion); $\min_\kappa\mathbb E_QX=C^*(\mathbb E_QK)$. $\square$ **So the product space holds all of these answers:** once $C^*$ and $m=\nabla C^*$ are known over the prices (§41.3), the whole trade-off is a search in as many dimensions as there are uncertain prices, without a further dispatch. In the sampled law the risk term enters the exponent as a convex function of $\kappa$; it stays log-concave, and near-optimal *cautious* systems are sampled as before.

**Prop. 158 (the first insurance is nearly free).** *With $M=-\partial m/\partial K=\beta_k\mathrm{Cov}$: a move from the optimum at $\bar K$ to that at $\bar K+\eta d$ raises the expected cost by $\frac12\eta^2d^{\sf T}Md$ and lowers the exposure $d\cdot\kappa$ by $\eta\,d^{\sf T}Md$, to leading order.* *Proof.* Expansion about the optimum, where the first derivative vanishes. $\square$ *Measured* (40 nodes, §41.2): a premium of 10 % on hydrogen stores means 13 ± 2 % fewer of them, 0.18 bn EUR less exposed, for 9 M EUR a year more expected cost.

**Example: two technologies for one service.** Safe 100; uncertain between 60 and 130 alike, mean 95.

| share of the uncertain one | expected cost | dearest case | worst regret |
|---|---|---|---|
| 0 | 100 | 100 | 40 (missed the cheap world) |
| 0.25 | 98.8 | 107.5 | 30 |
| 0.5 | 97.5 | 115 | 20 |
| **0.57** | 97.1 | 117 | **17** |
| 1 | 95 | 130 | 30 |
| *a plant that can use both, 5 dearer* | **93.6** | 105 | **5** |

Least worst regret at the share $(c-l)/(u-l)$, $c$ the safe price, $l$, $u$ the ends of the other: no probabilities needed. *The last line is the point:* whoever can decide after the price is known gains from uncertainty, $\mathbb E\min(c,K)<\min(c,\bar K)$. Uncertainty speaks against a technology one must commit to and *for* one that one may still leave.

**Hydrogen and methane are uncertain in different places.**
- *Methane:* little capital, the price of fuel and CO2 uncertain. It shows in the dispatch, and the plant can then run less: part of the loss is avoided by itself. Scenarios of it need a dispatch each, like weather years; the slope (fuel burnt) is there in every dispatch.
- *Hydrogen:* capital of electrolysers and stores, sunk once built; the electricity it uses is priced by the system itself. Scenarios cost no dispatch.
- *Turbines that burn either, pipelines, caverns:* the options. They are bought before, used after.

So the full problem has **two stages:** commit $x$ now; prices show; add $y$ and dispatch: $\min_xK_0x+\mathbb E_K\min_y[Ky+v(x+y)]$, or its CVaR or worst regret. Convex; as a law one more level of the same kind as today's two (39 has the same form for decades). Its cost: a set of second-stage capacities for each price scenario.

*In today's model* hydrogen is a store and methane a plant with 120 EUR/MWh, electricity only. Their capacities hardly answer to each other's capital cost (+0.05 ± 0.02 and +0.13 ± 0.05 % per 1 %), so as *capacities* they are not rivals there; as *energy* in long calms they are, through the fuel price, which has not been varied. A real contest (heat, industry, transport) needs the sector model.

**What to run first** (40 nodes, fixed weather): price points over (hydrogen capital, methane fuel with CO2, one factor common to wind, solar and batteries), some 30; from them $C^*$, the trade-off curves "expected cost against worst regret and against CVaR", the share of each technology along them, and the sampled systems with the least worst regret among all within 1 % of the least expected cost.

## 41.7 Is the sector model the better place for this question?
*1 January 2027, 10:34. The user: "Would the combined sector model be more suitable for this?" Yes for the question, not for testing the method. Counts from `carbon_management.nc` (`scripts/check_sector_count.jl`); the lean count is an estimate by hand.*

**Why yes.** In the electricity model hydrogen is a store and methane a plant; they meet only in long calms. With all sectors they compete in four places: making hydrogen (electrolysis against methane reforming, with and without capture), heat (heat pumps against gas boilers and CHP), backup power, and synthetic fuels. Hydrogen then also has a demand of its own, mostly given from outside, so a wrong bet costs more than an idle store.

**What carries over.** Props. 156–158 use only that capital costs are linear in $\kappa$ and the dispatch cost is convex. Both stay true. A price of capital still needs no new dispatch for the regret table; a price of fuel or CO₂ does.

**What changes.**
- *The CO₂ rule becomes an axis of its own.* Under a cap the CO₂ price is a result of the model, and the price of methane alone no longer describes its risk. Under a given CO₂ price it does. To be chosen by the user.
- *The options are missing in that example file:* its turbines burn gas only (hydrogen has fuel cells), and no gas pipeline can be turned into a hydrogen pipeline. §41.6 says that exactly these gain from uncertainty. Without them the model would overstate the case for the safe technology. They must be added.
- *Two stages* are needed in either model and can be worked out on electricity.

**Size.** All sectors: 109 variables per node and hour (86 after the balances), about 100 nodes hourly on one card by proportion (38 §38.4). A lean choice, electricity, hydrogen, gas, one heat demand per node instead of five, no separate biomass, methanol, oil and CO₂ networks: some 25 to 35 per node. So 40 nodes fit on one card either way; the time per step is not measured.

**Order.** (1) The price points of §41.6 on the 40-node electricity model: tests the method and the fuel-price axis. (2) After the full-grid test: a lean sector model at about 40 nodes, with the two options added. (3) The same price points there.

## 41.8 The regret table from both sides, and what the literature has
*1 January 2027, 10:43. The user: "Sure. Then look at what is in the literature on these type of questions". Two short statements for the run X84, then the literature. Not refereed.*

$m_i$: systems with known dispatch cost $v_i^f=v(m_i;f)$ and rents $\varrho_i^f$ at the fuel prices $f$; worlds $j=(K_j,f_j)$; $R_{ij}=K_j\cdot m_i+v_i^{f_j}-C_j^*$.

**Prop. 159 (least worst regret between two small linear programmes).**
$$\min_\kappa\max_{i,j}\big[K_j\cdot\kappa+v_i^{f_j}-\varrho_i^{f_j}\cdot(\kappa-m_i)-C_j^*\big]\;\le\;\min_\kappa\max_jR_j(\kappa)\;\le\;\min_{w\ge0,\sum w=1}\max_j\sum_iw_iR_{ij}.$$
*Proof.* Left: $v$ is convex in $\kappa$, its tangents lie below. Right: take $\kappa=\sum_iw_im_i$, convexity. $\square$ The right side names a system, the left says how much better any other could be. An error of $C_j^*$ (known from above by the best cost in the table, from below by the tangents) enters once. With CVaR over worlds in place of the worst one the same holds. *Toy check* (two capacities, 8 worlds, 200 hours): lower 2 059, true 2 068 (grid), upper 2 105, best single system 2 128.

**From two bounds to a method** *(11:47; `scripts/evaluate_regret.jl toy`; not refereed).* With more capacities the left bound is weak: thirty tangents do not enclose a space of 217 dimensions. Example with 8 capacities, 21 worlds, regret in bn: from below 13.1, exact 18.0, the mixture's system when dispatched 20.0, its bound 23.7. But the table can be extended where it matters: take the system nearest to the best one so far among those whose tangents all stay below a level halfway between the two bounds, dispatch it at the five running costs of gas, add its tangents, repeat (the level method of Lemaréchal, Nemirovskii and Nesterov, from memory). Both bounds are valid at every moment, so it says itself how good its answer is.

| capacities | gap between the bounds after 5, 10, 20, 40, 60 further systems | best system found, above the exact optimum, after 10, 20, 40, 60 |
|---|---|---|
| 8 | 9, 1, – | 0.4 %, – |
| 24 | 34, 29, 10, 2, – | 7, 2.4, 0.6 %, – |
| 60 | 42, 38, 19, 8, 2 % | 7, 4.5, 2.0, 0.4 % |

So about as many systems as there are capacities for one or two per cent, a third of that for a system within some 5 %.

**Lemma 163 (one table for every question).** *$v(\cdot;f)$ does not contain the capital costs. So one dispatched system gives a valid tangent for every world with that $f$, whatever its $K$, and the best costs $C_j^*$ of all worlds, the least worst regret, the same for the mean of the worst fifth and the curve of cost against regret are all small programmes over one growing table.* *Proof.* $F_j(\kappa)=K_j\cdot\kappa+v(\kappa;f_j)$; convexity of $v$ alone is used. $\square$

**What follows for the work.** For the regret question *alone* the chains at 30 price points are not needed: a few hundred dispatches at fixed capacities answer it for a whole box of capital costs. The chains give what these cannot: the whole set of near-optimal systems at each price, hence how much of the answer is a choice. Since a mean system of the law is dearer than the optimum (each capacity near zero adds about $1/\beta_k$, 0.025 bn EUR a year), regrets are to be compared among mean systems, or among optima, not across. *Open:* time of one dispatch at 40 nodes (measured soon, X84 (b)); at 1 730 nodes the number of capacities, some 10 000, rules the plain method out, and sums per kind and region would have to serve as coordinates.

**Lemma 160 (corners are enough for capital costs).** *At fixed $\kappa$ and $f$ the regret $K\cdot\kappa+v-C^*(K,f)$ is convex in $K$: its maximum over a box lies at a corner.* *Proof.* $C^*$ is a minimum of functions linear in $K$. $\square$ In $f$ this is not so ($v$ and $C^*$ are both concave), so $f$ needs levels.

**What exists.** (S: the results used were read; A: abstract only)

| work | question | result | compared with ours |
|---|---|---|---|
| **Schricker et al., November 2026**, [2611.21531](https://arxiv.org/abs/2611.21531) (S) | one industrial site, hydrogen or natural gas, 7 price scenarios; *all* plans that stay below a regret limit in every scenario | plans for one scenario: worst regret 6 to 31 %; the best common plan 2.2 %, **it builds both connections and can switch** | the nearest. 4 typical days, 0.55 m variables, shown in pairs of capacities; prices of energy, not of capital |
| Xiong, Brown, Riepin 2025, [2507.01860](https://arxiv.org/abs/2507.01860) (S) | PyPSA-Eur, all sectors, 2 190 time steps: hydrogen and CO₂ pipelines, 5 plans against 3 outcomes | regret table of 60 optimisations; late pipelines cost up to 24 bn EUR a year after 2040 | the largest model with a regret table; outcomes are policies and delays, not prices; given plans, no best common one |
| Möbius, Riepin 2020, working paper BTU 2020(3) (S) | European power and gas, 3 scenarios | perfect knowledge worth 6 % of the investment in plants; ignoring the uncertain **CO₂ price: regret 0.1 to 3.6 bn EUR**, the widest of all | fuel and CO₂, not capital costs |
| Wiest et al. 2025, [2505.13277](https://arxiv.org/abs/2505.13277) (S) | Switzerland, biomass; 1 000 sampled worlds with uncertain capital costs, demand, resources | regret *curves* of strategies over all worlds | the nearest in method for capital costs; strategies are single shares, the rest adapts |
| van Greevenbroek et al. 2025, [2412.07464](https://arxiv.org/abs/2412.07464) (S) | green hydrogen in Europe (PyPSA-Eur, all sectors), 216 scenarios: electrolyser cost, CCS, biomass, imports, transport, weather | 25 Mt by 2040 within 10 % of the optimum in all with today's biomass; *none at all* costs 2 % or less in more than half of the scenarios; CO₂ storage and electrolysis matter most; **price of gas fixed at 29 EUR/MWh** | scenarios, no common plan; one quantity (hydrogen) |
| Neumann, Brown 2021, [2111.14443](https://arxiv.org/abs/2111.14443) (S) | PyPSA-Eur, electricity: near-optimal ranges under uncertain capital costs | wide ranges, some wind, grid and long storage always; surrogate of polynomial chaos | prices known before building: no regret, no hedge; 5 cost ranges that we use |
| Grochowicz et al. 2023, [2206.12242](https://arxiv.org/abs/2206.12242) (A) | the systems near-optimal in *every* weather year, as an intersection | geometry in few dimensions | the same set as ours with weather in place of prices; at most 8 dimensions (Schricker) |
| Ganter et al. 2024, [2407.05988](https://arxiv.org/abs/2407.05988) (A) | hydrogen chains for industry, demand and biomass uncertain | least regret: reforming with capture *and* electrolysis, biomass not | demand, not prices; best of the scenario designs, no mixtures |
| Riepin et al. 2020, [2008.07221](https://arxiv.org/abs/2008.07221) (S) | European power and gas, two stages | ignoring uncertainty costs 10 to 21 % of the investment in plants; demand and CO₂ price weigh, gas price little | three scenarios |
| van der Weijde, Hobbs 2011, [EPRG 1102](https://jbs.cam.ac.uk/wp-content/uploads/2023/12/eprg-wp1102.pdf) (S) | British grid, two stages, capital costs among the unknowns | perfect knowledge worth 3.0 % of cost, for the grid alone 0.08 %, waiting 0.02 % | the vocabulary of values |
| Patankar et al. 2022, [Energy Strategy Rev. 42, 100892](https://ardequeiroz.github.io/files/paper42.pdf) (S) | USA, all sectors, robust with a budget of bad surprises | 12 % less expected cost than the naive plan under bad surprises, **more diverse** | few time steps; prices can only get worse there, so "expected" is not about symmetric uncertainty |
| Möbius et al. 2021, [2110.04088](https://arxiv.org/abs/2110.04088) (A) | Europe, CVaR | risk aversion moves towards less emitting plants, flexible ones gain value, same total capacity | agrees with §41.6 on options |

**What this says for us.**
1. *The effect of §41.6 is known and confirmed:* a mixture, or a plant that can switch, has far less regret than any bet. New is not the phenomenon.
2. *Apparently open* (searches of one morning, no proof of absence): the whole law of low-regret systems at full resolution in time and space; the best common system for uncertain *capital* costs, with the table free of further dispatch (Prop. 157, Lemma 160). Regret tables for a few given plans exist, with all sectors too (Xiong); sets of low-regret plans exist for one site or few dimensions (Schricker, Grochowicz); many worlds exist for a small country (Wiest). No work found varies the capital cost of hydrogen and the price of gas together and asks for the best common European system.
3. *Gas and CO₂:* the price of gas is fixed in the large European hydrogen study, counts little in the two power-and-gas studies, where the CO₂ price counts much more, and decides at the industrial site, where hydrogen and gas are both bought. So gas matters where the two are exchangeable, in the sector model, and the CO₂ rule is the axis to choose with most care (§41.7).
4. *Two stages with new building after the price is known* are rare at this size (Schricker and Hobbs differ here: the first fixes all investments at once).

## 41.9 What does sampling add, and what does uncertain weather add?
*1 January 2027, 10:53. The user: "Does our sampling approach add anything methodologically? Would introducing weather uncertainty?" Two statements, one table from H120. Not refereed, the law of Prop. 161 never run.*

**What it does not add.** The one best hedge is an optimisation: price points, tangents, a small linear programme (Prop. 159). Any solver that can solve the price points gives it. Shares of sampled systems are not probabilities of the world; they depend on the temperature and on counting in MW.

**What it adds.**

**Prop. 161 (the law of hedged systems costs no more than today's).** *Worlds $j$ with weights $\pi_j$ that differ in capital costs only, $C_j^*$ known from the price points. With $R_j(\kappa)=K_j\cdot\kappa+v(\kappa)-C_j^*$ and a caution $\lambda\ge0$*
$$\frac1\lambda\log\sum_j\pi_je^{\lambda R_j(\kappa)}=v(\kappa)+G(\kappa),\qquad G(\kappa)=\frac1\lambda\log\sum_j\pi_je^{\lambda(K_j\cdot\kappa-C_j^*)}.$$
*$G$ is explicit and convex. So $\rho_\lambda(\kappa)\propto e^{-\beta_kG(\kappa)}Z(\kappa)^r$ is log-concave, and its step is today's with the capital cost $\tilde K(\kappa)=\sum_j\omega_jK_j$, $\omega_j\propto\pi_je^{\lambda(K_j\cdot\kappa-C_j^*)}$, in place of $K$.* *Proof.* $v$ leaves the sum; log-sum-exp of linear functions is convex; $\nabla G=\tilde K$. $\square$
- $\lambda\to0$: today's law at the mean price (least expected cost). $\lambda\to\infty$: worst regret. In between a curve of caution, one run per point.
- The dispatch does not notice: the change is one line in the force of the capacities. New curvature $\beta_k\lambda\,\mathrm{Cov}_\omega(K)$ along the uncertain prices; for large $\lambda$ the step has to be shorter there.
- So **all systems with low regret, in all capacities at once,** where the methods of §41.8 handle one site, pairs, or at most eight dimensions. Uncertain fuel needs one dispatch per price of fuel and step.
- *Also from sampling:* the response to all prices from one run (Prop. 156 a), smooth where optima jump; X84 tests it over large changes.
- *Limit:* in many dimensions a typical sample is well above the optimum, 5.2 bn EUR a year at 40 nodes daily (36), some 7 % of the cost. Regrets have to be compared between means, or at a lower temperature.

**Weather is another kind of uncertainty.** Prices turn out once; weather is drawn anew every year. So the first gives regret, the second an expectation with a limit for bad years; but *which law the weather follows* (1940 to 2025 or the recent climate, how heavy the tail) is uncertain once, like a price.

**Lemma 162 (the law of the weather is an axis as cheap as capital costs).** *$v=\sum_yp_yv_y(\kappa)$ over weather years with weights $p$. At fixed $\kappa$ the regret is convex in $(K,p)$ together, its maximum over a polytope lies at a corner; and one table $v_y(m_i)$ serves all $K$ and all $p$.* *Proof.* $C^*(K,p)$ is a minimum of functions linear in $(K,p)$. $\square$ The mean of the worst share of the years (CVaR) is one such polytope.

**Measured** (`scripts/check_weather_ranks.jl`; H120: 8 systems sampled with one weather year, 40 nodes hourly, 86 years of ERA5, today's prices; yearly income over capital cost):

| | mean | spread over the years | middle year | share of the 5 dearest years of 86 |
|---|---|---|---|---|
| wind, solar, batteries | 0.8 to 1.1 | 0.15 to 0.19 | 0.8 to 1.0 | 8 to 9 % |
| **gas** | 1.17 | **2.08** | **0.09** | **38 %** |
| hydrogen | 0.54 | 0.24 | 0.42 | 13 % |

- Gas is paid by a few years in a century, hydrogen in all years somewhat; they earn in the same years (rank correlation 0.76). A single weather year therefore decides the contest of the two beforehand.
- *Against it:* among these 8 systems, all of one price point and much alike, the best on average is also the best in 76 of 86 years, and a choice by one random year costs 0.03 bn a year. Weather hardly reorders *similar* systems. Whether it reorders gas-rich and hydrogen-rich ones is open; the mean systems of X84 are the right ones to ask.
- *New question that becomes possible:* the weather in which a given hedge fails. In the search of 38 and 40 replace the score "dear" by the difference $v_y(m_a)-v_y(m_b)$ of two systems.

**Decided, 1 January, 22:49** (the user left it to my judgement and sees no need): not all 30 systems. What the single weather year may decide beforehand is only the contest of gas and hydrogen. So after X84: four systems, the richest in gas, the richest in hydrogen, the mean one and the best hedge, through the 86 years, some 350 dispatches, one to two hours of a card (*estimate*), and only if the regret table turns on gas against hydrogen at all.
**Outcome, 2 January, 13:54:** it does not, so they are dropped. The best hedge among the 30 systems still has 93 % of the worst regret of today's system and holds the least hydrogen. Missing cheap hydrogen stores costs 0.0 to 2.8 bn EUR a year, having committed to them when they stay dear 2.9 to 11.5; gas is the other way round, missing its high price costs 24.5, preparing for it in vain 7.9 (NEXT_EXPERIMENTS X84). With everything decided at once, one weather year, and systems that all carry the slack of the law.

*The larger plan it replaces:* the 30 mean systems of X84 through the weather years of ERA5 at fixed capacities (about 2 600 dispatches per fuel price, by H120's times 8 to 15 hours of one card; 20 chosen years a quarter of it). Then regret over capital costs *and* weather laws from one table.
