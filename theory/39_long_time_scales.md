# 39. REMIND-type long time scales in the near-optimal ensemble

31 December 2026. Marks: **[S1]** etc. = from that source (linked, listed at the end); **[P]** = from our own files; **[D]** = derived here; **[C]** = conjecture. Unmarked sentences are definitions, connecting text or, in §5, my proposals.

*Asked for by the user on 31 December 2026. Written by a subagent; read, checked and corrected by the theory session (16:34). An exploration: nothing here is planned before the electricity system at a fixed year is settled.*

**What was checked.** The derivations of §2.1 to §2.3, §3 and §4 and the numbers in them were redone and hold; the small checks were run again; the statements on the published coupling were compared with the paper and the code. Not checked: the statements on REMIND's inner structure beyond the cited pages, and §6. **Added by the review** are the paragraphs marked *[Review]*. The numbers use $\beta_k=4\cdot10^{-8}$ per EUR, which is also that of today's 40-node runs.

## Summary and recommendation

**Recommendation.** Build the pathway into our own law, and take the economy one-way from published REMIND scenarios. Do not couple to a live REMIND now. In order:

1. Run single-year ensembles for, say, 2030, 2040, 2050 with a corrected capital cost, the *user cost* (§2.1).
2. Join them by the condition that additions are non-negative, plus growth limits. That gives one law over paths, still log-concave, at the price of one dispatch per period and step.
3. Treat the carbon budget as a price path, with one number solved for if the budget itself must hold.
4. Measure how prices respond to demand, from covariances of an existing run. Only if that response is large does feedback to the economy deserve work.

*[Review]* I agree with the direction and would change the order: **the first experiment that decides something is the path law with two periods**, not independent years. Siting is nearly free, so independent years will contradict each other at many places, whatever is true of the system; that can be said in advance. And everything that makes REMIND interesting for Europe (electrification, hydrogen demand, fuels) needs the sector model first; until then the demand path is a given number.

**Why this works.**
- Without binding constraints between periods, the law of a whole path *is* a product of single-year laws of today's form. Periods talk to each other only through falling costs (absorbed by the user cost), irreversibility and growth limits, and budgets over time.
- Discounting inside one joint law makes later years hotter: at 5 % the year 25 years ahead is allowed 3.4 times today's excess cost. I advise equal temperature per period.

**About the published couplings.**
- REMIND and an hourly power model are iterated until a few averages agree. The authors derive that a fixed point is consistent with one joint optimum for a reduced case (one region, one year, no learning, no storage). Convergence is not proved, and they say so.
- An ensemble offers something the couplings lack: the response slopes, now set by hand, are covariances of the capacities.

**What does not work.** One budget imposed on the dispatches of all periods under today's exponents; sampling the carbon price as a variable; reading the frequencies of competing learning futures as probabilities; one joint potential for REMIND's default regional mode.

## 1. What REMIND does, and what is coupled

**REMIND** maximises discounted utility of consumption over the century, per world region, with perfect foresight [S1]. Terms used below:
- *Nested CES production*: output is made from labour, capital and energy services, which replace each other with fixed elasticities, in a tree.
- *Vintages*: capacity is remembered by its year of construction and dies along a lifetime curve.
- *Adjustment cost*: an extra cost, quadratic in the change of the building rate.
- *Nash* and *Negishi mode*: regions optimise separately and trade prices are iterated (the default), or one weighted world welfare is maximised.

Time steps are 5 years to 2060, then 10 and 20, up to 2150; there are 12 default regions. The interest rate follows from consumption growth. The solver finds a local optimum, "not guaranteed to be the global optimum". The carbon budget is met by adjusting a carbon price between iterations [S1]. Uncoupled, variability enters as storage, grid, curtailment and backup needs that grow with the wind and solar shares ([S1], [S2]).

**REMIND–DIETER** (2023; Germany, one node, one weather year) [S3]:
- *To the hourly model:* fixed and variable costs including fuel and CO₂ prices and the interest rate, annual demand, standing capacities.
- *Back:* for each technology $s$ the capacity factor, curtailment, and *markup* $\eta_s$ = its average price earned minus the average price paid by demand; also the peak residual load.
- *Stopping rule:* REMIND has converged and generation shares differ by at most about 5 %.

**REMIND–PyPSA-Eur** (published February 2026; Germany as an electrical island, 4 nodes, hourly, one weather year, 14 model years per iteration) [S4]: the same scheme with sector demands, storage and hydrogen. It stops when the imported parameters change by less than 5 % in four consecutive iterations. The code is in forks [S5]; REMIND's main release 3.7.1 contains no such coupling [S2]. For PyPSA-China a partial coupling is documented as unpublished [S6]. I found no coupling of PyPSA with another integrated assessment model.

**What is proved.** Gong et al. match the Lagrangians of two reduced models term by term [S3]. *Assumptions:* welfare maximisation equals cost minimisation of the power sector (they know of no theory proving this); one region; one year, with standing capacity and growth limits not binding; no adjustment cost; costs exogenous, so no learning; fixed demand; the same technologies; no storage or flexible demand. They call the conditions necessary, perhaps not sufficient, with full convergence "not guaranteed". The PyPSA paper adds no proof.

**PyPSA-Eur over several years** has three modes [S7]: *overnight* (one year from scratch); *myopic* (years in sequence, stock carried on, no knowledge of the future); *perfect foresight* (one linear programme over all years, with an optional total budget; years are weighted and annuities are paid while a unit is active [S8]). Myopic paths cost more than perfect-foresight ones [S9].

**Which ingredients matter for Europe** (my judgement, **[C]** unless marked):

| ingredient | effect on the law | weight |
|---|---|---|
| vintages, lifetimes, irreversibility | chain over periods | high |
| growth limits | nearest neighbours in time | high |
| demand path, electrification | data, or few extra variables | high |
| carbon budget over time | one global constraint | high for timing |
| falling costs, given in advance | user cost | medium |
| learning caused by Europe | not log-concave | low for solar, open for electrolysis |
| endogenous interest rate | negligible feedback (§2.4) | low |
| other regions, trade | rising import supply curves, convex | medium for fuels |

## 2. Each ingredient in the law

**Today.** With $F(\kappa)=-\beta_v^{-1}\sum_y w_y\log Z_y(\kappa)$ the law is $\rho(\kappa)\propto e^{-\beta_k[K\cdot\kappa+F(\kappa)]}$ and the force on a capacity is its expected rent $\varrho=-\partial F/\partial\kappa$ minus its annual cost [P]. $F$ is convex because $Z$ is log-concave (Prékopa). One caveat: the sampled form of $\log Z$ has a small convex kink where a store changes from charging to discharging while dumped energy has a price [P]. "Log-concave" below means "up to that kink".

### 2.1 Periods and vintages

**Path law.** Periods $p=1..P$, additions $a_p\ge0$, stock $\kappa_p=\kappa^0_p+\sum_{q\le p}\omega_{p-q}a_q$ with survival $\omega$, $\omega_0=1$. Let $W_p$ be the discount weight ($W_1=1$), $c_p$ the annuity of a unit built in $p$, and $C_p=c_p\sum_{q\ge p}\omega_{q-p}W_q$ its payments in present value. Near-optimality in present value gives **[D]**

$$\rho_J(a)\propto\exp\Big(-\beta_k\sum_p\big[C_p\cdot a_p+W_pF_p(\kappa_p)\big]\Big)\,\mathbf 1[a\ge0].$$

- *Log-concave*: each $F_p$ is convex and $\kappa$ is linear in $a$.
- *Force on* $a_p$: $\sum_{q\ge p}\omega_{q-p}W_q\varrho_q-C_p$, rents over the whole life minus the full cost.
- *Cost*: $P$ dispatches per step (times weather years), all parallel. No dispatch sees another period.

**Product theorem [D].** *Let $u$ solve $\sum_{q\ge p}\omega_{q-p}u_q=C_p$. Then*
$$\rho_J(\kappa_1..\kappa_P)\propto\prod_p e^{-\beta_k[u_p\cdot\kappa_p+W_pF_p(\kappa_p)]}\;\mathbf 1[a(\kappa)\ge0].$$
*Proof.* $a\mapsto\kappa$ is linear and triangular with ones on the diagonal, so its determinant is 1, and $\sum_pC_p\cdot a_p=\sum_pu_p\cdot\kappa_p$ + constant. $\square$

So the path is a product of single-year laws, cut by $a\ge0$. If annuities do not change with the vintage, $u_p=c_pW_p$, today's cost. If they fall, then for infinite life $u_p=c_pW_p+(c_p-c_{p+1})\sum_{q>p}W_q$: the annual cost plus the loss from having built before the price fell. This is the classical user cost of capital. For a steady decline at rate $g$ it is the annuity formula at the interest rate $r_i+g$. At 5 % interest and 25 years of life that is 10, 21 or 32 % above the annuity for $g$ = 1, 2 or 3 % a year **[D]**.

**Consequence [D].** The couplings pass annuities ([S3], [S4]). With falling costs the hourly model then asks for $\varrho_p=c_p$ and REMIND's vintages for $\varrho_p=u_p/W_p$. These differ by the numbers above unless a bound is active. I found no discussion of this; REMIND's own cost paths may make it small.

**What the walls do [C].** Siting is nearly free in cost, so independent draws would put wind in different places in 2030 and 2040. The walls $a\ge0$ make places persist. I expect many violations node by node, few by country; experiment 1 tests this.

*[Review]* **The walls are of the kind we already have.** In the coordinates $a$ the law is $e^{-\beta_k[C\cdot a+\text{convex}(a)]}$ on $a\ge0$: a linear cost, a convex function, and one wall per coordinate at zero, exactly the form of today's law in $\kappa\ge0$, with $P$ times as many coordinates. Thousands of capacities near zero are normal in today's full-grid runs. New is only that additions of different periods at one place act together through their sum: the sum is held by the rents, the timing hardly. So the risk "mixing with thousands of walls" (§5) looks smaller to me than the report puts it. Not tested.

*[Review]* **What the walls cost.** In our law every coordinate earns its cost less one unit of noise, $1/\beta_k$ = 25 million EUR a year. Today the coordinate is the stock, in the path law it is the *addition*. If siting is free, the site capacities are uniform given the totals $D_1<D_2$, and the walls change the weight of the totals by the exact factor $(1-D_1/D_2)^{n-1}$, $n$ the number of sites. The noise pushes early totals down and late ones up. A toy (40 sites, cost of onshore wind, made-up rents; `scripts/check_path_slack.py`): needs of 100 and 150 GW give 99 and 152, needs of 100 and 120 give 97 and 125, **needs of 100 and 100 give 93 and 108.** So growing technologies hardly notice; a technology that should stand still is built on by some 15 GW per period. For gas, cheaper per GW, it is more. Short periods and many sites make it worse: a path wants periods of ten years rather than five, or fewer places for the additions than for the stock.

### 2.2 Discounting is a temperature gradient

In $\rho_J$ period $p$ has the coldness $\beta_kW_p$, so its excess cost in its own money is about $n/(\beta_kW_p)$, with $n$ the number of free directions **[D]**. The factor after 25 years is 1.64 at 2 % and 3.39 at 5 %; after 75 years at 5 % it is 39. Our 40-node excess of about 5.5 bn €/a, 7–8 % of cost [P], becomes 13 % (at 2 %) or 27 % (at 5 %) in the last year of a 25-year path. That is a statement about discounting, not about the future.

Two repairs **[D]**:
- **Nested law N.** Each stage has its own temperature, and later stages enter by their value:
$$V_p(\kappa_{p-1})=-\tfrac1{\beta_k}\log\int_{a_p\ge0}e^{-\beta_k[\text{cost}_p+\delta_pV_{p+1}(\kappa_p)]}da_p ,$$
 with $\text{cost}_p=(C_p/W_p)\cdot a_p+F_p(\kappa_p)$ and $\delta_p=W_{p+1}/W_p$. ($\kappa_p$ stands for the stock by vintage.)
 With coldness $\beta_{p+1}=\delta_p\beta_p$ instead of $\beta_k$ throughout, this *is* $\rho_J$: the exponents cancel. With equal coldness the later partition function enters with the power $\delta_p<1$, exactly as $Z^r$ does today; physics calls this partial annealing [S18]. The least-cost limit is the same. Sampling it exactly needs later periods to relax faster than earlier ones.
- **Product law C.** $\prod_pe^{-\beta_k[(u_p/W_p)\cdot\kappa_p+F_p(\kappa_p)]}\,\mathbf 1[a\ge0]$. One density, log-concave, no separation of time scales. Where walls do not bind, C and N agree exactly. Where they bind, C weighs a conflict between two years without discounting, so its cold limit is slightly wrong. (A two-period toy confirms both statements and the identity with $\rho_J$.)

I recommend C as the working law and N as the yardstick on small cases.

### 2.3 Growth limits, adjustment cost, carbon budget

**Growth limits** $a_{p+1}\le\gamma a_p+s$ are linear. REMIND's **adjustment cost** has the form $(a_p-a_{p-1})^2/(a_{p-1}+s)$ in the code [S2], jointly convex as a quadratic over a linear term **[D]**. Both couple neighbouring periods, keep log-concavity and cost nothing.

**Carbon budget** $\sum_pE_p\le G$. It cannot be laid on the dispatches as they stand: their integrals carry different powers $rW_p$, and a product of powers is not one integral in which a common constraint could sit **[D]**. Three forms work **[D]**:

1. *Price path.* If emissions may move freely between periods, the budget means one present-value price $\lambda$, so $\mu_p=\lambda/W_p$, rising at the interest rate (Hotelling). Periods stay independent; the budget holds on average only. REMIND's default uses a prescribed shape up to the emissions peak instead [S2].
2. *Solved price.* $\rho\propto e^{-\beta_k\Phi^G}$, $\Phi^G(a)=\max_\lambda[\Phi_\lambda(a)-\lambda G]$. This is a maximum of convex functions, hence convex. The force is today's force at the price $\lambda(a)$; one scalar must be tracked. It adds one stiff direction, "more emissions in all periods at once". $\lambda$ itself cannot be sampled: it is a saddle, maximised while $a$ is minimised.
3. *Budget shares as plan variables.* Split $G$ into $e_p$, $\sum_pe_p\le G$, and sample them with the capacities. This is log-concave in $(\kappa,e)$, and equilibrium equalises $W_p\mu_p$. The extra slack is of order $P/\beta_k$, about 0.15 bn € for six periods.

Forms 2 and 3 agree to leading order. Form 2 is cheaper, form 3 is easier to trust.

### 2.4 Elastic demand and the economy

**Hourly elasticity** belongs in the dispatch and is convex. Even about −5 % removes most price peaks [S21]. **Annual service demand** and electrification are plan variables $d$ with a concave benefit $U(d)$: add $-U(d)$ to the exponent. The law stays log-concave, with the force "marginal benefit minus mean price" **[D]**.

**The whole economy.** Let $V(X,d)$ be the welfare, in money, that REMIND reaches when the power system costs $X=(X_1..X_P)$ and delivers $d$. If production and utility are concave, $V$ is concave and decreasing in $X$, so
$$\rho(a,d)\propto\exp\big(\beta_kV(X(a,d),d)\big)$$
is one log-concave law **[D]**. To first order it returns $\rho_J$, with $W_p$ the ratios of marginal utilities, that is the endogenous interest rate. The second order is $\tfrac12\beta_k\eta\,\delta X^2/C$. With consumption $C\approx10^{13}$ €/a and $\eta\approx2$ (my round numbers) it is below $10^{-3}$ nats for typical fluctuations and about 0.1 for the whole excess of 5.5 bn. **So the endogenous interest rate is irrelevant for the spread, and given discount factors suffice.**

Demand is different. A price error of 2 % on a bill of 210 bn €/a with elasticity 0.3 costs $\tfrac12\beta_k\,\varepsilon\,p\,d\,(\delta p/p)^2\approx0.5$ nat **[D]**. Above a few per cent of price spread the response matters.

### 2.5 Learning by doing

The unit cost $c(Q)$ falls with cumulative capacity, so total cost is concave in it and the law is not log-concave; optimisation needs integer variables ([S10], [S11]). For Europe, endogenous learning lowered hydrogen cost strongly: without it, it was overestimated by up to 67 % in 2030 and 38 % in 2050 [S10].

**Structure [D].** Cumulative deployment $Q$ is linear in $a$. Write $\Phi=\Phi_0(a)+T(Q)$, with all learning in $T$. Then:
- Given $Q$, the law of everything else is log-concave and does not depend on the learning curve.
- The marginal of $Q$ is $\exp(-\beta_k[A_0(Q)+T(Q)])$ with $A_0$ convex. A few runs with exogenous costs give $A_0$, since its gradient is a mean force.
- *Any* learning curve, or any assumption about building outside Europe, can be added afterwards. There can be two basins only where $|T''|>A_0''$.

**This is an opportunity:** a map of cost against early deployment for all learning assumptions at once, where the optimiser gives one point per assumption.

**Limits.** 1 bn €/a of difference is $e^{40}$ in weight, so basins are populated all or nothing. Report the curve, never frequencies. A one-dimensional toy (electrolysis, learning rate 16 % as in [S10], from 4 GW, 1 000 €/kW, linear demand curve) had two minima in three of four cases, the barrier only 0.5 to 3 nats, the difference 5 to 100 **[D, toy]**. So crossing may be easy while the choice is stiff.

**Size.** 500 GW of extra European solar on about 3 000 GW worldwide [S19] lowers its cost by 5 % at a learning rate of 20 % **[D]**: given cost paths suffice. Electrolysis stood at a little over 4 GW [S20]; 50 GW more would roughly halve its cost **[D]**: there it matters.

## 3. The coupling itself

**When is there one law? [D]** Let the power side respond to macro variables $x$ (demand, prices, interest) and the macro side to $\kappa$. The two conditions are the gradient of one $\Phi(\kappa,x)$ only if the cross-derivatives are symmetric. That holds when both sides exchange true marginal values of quantities they share. It fails for:
- regions in Nash mode with global learning: REMIND's Nash and Negishi results differ because of this spillover [S1];
- price-taking investors with learning: today's building cheapens later vintages, not the reverse;
- distorting taxes. Böhringer and Rutherford give such cases as those where no equivalent optimisation problem exists [S12].

Then only a fixed point is defined. "The ensemble" means the power law *given* the fixed-point $x$, not a joint law.

**If one side is a distribution [D].** Take
$$\mathcal F[\rho,x]=\int\rho\,\Phi(\kappa,x)\,d\kappa+\beta_k^{-1}\int\rho\log\rho\,d\kappa .$$
Its stationary points are: $\rho$ is our law at given $x$, and $\int\rho\,\partial_x\Phi=0$, the macro side optimal against ensemble **means** of the marginal values. Alternating between the sides never increases $\mathcal F$, and for jointly and strictly convex $\Phi$ the fixed point is unique. Hence:
- Exchange means, and form ratios last: the market value is $E[\sum_h\lambda_hG_h]/E[\sum_hG_h]$, not the mean of ratios.
- This is *one economy facing the whole ensemble*. Letting each system have its own economic response is a different law, $e^{-\beta_k\min_x\Phi(\kappa,x)}$. They differ by the 0.5 nat of §2.4 for small price spreads.

**Slopes for free [D].** With $\Phi_{\rm eff}(x)=-\beta_k^{-1}\log\int e^{-\beta_k\Phi}d\kappa$,
$$\Phi_{\rm eff}''=E[\Phi_{xx}]-\beta_k\,\mathrm{Cov}(\Phi_x),\qquad \partial E[\kappa_i]/\partial K_j=-\beta_k\,\mathrm{Cov}(\kappa_i,\kappa_j).$$
The first term is the response at fixed capacities, the second what rebuilding takes off. (Checked numerically on a one-variable law.) The couplings set these slopes by hand and name their numerical determination as future work [S4].

**Three weaknesses of the published exchange.**
1. *The coarse problem is degenerate [D].* At the joint optimum every technology in use earns its cost, so cost minus markup is the same for all, and REMIND's linearised power sector is indifferent between all mixes. A toy confirms it: 70.29, 70.29, 70.51 against a mean price of 70.3 €/MWh. Averages certify the optimum but do not select it; the curvature must come from elsewhere.
2. *Hand-set slopes may shift the answer [D, to be checked with the authors].* The paper says that these "anticipation factors" vanish at agreement and do not affect the equilibrium [S4]. In the code I read, the markup depends on the share and is multiplied by the technology's own generation [S5]. The derivative of the product keeps a term $|\eta_s|\,a_s\,\text{share}_s$ even at agreement. In a three-technology toy with the slopes found in that code the optimum moved from shares 0.51/0.19/0.30 to 0.54/0.31/0.15. The integrated form, zero slope at the reference, reproduced it; [S12] does this. I have not run REMIND, whose other terms may hide the effect. *[Review]* The product is in the code as described (markup equation in `modules/32_power`, times own generation in `21_tax`), and the paper does say that the factors "only affect the convergence behaviour, not the equilibrium solution". But the code also has a switch that fades the factors out over the last iterations, after which the effect would be gone. Its default is off; whether the published runs used it is not known. So this is a question to the authors, not a finding.
3. *Convexity gaps.* Prices reach only points on the concave envelope of $V$ **[D]**. REMIND as coded has learning, early retirement multiplied by stock, and share-dependent costs ([S1], [S2]), so $V$ need not be concave.

**Conclusion.** Do not send markups and capacity factors into a second copy of the power mix. Send three things: the value $\Phi_{\rm eff}$ as a function of annual demands and prices, its gradient, its Hessian. Passing a locally fitted *function* and its integral is what [S12] does for energy demand, and it converges there if energy is a small part of the economy.

## 4. Foresight and uncertainty

One recursion covers all cases **[D]**; $\xi$ is what is learned before stage $p{+}1$:
$$V_p(\kappa_{p-1})=-\tfrac1{\beta_p}\log\int e^{-\beta_p\left[\text{cost}_p(a_p,\kappa_p)+\delta_p\,E_\xi V_{p+1}(\kappa_p;\xi)\right]}da_p .$$

- *Perfect foresight, joint:* no $\xi$, $\beta_{p+1}=\delta_p\beta_p$: $\rho_J$.
- *Perfect foresight, equal temperature:* $\beta_p=\beta_k$: N.
- *Myopic:* $V_{p+1}$ dropped, annuities as cost: a product of conditional laws. It equals the overlay of single-year laws only if annuities are constant and nothing binds between periods.
- *Limited foresight:* $V_{p+1}$ cut after some periods or replaced by a linear residual value. The user cost is the best linear choice when nothing binds.
- *Uncertain future:* a tree. The average sits *outside* the logarithm, so each branch enters with its probability as a power.

This is the recursion our files use for weeks within a year [P], with periods instead of weeks. The same warning holds: a flat joint law, in which a later decision has the weight "probability × discount", overheats that decision **[D]**. Temperature belongs to the stage, not to the weight.

**Two spreads, to be kept apart [D].** *Near-optimality:* plans that are all acceptable under the same beliefs; its size is our choice of $\beta_k$. *Uncertainty:* unknown costs $\theta$, demand, politics; its size is a claim about the world. There are three ways to average over $\theta$:
- in the exponent, $e^{-\beta_kE_\theta\Phi_\theta}$: one plan that must serve all futures;
- outside the law, $E_\theta[\rho_\theta]$: what one would build knowing $\theta$. This is Monte Carlo over scenarios; the decision then ignores the uncertainty [S17];
- inside the integral, $E_\theta[e^{-\beta_k\Phi_\theta}]$: wrong, it favours lucky futures. This is the reason why our weather average stands outside the logarithm [P].

Report $\mathrm{Var}=E_\theta\mathrm{Var}(\cdot|\theta)+\mathrm{Var}_\theta E(\cdot|\theta)$ as two numbers.

**What others do.** Alternatives over pathways "remain scarce" [S13]: found by minimising and maximising quantities in a cost band, combined with two-stage uncertainty [S13], or myopically over 216 scenarios [S14]. For one year the band has been sampled uniformly [S15]. Multi-horizon stochastic programming hangs operating years on the nodes of a strategic tree [S16], the structure used here. I found no one who samples pathways from a law of this kind.

## 5. Candidates

Costs assume about 25 minutes per year-ensemble at 40 nodes hourly and 1 500 steps on one card [P], and 0.7 to 1.6 days on the full grid (38 to 90 s per step).

**0. Independent years with user cost.**
- *Law:* $\prod_pe^{-\beta_k[(u_p/W_p)\kappa_p+F_p(\kappa_p)]}$, no walls.
- *Answers:* near-optimal systems of 2030, 2040, 2050; where the years contradict each other.
- *Lost against REMIND:* everything between periods except cost decline.
- *Cost:* 3 periods ≈ 1.2 h. *Risk:* none new.
- *Smallest experiment (1):* three chains; the cost-weighted share of $a<0$, per node and per country.

**1. Path law with walls, growth limits and a carbon price path.**
- *Law:* C of §2.2, or $\rho_J$ if near-optimality in present value is wanted.
- *Answers:* which 2030 decisions stay open or close options for 2050; near-optimal timing; stranded assets as a distribution.
- *Lost:* response of demand, fuel prices, learning.
- *Cost:* 6 periods ≈ 2.5 h; full grid 4 to 9 days.
- *Risk:* mixing with thousands of walls $a\ge0$, many active.
- *Smallest experiment (2):* one node, three periods, against the perfect-foresight linear programme; J, N and C side by side.

**2. Carbon budget and a scenario tree.**
- *Law:* the recursion of §4 on a tree, with $\Phi^G$.
- *Answers:* robust first steps; near-optimality against uncertainty in two numbers; the distribution of emission timing under a fixed budget.
- *Lost:* the economy.
- *Cost:* 6 periods × 3 futures × 5 weather years = 90 dispatches per step, ≈ 37 h at 40 nodes.
- *Risk:* the time-scale separation of N. As $\delta_p$ is near 1 and coupling runs only through walls, I expect a mild one **[C]**.
- *Smallest experiment (3):* the scalar price controller on candidate 1, two periods.

**3. Learning as a map.**
- *Law:* $e^{-\beta_k[A_0(Q)+T(Q)]}$ for one technology, electrolysis.
- *Answers:* what early deployment costs and buys, for every learning curve at once.
- *Lost:* learning in the rest of the world, which stays an assumption.
- *Cost:* 5 to 10 runs of candidate 1.
- *Risk:* $Q$ is a path, not a number; it needs one or two parameters (early volume, late volume). *[Review]* In today's electricity model electrolysis only fills a store (some GW). A learning map for it makes sense with hydrogen demand, that is, after the sector model.
- *Smallest experiment (4):* $A_0$ at three volumes in the three-period toy.

**4. Economy as a mean field.**
- *Law:* stationary point of $\mathcal F[\rho,x]$ with $V$ quadratic around a REMIND scenario.
- *Answers:* demand and prices consistent with the ensemble; whether near-optimal freedom is visible to the economy at all.
- *Lost:* REMIND's non-convex parts; regions in Nash mode have only a fixed point.
- *Cost:* 5 to 10 runs of candidate 1, plus REMIND runs by others.
- *Risk:* noisy covariances; non-concave $V$.
- *Smallest experiment (0), possible now:* the price–demand slope by the covariance formula from a recorded run, against one run with 10 % more demand. *[Review]* Nearly: the records hold prices per capacity, not the mean price paid by demand, and the first term of the formula needs the dispatch at another demand. Both come from the approximate dispatch at some 16 recorded states, minutes on one card.

**Recommendation.** Do experiments 0 and 1 first: they need no new sampler. Then experiment 2 and candidate 1 at 40 nodes, three periods, then six. *[Review: experiment 0, then the path law with two periods directly; experiment 1 is a by-product.]* Candidate 2 comes next, because it answers the question a planner has: what to do now. Candidate 3 is the most original and depends only on candidate 1. Leave candidate 4 until experiment 0 shows a price response above a few per cent.

## 6. What I could not establish

- Whether REMIND–PyPSA-Eur has been compared with a joint optimum. I found none; "converged" means that parameters stopped moving.
- The real size of the user-cost gap (§2.1) and of the anticipation shift (§3): both need the authors or a REMIND run.
- Part of Gong et al.'s derivation (capacity factors of renewables) is only "available on request".
- The state of the unpublished PyPSA-China coupling, and REMIND's stochastic version, which [S1] mentions and I did not find.
- Whether 1 500 steps suffice for a path law. The cost figures assume it.
- REMIND's discount and cost paths were not checked against our cost data.

**Mine, not from sources:** the product theorem in this setting, discounting as temperature, laws N and C, the budget forms, the learning map, the free-energy form of the coupling, the covariance slopes, and the criticisms in §3. User cost, Hotelling's rule, partial annealing and fluctuation–response are textbook. I did not search whether others combined them this way.

## Sources

- [S1] Baumstark et al. 2021, REMIND2.1, *Geosci. Model Dev.* 14, 6571. <https://gmd.copernicus.org/articles/14/6571/2021/>
- [S2] REMIND code, release 3.7.1 (25 September 2026). <https://github.com/remindmodel/remind>
- [S3] Gong et al. 2023, REMIND v3.0.0 with DIETER v1.0.2, *Geosci. Model Dev.* 16, 4977. <https://gmd.copernicus.org/articles/16/4977/2023/>
- [S4] Odenweller et al. 2026, REMIND v3.5.1 with PyPSA-Eur v2025.07.0, *Prog. Energy* 8, 025001. <https://doi.org/10.1088/2516-1083/ae3ffe>; preprint October 2025, <https://arxiv.org/abs/2510.04388>
- [S5] Code of [S4]. <https://github.com/aodenweller/remind> and <https://github.com/aodenweller/pypsa-eur>
- [S6] PyPSA-China v1.3.2 (December 2025). <https://github.com/PyPSA/PyPSA-China>; coupling tools <https://github.com/pik-piam/IAM-PyPSA-coupling>
- [S7] PyPSA-Eur documentation v2026.11.1, "foresight". <https://pypsa-eur.readthedocs.io/en/latest/>
- [S8] PyPSA documentation, pathway planning (periods with weights, annualised cost while active). <https://docs.pypsa.org/latest/user-guide/optimization/pathway-planning/>
- [S9] Victoria et al. 2022. <https://arxiv.org/abs/2109.09563>
- [S10] Zeyen, Victoria, Brown 2023, *Nat. Commun.* 14, 3743. <https://doi.org/10.1038/s41467-023-39397-2>
- [S11] Messner 1997, *J. Evol. Econ.* 7. <https://pure.iiasa.ac.at/id/eprint/5296/1/RR-97-15.pdf>
- [S12] Böhringer, Rutherford 2009, *J. Econ. Dyn. Control* 33, 1648; read as the 2006 discussion paper. <https://madoc.bib.uni-mannheim.de/1222/>
- [S13] Schricker et al., November 2026, preprint. <https://arxiv.org/abs/2611.21531>
- [S14] van Greevenbroek et al. 2025, *Joule*; read as preprint. <https://arxiv.org/abs/2412.07464>
- [S15] Pedersen et al. 2021. <https://arxiv.org/abs/2010.00836>
- [S16] Kaut et al. 2014 (abstract only). <https://optimization-online.org/2012/08/3551/>
- [S17] Cai 2025, review of uncertainty in integrated assessment models. <https://arxiv.org/abs/2511.00378>
- [S18] Coolen, Penney, Sherrington 1993. <https://papers.neurips.cc/paper_files/paper/1993/file/c0f168ce8900fa56e57789e2a2f2c9d0-Paper.pdf>
- [S19] IEA PVPS Snapshot 2026. <https://iea-pvps.org/snapshot-reports/snapshot-2026/>
- [S20] IEA Global Hydrogen Review 2026. <https://www.iea.org/reports/global-hydrogen-review-2026/executive-summary>
- [S21] Brown, Neumann, Riepin 2024. <https://arxiv.org/abs/2407.21409>
- [P] Our files: `docs/system/ensemble.md` (law, temperatures); `theory/36` (kink of log Z, excess cost, temperature by stage); `theory/37` (limited foresight within a year); `theory/38` (several years, annual limits, costs).

The papers read closely are in `literature/` (not versioned; list in [literature/README.md](../literature/README.md)).

[S1]: https://gmd.copernicus.org/articles/14/6571/2021/
[S2]: https://github.com/remindmodel/remind
[S3]: https://gmd.copernicus.org/articles/16/4977/2023/
[S4]: https://doi.org/10.1088/2516-1083/ae3ffe
[S5]: https://github.com/aodenweller/remind
[S6]: https://github.com/PyPSA/PyPSA-China
[S7]: https://pypsa-eur.readthedocs.io/en/latest/
[S8]: https://docs.pypsa.org/latest/user-guide/optimization/pathway-planning/
[S9]: https://arxiv.org/abs/2109.09563
[S10]: https://doi.org/10.1038/s41467-023-39397-2
[S11]: https://pure.iiasa.ac.at/id/eprint/5296/1/RR-97-15.pdf
[S12]: https://madoc.bib.uni-mannheim.de/1222/
[S13]: https://arxiv.org/abs/2611.21531
[S14]: https://arxiv.org/abs/2412.07464
[S15]: https://arxiv.org/abs/2010.00836
[S16]: https://optimization-online.org/2012/08/3551/
[S17]: https://arxiv.org/abs/2511.00378
[S18]: https://papers.neurips.cc/paper_files/paper/1993/file/c0f168ce8900fa56e57789e2a2f2c9d0-Paper.pdf
[S19]: https://iea-pvps.org/snapshot-reports/snapshot-2026/
[S20]: https://www.iea.org/reports/global-hydrogen-review-2026/executive-summary
[S21]: https://arxiv.org/abs/2407.21409
