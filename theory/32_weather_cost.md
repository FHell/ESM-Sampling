# 32. The cost of a weather year, and sampling expensive years more often

2026-12-28. *Question of the owner:* bias the weather toward the challenging and expensive years, by something like the real cost a year causes; simplest the cost of dispatch. Can it be calculated or learned? No sampling of weather here, only paper and single deterministic programs (fixed weather first).

## 32.1 Definitions
$Q(\kappa,\omega)$: least cost of dispatch in year $\omega$ with capacities $\kappa$, load not served at 3 000 EUR/MWh included. $C(\omega)=\min_\kappa[K\kappa+Q(\kappa,\omega)]$: least total cost if the system were built for this year alone.

**Lemma 110 (prices of one year bound every other year).** At fixed $\kappa$ the weather enters the dispatch program only through its right-hand sides $b(\kappa,\omega)$ (load, availability times capacity, inflow). The set $Y$ of admissible prices does not depend on it. So $Q(\kappa,\omega)=\max_{y\in Y}y^{\mathsf T}b(\kappa,\omega)$: convex in the weather, and *any* prices $y$, for example those solved for another year or another $\kappa$, give a lower bound $y^{\mathsf T}b(\kappa,\omega)\le Q(\kappa,\omega)$ for the price of one pass over the data. *Proof:* duality of linear programs. $\square$

## 32.2 Test: 22 historical years at 40 nodes, daily means
`scripts/check_weather_cost.py`; own linear program from `data/processed/model.h5` (NASA weather and load model, 2001 to 2022), solved by HiGHS. First $C(\omega)$ and the best capacities of every year; then $Q$ at two fixed references: the mean of those capacities, and those of the year with the lowest $C$ ("mild").

**Stopped on 2026-12-28 at the owner's wish, before any result** (theory only for now). Known so far: one dispatch year takes 21 s, and the bound from its own prices equals its cost. The mode `score` of the script has never been run.

*Predictions, before the runs:*
1. $Q$ at the mean capacities varies between the years with a standard deviation of 5 to 15 % of its mean (65 %).
2. Correlation of $Q$ (mean capacities) with $C$ over the years at least 0.8 (65 %).
3. The two references rank the years alike: rank correlation at least 0.8 (70 %).
4. Correlation of $Q$ with the annual mean residual load, the indicator of the present stress tilt, between 0.7 and 0.95 (65 %).
5. The best lower bound from the prices of the other 21 years reaches at least 90 % of $Q$ in the median year (60 %), and its correlation with $Q$ is at least 0.8 (60 %).

## 32.3 How to use the cost (paper; not refereed)
Let $\rho$ be the law of the weather and $S(\omega)$ a score of the *weather alone*: $Q(\bar\kappa,\omega)$ at fixed reference capacities $\bar\kappa$, or something learned that comes close.

1. **Tilted weather.** Draw from $\rho_\lambda\propto\rho\,e^{\lambda S}$ instead of $\rho$. The weather chain needs only $S$, nothing of the dispatch. Every mean over $\rho$ comes back with the weights $e^{-\lambda S}$. *An error of $S$ biases nothing:* the known, imperfect $S$ is in the law and in the weights. It only makes the tilt less useful.
2. **What it costs.** If $S$ is about normal with standard deviation 1, the law moves by $\lambda$ standard deviations and the untilted means keep the fraction $e^{-\lambda^2}$ of the sample: 78 % at $\frac12$, 37 % at 1, 2 % at 2.
3. **For better means alone** a much weaker tilt is enough. The smallest variance for a mean of $f$ is reached with a law $\propto\rho\,|f|$. For the mean cost that is $\rho\,S$ itself: every year in proportion to its cost, with weights $\bar S/S$, close to 1.
4. **For cautious capacities** the tilt is part of the goal and is not weighted away. Two forms. (a) *Fixed score:* capacities for the law $\rho_\lambda$; an ordinary mean over years, so everything proved for means over years stays, Theorem 105 included. (b) *Score at the current capacities:* the goal becomes $K\kappa+\frac1\lambda\log\mathbb E_\rho e^{\lambda Q(\kappa,\omega)}$.

**Lemma 111.** For $\lambda\ge0$ the goal (b) is convex in $\kappa$ (fixed impedances), and its slope is $K+\mathbb E_{\rho_{\lambda,\kappa}}\partial_\kappa Q(\kappa,\omega)$ with $\rho_{\lambda,\kappa}\propto\rho\,e^{\lambda Q(\kappa,\cdot)}$. *Proof:* $Q(\cdot,\omega)$ is convex; the logarithm of a mean of exponentials of convex functions is convex (Hölder) and increasing in each. The slope is the derivative of the logarithm. $\square$ So (b) is as good-natured as the present goal, and it cannot be fooled by a reference that hides a weakness of the current capacities. Whether Theorem 105 survives in (b) is open: the logarithm adds the covariance of the prices of two capacities over the years, with the wrong sign when both are valuable in the same years.

5. **Unit of $\lambda$.** In (b) $\lambda$ is one over an amount of money: the extra cost of a year that makes it $e$ times more important. That is easier to choose than a number of standard deviations.

## 32.4 Which events drive the cost of the whole system? (paper; standard duality, put together for this question; not refereed)
*The owner's question, 2026-12-28:* sample and identify the compound events (Dunkelflaute and the like) that drive the total cost, including capacity that is built only for rare, intense events.

Goal $\min_\kappa K\kappa+\mathbb E_\rho Q(\kappa,\omega)$, optimum $\kappa^*$. Rent of capacity $i$ in year $\omega$: $r_i(\omega)=-\partial_{\kappa_i}Q(\kappa^*,\omega)=\sum_t a_{it}\mu_{it}\ge0$, the prices of its own limits, summed over the hours (for stores also the limits of the level).

**(1) Who pays.** For every capacity that is built and not at its upper bound $K_i=\mathbb E_\rho r_i$. So $\sum_iK_i\kappa_i^*=\mathbb E_\rho R$, $R(\omega)=\sum_i\kappa_i^*r_i(\omega)$: the capital cost is split over years, hours and places without remainder, and all parts are $\ge0$. *The law of the driving events* is therefore
$$\rho^R(\omega,t,i)\propto\rho(\omega)\,\kappa_i^*a_{it}(\omega)\mu_{it}(\omega):$$
draw a euro of capital cost at random and ask in which hour of which weather it is earned.

**(2) The same law is the best one to sample.** The capacity chain needs $\mathbb E_\rho r_i$. An event of probability $p$ that has to pay for a capacity alone has rent $K_i/p$ and gives the estimate the variance $K_i^2(1/p-1)$. Drawn from $\rho\,R$ with the weights $1/R$, the estimate of $\mathbb E_\rho R$ has no variance at all. A share of $\rho$ mixed in keeps the weights bounded. The law $\rho R$ needs an estimate of $R$; an error of it biases nothing (32.3, 1).
*Not the cost of dispatch:* once the backup is built, the rare event costs little more than fuel, while the rent shows what the backup is worth.

**(3) How rare can an event be and still build something?** The price is at most $V$, that of load not served. A capacity with running cost $c$ that earns only in events of $D$ hours with frequency $p$ per year is built only if $pD\,(V-c)\ge K_i$. Here for gas ($K=43\,900$ EUR/MW a year, $c=120$, $V=3\,000$ EUR/MWh): $pD\ge15$ hours per year; ten days of shortage justify it down to about once in 16 years. Rarer ones are met by not serving load. With $V=\infty$ the answer is the worst event the weather law can produce, that is, a statement about its tail and not about the energy system.

**(4) What an event causes.** Rents cannot tell what would happen without the event: two events that need the same capacity share its rent, and without one of them nothing would change. Let $\rho_p=(1-p)\rho_0+p\,\nu$, $\nu$ the event years, $C(p)$ the least total cost, $\kappa_p$ the optimum. $C$ is concave in $p$ (a minimum of linear functions), $C'(p)=\mathbb E_\nu Q(\kappa_p)-\mathbb E_{\rho_0}Q(\kappa_p)$, and
$$C(p)-C(0)=\underbrace{p\,C'(p)}_{\text{dearer operation when it happens}}+\underbrace{\big[K\kappa_p+\mathbb E_{\rho_0}Q(\kappa_p)\big]-\big[K\kappa_0+\mathbb E_{\rho_0}Q(\kappa_0)\big]}_{\text{premium: what the prepared system costs more in ordinary weather}},$$
both $\ge0$ when the event years are the dearer ones for $\kappa_p$. *Proof:* insert $C(p)=K\kappa_p+(1-p)\mathbb E_{\rho_0}Q(\kappa_p)+p\,\mathbb E_\nu Q(\kappa_p)$; $\kappa_0$ minimises the last bracket. $\square$ "Capacity built only for the rare events" is $\kappa_p-\kappa_0$. Ordered by severity (leave out all events beyond a level, then lower the level) the parts add up, which single events do not.

**(5) In the ensemble.** With $F=-\frac1{\beta_\kappa}\log\int e^{-\beta_\kappa[K\kappa+\mathbb E_\rho Q]}$ in place of $C$ all this holds with means over the near-optimal systems; $F$ is concave in $\rho$ too, and $\partial_p\mathbb E\kappa=-\beta_\kappa\,\mathrm{Cov}\big(\kappa,\ \mathbb E_\nu Q-\mathbb E_{\rho_0}Q\big)$ comes from the fluctuations of one run. (1) becomes $K_i=\mathbb E r_i+$ a term of the size $1/(\beta_\kappa\kappa_i)$, so small capacities pay part of their cost with the slack.

**(6) What an event is.** Not a threshold on wind and sun. $Q(\kappa,\omega)=\max_{y\in Y}y^{\mathsf T}b(\kappa,\omega)$ with a set $Y$ that does not depend on the weather: every year picks a price pattern $y$, which says in which region and over which hours a missing MWh counts. Similar patterns are one kind of event. Its length follows from the stores: from the last time they were full to the time they are empty the price of stored energy hardly changes. Its reach follows from the full lines.

**Open.** (a) The weather chain must reach the rare years and come back: levels of rising $R$ (splitting) in the coordinates of the weather model, in which the prior is Gaussian; not worked out. (b) The law of the weather is fitted to 22 years and its extremes are not validated (`docs/system/weather_model.md`). 22 years hold an event of once in 16 years only once or twice, so already there it is mostly the model speaking. (c) The slack of the present ensemble (some 5 billion EUR) is large against the cost of backup for rare events; for this question the capacities probably have to be colder. (d) Rare events of a few hours need hourly steps.
