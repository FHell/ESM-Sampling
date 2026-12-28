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
