# 32. The cost of a weather year, and sampling expensive years more often

2026-12-28. *Question of the owner:* bias the weather toward the challenging and expensive years, by something like the real cost a year causes; simplest the cost of dispatch. Can it be calculated or learned? No sampling of weather here, only paper and single deterministic programs (fixed weather first).

## 32.1 Definitions
$Q(\kappa,\omega)$: least cost of dispatch in year $\omega$ with capacities $\kappa$, load not served at 3 000 EUR/MWh included. $C(\omega)=\min_\kappa[K\kappa+Q(\kappa,\omega)]$: least total cost if the system were built for this year alone.

**Lemma 109 (prices of one year bound every other year).** At fixed $\kappa$ the weather enters the dispatch program only through its right-hand sides $b(\kappa,\omega)$ (load, availability times capacity, inflow). The set $Y$ of admissible prices does not depend on it. So $Q(\kappa,\omega)=\max_{y\in Y}y^{\mathsf T}b(\kappa,\omega)$: convex in the weather, and *any* prices $y$, for example those solved for another year or another $\kappa$, give a lower bound $y^{\mathsf T}b(\kappa,\omega)\le Q(\kappa,\omega)$ for the price of one pass over the data. *Proof:* duality of linear programs. $\square$

## 32.2 Test: 22 historical years at 40 nodes, daily means
`scripts/check_weather_cost.py`; own linear program from `data/processed/model.h5` (NASA weather and load model, 2001 to 2022), solved by HiGHS. First $C(\omega)$ and the best capacities of every year; then $Q$ at two fixed references: the mean of those capacities, and those of the year with the lowest $C$ ("mild").

*Predictions, before the runs:*
1. $Q$ at the mean capacities varies between the years with a standard deviation of 5 to 15 % of its mean (65 %).
2. Correlation of $Q$ (mean capacities) with $C$ over the years at least 0.8 (65 %).
3. The two references rank the years alike: rank correlation at least 0.8 (70 %).
4. Correlation of $Q$ with the annual mean residual load, the indicator of the present stress tilt, between 0.7 and 0.95 (65 %).
5. The best lower bound from the prices of the other 21 years reaches at least 90 % of $Q$ in the median year (60 %), and its correlation with $Q$ is at least 0.8 (60 %).
