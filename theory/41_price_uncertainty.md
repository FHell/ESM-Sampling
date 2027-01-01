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
