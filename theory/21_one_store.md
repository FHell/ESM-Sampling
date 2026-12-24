# 21. One store, any length: rounds for the present density

2026-12-24. Item 1 of [19](19_solver_ideas.md) §19.5: problem A (HANDOVER §4) for one store with given prices, $b=0$. The project owner: *"Go ahead with both."* The other half is [20](20_trajectory_theorem.md).

## In short
- **Proved (Theorem 15), for a constant price:** the number of rounds does not depend on the length of the year or the size of the store, with the present density. The first result of that kind at $b=0$ with a level that hits its limits.
- **It takes another recipe than expected.** Not extra moves, but *less information*: the Gamma variables of the level limits hold the seasonal level in place, $T$ times over. Give them to the power limits and to the level at one moment only.
- **For any prices: computed, not proved.** The best constant of the same proof, for *all* functions of the path, is 1.4 to 3.4 in every case tried: up to 400 steps, stores of 0.5 to 30 steps' worth of power, strong random or periodic prices.
- **The conjecture I was going to prove is false as stated.** Pairs of steps drawn uniformly do not help when only a few steps of the season are free to exchange; then the constant grows in proportion to the season. Real prices need not look like that, but pairs are better drawn by room.
- **It does not make the sampler faster by itself.** The theorem counts rounds with an *exact* second step. E51 already measured nearly weightless level limits with one pass of line draws per round: slow (§21.5). The difficulty has moved from the rounds into the second step.
- **What I propose instead** for that step: draw a store's whole path at once, on a lattice of levels (§21.5, exact, cost linear in $T$). To test: X12.

## 21.1 Setting
Levels $e_0,\dots,e_T\in[0,E]$, changes $d_s=e_{s+1}-e_s\in[-1,1]$ (unit: the largest change per step), density $\propto e^{-\sum p_sd_s}$, prices in units of the temperature. $u_s=\min(1+d_s,1-d_s)$: room of the power; $u_{\rm lev}=\min(e_0,E-e_0)$: room of the *first* level. $\eta_s=\sum_{t>s}\partial_{e_t}f$: derivative of $f$ along $d_s$; $\eta_{\rm lev}=\sum_t\partial_{e_t}f$: along a shift of all levels.

**Theorem 15.** *Let the price be constant ($p_s=0$: stored energy is worth the same at all times and at the end) and $E\ge4$. For every $\epsilon\in(0,1]$ there is $C_\epsilon$, independent of $T$ and $E$, such that for all functions $f$ of the whole path*
$$\mathrm{Var}f\ \le\ C_\epsilon\ \mathbb E\Big[u_{\rm lev}^2\eta_{\rm lev}^2+\sum_s(u_s+\epsilon)^2\eta_s^2\Big].$$

**Corollary.** *Rounds with Gamma variables $r_a\sim\mathrm{Gamma}(k,\ \text{rate }u_a+\epsilon)$ for the power limits, $\mathrm{Gamma}(k,u_a)$ for the two limits of $e_0$, none for the other level limits, and exact step 2, relax in at most $1+2kC_\epsilon$ rounds, for every $T$ and $E$.* (As in Theorem 7: the scores have variance $k/(u_a+\epsilon)^2$; the 2 because each change has two limits.)

- Seen from the metric: the level limits at the other $T$ moments simply do not appear.
- The constant of the proof is about $4\,300+1\,000/\epsilon^2$; the computed one 2 to 3.4 (§21.3).
- The floor $\epsilon$ is needed at one place only: a store that arrives at its limit at just full power. There the argument loses a logarithm of $1/\epsilon$ (the proof, being crude, $1/\epsilon^2$). I believe it can be removed.

## 21.2 Proof
**The path as a Markov chain.** $h_T=1$, $h_s(e)=\int_{I(e)}h_{s+1}$, $I(e)=[e-1,e+1]\cap[0,E]$. Given $e_s=e$, $e_{s+1}$ has the density $q=h_{s+1}/h_s(e)$ on $I(e)$; $e_0$ has density $\propto h_0$. All $h_s$ are log-concave and symmetric about $E/2$. $\lambda_s=(\log h_s)'$ and $\ell_s=-\lambda_s'\ge0$ (a measure). $Q$: distribution function of $q$. An end of $I(e)$ is a *power end* ($e\pm1$) or a *wall end* ($0$ or $E$; never both, as $E\ge4$).

**Transport.** For smooth $F$: $\frac d{de}\mathbb E[F(e_{s+1})|e]=\mathbb E[a_sF'(e_{s+1})|e]$ with $a_s=-\partial_eQ/q$. One finds $a_sh_{s+1}(y)=(1-Q)\,h_{s+1}(e-1)+Q\,h_{s+1}(e+1)$, each term only if that end is a power end. $U=1-a_s$ satisfies $(Uq)'=(\lambda_{s+1}-\lambda_s(e))\,q$, with $U=0$ at power ends and 1 at wall ends. The bracket decreases in $y$, so $0\le U\le1$. Integration by parts gives
$$\ell_s(e)=\mathbb E[a_s\ell_{s+1}|e]+q_{\rm wall}\,q_{\rm power}\,1\{\text{wall end}\},\tag{1}$$
$q_{\rm wall},q_{\rm power}$ the density at the two ends.

**A field with divergence $f$.** Let $\mathbb Ef=0$, $f_s=\mathbb E[f|e_0..e_s]$, $\varphi_s=f_s-f_{s-1}$, $\varphi_0=f_0$; $\mathrm{Var}f=\sum\mathbb E\varphi_s^2$. Given the past define $\psi_s$ by $(\psi_sq)'=-\varphi_sq$, zero at both ends. Then $\mathbb E[\varphi_sf]=\mathbb E[\psi_s\,\partial_{e_s}f_s]$, and by transport $\partial_{e_s}f_s=\mathbb E[\sum_{t\ge s}a_s\cdots a_{t-1}\partial_{e_t}f\,|\,e_0..e_s]$. Summed over $s$:
$$\mathrm{Var}f=\mathbb E\sum_tV_t\,\partial_{e_t}f=\mathbb E\Big[\psi_0\eta_{\rm lev}+\sum_s\Delta_s\eta_s\Big],\qquad V_0=\psi_0,\quad V_{s+1}=a_sV_s+\psi_{s+1},\quad\Delta_s=\psi_{s+1}-(1-a_s)V_s.\tag{2}$$
By Cauchy and Schwarz it is enough to show $\mathbb E\big[\psi_0^2/u_{\rm lev}^2+\sum_s\Delta_s^2/(u_s+\epsilon)^2\big]\le C_\epsilon\mathrm{Var}f$.

**Lemma 1 (exact Brascamp–Lieb step).** $\mathbb E[\psi_{s+1}^2\,\ell_{s+1}/(1-a_s)\,|\,e_s]\le\mathbb E[\varphi_{s+1}^2|e_s]$, and $\mathbb E[\ell_0\psi_0^2]\le\mathbb E\varphi_0^2$.
*Proof.* Write $\psi=\chi U$, $\Gamma=\lambda_{s+1}-\lambda_s$. Then $-\varphi=\chi'U+\chi\Gamma$. Square, and integrate the mixed term $(\chi^2)'\,U\Gamma q$ by parts, with $(U\Gamma q)'=\Gamma^2q-U\ell_{s+1}q$: $\mathbb E\varphi^2=\mathbb E[\chi'^2U^2]+\mathbb E[\chi^2U\ell_{s+1}]$. No boundary terms: $\chi=0$ at walls, $U=0$ at power ends with $\chi$ bounded. The second term is the claim. For $e_0$ the same with $U=1$. $\square$

**Lemma 2 (energy).** With $\sigma_s=\frac12\mathbb E[a_s(1-a_s)\ell_{s+1}|e_s]+q_{\rm wall}q_{\rm power}1\{\text{wall end}\}$: $\ \sum_s\mathbb E[\sigma_sV_s^2]\le2\,\mathrm{Var}f$.
*Proof.* $(aV+\psi)^2\le\frac{2a^2}{1+a}V^2+\frac2{1-a}\psi^2$ and $\frac{2a^2}{1+a}\le a-\frac12a(1-a)$. Multiply by $\ell_{s+1}$, take the mean, use (1) and Lemma 1: $\mathbb E[\ell_{s+1}V_{s+1}^2]\le\mathbb E[(\ell_s-\sigma_s)V_s^2]+2\mathbb E\varphi_{s+1}^2$. Sum over $s$. $\square$

**Lemma 3 (Hardy).** For mean zero $\varphi$: $\mathbb E[\psi^2/\rho^2|e]\le C_0\,\mathbb E[\varphi^2|e]$, $\rho(y)$ the distance to the nearer end of $I(e)$, $C_0=4/\ln^22$.
*Proof.* Hardy's inequality on both halves of $Q\in(0,1)$ gives it with $w=\min(Q,1-Q)/q$ for $\rho$ and constant 4. And $w\le\rho/\ln2$: let $t$ be the distance to the lower end and $c=-(\log q)'(y)$. For $c\le0$, $Q\le tq$; else $Q\le q\,(e^{ct}-1)/c$ and $1-Q\le q/c$ by log-concavity, and $\min(e^z-1,1)/z\le1/\ln2$. The same for the upper end. $\square$

**Lemma 4 (neighbours).** $h_s(e)\le8h_s(e')$ for $|e-e'|\le1$.
*Proof.* By log-concavity and symmetry the worst case is $h_s(1)/h_s(0)$. It is 1 for $s=T$ and 2 for $T-1$. Otherwise $h_s(0)\ge\int_0^1\!\!\int_1^{1+y}h_{s+2}\ge\frac12h_{s+2}(1)$, as $h$ increases up to $E/2\ge2$; and $h_s(1)\le4h_{s+2}(1)$, because $2^{s-T}h_s(1)$ is the probability to stay in $[0,E]$ for $T-s$ steps, which falls with their number. $\square$

**End of the proof.** $\Delta_s^2\le2\psi_{s+1}^2+2(1-a_s)^2V_s^2$. Distances to the ends of $I(e_s)$ are at most the rooms, $\rho\le u_s$, so by Lemma 3 the first part and $\psi_0$ cost at most $2C_0\mathrm{Var}f$.
*Both ends power ends:* $U=1-a_s$ is itself a $\psi$, namely of $\varphi=\lambda_s-\lambda_{s+1}$. So $\mathbb E[U^2/u_s^2|e_s]\le C_0\mathrm{Var}(\lambda_{s+1}|e_s)=C_0\mathbb E[(1-a_s)\ell_{s+1}|e_s]$, and $a_s\ge\frac1{64}$ by Lemma 4 makes this at most $128\,C_0\sigma_s$.
*A wall end:* $U^2/(u_s+\epsilon)^2\le\epsilon^{-2}$, while $q_{\rm wall}\ge\frac1{128}$ and $q_{\rm power}\ge\frac12$ by Lemma 4 and monotonicity, so $\sigma_s\ge\frac1{256}$.
With Lemma 2 the second part costs at most $4\max(128C_0,256\,\epsilon^{-2})\,\mathrm{Var}f$. $\square$

## 21.3 The same constant computed, for any prices
(2) holds for every price series (with $h_s(e)=\int_{I(e)}e^{-p_s(y-e)}h_{s+1}(y)dy$), and the best constant $K$ of $\mathbb E[\sum\Delta^2/u^2+..]\le K\,\mathrm{Var}f$ is a recursion backwards in time: a quadratic problem per step and level. It covers all functions $f$, with no sampling and no floor other than the grid (`scripts/check_store_bound.py`, up to a minute each).

| prices (size in units of temperature / full power) | $T$ | $E$ | cells per unit | $K$ |
|---|---|---|---|---|
| constant | 8 to 400 | 4 | 4 | 2.2 |
| constant | 60 to 128 | 10, 20, 30 | 3, 4 | 2.2, 2.3 |
| constant | 32 | 4 | 8, 16 | 2.5, 2.9 |
| random, 3 and 10 | 32 to 64 | 4 | 8, 16 | 2.5 to 2.8, 3.2 |
| random, 10, grid as fine as possible | 20 | 4 | 24 | 3.4 |
| random, 30 | 64 | 4 | 8 | 3.0 |
| day cycle 5, 20; blocks of ten steps 3, 10, 30 | 32 to 60 | 4 | 8 | 1.9, 1.4; 2.8 to 2.9 |
| random or constant, small stores | 32 | 0.5, 1, 2 | 8, 16 | 1.6 to 2.7 |

- The rise with the number of cells is mostly Hardy's constant, which is 4 and is reached only in the limit: a single step has 2.5, 3.2 at 8, 32 cells as well.
- *Independent check* (`scripts/check_store_exact.py`): the true constant for paths of 2 to 4 levels, as an eigenvalue on a grid: 1.1 to 1.9, always below $K$.
- So I expect the theorem for all prices with a small constant. Missing for the proof: a lower bound for $\sigma_s$ when the price pins a full or empty store; there Lemma 2 says too little.

**With the level limits of every step in the metric** (what the rounds do today), constant price:

| $E$ | 4 | 6 | 10 | 20 |
|---|---|---|---|---|
| weight 1 | 7.7 | 12.9 | 27.5 ($T=250$) | 54 ($T=100$, still rising) |
| weight 0.1 / 0.01 at $E=10$; $1/E^2$ at $E=20$ | | | 3.7 / 2.3 | 2.2 |

For the rounds a weight $(D/E)^2$ is harmless ($D$ the largest change per step).

## 21.4 Uniform pairs are not always enough
Problem A asked for the full metric plus a shift and $T$ random pairs of steps, starts uniform, distances log-uniform. **Counterexample:** prices so strong that the store cycles at full power every day, except at two steps $\ell$ apart whose price is marginal; start and end level given, both at 0. What is free is the offset $y\in[0,1]$ of the cycle between the two steps, uniform. The lower level limit is met on every one of $\ell/2$ days with room $y$. For $f=y$: $\mathrm{Var}f=\frac1{12}$, the rounds contribute at most $\mathbb E\frac{2y^2}\ell=\frac2{3\ell}$, the shift nothing, and the one useful pair is drawn with probability about $\frac1{\ell\ln T}$ per round. So $C\ge\ell/9$.
*Computed* with one free step in a strong day cycle, $E=3$: $K=16,25,38$ for $T=24,48,96$ with the level limits of every step, **2.2** without them.
- E51 and E55 saw nothing of it ($C\le5.5$): there many steps share a price, so uniform pairs find partners.
- **Remedies:** the path draw of §21.5, or pairs drawn by *room*. That choice may use fixed numbers (prices, averages over an earlier run), not the current state, otherwise the draw is no longer exact.

## 21.5 What follows
**Not: small weights on the level limits, as they stand.** By the table above one would give them $k(D/E)^2$ instead of $k$. But E51 had an arm of that kind ($b_a=2/T$, so $k_a=0.13$ at $T=64$ and falling): exact rounds would relax in 5 there (corollary of Theorem 7), measured were up to 700. So nearly all of the slowness came from the *one pass of line draws* that stands for step 2. With small weights the level limits are nearly hard walls for these draws. That arm had neither shift nor pairs, but I expect no wonders from them.

**Pairs by room** (§21.4): a small change of what exists.

**A whole path at once.** Fix a width $\Delta$, for instance a quarter of $D$. Keep the remainder of every level modulo $\Delta$ and draw all the integer parts $j_0,\dots,j_T$ together from their conditional law. The other units answer within their own step, along fixed directions as in the present chains. Then the weight is a product over steps $\prod_sw_s(j_{s+1}-j_s)$ times the walls: a chain in time, drawn exactly by one pass forwards and one backwards.
- *Exact* for every $\Delta$: it is a Gibbs step. (Related: Neal's embedded hidden Markov models; from memory, not read for this.)
- *Contains* the shift, the exchange between any two distant steps, and all their combinations, without having to guess the pairs. In the counterexample of §21.4 it finds the two free steps by itself.
- *Cost* per store: $T\cdot\frac E\Delta\cdot\frac{2D}\Delta$ additions, and the $w_s$: $\frac{2D}\Delta$ evaluations per step of the limits that answer. Linear in $T$. A long hydro store ($E=50D$) has 200 levels and 9 moves at $\Delta=D/4$: about $7\cdot10^6$ additions at 4 096 steps. With followers anywhere the evaluations cost $O(N)$ per store and step, the same $N_sNT$ as the present pass.
- With standing losses $w_s$ depends on both levels, not only on their difference: still exact, about $E/\Delta$ times as many evaluations.
- *Not known:* the gain with several stores, which still move one after another. It leaves the remainders to the line draws.

**Limits of the theorem.** One store with given prices needs no rounds at all: the same forward and backward pass on a fine grid samples it directly. The theorem matters as the first stone of a proof for systems where that is impossible, and because it says *which* limits make the rounds slow.
- **Against [20](20_trajectory_theorem.md):** a trajectory needs smooth limits, so a large $k$ everywhere, and then the level needs help (path draw, or shift and pairs) in every round.
- **Next in theory:** (i) all prices; (ii) several stores and a network inside each step: (2) and Lemma 1 have matrix versions (Brascamp and Lieb), Lemmas 3 and 4 are one-dimensional; (iii) the constant with the full weights *plus* the path draw, which is the version one would run.
