# 44. The proof: what is claimed, what is proved, what is missing
*Begun 1 January 2027, 13:25. The user: "Mathematically proving the sampler is also a goal." One place for the whole chain of argument; the pieces are in the notes named. Status of every line is given. §44.2 and the assembly in §44.3 are new and not refereed.*

**In short.** There are two samplers and they need different proofs.
- **For the study of places** ([43](43_places.md) §43.4) the systems are drawn *independently*: hidden costs at random, then the best system for them. There is no mixing to prove. What has to be proved is that each computed system is what it claims to be, and that is complete: **Theorem 168**, for every sector, the voltage law, losses and limits over the year, with a certificate for each single system.
- **For the sampler of the dispatch** (rounds at fixed capacities) exactness is proved for every model (Theorem 30). The speed is proved up to one number of the law, the crowding $\lambda$, for grids of links, units and stores that can charge (**Theorem 169**). Missing: a bound on $\lambda$, and the voltage law without an extra condition.
- *For the capacity chain* (capacities at their own temperature) there is no such proof. For the study it is not needed if X85 finds the centre good enough.

## 44.1 What each proof is for
| question | needs | state |
|---|---|---|
| which places, what share, who steps in, what a refusal costs | Theorem 168 | proved here |
| prices, scarce hours, spread of the dispatch at a given system | Theorem 30 (exact), Theorem 169 (speed) | exact: proved; speed: up to $\lambda$ |
| the law of capacities at a slack $W$ (H112, X84) | a bound for the chain's held forces and step | measured only (27, 34) |

## 44.2 Systems with a certificate
**Setting.** $\Phi(\kappa)=K\cdot\kappa+Q(\kappa)$, $Q$ the least cost of operating the capacities $\kappa$: a linear program with any sectors, networks, stores and limits over the year, feasible for every $\kappa\ge0$ (load can be shed, at a price). Then $\Phi$ is convex and continuous. Hidden costs $\xi$: random with a density, $\xi_i\ge-\frac12K_i$. $F(\xi)=\min_\kappa[\Phi(\kappa)+\xi\cdot\kappa]$. For draws $\xi^1,\dots,\xi^n$, independent, a solver returns $\hat\kappa^j$ and prices that prove
$$\Phi(\hat\kappa^j)+\xi^j\cdot\hat\kappa^j\ \le\ F(\xi^j)+\varepsilon .$$
Any prices give such a bound, also from a solver stopped early (16, Prop. 15 and the points after it). Distances in money: $|\kappa-\kappa'|_K=\sum_iK_i|\kappa_i-\kappa_i'|$.

**Theorem 168.** *(0) For almost every $\xi$ the best system $\kappa(\xi)$ is unique.*
*(1) For every $\lambda>0$ and every $j$ there are hidden costs $\xi'$ and a system $\kappa'$ with*
$$|\kappa'-\hat\kappa^j|_K\le\lambda,\qquad|\xi'_i-\xi^j_i|\le\frac\varepsilon\lambda K_i\ \text{ for all }i,\qquad\kappa'\ \text{exactly optimal for}\ \xi' .$$
*(2) For $J$ statements about systems ("at least $a$ stands at place $i$"), with probability $1-p$ all $J$ counted shares are within $\sqrt{\ln(2J/p)/2n}$ of the probabilities for a computed system.*
*(3) The true cost of $\hat\kappa^j$ exceeds the optimum by at most $\xi^j\cdot(\kappa^*-\hat\kappa^j)+\varepsilon$, $\kappa^*$ the optimum without hidden costs.*
*(4) With exact linear solves a draw costs $O\big(\sqrt m\,\ln\frac{mC}{\varepsilon}\big)$ Newton steps, $m$ the number of limits, $C$ the scale of the costs.*

*Proof.* (0) $F$ is concave and finite, so differentiable almost everywhere (Rademacher), and at such points the minimiser is unique, since every minimiser is a supergradient. (1) The assumption says $-\xi^j\in\partial_\varepsilon\Phi(\hat\kappa^j)$. The theorem of Brøndsted and Rockafellar (1965), for the norm $|\cdot|_K$, whose dual is $\max_i|\xi_i|/K_i$, gives $\kappa'$ and $-\xi'\in\partial\Phi(\kappa')$ with these distances. (2) Hoeffding for each statement, and the sum over all. (3) As 43, Prop. 167 (2). (4) Path following (Nesterov and Nemirovskii 1994; for the centre used here 16 §16.1). $\square$

- *In words:* every computed system is, up to $\lambda$ of misplaced capital, **the best possible system for hidden costs that differ from the drawn ones by a few per cent at most.** Since hidden costs are an assumption of size 10 to 20 %, an error of 1 or 2 % in them is of no interest. So nothing has to be assumed about flat directions, which usually make the distance to the optimum impossible to bound.
- *What does not appear:* mixing, warm starts, crowding, the shape of the grid, the temperature of the capacities. The number of places enters only through the work of a solve and a logarithm in (2).
- *How good must a solve be?* Europe's capital is some 51 bn EUR a year. $\lambda=1$ bn (2 %) and 2 % of the hidden costs need $\varepsilon=20$ M EUR, 0.03 % of the cost. Today's centre at 40 nodes proves 92 M EUR ($NT/\beta$) plus the slack of the capacities. So: one temperature for everything (16, 28), five times as cold. On the full grid the same relative gap; the number of variables does not enter (30, Prop. 31).
- *Weak point of (1):* $\lambda$ is a sum over Europe. It does not exclude that all of it sits at one place. A statement about one place should be checked by asking for it: a surcharge there (43, Prop. 167 (3)).
- *How many draws?* For one share 100 draws give ± 10 points (two standard errors), 400 give ± 5. For all of 40 000 statements at once, with $p=0.05$: ± 27 points at 100 draws, ± 13 at 400.
- *Not covered:* impedances that follow the capacity of a line (13), whole units, start-up costs: $\Phi$ is then not convex.
- *The price of the proof:* these are best systems for random costs, not draws from a law at a temperature. They sit at corners: a place has nothing, or all its room, or what a limit elsewhere leaves. For a share per place that is what one wants to know.

## 44.3 The rounds: one theorem from the pieces
**Setting.** The grids of 31 §31.36: links with limits, units, at every node shedding at a positive price, dump, and one store that can charge; linear costs; fixed capacities; any year. $\pi$ the flat law at $\beta$. Every limit has a variable. Every $q$-th round is *plain* ($\alpha=0$, all variables drawn anew, exact solve); in between any steps that leave $\pi$ invariant, such as rounds with reflections, unfinished solves with their test, shifts, pairs.

**Theorem 169.** *Start with a density of at most $B$ relative to $\pi$. Let $k\ge c_0\ln\frac{mBR}\delta$ and*
$$R\ \ge\ (1+c_*k)\,\ln\frac{2\sqrt B}\delta ,\qquad \frac\lambda2\le c_*\le\big(\sqrt A+B'\sqrt{C_K\lambda}\,\big)^2 .$$
*Then after $R$ plain rounds the law of the state is within $\delta$ of $\pi$ in total variation. $\lambda$ is the largest eigenvalue of $\mathrm{Cov}(u_a/\bar u_a)$ over all limits. $A$, $B'$ come from local data and contain neither the number of nodes nor of steps; $C_K$ is at most of the order of $\ln(NT)$.*
*Proof.* *One plain round with an exact draw* contracts the standard deviation of every function by $\frac{c_*J}{1+c_*J}$, $J\le k$ (22, Theorem 16 (2)); steps that leave $\pi$ invariant do not increase it. After $R$ plain rounds the distance is at most $\frac12\sqrt{B}\,\big(\tfrac{c_*k}{1+c_*k}\big)^R\le\frac\delta2$ for the chain with exact draws. *The real round:* a density of at most $B$ relative to $\pi$ stays so under every step that leaves $\pi$ invariant, so Theorem 16 (3) applies to each plain round and costs at most $\frac\delta{2R}$ with a suitable $c_0$. Together $\delta$. The bounds on $c_*$: 31, Theorem 96. $\square$

So up to logarithms and local constants **the number of rounds grows with the grid and the year only if $\lambda$ does, and then it must.**

**What is known about $\lambda$:**
| part | bound | status |
|---|---|---|
| units, shedding, dump, all networks without losses | at most 2 per limit used | proved (Theorem 98) |
| the same with losses and conversion | the same on trees; rings open, 18 million exact cases without a violation | Theorem 104, not refereed |
| links and stores, no losses | the number of near limits an extra MWh passes on its way | proved (Theorem 103) |
| that this way is bounded by local data | – | **open; the core** |
| measured on the real grids | 2 to 3.5 without levels, 3 to 6 with, from 40 to 1 730 nodes; reservoirs about 220 each | 31 §31.39 |

**What separates Theorem 169 from the sampler as it runs:**
| | in the theorem | in use | gap |
|---|---|---|---|
| $k$ | $c_0\approx256$ times a logarithm | 32 to 50 | the theorem's numbers are useless, only growth is proved |
| voltage law | not in | in | Theorem 94: with the size of groups of full lines, not bounded over all states |
| reservoirs without pumps, several stores at a node | not in | in | open |
| solves | exact in the plain rounds | stopped early, with the test | Prop. 50: costs a factor 2 at an absolute error of one over the logarithm of the rounds; for a fixed polynomial, not for conjugate gradients |
| implied limits without a variable | not in | in some runs | Theorem 47, Prop. 49 |
| capacities | fixed | moving | open |

## 44.4 Order of work on the proof
1. **Referee** for 43 §43.4 (Lemma 166, Prop. 167), Lemmas 164, 165, Theorems 168, 169.
2. **Theorem 168 in use:** X85 gets the certificate as a number per draw; the rung S1 of 43 is its first test with all sectors.
3. **The way of an MWh** (the core of Theorem 169). *First question:* is there a family of grids with bounded local data on which $\lambda$ grows? If yes, the right theorem has the way length in it, a number with a meaning that every run reports, and the matter is closed in that form. If no, why not.
4. Voltage law with rare large groups.
5. Reservoirs.
