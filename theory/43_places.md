# 43. Towards the study of places and alternatives: plan and split of the work
*Begun 1 January 2027, 13:05. The user, on the study of 42 §42.8 ("which places does a climate-neutral Europe really need, and where is it free?", all sectors, fine grid, one fixed weather year): "Let's go for that. The goal is now to build towards that study of places and alternatives. Mathematically proving the sampler is also a goal, so split the work with the other session as you see fit and go ahead without getting back to me." Not refereed.*

*My reading:* (1) the study of places is the goal the work is ordered by; (2) the yes also answers the question it followed, so the security study (42 §42.4, stage 1) is prepared, to start when H112 has passed; (3) the proof is a goal of its own, not only a means. Unchanged: no runs with really different years or with sectors before H112 has passed; preemptible queues only; runs over a week are settled with the user.

## 43.1 Who does what
| | implementing session | theory session |
|---|---|---|
| now | H112, X84, synthetic3 to their ends | verdicts on them |
| sectors | S0 to S5 below: reader, centre, rounds, capacity chain, data, splitting | form of the problem (§43.3), the law of places (§43.4), predictions and rules for every rung, reading of the results |
| security study | stage 1 of 42 §42.4 as a campaign, ready to start | weights, predictions A to C, evaluation |
| proof | – (numbers from runs where a condition has to be computed) | [44](44_proof.md): one theorem for the sampler as it runs, its conditions, a referee |

## 43.2 The rungs
The example network `data/raw/carbon_management.nc` is the first rung: 91 nodes, 168 steps of 3 h, all sectors, with capacities, dispatch, prices, and the prices of its four yearly limits (CO₂ 386 EUR/t). *Corrected 16:57:* the file holds only 168 of the 2 920 steps of its year, so **its optimum is no reference** for these steps alone (found by the implementing session in S0). It is not needed: the centre proves its own distance from the optimum by its prices.

| | what | passes if |
|---|---|---|
| S0 | reader: any PyPSA network file → variables with lower and upper bound, balances, stores, capacities, limits over the whole time. No carrier named in the code; whatever is left out is listed | the file's own solution is feasible and its prices satisfy the optimality conditions, both to the file's digits |
| S1 | centre at fixed capacities (the file's), then with free capacities, on the CPU | the 168 steps taken as the whole time, yearly amounts shrunk. Cost and the lower bound from the centre's own prices (16, Prop. 15) differ by no more than $n/\beta$, for two values of $\beta$; on a small cut (8 steps) the optimum of an LP solver lies between them. Where a balance has no way out, shedding at ten times today's price and a free dump are added and what they take is reported: it should be nothing. *(Rule changed 16:57, before any run of S1.)* |
| | **S1 passed, 1 January, 20:25:** 168 steps, everything free, with the solver of §43.5 on a card, one hour from nothing. $n/\beta$ = 1.5, 0.15, 0.015 % of the cost of 25.1 bn EUR, gap 0.909 to 0.911 of it each time; distance to the centre below the rule's 0.01; the ways out take 13 MWh in all at the coldest, the logarithm's own amount for 370 000 of them. On 8 steps the optimum of the LP solver is enclosed from 1 to 0.001 % | |
| S2 | rounds at fixed capacities | the exact tests of the electricity model (one round against the law on a small cut, same numbers on card and CPU); acceptance; two far starts agree |
| S3 | capacity chain, 91 nodes, 168 steps, two far starts. *After H112* | the rules of H112, per kind |
| S4 | a whole year: first about 40 nodes hourly, then the finest grid that fits on one node of 4 cards. Data built on the cluster by a versioned script | memory, time per step, arrival |
| S5 | the study: two cost tolerances, two starts each, a second weather year as a check | 42 §42.8 |

*Data of S4* (19:04; script and list by the implementing session, `sectors/data/README.md`): PyPSA-Eur v2026.09.0, 33 countries, 90 and 150 regions, 2013, steps of 3 h, costs of 2040, net zero with 200 Mt CO₂ storage a year. *Choices that decide where things go and are varied in the study, by factors on the finished network:* room for onshore wind (1.2 MW/km² as in the example, 3 as in the present defaults) and the volume of transmission (1.2 times today's). One system hourly at 90 regions as a check of the 3 h. **The network for 90 regions stands, 1 January, 22:44** (`sec90y2013_3h.nc`: 2 920 steps, 10 849 flows, 1 469 levels, 6 512 free capacities, 1 663 capacities tied to a partner, return directions of pipes among them; no line losses). On eight steps across the year the LP solver keeps every condition: 1.8 bn EUR a day, CO₂ at 560 EUR/t. *Its centres there* (implementing session): the optimum is enclosed at 1, 0.1, 0.01 and 0.001 %, gap 0.897 to 0.900 of $n/\beta$. *Its first 168 steps, everything free, straight to 0.007 %* (2 January, 00:40): cost 62.4 bn EUR, gap 0.901 of $n/\beta$, distance to the centre $2\cdot10^{-4}$, 206 factorisations, smallest pivot of a level $10^{-10}$; load not served 15 MWh in all, nowhere above $4\cdot10^{-5}$ MW. *A region's biogas and solid biomass of the year are written as a level that starts full and only falls.* The optimum is the same; the centre gets 2 920 limits where one would do, and early use is dearer than late use by at most $\sum_s\frac1{\beta e_s}$, some 0.01 EUR/MWh at 0.015 % and $e$ around $10^6$ MWh. Harmless. *Known fault, to be mended before S5:* no satellite sunshine north of 65° was read as no sun, so one Norwegian region has no solar at all. *Filled by us:* 138 lines north of about 65° have no weather rating in the workflow, for want of satellite sunshine there; they get the sunshine of the nearest cell to the south.

*Before S4 the user is asked nothing; the choice made here:* all sectors of PyPSA-Eur as in the example, since the study is about where things go, and the lean choice only if S4 shows that the grid would otherwise stay below some 200 nodes.

**How much is it? Counted instead of by proportion** (`scripts/check_sector_fill.jl`, one hour of the example network):

| per node | electricity | all sectors | factor |
|---|---|---|---|
| variables | 5.3 | 109 | 21 |
| entries of the factor of one step | 16 | 191 | 12 |
| its operations | 164 | 4 260 | 26 |
| stores with a level | 2 to 4 | 15 | 4 to 7 |

- The four networks do not fill up as feared in 38 §38.4: heat, tanks and boilers are leaves, and hydrogen, gas and CO₂ pipes follow the same map. CO₂ in the air, oil and methanol, one bus each for all of Europe, cost only 20 % more entries and 40 % more operations if kept exactly.
- *Memory, rough:* limits some 17 kB per node and hour (ten numbers for each of 218), factors 1.5 to 3 kB, stores 6 to 46 kB, by how many stores have to be solved together (16 to 128). Together **25 to 65 kB instead of 88 by proportion**: 100 to 300 nodes hourly on a card, 400 to 1 200 on a node with four. The group size of the stores decides, and nobody knows it yet. *To be measured in S1.*

**What a place misses** (2 January, 11:30; `scripts/where_free.jl`, 20 s on the short systems, reads a finished centre). For every place and kind: the yearly cost of a unit of capacity less what it earns at the prices of this one system. Below zero its ceiling holds it, near zero it is built or might as well be, above zero it is that share dearer than what is built elsewhere. It is the first-order answer to "where is it free", from one solve; it says nothing about large moves, because the prices are those of this system, and it leaves out lines and storage units. *Check:* a capacity between its bounds must miss nothing. On the 8-step and the 168-step centre 2 000 and 2 719 capacities are inside their bounds; what they miss times their size is at most 5 EUR and 900 EUR, as the temperature allows (at most $1/\beta$, 0.11 and 1.05 EUR in the two systems, for each of the limits a capacity enters, several per step).
- *Three weeks of January only, so a test of the script and not a result:* electrolysis is within 2 % of paying at 29 of 90 places, misses 2 to 10 % at 8 and more than 10 % at 53; methanol synthesis 19, 2 and 69; batteries 60, 20 and 10. Onshore wind is held by its ceiling at 59 of 89 places, where a unit earns more than 2 % above its cost.

## 43.3 What the sector model changes in the mathematics
**(a) The law and the rounds: nothing.** Everything is a linear program whose limits are bounds on single variables. Theorem 30 holds for every polytope and every linear cost. *Added 16:57:* the bound on the crowding ([44](44_proof.md) §44.5) covers conversion, losses and links with many ends, so it holds for sector networks too, as far as they have no voltage law, every balance has shedding and a dump at finite prices, and every store can charge at every step and loses nothing while standing; limits over the whole year are not in it. The law of capacities (Theorem 173) is covered with voltage law and yearly limits, as long as more capacity never hurts and no limit acts on several capacities together (volume of lines: as a price). *The reader keeps charging and releasing apart, so a price on the dump is allowed (theory/44 §44.4).*

**(b) Coordinates: let the balances choose.** Today every node has one balance and the dump follows from it. With 24 balances per node there is no natural variable to eliminate in each. The step solve can avoid the choice:

**Lemma 164 (step solve by prices).** *Variables $v$ of one step, levels given, balances $Bv=d$, one positive weight $D_i$ per variable from its two limits (in the limit $D_i^{-1}\to0$ with $g=D^{-1}h$ held: the variable stands still), $B\,D^{-1}B^\top$ regular. The minimum of $\tfrac12v^\top Dv-h^\top v$ on $Bv=d$ is $v=D^{-1}(h-B^\top p)$ with $(BD^{-1}B^\top)p=BD^{-1}h-d$. If $h$ carries the noise of the limits, $h=\bar h+\sum_a\sigma_aa_a\xi_a$ with $\sum_a\sigma_a^2a_aa_a^\top=D$, then $v$ is an exact draw of the Gaussian with matrix $D$ on the plane $Bv=d$.*
*Proof.* Stationarity with multiplier $p$ gives the formula. The map $h\mapsto v$ is affine with linear part $C=D^{-1}-D^{-1}B^\top(BD^{-1}B^\top)^{-1}BD^{-1}$; $CDC=C$, so $\mathrm{Cov}\,v=C\,\mathrm{Cov}(h)\,C=C$, which is the covariance of the Gaussian on the plane. $\square$
- One unknown per bus: a price. 25 per node instead of 109 variables. The pattern is that of the table above.
- Free variables (voltage angles) come in as further unknowns beside the prices; the matrix is then symmetric and indefinite, or the cycles are written as balances.
- A variable pressed against its limit has $D_i^{-1}\to0$ and simply drops out. In today's form it makes the matrix stiff (31 §31.17, §31.20). *So this form may also be the more robust one; not tested.*
- *Needed for exactness:* the proposal must lie in the plane however early the outer solver stops. So the outer iteration runs over the store levels only (NEXT_EXPERIMENTS X46, Lemma 112), and every step is solved directly. Then the balances hold to round-off and Theorem 30 applies.
- Any new unit type, with any number of buses, is a new column of $B$. Nothing else changes (30 §30.11).

**(c) Limits over the year must stay limits.** The electricity model has a CO₂ price. Here the four yearly limits could also be replaced by their prices from the file. That keeps the optimum and **spoils the law**:

**Lemma 165 (a limit is not its price).** *Linear program $\min c\cdot x$ on a polytope $P$ with the further limit $g\cdot x\le G$; its price $\mu>0$ unique. Then $c+\mu g$ is smallest on $P$ on a face $F$ that contains points with $g\cdot x<G$ and points with $g\cdot x>G$, and the law $e^{-\beta(c+\mu g)\cdot x}$ on $P$ tends for $\beta\to\infty$ to the uniform law on $F$.*
*Proof.* The value $V(G)$ is convex and piecewise linear, and $-\mu$ is its only slope at $G$, so $V$ is linear on an interval around $G$. For $G'$ in it let $x'$ be optimal with $g\cdot x'=G'$. Then $c\cdot x'+\mu g\cdot x'=V(G')+\mu G'=V(G)+\mu G$, which is the minimum of $c+\mu g$ on $P$ by duality. So all $x'$ lie in $F$. The limit for $\beta\to\infty$ is that of every linear cost on a polytope. $\square$
- *Plainly:* at the right CO₂ price capturing one more tonne costs as much as it earns. With a price only, the law is then indifferent between no and a great deal of capture, and the year's emissions are wherever the width of $F$ allows. (If the price is not unique, a coincidence of the numbers, the year's emissions can stay pinned.)
- So: **CO₂, biomass, sequestration and the volume of lines as real limits**, each one more limit with a variable of its own in the round. For the solver one dense row each: a border of four, or four more kept vectors in the iteration.
- Two of them (CO₂, biomass) tie all steps and nodes together in the dispatch. They are the analogue of one huge store; whether they slow the rounds, as the level of a reservoir does, is open. Cure at hand if so: the draw along one direction (11 §11.2).

**(d) Capacities without a cost.** Counted in the example: 2 104 of 9 079 free capacities have capital cost 0 and no ceiling. For them the law cannot be normalised: nothing stops them. Two kinds, by name:
- *Partners:* the return direction of a pipe (660), the discharger of a battery (180), pumps in and out of water tanks (900). PyPSA ties return pipes and dischargers to their partner by an extra equation that is not in the file. They are **one capacity with their partner**, not two.
- *Passages:* process emissions, sequestration, gas and biomass for industry (360), the European stores of oil, methanol and CO₂ and the oil supply (4). They are no capacities at all: the flow has **no upper limit**, and that limit disappears.
- Rule for the reader, without names: a free capacity with zero cost and no ceiling is an unlimited flow unless it is tied to another; every such case is listed. *Settled in S0:* battery dischargers are tied to the charger (to 3e-13), the pumps of the tanks are not, and the return directions of the hydrogen and CO₂ pipes are not either: in the file they carry flow where no pipe is built. For the study the return shares the pipe's capacity.

## 43.4 The law of places
*1 January 2027, 13:20. Not refereed. Test: `scripts/check_law_of_places.jl` (4 s).*

**In short.** Today's law cannot carry this study: on a fine map it holds the total of a kind, at given shares of the places, by counting alone. What varies between near-optimal systems has to be put in openly, as what we do not know about a place: a hidden cost (land, permits, acceptance, finance). The systems then follow, each near-optimal for somebody. Responses, substitutes and the price of a refusal come out of the same runs.

### (a) Today's law pins totals
**Lemma 166.** *Density $\propto e^{-\beta_k\Phi(\kappa)}$ on $\kappa\ge0$, $\Phi$ convex. Take $m$ capacities of one kind and hold their shares of the total $s$ and all other capacities fixed. Then $\mathrm{Var}(s)\le\frac1m(\mathbb E s)^2$: a relative spread of at most $1/\sqrt m$, whatever the temperature and the costs.*
*Proof.* Given the shares the density of $s$ is $s^{m-1}h(s)$ with $h=e^{-\beta_k\Phi}$ log-concave along the ray. For such $h$ the function $p\mapsto\frac1{\Gamma(p)}\int_0^\infty s^{p-1}h\,ds$ is log-concave (Borell 1973). At $p=m,m+1,m+2$ this is $\mathbb Es^2\le\frac{m+1}m(\mathbb Es)^2$. $\square$
- At 40 places the bound is 15.8 %, at 1 730 it is **2.4 %**. The 0.5 to 2 % by which sums vary on the full grid (42 §42.3) are below a bound that holds *for every cost function* at fixed shares. They say nothing about Europe. *My sentence "the totals are nearly fixed" in 42 §42.8 was wrong as a statement about the system; corrected there.*
- *Why:* each place is given the same amount $1/\beta_k$ to lose, $\mathbb E\,\kappa_i\partial_i\Phi=1/\beta_k$. With the slack $W=n/\beta_k$ held, $\beta_k$ grows with the map, and the law tends to one system: the minimum of $\Phi-\sum_i w_i\log\kappa_i$, $w_i=1/\beta_k$.
- *Toy* (one-dimensional map cut into 8, 32, 128 cells, same slack): total of a kind 10.1, 5.1, 2.8 %.
- *What the lemma is not* (review 24): a bound on the whole spread. The shares vary too, and then a sum can vary more (40 independent exponentials, one of them large: 51 % against 16 %). So a measured 0.5 to 2 % says: the shares add little, and in the remaining direction the costs are not seen.
- **How much of a kind is there because the law is generous?** Exact: $\mathbb E\,\kappa_i(K_i-\text{rent}_i)=1/\beta_k$ for every capacity, 25 M EUR a year at 40 nodes (less where a ceiling binds). Share of a kind's capital that it does *not* earn (H118): onshore 5 %, solar 6 %, **hydrogen 71 %**, gas 27 %, batteries 24 %, offshore 21 %. So most of the hydrogen in the systems sampled at today's prices is not paid for by the system; *for offshore, which I had put beside it, that is not so* (corrected 17:15). To be kept in mind for 41 and X84 at the points with little hydrogen.

### (b) Two ways that do not work
- *Another exponent,* $\prod\kappa_i^{a_i-1}$ with $a$ additive over the map. It is the only product measure that does not notice when a place is cut in two and does not depend on the unit (MW or GW): such densities must be powers, and powers convolve by adding exponents. But with $\sum a_i$ held it consists of a few point-like heaps, and where the room per area is limited (wind, sun) heaps are impossible; on a fine map nothing would be built.
- *Uniform in the near-optimal set* (as in published work with few aggregated variables): the volume sits at the edge of the set and depends on the number of variables in the same way.

### (c) Hidden costs drive, systems follow
$\xi_i$: a further yearly cost per MW of capacity $i$, a random field over the map, one per technology: size $\sigma$ (share of the capital cost), correlation length $\ell$ on the map, plus one common part per technology (the uncertain price of 41). $F(\xi)=\min_\kappa\,[\Phi(\kappa)+\xi\cdot\kappa]$, $\kappa(\xi)$ the minimiser.

**Prop. 167.** *(1) $F$ is concave, $\nabla F=\kappa(\xi)$; where it is smooth the response $H=-\partial\kappa/\partial\xi$ is symmetric and not negative: if $j$ steps in for $i$, $i$ steps in for $j$ by as much per euro. In the law at temperature $1/\beta_k$ it is $\beta_k\mathrm{Cov}(\kappa)$. (2) $0\le\Phi(\kappa(\xi))-\Phi^*\le\xi\cdot(\kappa^*-\kappa(\xi))$, $\kappa^*$ the optimum. (3) Worth of a set of places $S$, the extra cost of a system without them: $c(S)=\int_0^\infty\kappa_S(t)\,dt$, $\kappa_S(t)$ what stands there when everything in $S$ costs $t$ more per MW and year. Every stretch $[0,t_1]$ gives a bound from below. (4) If place $i$ is cut in two with equal data and equal $\xi$, no total changes.*
*Proof.* (1) A minimum of functions linear in $\xi$; envelope theorem; second derivatives commute; for the law see 41, Prop. 156 (a). (2) $\Phi(\kappa(\xi))+\xi\kappa(\xi)\le\Phi(\kappa^*)+\xi\kappa^*$. (3) $\frac d{dt}F(t1_S)=\kappa_S(t)$, $F(0)=\Phi^*$, and $F(t1_S)$ rises to $\min_{\kappa_S=0}\Phi$; for a linear program with a system that does without $S$ it gets there at a finite $t$. (4) Convexity and symmetry: the even split is optimal. $\square$
- *For the best systems themselves $F$ is a polyhedron and $H=0$ almost everywhere* (review 24): $\kappa(\xi)$ jumps from corner to corner. $H$ has a meaning at a temperature, or as an average over draws. For single best systems use finite surcharges, (3).
- *Independent of the map's cut* as long as the cells are smaller than $\ell$. Toy: total 14.1, 14.0, 14.0 %, the middle fifth 41, 44, 43 %, single cells 38, 47, 49 %, at 8, 32, 128 cells.
- *What is asked becomes answerable:* **share** of the drawn systems that build at a place; **who steps in** ($H$, a row per place); **what a refusal costs** ($c(S)$; near the optimum $\frac12\kappa_S^\top H_{SS}^{-1}\kappa_S$); **many refusals together:** the same formula for the union. If neighbours replace each other, each refusal alone is cheap and all together are not. That is the number nobody has.
- *Totals as money, already now* (linear, from the fluctuations of 41 §41.2, so for some per cent only; 10 % is three spreads at 40 nodes): 10 % less solar or onshore wind than the best costs some **0.13 bn EUR a year, 0.2 %** of the system; 10 % less gas 0.16 bn. So the totals are free as well, at a price, and the price is small.
- *What has to be chosen, and said:* $\sigma$ (10 and 20 %), $\ell$ (100 and 200 km, about the size of planning regions), independence between technologies. These are assumptions about people, not about the grid; each at two values.

### (d) How to run it
- The sampler stays as it is, with other capital costs (built for X84). Slack $W$ small, 1 % of the cost or less, so that the differences come from $\xi$ and not from the generosity of the law; hydrogen shows that this matters.
- Draws of $\xi$ independent, each started at the mean system moved along $H$; the chain only has to arrive. Or $\xi$ moving slowly (41, Prop. 156 (b), with its known bias). First the independent ones.
- *(Added 1 January, evening:)* $H$ of a single draw reaches only as far as the temperature (43.5, "What the last matrix says about replacing"). Its mean over the draws is a slope at zero surcharge. Surcharges of 10 or 20 % and refusals are solved anew.
- *How many?* A share is known to $\sqrt{p(1-p)/n}$: 5 points at 100 draws. $H$ comes from the fluctuations at every draw, not from a regression over draws, so the number of places does not matter for it.
- *Is the chain needed, or only its centre?* For the systems themselves the centre with free capacities (28) may do. The rounds are needed for the right prices of the scarce hours, and the fluctuations give $H$. To be settled by X85. **If the centre will do, the whole method is proved,** with a certificate per system: [44](44_proof.md), Theorem 168. The solves then use one temperature for everything and a proved gap of about 20 M EUR.

## 43.5 Solving across the year: regions and kinds
*Refereed 19:43 ([review 25](reviews/25_year_and_repairs.md)): Lemmas 175, 176, 178 to 180 and the recursion of (d) stand; the linear term of Lemma 177, the closing of the year, the use of the last matrix and the cost table are repaired below, marked (R25).*

*1 January 2027, 17:41; corrected 17:56. Not refereed. Occasion: the first count on the sector model (implementing session; 8 steps a day apart, 1 369 levels, 90 regions with 14 to 16 levels each). **The iteration counts that stood here (27, 63, 161 for regions, 39, 67, 136 for single levels) are withdrawn by the session that made them:** fixed levels had $10^{12}$ on the diagonal and ruled the norm that stopped the iteration. Recount to $10^{-8}$, at most 1 500 iterations:*

| $n/\beta$, share of the cost | single levels, regions or kinds alone | regions and kinds added |
|---|---|---|
| 1 % | not reached | 721 |
| 0.1 % | not reached | 1 392 |
| 0.01 % and colder | not reached | not reached |

*Consequence:* **(b) is the way, (a) is not,** as long as (b) fits. The slowest direction is still hydrogen between the regions, then stored CO₂; the toy of (a) has no such direction, so its 26 to 81 iterations say nothing about the real matrix.*

**Why.** A level is tied to the others of its region by converters and to the same kind elsewhere by a network. Each grouping solves one of the two exactly and leaves the other to the iterations. The colder the centre, the freer a pipe far from its limits, the stronger the second tie.

**(a) Both groupings, added.** $B=\sum_gR_g^\top M_g^{-1}R_g$ over all regions *and* all kinds, each group through the whole time. A sum of exact solves is always a valid (positive) preconditioner. One after the other (region, kind, region) is so only if each sweep is divided by its largest eigenvalue: with strongly tied groups that is 10 to 30, not below 2, and the undamped form looked converged after 2 to 7 iterations when it was not.
- *Toy* (`scripts/check_two_partitions.py`, 6 s; 12 or 30 regions, 5 or 10 kinds, weights spread over 1 to 7 decades, true error $10^{-8}$):

| converters against networks | single | regions | kinds | both added | in turn, damped |
|---|---|---|---|---|---|
| weak | 360 to 750 | 260 to 350 | 41 to 100 | **33 to 51** | 20 to 39 |
| strong | 200 to 850 | 170 to 290 | 170 to 280 | **27 to 81** | 26 to 61 |
| very strong | 150 to 910 | 130 to 220 | 270 to 330 | **26 to 81** | 31 to 67 |

- "Kind" is the label the file gives; nothing depends on what it says. A new technology is a new group. A kind without a network costs next to nothing and may stay with its regions.
- *Cost* for $N$ regions, $K$ kinds: $\frac K2N^2$ numbers and some $2.3KN^3$ operations per step and factorisation, $K$ times less memory and $K^2$ times less work than everything together. At 90 regions nothing; at 1 730 regions, 15 kinds and 2 920 steps some 260 GB in single precision: one node with four cards. It is $N^2T$, which the rule for the moves allows if the coefficient is good; beyond that the groups of a kind are networks and can be cut in turn.

**(b) Everything at once. First choice.** *(18:06: the form of Lemma 175 loses its digits when the centre is cold; the form that runs is (d). Sizes and work stay.)*
**Lemma 175.** *$M$ block tridiagonal in time with off-diagonal blocks $-S_tk$, $S_t$ the matrix of step $t$ in the changes of the levels, $k$ what is left of a level after a step. Elimination in time needs, besides the steps' own sparse factors, one triangle of size $\frac12n^2$ per step, $n$ the number of levels.*
*Proof.* Pivots $P_t=M_{tt}-S_tP_{t-1}^{-1}S_t$. In the forward and the backward pass $S_t$ is only applied to a vector, and $S_tv$ is the force of the best flows for the change $v$: one solve with the sparse factor of step $t$. So only the Cholesky factors of the $P_t$ are kept. $\square$
- 1 369 levels, 2 920 steps: **22 GB in double precision**, not 44 (single is ruled out by (d)). Some $2\cdot10^{13}$ operations; in time one step after the other, so the clock is set by small factorisations: seconds to a minute, *to be measured*. No slow direction. *(R25)* A year that returns to its start ties the last level to the first with full rank: $n$ more right sides, that is the last level as a constant state of (f). With capacities held this adds 44 GB at 90 regions.
- The triangles are used once going forth and once coming back, in order. They can stay in the node's main memory (1.45 TB on the GPU nodes) and be streamed to the card.
- *Capacities free:* as the last block of the elimination, in the form of (e).

**(c) Finer maps: leave out what is pressed against a limit** (1 January, 17:59; refereed). $M=W+D$: $W$ what changes of the levels cost, $D$ diagonal, the pull of the two limits of each level at each step, $1/\text{distance}^2$. A store that is full or empty has a huge $D_i$ and hardly moves.

**Lemma 176.** *Let $0<\varepsilon<1$ and $F$ the set of entries (level, step) with $D_i\ge\varepsilon^{-2}\sum_j|W_{ij}|$, $E$ the rest. Then $B=M_{EE}\oplus D_{FF}$ satisfies*
$$(1-\varepsilon)\,B\preceq M\preceq\Bigl(1+\tfrac12\bigl(\varepsilon^2+\sqrt{\varepsilon^4+4\varepsilon^2}\bigr)\Bigr)B .$$
*With $\varepsilon=\frac12$ conjugate gradients reach $10^{-8}$ in at most 16 iterations, with $\frac14$ in at most 10, for any sizes, any temperature, any kinds of store.*
*Proof.* $W_{FF}\preceq\mathrm{diag}(\sum_j|W_{ij}|)\preceq\varepsilon^2D_{FF}$ (Gershgorin). $W\succeq0$, so with $u^2=x_E^\top M_{EE}x_E$ and $v^2=x_F^\top D_{FF}x_F$ Cauchy–Schwarz gives $2|x_E^\top W_{EF}x_F|\le2u\,\varepsilon v$. Hence $x^\top Mx\ge u^2+v^2-2\varepsilon uv\ge(1-\varepsilon)(u^2+v^2)$ and $\le u^2+2\varepsilon uv+(1+\varepsilon^2)v^2$, whose largest eigenvalue is the one stated. The iterations follow from $2\bigl(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\bigr)^k\le10^{-8}$ with $\kappa=3.28$ and 1.71. $\square$
- Each step's triangle then has the size of the levels *free at that step*. Levels fixed by the data are the case $D_i=\infty$. Nothing names a kind of store: a battery that is full every night drops out at night by itself, a cavern half full stays.
- *Toy* (`scripts/check_two_partitions.py held`, 17 s), $\varepsilon=\frac12$: weights over 5, 8, 11 decades keep 76, 54, 43 % of the levels; 7 or 8 iterations. Over 2 decades nothing may be left out and nothing is. The share in the real model is not known.
- *In the form of (d)* this saves work, hardly memory: the answer of the levels left out has to be kept too ($\frac12n_E^2+n_En_F$; at 55 % kept 80 % of the memory and about a third of the work). An option if the work becomes the limit. *(R25)* For capacities held; and the row sums of $W$ belong to the form from $S_t$, which (d) does not build, so they would have to be made for this.

**(d) Which form keeps its digits** (1 January, 18:06; not refereed; `scripts/check_year_forms.py`, 1 s). The implementing session found that $S_t$, built in double, is no longer positive at the centre of the 8-step cut from $n/\beta=0.01\,\%$ on. The softest directions are levels of large reservoirs lifted as a whole: only their own far limits hold them, with $10^{-13}$ of the weight of the flows, and that is gone in the sum $D_t+S_t+\dots$ before anything is subtracted. Scaling does not bring it back. Its new form adds only positive matrices:
$$W_t=kX_{t-1}k+Q_t,\qquad X_t=(D_t+W_t^{-1})^{-1},\qquad Q_t=S_t^{-1},$$
$Q_t$ what the flows of step $t$ allow the levels to change, straight from the step's sparse solve. $X_t$ is what is still free in the levels at $t$, given everything before (the variance of a Kalman filter). One triangle a step is kept as before; the unknowns are levels *and* their prices, and the residuals of both are formed from $D$, $Q$, $k$ alone.

*Toy* (32 levels, 10 steps, loosest stores at $10^{-13}$ and free to be lifted as a whole, four draws; error after one and two passes):

| flows spread over | pivots from $S_t$, double | the new form, double | the new form, kept in single |
|---|---|---|---|
| 4 decades | $10^{-3}$, $2\cdot10^{-6}$ | $2\cdot10^{-9}$, $10^{-13}$ | 0.2, $10^{-8}$ |
| 8 | 0.4, 0.4 | $3\cdot10^{-8}$, $10^{-12}$ | 2, $2\cdot10^{-6}$, then growing |
| 12 | breaks down | $8\cdot10^{-7}$, $10^{-11}$ | diverges |
| 14 (loosest $10^{-15}$) | breaks down | $3\cdot10^{-5}$, $10^{-9}$ | diverges |

- **Each form loses one end.** From $S$: the loose directions. From $Q$: the stiff ones, where the flows of a step allow almost nothing (small eigenvalues of $W_t$ scaled by its diagonal). Double has room for the second down to some 14 decades, single has not. *So the single precision recommended at 17:56 is withdrawn;* the toy behind it had no store that could be lifted as a whole, and used the other form.
- *How cold can it get?* The smallest pivot of $W_t$ relative to its diagonal says it, step by step. A flow close to its limit has a weight $(1/\beta c)^2$, with $c$ its cost, an open pipe the square of its size: ten times colder costs two decades.
- *$X_t$ by one sum, not by two inversions:* $W=LL^\top$, $X=L(I+L^\top DL)^{-1}L^\top$, some $3n^3$ per step. The toy saw no harm in the inversions; on the real cut they smear the round-off of the loosest levels into the others, and the error grew $10^{10}$ times per pass at 0.01 %, with the sum 10 times.

*The real cut* (implementing session, about 18:10; 8 steps, capacities held, a Newton step from each centre, reference with residuals in 128 bits; error after passes 1 to 4):

| centre at | new form, double | pivots from $S_t$, double | smallest pivot of $W_t$ over its diagonal |
|---|---|---|---|
| 0.01 % of the cost | $3.5\cdot10^{-4}$, $1.5\cdot10^{-7}$, $3\cdot10^{-10}$, $7\cdot10^{-12}$ | $1.4\cdot10^{-3}$ to $4\cdot10^{-8}$ | $2\cdot10^{-11}$ |
| 0.001 % | 0.10, 0.012, 0.002, $5\cdot10^{-4}$ | stays at 0.1 | $2\cdot10^{-13}$ |
| 0.0001 % | fails | – | $3\cdot10^{-15}$ |

Single precision fails at every temperature, 1 % included. The study's 0.002 % is reached with about two decades in reserve *(on 8 steps; not on long cuts, see (i))*. Ten times colder costs two decades of the pivot, as expected above.

**(e) Free capacities: add, never subtract** (1 January, 18:16; refereed). The flat directions of the capacities are what the study asks for. A store that is always full presses on its own limit with a weight of $10^{12}$ and could all the same be larger: formed as "own curvature less what the levels give way", that flatness is round-off.

**Lemma 177** *(linear term of the steps added, R25)***.** *Capacities $K$ as a state that never changes. Linear terms: $f$ on a level (force), $q$ on its balance (inflow from outside), $f_v$ on the flows (less their costs), $a$ the right side of the balances (load), $b$ collects those of $K$ and starts with its own (less the capital cost, and what the limits pull on $K$ directly). $m+MK$ is the best level given $K$. Step: inflow of the levels $d_t=Q_tg_t+B_tK$, own curvature $A_t\succeq0$ at free prices. Level limits with weights $h_1$ from below and $h_2$ from above at $\eta K$; $H=h_1+h_2$, $F=H^{-1}h_2\eta$. With*
$$W=kXk+Q,\quad P=kM+B,\quad X^+=(H+W^{-1})^{-1},\quad M^+=P+X^+H(F-P),$$
$$C^+=C+A+\tfrac{h_1h_2}{H}\eta^2+(F-P)^\top(H^{-1}+W)^{-1}(F-P),$$
$$p=km+q,\quad m^+=p+X^+(f-Hp),\quad b^+=b+\Phi^\top(f_v-A^\top l)+F^\top f+(F-P)^\top(H^{-1}+W)^{-1}(p-H^{-1}f)$$
*($l$ the balances' prices of the step at free level prices and $K=0$: $hu+A^\top l=f_v$, $Au=a$)*
*the least cost of everything up to step $t$, given $e_t=e$ and $K$, is $\frac12\|e-m-MK\|^2_{X^{-1}}+\frac12K^\top CK-b^\top K$ + const. All terms added to $C$ are positive. At the end $K=C^{-1}b$; the levels follow in one pass with $K$ known.*
*Proof.* By induction. Minimising over the last level and the flows adds their variances and carries the mean along: $W$, $P$, $p$, and $A$ stays. The limits are $\frac12\|e-FK\|_H^2+\frac12\|\eta K\|^2_{h_1h_2/H}$, and the linear term shifts $FK$ by $H^{-1}f$. The sum of two squares in $e$ with centres $PK+p$ and $FK+H^{-1}f$ is one square with matrix $H+W^{-1}$ and the rest $\frac12\|(F-P)K+H^{-1}f-p\|^2$ in $(H^{-1}+W)^{-1}$. Collect $K$. $\square$
- *(R25)* Without the steps' term $\Phi^\top(f_v-A^\top l)$ the capacities come out 35 to 120 % wrong in the referee's test, with it right to $10^{-15}$. The code had it, this note did not, and the toy below has no costs on flows and cannot see it.
- *Eliminating the balances* inside a step adds $(A_bF_y)^\top(A_bH_y^{-1}A_b^\top)^{-1}(A_bF_y)$ to $A_t$: again positive.
- *Toy* (`scripts/check_year_capacities.py`, 1 s; 12 levels, 42 capacities, 10 steps, every fourth store always full and free to grow; three draws). First pass, 8 decades, flatness $10^{-8}$: added $10^{-6}$ to $3\cdot10^{-5}$, subtracted $2\cdot10^{-3}$ to 0.05. At 12 decades the subtracted form breaks down in one draw of three, the added one ends where the reference in long double ends too (0.1 to 0.004).
- *The right side matters as much.* With $b$ as above the error stays at the reference in almost all passes. With the plain sum of $h_2e$ it diverges in the hardest cases, also if that sum is rewritten through the prices. It needs $F-P$ of every step: made together with the factorisation (good for one right side), kept in main memory (*R25:* with the last levels 267 GB a draw at 90 regions), or made again in every pass (some 30 % of a factorisation).
- *Residuals* of the passes are formed from the flows and balances themselves. An inexact $Q_t$ then costs passes, not correctness.

**(f) One step by adding only** (1 January, 18:27; design of the implementing session, formulas and bound checked here; not refereed). One right side per level and per capacity through the step's sparse factor would dominate everything. The step can be solved densely on the card if the loosest flows carry the balances.
- Flow $v=u+\Phi K$, $\Phi$ the mean of its two limits weighted by their curvatures, $h$ their sum: $u$ has cost $\frac12\sum hu^2$, no coupling to $K$ except $Au=-A\Phi K$, and $K$ keeps $\frac{h_1h_2}h(hi-lo)^2\ge0$.
- $L$ a basis of the balances among the flows with the largest $1/h$, $N$ the rest; $S=A_L^{-1}A_N$, $D=H_L^{1/2}SH_N^{-1/2}$, $T=I+DD^\top$, $G=A_L^{-1}A\Phi$, $C_N\to C_N-C_LS$, $[Z_K,Z_C]=T^{-1/2}[H_L^{1/2}G,\ DH_N^{-1/2}C_N^\top]$. Then
$$A_t=Z_K^\top Z_K,\qquad Q=C_NH_N^{-1}C_N^\top-Z_C^\top Z_C,\qquad B=C\Phi-C_LG-Z_C^\top Z_K .$$

**Lemma 178.** *$Q\succeq\bigl(1+\|D\|^2\bigr)^{-1}C_NH_N^{-1}C_N^\top$. The one difference in $Q$ loses at most the factor $1+\|D\|^2$ in any direction, at any temperature. If no exchange of a flow in $L$ for one in $N$ enlarges the volume of $A_LH_L^{-1/2}$, all $|D_{ij}|\le1$.* *(R25: that does not bound $\|D\|$ usefully: 2 % full at 90 regions it could reach $3\cdot10^5$. $\|D\|^2$ has to be printed per step; by all entries, which bounds it from above, the implementing session finds about 10 at the centres and 44 to 93 in the first Newton steps at 1 %: at most two and four digits. The cold end is being watched.)*
*Proof.* $Q=C_NH_N^{-1/2}(I+D^\top D)^{-1}H_N^{-1/2}C_N^\top$, and $(I+D^\top D)^{-1}\succeq(1+\|D\|^2)^{-1}$. Exchanging $i$ for $j$ multiplies the volume by $|S_{ij}|\sqrt{h_i/h_j}=|D_{ij}|$. $\square$
- *Check* (`scripts/check_step_basis.py`, 1 s, weights over 12 decades, against elimination in 60 digits, four draws): errors $10^{-15}$; the bound is nearly sharp (0.507 for 0.517). On the real cut the largest entry of $D$ is 1.2, and the passes are as good as with the sparse factor.
- *Flows for nothing between two stores* (138 of 1 263 flows without limits) make the variance of $e_1-e_2$ endless and the sum $e_1+e_2$ stiff beside it. Cure: $e_1+e_2$ as the coordinate in place of $e_2$; the endless variance then stands alone on the diagonal. *(R25: not written out; $H$ is then no longer diagonal. Not needed so far: a small curvature does it.)*
- *Limits over the whole year:* on a last level or on capacities (CO₂ in the air, CO₂ storage, line volume) they go straight into the last matrix. On a sum of flows (biomass) they stay outside: one solve each and a small matrix, the sum formed from the flows themselves. As an extra level that runs along it is exact on paper, but its round-off times a stiff limit made the passes grow (implementing session).
- *Return of the year:* the last level as one more constant state, $M=I$ there at the start; at the end $\frac12\|z-MK-m\|^2_{X^{-1}}$ is added: $(I_z-M)^\top X^{-1}(I_z-M)$ to $C$, positive again, and $(I_z-M)^\top X^{-1}m$ to $b$.

*The whole solver on the 8-step cut, all capacities and yearly limits free* (implementing session, about 18:45; `sectors/src/year.jl`; size of the correction over the size of the step, passes 1 to 5; no outside reference): at 0.01 % $1,\ 2\cdot10^{-4},\ 3\cdot10^{-9},\ 6\cdot10^{-12}$; at 0.001 % $1,\ 10^{-2},\ 3\cdot10^{-6},\ 2\cdot10^{-8},\ 2\cdot10^{-10}$. Smallest pivot of the capacities' matrix $5\cdot10^{-10}$ and $4\cdot10^{-10}$: it does not fall with the temperature.

**What the last matrix says about replacing** (18:50; not refereed). At a centre $\partial\kappa/\partial\xi=-C^{-1}$: the gradient of the centre's objective in $\kappa$, everything else at its best, is $K+\xi$ plus the limits' forces, and its derivative is $C$. Every drawn system brings this matrix with it. *(R25) Three conditions.* (1) $C$ must contain every limit. The solver leaves limits on sums of flows (biomass) outside; $C^{-1}$ alone is then the response with that limit replaced by its price, in a small example 17 to 400 times too large. The right one is $(C^{-1})_{KK}-U_K(w^{-1}+g^\top U)^{-1}U_K^\top$, $U$ the kept solves, $g$ the limit, $w$ its curvature. (2) With a returning year take the block of the inverse, not the inverse of the block, which was down to 0.32 of it. (3) Units: here the cost has weight 1 and the logarithms $1/\beta$; with logarithms of weight 1, as in Lemma 180, it is $-\beta C^{-1}$. *And it reaches only as far as the temperature.* Toy (`scripts/check_kept_factor.py 8 12 response`; 8 regions, 12 steps; one wind park dearer, the whole change of capacities predicted by $C^{-1}$ against solving again), error of the prediction:

| centre at | 0.1 % dearer | 1 % | 5 % |
|---|---|---|---|
| 1 % of the cost | 1 % | 8 % | 62 % |
| 0.1 % | 5 % | 58 % | 87 % |
| 0.01 % | 8 % | 88 % | 97 % |

- So the matrix of one cold system does *not* answer what a surcharge of 10 % or a refusal does; that takes a second solve (Prop. 167 (3)). The cold system sits near a corner and jumps.
- *What it is good for (R25):* over the draws $\mathbb E[C^{-1}]=-\partial\,\mathbb E[\kappa(\xi)]/\partial\bar\xi$ under condition (1): the first movement of the *average* system when the average surcharge at a place rises, at the temperature of the centres it is taken from. At 1 % it describes the 1 % systems, whose single places are off by GW; for single places it has to come from the cold centres, where it rests on few draws near a jump. It is a slope at zero: for a jump blurred by surcharges of spread $\sigma$ it is 17 % too large at $1\sigma$, 67 % at $2\sigma$. A surcharge of 20 % needs draws with that surcharge in them.
- *How far one matrix reaches, computed:* after a change $\Delta\xi$ the old centre has the decrement $\delta=\beta\sqrt{\Delta\xi^\top C^{-1}\Delta\xi}$ (logarithms of weight 1). One Newton step is the prediction, its own decrement is at most $(\delta/(1-\delta))^2$, and Lemma 180 bounds the error of every capacity. Use it where $\delta$ is well below $\frac12$.

**What it costs, in double, everything kept.** Counted in the file: 6 974 free capacities and 2 200 balances at 90 regions; the last levels count as capacities. Speed from the implementing session's timing on a card, $2\cdot10^{13}$ operations a second (3.5 ms for one factorisation, one triangular solve and one product at 2 738). $D$ is 2 % full (counted on the real cut; its columns are the paths a flow closes), its products are left out here. *Estimate:*

| regions | memory for $X$ | one Newton step of a year, capacities fixed | capacities free | 64 draws of 100 steps on a node of four, free | fixed |
|---|---|---|---|---|---|
| 90 | 22 GB | 4 s | 1 min | 1 day | 2 h |
| 150 | 60 GB | 18 s | 4 min | 4.5 days | 8 h |
| 200 | 110 GB | 42 s | 10 min | 11 days | 19 h |
| 250 | 170 GB | 1.4 min | 19 min | 3 weeks | 1.5 days |
| 340 | 310 GB | 3.5 min | 48 min | 7.5 weeks | 4 days |

*First measurement (implementing session, 19:04; 8 steps on a card, nothing optimised):* dense part 0.07 s a step, so 3 to 3.5 minutes a year instead of the 1 minute of the table; the sparse part of the steps 1.3 to 1.6 s on 16 threads, so 8 to 10 minutes a year. By the count of operations the dense part should take 15 to 20 ms a step; the rest is probably copying. Until that is done the times of the table are three times too low, and the sparse part comes on top: **11 to 13 minutes a Newton step at 90 regions as it stands, two weeks for the 64 draws.** *(R25)*

*Left out of the table (R25):* the answers $F-P$ of the capacities, per draw 267 GB at 90 regions, 740 at 150, 1 320 at 200, 2 060 at 250 (a node has 1 450: four draws side by side at 90 only, one at 200), or 30 % of a factorisation in every pass; the passes themselves, two right sides a Newton step with several passes each, about a minute at 90 regions if $F-P$ is read from main memory; building $Q_t$ and closing the year in the column "fixed".

**Time decides, not memory, and the capacities make up more than nine tenths of it.** *As an aim,* once copying and the sparse part are mended: some 150 regions in a week on one node, 200 on two. (g) says what can be saved. This is $N^2T$ in memory and $N^3T$ in work, outside the rule for the moves. It serves here because the study needs some thousand factorisations, not a chain of capacity steps; for `clusters: all` it is not the answer.
- *Finer maps:* regions and kinds added (a) leave 10 to 30 soft directions of 10 390 on the real 8-step matrix (eigenvalues of the implementing session). A coarse space for those, on top of (a), would be the next thing to try. Not needed now.

**(g) The capacities' factor kept for several Newton steps** (1 January, 18:40; refereed).
**Lemma 179.** *If all weights change by factors between $a$ and $b$, then $aC\preceq C'\preceq bC$: conjugate gradients on the new matrix with the old factor see a condition of at most $b/a$.* *Proof.* $C$ is the least cost of the rest at given $K$; it is monotone and homogeneous in the weights. $\square$
- As a number the bound is useless: near limits the weights change by $10^6$ to $10^7$ within two decades of cooling. What counts is that few limits change much at a time.
- *Toy* (`scripts/check_kept_factor.py R T`; capacity planning with wind, gas, storage and lines on a ring of 6, 12, 24 regions, 12 steps, cooled from 1 to 0.01 % of the cost):

| capacities | renewed every 5th step: passes to $10^{-2}$ / $10^{-6}$ | kept for a decade of cooling |
|---|---|---|
| 30 | 5 to 7 / 10 to 13 | 14 / 22 |
| 60 | 7 to 10 / 16 to 22 | 27 / 50 |
| 120 | 7 to 10 / 16 to 24 | 37 / 75 |

  Means; the worst single steps take three to four times as many. Renewed every fifth step the number hardly grows with the size, kept for a decade it does. Smaller cooling steps need more Newton steps and gain nothing.
- *What it saves* (20 passes, each reads the triangles of $X$ twice from main memory at 50 GB/s, a factorisation of the levels every step; *estimate*): at 90 regions 1.7 times, at 200 2.5 times, at 250 2.7 times. A study of 64 draws on one node then takes some 14 hours at 90 regions, 4.5 days at 200, 8 days at 250, 2.5 weeks at 340. Not counted: the flows of each step, solved in every pass with the sparse factors, all steps at once. To be built only when the plain form stands.
- *Does it survive round-off?* (Question of review 25: the iteration needs products with the new $C'$, which without its factorisation is the subtracting form of (e).) Tried 19:44 on the toy of (e) with stores always full and free to grow (`scripts/check_kept_flat.py`, 3 s; the iteration runs on the whole system, levels, prices and capacities together):

| weights change by | 4 decades, flat $10^{-4}$ | 8, $10^{-4}$ | 6, $10^{-8}$ | 8, $10^{-8}$ |
|---|---|---|---|---|
| a factor up to 2: passes until as good as with the new factor | 10 to 20 | 5 to 10 | 5 | 5 |
| and 5 % of them by 100 | 20 to 40 | 20 to 40 | 20 to 40 | diverges |

  So it holds near a centre, where the weights hardly change any more, and is not safe in the big steps after each cooling. *Use:* old factor for the last Newton steps of each temperature only, perhaps half of them. The saving is then below 2, not 2.5 to 2.7, and the study times two lines above are too short by as much.

**(h) When a draw is finished** (1 January, 19:26; not refereed). Two solvers ended at the coldest centre of 24 steps with costs equal to $4\cdot10^{-10}$ and one capacity 1.2 % apart: a gas store of 94 GWh, by 1.1 GWh, which costs next to nothing and has no ceiling; its spread at that centre is some 12 GWh (*estimate*), so a decrement of 0.1 explains it, and the stopping rule allowed that. The cost says little about capacities that hardly cost anything.
**Lemma 180.** *Let $\delta<1$ be the Newton decrement at a point (logarithms with weight 1, the cost with weight $\beta$) and $C$ the capacities' matrix there in the same units. Then every capacity is known to*
$$|\kappa_i-\kappa_i^{\rm centre}|\le\frac{\delta}{1-\delta}\sqrt{(C^{-1})_{ii}} .$$
*Proof.* The logarithms are self-concordant, so $\|x-x^{\rm centre}\|_x\le\delta/(1-\delta)$ (Nesterov, known). $\kappa_i$ is a linear function of $x$ with dual norm $\sqrt{(H^{-1})_{ii}}$ on the plane of the balances, and that block of $H^{-1}$ is $C^{-1}$. $\square$ *(R25: confirmed. With the solver's matrix, logarithms of weight $1/\beta$, put $\sqrt{(C^{-1})_{ii}/\beta}$. A limit left outside $C$ makes the bound larger, so it stays true.)*
- **Rule for the study, simpler (R25):** every capacity has the limit $\kappa_i\ge0$, so $C\succeq e_ie_i^\top/\kappa_i^2$ and $(C^{-1})_{ii}\le\kappa_i^2$. Hence **$\delta\le0.0099$ gives 1 % for every capacity at once,** without looking at $C$ (above a floor $lo_i$: 1 % of $\kappa_i-lo_i$). The implementing session's rule, length of (distance × price × $\beta-1$) below 0.01, does this if the balances hold exactly. It may also stop when that number no longer falls: then the rule is not met, and that is reported with the draw.
- It bounds the distance to the *centre*, not to the best system of that draw. What the temperature leaves open is the other part: on the 8-step cut capacities differ from the optimum by 0.9 %, 0.11 %, 0.015 %, 0.002 % of their cost at 1, 0.1, 0.01, 0.001 % (sum of $|$change$|$ times cost), single ones by 7 to 9 GW at 1 % (onshore wind in Italy and Switzerland, batteries between two British regions), by 0.3 GW at most at 0.01 %. *Single places need 0.01 %, sums by kind are content with 1 %.*

**(i) Where the digits go, and how to keep them** (21:47; the formulas refereed, [review 26](reviews/26_cold_start.md), all correct; the numbers of the real cuts not; `scripts/check_own_flows.py`, 2 s; real cut: `scripts/own_flows_real.jl`). At the coldest centre of the 168 steps the smallest pivot of $W_t$ is $7\cdot10^{-13}$, at 24 steps it was $3\cdot10^{-9}$, and a solve takes up to 40 passes. *My expectation that length would not matter for the pivots was wrong.* Two separate losses. ***In short (22:20):* on every cut of consecutive steps, the week included, the second one is the whole trouble, and its repair, the two stages, is cheap and enough. The first one shows at 0.001 % only.**
- *First, in $Q_t$.* It is added up in units of the levels, where open pipes have entries 1, and a direction that only tight flows can move keeps a remainder of $10^{-13}$ of that: one digit or two. Evidence: whatever is done behind $Q_t$, the error per pass stays the same to two figures, and it is some $2\cdot10^{-14}$ over the smallest pivot at 0.01 and at 0.001 %; at 0.0001 % that would be above 1, and the passes stand still. Which direction? Not one network: hydrogen, batteries, water tanks, biogas, biomass and stored CO₂ together, tied by loose conversions. *So totals over networks, my first idea, would be the wrong units.*
- *Second, in the prices.* $g=n-He$ gives back the rounding of a level times its tightest limit, $10^{-16}\cdot10^{12}$, and the price runs on into the earlier steps.

**Lemma 181.** *Let $C$ be the levels' rows of a step's free flows $N$ (balances already taken out as in (f)), $r$ their rooms, $B$ a basis of them for the levels, $V=(C_B\,r_B)^{-1}$, $E=V C_R\,r_R$ for the others.*
*(1) In units of these flows $VQV^\top=[I\;E](I+D^\top D)^{-1}[I\;E]^\top\succeq(1+\|D\|^2)^{-1}(I+EE^\top)$. Scaled to diagonal 1 its eigenvalues are at least $\frac1{(1+\|D\|^2)(1+\max_i\|E_i\|^2)}$: no temperature in it as long as $\|D\|$ and the rows of $E$ stay moderate (elimination with pivots by size does not guarantee it, so the largest entry of $E$ is printed). For $W'_t$, which is what gets factorised, there is no such bound.*
*(2) Let $W=LL^\top$, $b$ the loose limits, $a$ the tight ones, $P=L(I+L_b^\top H_bL_b)^{-1}L^\top$, $S=H_a^{-1}+P_{aa}$. Then the solution of $(H+W^{-1})\delta=\rho$ and the prices $g=\rho-H\delta$ are*
$$g_a=S^{-1}\bigl(H_a^{-1}\rho_a-P_{ab}\rho_b\bigr),\quad\delta_a=H_a^{-1}(\rho_a-g_a),\quad\delta_b=P_{bb}\rho_b+P_{ba}g_a,\quad g_b=\rho_b-H_b\delta_b .$$
*Proof.* (1) $(I+D^\top D)^{-1}\succeq(1+\|D\|^2)^{-1}I$; diagonal of $VQV^\top$ at most $1+\|E_i\|^2$. (2) $\delta=Wg$. Row $b$ with $g_b=\rho_b-H_b\delta_b$: $\delta_b=(I+W_{bb}H_b)^{-1}(W_{bb}\rho_b+W_{ba}g_a)=P_{bb}\rho_b+P_{ba}g_a$. Row $a$ with $\delta_a=H_a^{-1}(\rho_a-g_a)$: $(H_a^{-1}+W_{aa}-W_{ab}H_bP_{ba})g_a=H_a^{-1}\rho_a-P_{ab}\rho_b$, and the bracket is $S$. $\square$
- *The recursion:* $W'_t=V_tQ_tV_t^\top+(V_tkY_{t-1})(V_tkY_{t-1})^\top$ with $X_{t-1}=Y_{t-1}Y_{t-1}^\top$, $W'_t=L'L'^\top$, $L_t=C_Br_BL'$, $Y_t=L_t(I+L_t^\top HL_t)^{-\top/2}$. The factor $Y$ is carried over, not $X$: rounding then is $10^{-16}$ of the largest *room*, before it was $10^{-16}$ of its square. $B$: the loosest flows, by elimination with pivots by size, the same step as for the balances. No names of carriers, no totals chosen by hand.
- *Two stages:* loose limits first, by the levels; tight ones after them, by their prices. Tight: $H_iW_{ii}>1$ (the table: $H_iX_{ii}>\frac12$; 22 to 58 % of the levels on the week). Most subtractions left take the smaller share from the larger. Not all (review 26): in $g_b$ many loose levels together can take all but $\frac1{1+n_b}$, at most three digits; two tight levels tied stiffly to each other can lose more, which in a test down to pivots of $10^{-14}$ cost $10^{-6}$ in the first pass and nothing after the second. *As built* (implementing session): a tight level from $e=\varphi K+(f-g')/h$ and its row of $M$ as $F_a-J_a/h_a$, without the detour over $p$; 15 % more per factorisation; with free capacities on the 24 steps $2\cdot10^{-4}$, $9\cdot10^{-8}$, $3\cdot10^{-10}$, floor, and the residual of the equations falls by three digits a pass.

*Real cuts* (my copy of the implementing session's `block_form.jl`, whose numbers it reproduces; capacities held; weights of levels that are mere numbers capped as in `year.jl`; error of a Newton step after passes 1 to 4, double; floor: below $10^{-11}$):

| cut, $n/\beta$ | smallest pivot of $W_t$ | now | two stages alone | own flows alone | both |
|---|---|---|---|---|---|
| 8 steps a day apart, 0.01 % | $2\cdot10^{-11}$ | $5\cdot10^{-4}$, $2\cdot10^{-7}$, $9\cdot10^{-11}$, floor | the same | $7\cdot10^{-7}$, $3\cdot10^{-11}$, floor | $2\cdot10^{-6}$, floor |
| 8 steps, 0.001 % | $2\cdot10^{-13}$ | 0.11, 0.010, $9\cdot10^{-4}$, $8\cdot10^{-5}$ | the same | $7\cdot10^{-5}$, $5\cdot10^{-7}$, $5\cdot10^{-9}$, $6\cdot10^{-11}$ | $8\cdot10^{-4}$, $5\cdot10^{-7}$, $4\cdot10^{-10}$, $5\cdot10^{-11}$ |
| 8 steps, 0.0001 % | $2\cdot10^{-15}$ | stands at 1 | not looked at | grows from 0.01 | 0.03, $9\cdot10^{-4}$, $5\cdot10^{-5}$, $9\cdot10^{-6}$ |
| 24 in a row, 0.16 % | $3\cdot10^{-9}$ | $3\cdot10^{-7}$, $2\cdot10^{-11}$, floor | $3\cdot10^{-7}$, floor | $4\cdot10^{-7}$, $6\cdot10^{-11}$, floor | $10^{-7}$, floor |
| 24 in a row, 0.016 % | $3\cdot10^{-11}$ | $7\cdot10^{-5}$, $9\cdot10^{-7}$, $2\cdot10^{-8}$, $3\cdot10^{-10}$ | $5\cdot10^{-5}$, $6\cdot10^{-9}$, floor | $4\cdot10^{-5}$, $2\cdot10^{-7}$, $2\cdot10^{-9}$, $10^{-11}$ | $2\cdot10^{-5}$, $10^{-9}$, floor |
| **168 in a row, 0.015 %** (*no reference: length of the next pass's correction*) | $6\cdot10^{-13}$ | $2\cdot10^{-4}$, $3\cdot10^{-5}$, $10^{-5}$, $4\cdot10^{-6}$ | **$4\cdot10^{-5}$, $3\cdot10^{-9}$, floor** | $5\cdot10^{-4}$, $3\cdot10^{-4}$, $2\cdot10^{-4}$, $10^{-4}$ | $2\cdot10^{-5}$, $10^{-8}$, floor |

- The pivots of $W'_t$ still fall, to $10^{-9}$ at 0.001 %, where one step's loose flows are another step's tight ones; that is what is left of the first loss.
- *Which loss rules?* On the 8 spaced steps the first: the two stages alone gain nothing, own flows alone a factor of $10^6$ after four passes at 0.001 %. On the consecutive steps the second: two stages alone do everything, and on the week own flows alone are worse than the present form. At 0.0001 % only both together arrive. **The smallest pivot of $W_t$ does not tell them apart** ($6\cdot10^{-13}$ on the week, where own flows are useless, $2\cdot10^{-13}$ on the 8 steps, where they are everything), and my rule from it, own flows below $10^{-12}$, was wrong, as was my expectation for the week. *Likely, not tested:* what counts is the pivot of $Q_t$ itself, one step alone, which falls with the temperature and not with the length; then a full year at 0.015 % does without own flows.
- *Failed before this:* $(I+H^{1/2}WH^{1/2})^{-1}$ for the tight levels as an explicit inverse diverges on the real cut (with the cap too); totals as units change nothing. A toy never showed the first loss.
- *A level that is a mere number* (1 682 of 32 856 on the 24 steps) needs its weight held at some $10^8$ over its variance. With a fixed weight of $10^{12}$ the product was up to $10^{20}$ and every form failed or crawled. `year.jl` has this cap, `block_form.jl` has not.
- *The whole solver, free capacities* (21:58, implementing session; one Newton step at the coldest centre of the 24 steps, present form): the answer is there after 5 or 6 passes, with the capacities free or held, with the limits over the year or without. **My suspicion that half the passes are lost where the capacities come in was wrong.** The 11 passes came from the stopping test, the largest entry of the equations' residual, which falls more slowly than the error of the answer. Now a solve ends when a pass moves the answer by less than $10^{-6}$ of its length in the energy norm. That is enough for the next Newton step (the error adds $10^{-6}$ of the decrement); *balances that carry hardly any weight are not seen by this norm,* so the centre's own test on the equations has to stay, and it does.
- **Single precision stays out,** also for the kept matrix alone (diverges on the real cut; on the toy it looked well again).
- *Cost, by counting:* the choice of $B$ and $E$ per step about as much as forming $Q_t$ now, two products and one small factor more per step: by counting half as much again, *in this test the recursion took nine times as long (121 s against 14 s on 16 threads, nothing optimised)*. The two stages alone cost one small factor (18 s). $B$ can be kept over several Newton steps as long as the entries of $E$ stay moderate (1.0 to 1.3 on the real cut when fresh).
- **With free capacities: variances in the new units, means in the old.** $Q,W,X$ are variances: rounding costs $10^{-16}$ over the smallest pivot. $B,P,M,F-P$ are means, and an error of a mean counts against the standard deviation: $10^{-16}$ over its *root*, $3\cdot10^{-10}$ at $10^{-13}$. So the capacities' rows stay in units of the levels. Where (e) has $(H^{-1}+W)^{-1}$, the two stages give, with $\Delta=F-P$,
$$\Delta^\top(H^{-1}+W)^{-1}\Delta=\bigl\|(I+H_b^{1/2}W_{bb}H_b^{1/2})^{-1/2}H_b^{1/2}\Delta_b\bigr\|^2+\bigl\|S^{-1/2}(\Delta_a-P_{ab}H_b\Delta_b)\bigr\|^2 ,$$
two positive terms with as many rows as before. Here tight has to mean $H_iW_{ii}>1$: then the first bracket has a diagonal of at most 2. *Toy:* 12 capacities, pivots down to $2\cdot10^{-12}$: $C$ right to $10^{-12}$. On the real 24 steps with free capacities the two stages work as said above; own flows with free capacities are not tested.

**(j) From one draw to the next** (21:53; not refereed; `scripts/check_next_draw.py`, 7 s to 100 s). A draw from nothing takes 108 + 26 + 20 factorisations on the 168 steps, and a factorisation of the year costs minutes. The 64 draws differ in capital costs only. Two ways to save, on a toy (8 regions, 12 steps, hidden costs of 10 and 20 %, six draws each, the same solver in small; factorisations to the centre at 0.015 %):

| start | over 1.5 and 0.15 % | straight to 0.015 % |
|---|---|---|
| from nothing | 24 | **15** |
| mean system at 1.5 %, prices of the floors corrected by $\xi$ | 26 to 29 | 17 to 19 |
| mean system at 0.15 % | 29 to 30 | 24 to 26 |
| system at the lowest costs that can be drawn, every draw a surcharge (valid start, nothing to repair) | 25 to 26 | 17 to 18 |

- **The centres on the way are not needed for a draw:** a third less. They were asked for by S1's rule, not by the study.
- *A warm start gains nothing,* on the toy and on the real cut. Colder starts are worse: most capacities then lie on the wrong side of their floor by orders of magnitude. *Why, in one line:* a start that leaves a balance open by $\rho$ MW can only be mended from a distance $\mu/z\gtrsim\rho$ to the limits, so at a $\mu$ of about gap × price; for a gap of 500 MW at 50 EUR/MWh that is 25 (in 1000 EUR), and the long stretch of short steps lies between 1 000 and 20. A finer grid started from a coarser one, or a year from a week, would save little for the same reason.
- **Measured on the 24 steps, 22:14** (implementing session; one draw of 20 % costs, so no spread known): over three temperatures 107 factorisations, straight to 0.016 % 95; with the new costs from nothing 81, from the centre at 1.6 % of the old costs 115. Same end to $3\cdot10^{-13}$ of the cost. *So every draw starts from nothing and goes straight to its last temperature: 80 to 95 factorisations.* *My estimate from this, 64 draws in two to three days on a node of four, was four to five times too low:*
- **The week straight to 0.015 %, 22:58:** 135 factorisations (151 over three temperatures), same system to $2.5\cdot10^{-13}$ of the cost and $2\cdot10^{-6}$ in the capacities. 26 GB, so some 450 GB for a year: the matrices go to main memory and the processor does the passes. By proportion a year at 90 regions takes 3.5 minutes a factorisation and 2 to 3 for its passes: **12 to 15 hours a draw on one card.** 64 draws are some 36 card-days: one to two days on 24 cards, twelve days on one node (three side by side by memory). *Estimate of the implementing session for one draw.* **Measured on the year, 2 January, 02:30:** 247 s a step with everything of (k) and after work on copying and threads (matrix 135 s, seven passes 114 s), some 280 steps expected: about 19 hours a draw, 64 draws some 50 card-days, two to three days on 24 cards. The first whole year runs since 02:22.

**(k) Fewer and cheaper steps** (2 January, 00:15; not refereed; `scripts/try_correctors.jl`, `.sbatch`; the implementing session came to the same idea at the same time). On the way to the centre a third of the steps are shorter than 0.15, all in one stretch: a few products distance × price lie a hundred times above the mean, or near zero, and block the step. The known remedy is to solve again with the same matrix, for a correction that brings the worst products back to between 0.1 and 10 times the target (Gondzio 1996). Eight steps of the 90-region network, straight to 0.01 %, direct solver; same cost to ten digits in every row:

| | matrices | solves | steps below 0.15 |
|---|---|---|---|
| as built: first and corrected direction (Mehrotra) | 87 | 174 | 24 |
| at most 1, 2, 3 corrections more | 66, 62, 59 | 193, 212, 230 | 14, 14, 14 |
| *helper solves with a random error of 1 %:* 0, 1, 2, 3 corrections | 76, 72, 69, 61 | 152, 210, 238, 226 | 20, 18, 18, 13 |
| the same, error 0.1 %, 1 correction | 64 | 186 | 13 |
| several corrections at once, their shares chosen for the longest step (two trials) | 73, 69 | *two helper passes with 2 and 3 right sides* | 2, 1 |

- The count varies by some ten with any small change, so only the large differences mean something. *Implementing session, 24 steps in a row on a card:* 110, 81, 67 matrices with at most 0, 1, 3 corrections.
- **Only the last direction of a step has to solve the equations; all solves before it only steer.** An error of 1 % in them does no harm. So one pass is enough for each of them, where the exact one takes three. In the year this matters more than the number of matrices: a matrix takes 240 s, a pass 19 s (measured), and a step as built has six passes.
- *Not worth it:* several right sides in one pass. It removes the short steps, but not more matrices than Gondzio's corrections do.
- *The start is not to blame* (my guess, wrong). In the long stretch of short steps the ceilings of wind and solar at single sites have products some 100 times the mean, and Mehrotra's start gives them such products. But a start with all products equal takes *more* matrices: 92 and 103 (87 as built), with three corrections 70 and 82 (59); with products ten or a hundred times smaller there is no centre after 150. What stops the steps is no small group of limits either: floors of wind, solar and gas, lines, batteries, with products near the mean (`who=1`). The steps are short because some directions are very long.
- **The count grows with the length of the time:** as built 87, 110, about 200 for 8, 24, 168 steps, like the length to the power 0.2 to 0.3. A year has to be measured, not computed from the week. With up to three corrections 65 and 118 for 24 and 168 steps (implementing session; cost and gap the same to every digit): a third to two fifths fewer, but the same growth, power 0.31. For the year that means some 280 (215 to 300). Predictions 77 (90 to 140) and 73 will then miss.
- **Which products stay far above the mean in the year** (2 January, `scripts/who_is_far.jl`, read from the saved states). At step 116 of the whole-year run 959 of 70 million products are more than ten times the mean, 152 more than a hundred times, 19 more than a thousand times. Nearly all of the large ones are limits that occur *once*, not once per step: ceilings of single sites of solar, onshore and offshore wind (188 of the 279 above thirty times), floors of lines and direct-current links, and one limit over the whole year (7 100 times the mean). At step 69 they were the same kinds and about twice as far out. In the week, at a smaller product (0.09), 34 are above thirty times the mean and none above a thousand. Each of these starts large because its distance is large (a site's whole potential), and it falls no faster than the mean as long as the steps are short.
  *They are not what to treat (tested on the eight-step cut, `calm=`):* asking a product above ten times the mean to fall only to half of itself in a step, not to the common target, makes it worse: 97 matrices without and 75 with up to three corrections (87 and 59 as built). Asking for a fall of a tenth only, above ten or above three times the mean, there is no centre after 150 steps in any of four variants; that much follows from the rule itself, because 150 such steps take a product down by a factor of $7\cdot10^6$ at most. So the table shows a difference between year and week, but not the cause of the short steps, and I have no remedy from it. What limits a step in the year itself has not been measured: the saved states hold no directions.
- *A toy did not show any of this:* check_next_draw's program needs 13 matrices and has no short steps (`scripts/check_correctors.py`, 2 s).

**(l) Leaving capacities out of the joint matrix** (2 January, 14:04; not refereed; `scripts/leave_out.jl`, `.sbatch`). By count of the operations 88 % of the dense work of a year comes from the 6 974 capacities, which tie all steps together; a year needs $1.1\cdot10^{15}$ operations a matrix, 56 s at the card's measured $2\cdot10^{13}$ a second, and takes 107 s. Most capacities are hardly built. Can those be kept by their own curvature alone, as Lemma 176 does for levels, with the rest left to conjugate gradients? *Tie:* the share of a capacity's diagonal in $C$ that comes through balances and levels. Matrices of the 168-step cut at 100, 10 and 1 times the last distance × price, one random right side:

| left out below a tie of | capacities that stay, of 6 512 | dense work | iterations to $10^{-2}$ | to $10^{-6}$ |
|---|---|---|---|---|
| $10^{-3}$ | 4 955, 4 857, 4 800 | 71 to 73 % | 1 | 5, 4, 4 |
| $10^{-2}$ | 4 487, 4 451, 4 428 | 65 % | 2, 1, 1 | 8, 6, 6 |
| 0.1 | 4 036, 4 104, 4 090 | 60 % | 3, 2, 2 | 13, 10, 11 |
| 0.5 | 3 153, 3 380, 3 499 | 48 to 52 % | 9, 7, 5 | 42, 40, 30 |

- **Less than hoped, and not worth building at 90 regions.** I had told the user 60 % less work from counting the 2 700 capacities above 1 MW; it is 30 to 35 %, since a capacity that is not built can still be tied to its neighbours. That saves some 35 s of a step of 243 s, and every further iteration of the last, exact solve costs a pass of 14.5 s, three to five of them. The helper solves cost nothing more.
- On finer maps the work grows like $N^3$ and a pass like $N^2$; from some 150 regions on it would pay. The selection names no technology.

**(m) Coarse years for most draws:** X87, running.

**Why the year needed 32 passes where the week needs 8** (argued, then partly tested by the implementing session). The matrix carries a small curvature $S$ that keeps variables without limits finite; the system the passes solve for does not. A pass then leaves the share $\frac{S(v)}{A(v)+S(v)}$ of an error in the direction $v$. $S$ is set by the median size, sums over the year are far larger than the median, and shifting a level without limits costs $S$ once per step: the share grows with a power of the length, up to $T^3$. *Measured on 730 steps:* the correction shrinks by 0.08 per pass at $S=10^{-7}$, steadily, and by 0.003 at $10^{-8}$: so it is $S$, not rounding. (What is left of the equations falls faster in the first pass than later.) *Wrong in my forecast:* 730 steps spread over the year are not worse than 730 in a row but a little better (0.05).
- **Repair, tested** (implementing session, the same 730 steps): with $S$ kept in the system the first pass already leaves $3\cdot10^{-9}$, step lengths unchanged to all digits printed. Keep $S$ in the system that is solved for. Then a step is a proximal one: $\frac12(x-x_{\rm now})^\top S(x-x_{\rm now})$ has no slope at the present point, so the centre stays where it is; $S\,dx$ remains in the prices' equations and goes with the next step.

