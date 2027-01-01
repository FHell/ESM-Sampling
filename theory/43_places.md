# 43. Towards the study of places and alternatives: plan and split of the work
*Begun 1 January 2027, 13:45. The user, on the study of 42 §42.8 ("which places does a climate-neutral Europe really need, and where is it free?", all sectors, fine grid, one fixed weather year): "Let's go for that. The goal is now to build towards that study of places and alternatives. Mathematically proving the sampler is also a goal, so split the work with the other session as you see fit and go ahead without getting back to me." Not refereed.*

*My reading:* (1) the study of places is the goal the work is ordered by; (2) the yes also answers the question it followed, so the security study (42 §42.4, stage 1) is prepared, to start when H112 has passed; (3) the proof is a goal of its own, not only a means. Unchanged: no runs with really different years or with sectors before H112 has passed; preemptible queues only; runs over a week are settled with the user.

## 43.1 Who does what
| | implementing session | theory session |
|---|---|---|
| now | H112, X84, synthetic3 to their ends | verdicts on them |
| sectors | S0 to S5 below: reader, centre, rounds, capacity chain, data, splitting | form of the problem (§43.3), the law of places (§43.4), predictions and rules for every rung, reading of the results |
| security study | stage 1 of 42 §42.4 as a campaign, ready to start | weights, predictions A to C, evaluation |
| proof | – (numbers from runs where a condition has to be computed) | [44](44_proof.md): one theorem for the sampler as it runs, its conditions, a referee |

## 43.2 The rungs
The example network `data/raw/carbon_management.nc` is the first rung: 91 nodes, 168 steps of 3 h, all sectors, **already solved** (capacities, dispatch, prices, and the prices of its four yearly limits are in the file; CO₂ 386 EUR/t). So the first tests have a known answer and need no data and no LP run.

| | what | passes if |
|---|---|---|
| S0 | reader: any PyPSA network file → variables with lower and upper bound, balances, stores, capacities, limits over the whole time. No carrier named in the code; whatever is left out is listed | the file's own solution is feasible and its prices satisfy the optimality conditions, both to the file's digits |
| S1 | centre at fixed capacities (the file's), then with free capacities, on the CPU | cost above the file's optimum by no more than the slack $n/\beta$ (16, Prop. 15), for two values of $\beta$; kinds within their spreads |
| S2 | rounds at fixed capacities | the exact tests of the electricity model (one round against the law on a small cut, same numbers on card and CPU); acceptance; two far starts agree |
| S3 | capacity chain, 91 nodes, 168 steps, two far starts. *After H112* | the rules of H112, per kind |
| S4 | a whole year: first about 40 nodes hourly, then the finest grid that fits on one node of 4 cards. Data built on the cluster by a versioned script | memory, time per step, arrival |
| S5 | the study: two cost tolerances, two starts each, a second weather year as a check | 42 §42.8 |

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

## 43.3 What the sector model changes in the mathematics
**(a) The law and the rounds: nothing.** Everything is a linear program whose limits are bounds on single variables. Theorem 30 holds for every polytope and every linear cost.

**(b) Coordinates: let the balances choose.** Today every node has one balance and the dump follows from it. With 24 balances per node there is no natural variable to eliminate in each. The step solve can avoid the choice:

**Lemma 164 (step solve by prices).** *Variables $v$ of one step, levels given, balances $Bv=d$, one positive weight $D_i$ per variable from its two limits ($D_i^{-1}=0$ allowed), $B\,D^{-1}B^\top$ regular. The minimum of $\tfrac12v^\top Dv-h^\top v$ on $Bv=d$ is $v=D^{-1}(h-B^\top p)$ with $(BD^{-1}B^\top)p=BD^{-1}h-d$. If $h$ carries the noise of the limits, $h=\bar h+\sum_a\sigma_aa_a\xi_a$ with $\sum_a\sigma_a^2a_aa_a^\top=D$, then $v$ is an exact draw of the Gaussian with matrix $D$ on the plane $Bv=d$.*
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
- Rule for the reader, without names: a free capacity with zero cost and no ceiling is an unlimited flow unless it is tied to another; every such case is listed. *To settle in S0:* whether the file's optimum shows the pumps of the tanks as tied or as unlimited.

## 43.4 The law of places
*Being written: shares that do not depend on how the map is cut, and what saying no costs.*
