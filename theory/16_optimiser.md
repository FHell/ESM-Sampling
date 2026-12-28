# 16. The same machinery as an optimiser

2026-12-24. The project owner: *"PyPSA with capacity optimisation is not possible at the largest sizes using sota generic solvers like Gurobi. Our work might well produce a novel custom optimizer that will enable solving PyPSA."* Exploration idea P7 of [../docs/experiments.md](../docs/experiments.md) asks the same question; this note adds what the theory says about it.

## In short
- **Yes, the pieces fit.** The closed free energy of [reviews/03](reviews/03_new_samplers.md) with free capacities is a solver for the capacity expansion: one smooth convex problem per temperature. Its answer is feasible, and its prices prove how far it is from the optimum: at most $n/\beta$ (proved below, checked on one node up to 34 560 variables).
- **As a method that is an interior-point method,** the class Gurobi's barrier belongs to. The path from warm to cold is not new.
- **New could be the linear algebra.** Every Newton step solves the same kind of system as a round of the sampler: inside each step of time, plus one chain over the year per store, capacities on top. If "steps + chains" works as a preconditioner within some 200 iterations, a Newton step at 1 000 nodes × 8 760 h costs about 100 times fewer operations than a factorisation (dispatch only; the capacities come on top), and its data fit on one large GPU. **So the question that decides the sampler (X4) also decides the optimiser**, with one addition: it has to hold at far lower temperature.
- **Update, the same day:** at the sampler's temperature and with given capacities the systems need 10 to 45 iterations up to 256 nodes, not 200, with a proved bound ([18](18_reach.md)). **With free capacities as well** (toys, [28](28_capacity_solver.md)): 11 to 16 iterations at a gap of 12 %, about 50 at 1 %, 160 at 0.1 %, if a tile's capacities and store levels are treated together. So the capacities are no longer a separate risk; the cold is.
- **"Not solvable by generic solvers" is the right wording.** A specialised one exists: PIPS-IPM++, built for this block structure and used for energy system models on supercomputers. It is the one to beat, with one machine instead of many.

## 16.1 The certificate

Program: capacities $K\ge0$ with capital cost $\kappa$, dispatch $0\le x_j\le u_j$ with cost $c$ and $Ax=b$. Each $u_j$ is either fixed or a non-negative multiple of capacities, $u=UK$. For prices $\pi$ let $r_j=\beta c_j+a_j\cdot\pi$, and let $z_j,m_j,f_j$ be the integral of $e^{-r_jx}$ over $[0,u_j]$, its mean, and its density at $u_j$.

**Proposition 15.** *Let $(K,\pi)$ be a stationary point (minimum in $K$, maximum in $\pi$) of $\ \beta\,\kappa\cdot K-\pi\cdot b-\sum_j\log z_j$. Then*
1. *$(m,K)$ is feasible, strictly inside every limit;*
2. *$\pi$ is feasible for the dual program: the rent $\frac1\beta\sum_jU_{jk}\max(-r_j,0)$ of every capacity is below its capital cost;*
3. *the gap between the two is $\frac1\beta\sum_j\gamma_j$, with $\gamma_j=1$ for every variable limited by a capacity and $0\le\gamma_j<1$ for a fixed limit. So the cost is at most $n/\beta$ above the optimum, and $\pi$ proves it.*

*Proof.* Stationary in $\pi$: $Am=b$. Stationary in $K_k$: $\beta\kappa_k=\sum_jU_{jk}f_j$, because $\partial_u\log z=f$. Now $f_j=r_j/(e^{r_ju_j}-1)$ is positive, and for $r_j<0$ it equals $|r_j|/(1-e^{-|r_j|u_j})>|r_j|$; this is (2). The bound that $\pi$ gives is $\frac1\beta\big[-\pi\cdot b+\sum_{\rm fixed}\min(r_j,0)u_j\big]$. The cost is $\frac1\beta\big[\sum_{\rm cap}f_ju_j+\sum_jr_jm_j-\pi\cdot b\big]$, by $\kappa\cdot K=\frac1\beta\sum f_ju_j$ and $\beta c\cdot m=r\cdot m-\pi\cdot b$. Integrating $(xe^{-rx})'$ gives $r_jm_j+f_ju_j=1$: the capacity variables contribute 1 each, the fixed ones $r_jm_j-\min(r_j,0)u_j=1-\frac{|r_j|u_j}{e^{|r_j|u_j}-1}$. $\square$

- *Known part:* $n$ is the parameter of the entropic barrier (Bubeck, Eldan [1412.1587](https://arxiv.org/abs/1412.1587); Chewi [2112.10947](https://arxiv.org/abs/2112.10947)), so about $\sqrt n$ Newton steps suffice in theory for fixed capacities.
- **Any prices give a bound,** solved to the end or not: with $c\ge0$, scaling $\pi$ down by the largest ratio of rent to capital cost makes them feasible. An inexact dispatch is repaired by shedding and dumping (errors in a store equation are first moved into its charging), as long as the errors are smaller than the room. So rough linear solves keep both sides rigorous.
- **Coarse prices** (reviews/04, addendum) are a relaxation, hence always a lower bound, for the linear program too. A chain of finer prices is a chain of rising bounds: warm start, coarse level of a preconditioner, and a certificate in one.

## 16.2 Check on one node
Two gas units, wind, solar, a 6-hour battery, a long store, hourly steps (`scripts/check_optimiser.py DAYS STORE_HOURS`); exact factorisation; $\beta$ from $4\cdot10^{-5}$ to 3.1 per EUR in eight steps of a factor 5. HiGHS for comparison.

| variables | optimum, MEUR | cost above it: ours at $4\cdot10^{-5}$ | at 0.005 | at 3.1 | Newton steps in all, capacities free / fixed |
|---|---|---|---|---|---|
| 2 016 (7 days) | 41.4 | 41.6 | 0.26 | 0.0005 | 98 / 70 |
| 8 640 (30 days) | 167.0 | 170 | 1.1 | 0.002 | 146 / 95 |
| 34 560 (120 days) | 705.7 | 676 | 4.4 | 0.008 | 224 / 138 |

- The two gaps add up to $n/\beta$ (four digits) with free capacities, to 0.66 to 0.91 of it with fixed ones, as the proposition says. Capacities agree with the linear program's.
- **The number of Newton steps grows, like $n^{0.25\text{ to }0.3}$.** Harmless here, not at $10^8$ variables. My step control is crude; the primal–dual methods in use need a few dozen steps, growing slowly. A real solver should take that outer method and only replace the linear algebra.
- No speed claim: 18 s against 14 s for HiGHS at the largest size. One node says nothing about a network.

## 16.3 What a real solver would cost
Operations of one Newton step, all stores included. Direct: symbolic elimination (10 §10.4) and its extrapolation (reviews/02). Local: exact factor of each step, one chain per store, and an **assumed** 200 iterations.

| | direct, dispatch only | capacities, one solve each | local |
|---|---|---|---|
| 256 nodes × 365 steps | $6\cdot10^{11}$, 3.5 GB | up to $2\cdot10^{12}$ (1 400) | $\sim4\cdot10^{10}$, 0.3 GB |
| 1 000 nodes × 8 760 | $9\cdot10^{14}$, 1 300 GB | up to $4\cdot10^{15}$ (5 500) | $\sim7\cdot10^{12}$, 30 GB |

- 300 such steps at the larger size: about $2\cdot10^{15}$ operations. That is hours on one GPU at $10^{11}$ to $10^{12}$ useful operations a second (guess). The steps are independent of each other, so they can be solved in batches.
- For scale: at 256 × 365 HiGHS takes 10 to 13 h per optimum of PyPSA's own model (H2b, H2c). *Added 28 December:* for our own program at that size it takes 1.1 to 1.9 h on 16 threads (22 years, H2), at 256 nodes × 6 h 7.2 h on 40 threads for one input and no answer for the other, and at 40 nodes hourly none in four tries of 68 to 75 h. The fair comparison is with these, not with the 10 to 13 h. Gurobi was not available to the project.
- **The capacities are a second, separate risk.** Each touches all steps, so eliminating them fills everything; for REMix models their number was found to be the main driver of the solution time. Here they would have to be iterated as well. *Done since on toys:* one iteration for levels and capacities together, 28.

**The temperature is the other difference to the sampler.** $n/\beta$ grows with the size: at $\beta=4\cdot10^{-5}$ the recorded dispatch at 40 nodes is about 0.3 billion EUR a year above its optimum, 0.1 % of the system cost of about 210. The same excess per variable at 1 000 × 8 760 would be of the order of the system cost itself. A gap of 0.1 % there needs $\beta$ larger by $10^3$ (by this extrapolation) to $2\cdot10^4$ (proven by the prices, $n/\beta$). (It also means that an ensemble of that size, meant to be *near*-optimal, needs a colder $\beta$; `docs/system/ensemble.md` §8 has the rule.) Colder means a wider range of rooms and probably more iterations.

## 16.4 What exists already
| | what | how it compares |
|---|---|---|
| **PIPS-IPM++** ([EJOR 2022](https://ideas.repec.org/a/eee/ejores/v296y2022i1p60-71.html), [2412.07731](https://arxiv.org/abs/2412.07731), [2603.03498](https://arxiv.org/abs/2603.03498)) | parallel interior-point solver for blocks of time linked by capacities and stores; more than $10^9$ nonzeros | same outer method; factorises the blocks and the linking part, on many machines |
| [its use for REMix](https://elib.dlr.de/222279/1/1-s2.0-S2352467725002759-main.pdf) (DLR, 2025) | about ten times faster than a leading generic interior-point solver | the bar for "novel" |
| BELTISTOS ([1907.05420](https://arxiv.org/abs/1907.05420)) | interior-point solver that uses the structure of storage over many periods (AC power flow, capacities given) | the store part of our idea, with exact elimination |
| PDLP and relatives on GPUs ([survey](https://arxiv.org/abs/2506.02174), [cuPDLP](https://arxiv.org/abs/2311.12180)) | no linear systems at all; good at moderate accuracy, weaker than barrier at high accuracy | cheapest to try: PyPSA's program as it is |

Read: abstracts, for the REMix study also the introduction. I found no published comparison on PyPSA.

**What would be new:** an iterative solve in which the network inside a step is exact and stores and capacities are local corrections, with an error bound per step (Prop. S of reviews/02); coarse prices as rigorous bounds; and *the near-optimal alternatives from the same solver*. Each extreme "most solar at cost at most $(1+\epsilon)$ times the optimum" is the same program with shifted capital costs, one unknown number for the shift, and needs a gap well below $\epsilon$ only, not a vertex.

**What does not help:** sampling itself. The cost is linear, so the average of many samples costs as much as one sample does on average: no gain below $n/\beta$. The optimiser is the solver inside the sampler, without the random numbers.

## 16.5 Chances and next step
My guesses: 40 % that a solver of this kind reaches a proven 0.1 % at sizes where generic solvers fail, on one GPU node; 20 % that it clearly beats PIPS-IPM++ there. Against it: iterations that grow with the cold, or with the number of capacities. For it: a near-optimal answer is enough here, which is where iterative methods are strong.

The test is **X10** in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md). It needs X4 and the solver of X8, no new model. Before building anything, a first-order solver on the 256-node program is the cheap comparison: the installed HiGHS (1.15.1) accepts `solver = pdlp`; not run.
