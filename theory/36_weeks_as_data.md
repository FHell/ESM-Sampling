# 36. The weeks as data: the plan is a posterior
*30 December 2026, 14:06. Fixed weather. Proofs are short and not refereed. Measured on recorded runs with `check_weeks.jl` and `check_cut_curvature.jl`; nothing of it is built.*

**Correction, a few minutes later the same day.** The first version said that sampling the stored energies at the cuts together with the capacities leaves today's law of the capacities unchanged. That holds at one temperature. *Our ensemble has two* (docs/system/ensemble.md §3): $\rho(\kappa)\propto e^{-\beta_kK\kappa}Z(\kappa)^r$, $Z=\int\prod_wZ_w\,ds$, $r=\beta_k/\beta_v$ some $3\cdot10^{-4}$. Sampled at the temperature of the capacities, $s$ gives $\int\prod_wZ_w^r\,ds$ instead: the same in the quadratic approximation, another law beyond it, and every energy at a cut brings a slack of its own of about $1/\beta_k$, as much as a capacity. (Here stood that this is several times the slack of the capacities. *Wrong,* 14:18: a store cannot waste more than its content is worth, §36.6.) **So $s$ must be at the temperature of the dispatch, and there it is $1/\sqrt r\approx60$ times stiffer and simply follows $\kappa$: it has to be solved for, not sampled.** What stays true and what follows is in §36.5; X68 is withdrawn in its first form, before any run.

**The idea in one line (first version).** Make the stored energy at the ends of the weeks part of the plan, like the capacities. Then all weeks are independent, exactly, and the near-optimal law of plans is a Bayesian posterior: the capital cost is the prior, every week is one observation.

## 36.1 What holds exactly
Year cut at fixed dates into blocks $w=1..B$; $\kappa$ capacities, $s_w$ stored energies at the cuts, $x_w$ dispatch inside block $w$. The ensemble is flat with weight $e^{-\beta\,\mathrm{cost}}$ on the feasible set.

**Prop. 127 (independence).** With $Z_w(\kappa,s_w,s_{w+1})=\int e^{-\beta q\cdot x_w}\,1[x_w\text{ feasible given }\kappa,s_w,s_{w+1}]\,dx_w$,
$$\pi(\kappa,s)\ \propto\ e^{-\beta K\kappa}\ \prod_w Z_w(\kappa,s_w,s_{w+1}),$$
and given $(\kappa,s)$ the $x_w$ are independent. *Proof:* every constraint but the balance of the stores holds within one time step, and the balance links neighbours only through the stored energy between them; with that fixed the feasible set is a product. $\square$ *Needs* no ramp limits and no limit over the whole year. *At one temperature* summing over $s$ gives the law of the capacities; for our two see the correction above. The independence given $(\kappa,s)$ holds in any case.

**Prop. 128 (one function for all weeks and all years).** $Z_w=Z(b_w)$, where $b_w$ is the right-hand side (available power $a_t\kappa$, demand, inflow, $s_w,s_{w+1}$) and $Z$ does not depend on the week, if the efficiencies do not and all blocks are equally long. (*Added after [review 23](reviews/23_held_forces_pieces.md):* and if the costs of the units are the same in all weeks.) For the form with burning $\log Z$ is concave (Prékopa); for the form without, which is the one sampled, it has a convex kink where a store changes from charging to discharging while the dump has a price, and the bound below can fail there by the size of that price. So every week computed once bounds every other, at any capacity and in any weather year: $\log Z(b')\le\log Z(b)+\nabla\log Z(b)\cdot(b'-b)$, with the expected prices as gradient. $\square$ (For the least cost instead of $\log Z$ this is the sharing of Benders cuts, known.)

**Prop. 129 (who pays, in the ensemble).** With $\rho_{iw}=E[\partial_{\kappa_i}\log Z_w\mid\kappa]/\beta_v$, the rent of $i$ in week $w$, **the limit on the level at its end included** (left out until [review 23](reviews/23_held_forces_pieces.md); the sampler's price sums have it): $K_iE\kappa_i=\sum_wE[\kappa_i\rho_{iw}]+1/\beta_k-(\text{term at the upper bound})$. *Proof:* $\int\partial_i(\kappa_i\pi)$. $\square$ So the capital cost is shared out over the weeks but for the slack $1/\beta_k$ (32 §32.4 (1), (5)).

**Prop. 130 (what a week does).** Give week $w$ the exponent $\eta$. Then $\partial_\eta E f=r\,\mathrm{Cov}(f,E[\log Z_w\mid\kappa])$ at $\eta=1$. $\square$ $\log Z_w$ along a run is the sum of the week's own force times the steps, **plus the price of stored energy at its two ends times the change of the levels there** (*corrected after [review 23](reviews/23_held_forces_pieces.md)*: without the second part the example $\log Z_1=-\frac\beta2(\kappa+s-1)^2$, $\log Z_2=-\frac\beta2s^2$ gives week 1 twice its share and week 2 nothing; whole years that close their own balance have no such part). So the influence of every week on every result comes from one run without a new one. For two weeks that share a rent see 32 §32.4 (4): derivatives do not replace leaving a week out.

## 36.2 What the recorded runs show
**One week pays for the gas.** Number of weeks (of 52) that earn 80 % of the rent of a kind:

| | gas | onshore | offshore | solar | batteries | hydrogen |
|---|---|---|---|---|---|---|
| 256 nodes daily (two states) | **1, 2** | 27 | 28–29 | 35–36 | 35–36 | 36–37 |
| 40 nodes hourly | **1** | 30 | 30 | 35 | 34 | 36 |
| 1 730 nodes daily | **1** | 27 | 29 | 36 | 36 | 37 |

**The stiff direction is an event, the same one at every size.** The recorded force, in widths, has one direction of largest second moment. Its change from step to step comes from:

| | frequency | gas in it | week 4 | squared velocity along it |
|---|---|---|---|---|
| 40 nodes hourly (H108) | 10.9 | 94 % | **100 %** | 1.06 |
| 256 nodes daily (H86) | 21.6 | 94 % | **99 %** (two days, 23 and 24 January: 97 %) | 1.14 |
| 1 730 nodes daily (H107) | 72.9 | 98 % | **98 %** | 7.65 |

In H107 (and H102) this direction is integrated beyond stability ($\varepsilon\omega=10.9$ before its treatment; found by the implementing session, repair H113). *Corrected after H113:* the frequency 72.9 was inflated by the unstable motion itself, 34 after the repair; and there is no second stiff direction (I had read one, 17.7, out of the same steps it was learned from; tested on the other run it is not there).

**The year waits for one week.** After how many Newton steps the part of a week stays within 0.01 widths of its end:

| | ways | Newton steps of the year | median week | hardest week | mean over weeks |
|---|---|---|---|---|---|
| 256 nodes daily | 16 | 7 to 13 | 1 | 4 to 12 | 1.1–1.4 |
| 40 nodes hourly | 7 | 8 to 19 | 1 | 1 to 11 | 1.0–1.2 |
| 1 730 nodes daily | 5 | 9 to 30 | 1 | 5 to 23 | 1.2–1.6 |

*Limit:* counted in the year solved as a whole, where the first step still couples all weeks. With the cut each block starts on its own; that count is not measured (X68 (c)).

This is the fact of 34 §34.9. There the hard days got steps of their own and it failed: with everything else held, a scarce day had to make do with the energy its stores happened to have. Here that energy is a coordinate of the state and moves by its own force, so the same situation is a legitimate state of the law and not an error.

**The price of the cut** is small. Variance of the capacities with the energies at the cuts held, over free (40 nodes daily, curvature at the centre):

| | onshore | solar | offshore | gas | battery | hydrogen |
|---|---|---|---|---|---|---|
| sums, 12 blocks | 0.93 | 0.94 | 1.00 | 0.92 | 0.97 | 0.85 |
| sums, 26 | 0.80 | 0.80 | 1.00 | 0.70 | 0.44 | 0.49 |
| sums, 52 | 0.70 | 0.71 | 1.00 | 0.59 | 0.37 | 0.40 |
| single, median, 12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.86 |
| single, median, 52 | 1.00 | 0.99 | 1.00 | 1.00 | 0.31 | 0.40 |
| *256 nodes daily:* sums, 52 | 0.73 | 0.74 | 1.00 | 0.74 | 0.31 | 0.53 |
| single, median, 52 | 1.00 | 1.00 | 1.00 | 1.00 | 0.24 | 0.51 |
| *40 nodes hourly:* sums, 52 | 0.81 | 0.81 | 1.00 | 0.48 | 0.38 | 0.54 |
| single, median, 52 (4 to 10 of a kind) | 1.00 | 1.00 | 1.00 | 1.00 | 0.08 | 0.52 |

It matters for law B only (§36.6). Hourly steps change little; single batteries are held more tightly (0.06 to 0.76).

**Refuted: computing only a few weeks anew.** With the old part of the others kept as it is, the ten most changed weeks anew (chosen beforehand) still leave 0.43–0.52 widths root mean square and up to 15 for single capacities after one step at 256 nodes daily (0.28 and 6 at 1 730 daily, 0.11 and 0.7 at 40 hourly); the swing in common is gone (10–12 to 1.1–1.5). So the easy weeks change too, smoothly: they need their one step, not none. Whether a *linear* forecast of them suffices is open; only then would the cost of a step not grow with the number of weeks, as in [Baker et al. 2019](https://arxiv.org/abs/1706.05439).

## 36.3 What follows for the sampler, if it holds up
1. **One chain on any number of cards.** Blocks exchange only $\kappa$, $s$ and their forces. Memory per card falls with the number of blocks (72.7 of 75 GB today).
2. **Every block goes its own way to its centre**, in as many Newton steps as it needs: from the table 1.0 to 1.4 (52 blocks) to about 2 (12 blocks: one of them needs all steps) full steps in place of 7 to 15. *Estimate, not measured.*
3. **Small steps for the event only.** The stiff force comes from one block, which costs $1/B$ of a year: it can be integrated with several inner steps while the rest takes one. The step length of the whole is then set by the rest. (Multiple time steps are known; that here the stiff part is also the small part is the point.)
4. **Weather years are more observations**, on more cards, with the same function (Prop. 128). Weather stays parked; this is only noted.
5. No unit type is named; what decides is which block is hard.

## 36.4 What can go wrong
- The energies at the cuts are new slow variables: at most 178 per cut at 40 nodes (hydro stores counted twice), some 3 500 and more on the full grid. The seasonal swing couples them over the year like a chain of springs. A metric that is tridiagonal in time per store should take that out; not checked.
- $s$ lies between 0 and the store's own capacity: a coordinate $s=E\,\sigma(y)$ brings $\log E$ per cut into the density.
- The curvature table is from the smallest system at daily steps. A scarce week with held stores is harder to solve than one with free ones.
- The cuts must be fixed dates. Choosing them by the state would change the law. A pilot run may choose them, away from the scarce spell.

## 36.5 What stays, and the form to try
**Tried and dropped, see §36.12.**

**In the right picture** the plan has a (tempered) posterior given a *time series*: capacities are the parameters, the stored energy is the hidden state, each week is an observation that depends on the state at its two ends. Nobody samples the hidden state of such a model at the temperature of the parameters; it is eliminated, week by week.

**Why this is the hierarchy the project looked for.** Block moves became dense because the *outside* of a block was eliminated, and the outside is everything. Here the *inside* of each week is eliminated, which is sparse, and what is dense lives only on the interface: the energies at one cut, coupled to those of the next. A week can be cut into days in the same way.

**The solver.** At given $\kappa$ the centre is the maximum over $s$ of $\Phi(s)=\sum_w\Phi_w(\kappa,s_w,s_{w+1})$, $\Phi_w$ the centre value of a week, concave. (1) Every week goes to its own centre, in as many steps as it needs. (2) One Newton step in $s$: gradient = difference of the prices of stored energy on both sides of each cut, matrix = block tridiagonal, one dense block per cut. Repeat (1), (2). The centre, the forces and the law are today's; nothing of the ensemble changes. **Even without (1) as a separate loop** the same cut splits every *linear* solve over several cards, exactly.
**What decides:** the number of outer steps. With 3 of them and 1.0 to 1.4 steps a week each time, the year costs about 4 full Newton steps, or 7 if the outer step itself costs as much as a full one, in place of 9 to 30 (1 730 nodes daily). With 8 there is no gain but the parallel one. The first attempt of this kind (34 §34.9: hard days on their own, then a full step) needed *more* full steps on an easy way, 7 to 25. The difference here is that the outer step is Newton's on the reduced function and not on the whole year from a point where one part is finished and the rest is not; whether that is enough is open.
**What falls away:** the price of the cut (§36.2, last table) no longer matters, as $s$ follows; small steps for the event alone (§36.3, 3) are not possible in this simple form.

## 36.6 Another law on purpose: the plan includes the seasonal storage schedule
**Tried and dropped, see §36.12.**

*14:18. The owner: "Changing the law is not entirely out of scope though. If the law is a reasonable model for questions we want to ask of the energy system it is useful. The law is not a physical model after all."*

**Law B.** Plan = capacities $\kappa$ and the filling share $\sigma_w\in(0,1)$ of every store at $B$ fixed dates:
$$\rho_B(\kappa,\sigma)\ \propto\ e^{-\beta_kK\kappa}\prod_wZ_w(\kappa,E\sigma_w,E\sigma_{w+1})^r .$$
Within a week the dispatch is as today. Law A is today's. Both go to the same optimum when they get cold.

**What it says about the energy system.** Law A: capacities near the optimum, storage run with perfect foresight of the whole year. Law B: capacities *and* seasonal storage near the optimum; foresight is perfect only within a week, over the season it is used imperfectly. *In favour:* (1) the cost-flat valleys of the seasonal storage are explored, which law A shows only at the cold dispatch temperature (the second goal of 2026-11-28); (2) in law A every store is full before the scarce week because the model knows it is coming, which makes rare events look cheap; (3) the capital cost is shared out over the weeks as in Prop. 129, and here the weeks are independent given the plan, so $\log Z_w$ is a number of each week alone. *Against:* it is no model of uncertainty, since a plan still counts by its result in this one year; it depends on the number and the dates of the cuts, which have to be stated; it is not comparable number by number with runs under law A.

**The measure must be in shares.** Flat in MWh, every cut would bring a factor $E$, not weakened by $r$: with 12 cuts the slack of a store capacity would be about 13 times that of the others. Flat in $\sigma$ there is no such factor.

**How much slack it adds** (capacities of the last 300 steps of H107 and H108; a store loses at most half its content times a price difference, and at most about $1/\beta_k$):

| per cut, bn EUR | all capacities | batteries, 50 / 200 EUR/MWh | hydrogen | hydro (222 stores), at most |
|---|---|---|---|---|
| 1 730 nodes daily | 5.5 | 0.004 / 0.015 | 0.016 / 0.065 | 0.14 |
| 40 nodes hourly | 5.5 | 0.010 / 0.042 | 0.016 / 0.064 | not estimated |

With 12 cuts batteries and hydrogen add at most 0.2 to 1.0 bn. Hydro is the larger part, by a crude bound.

**What it gives the sampler:** all of §36.3 again, exactly: weeks on separate cards, each with its own number of steps, small steps for the scarce week alone.
**Difficulties:** the levels of neighbouring cuts bound each other (a reservoir fills only by its inflow; a hydrogen store of 168 h needs a week to fill), so a step may leave the possible set; the seasonal mode of large reservoirs may be slow.

## 36.7 The temperature belongs to the stage of the decision
*14:19. The owner: "I do think we need two temperatures in some sense, in the sense that they arise from the idea that capacities optimize the expected cost over weather years." Theory only; weather stays parked.*

**One temperature does not survive the average.** Near-optimal in the expected cost over $N$ years at one temperature means $e^{-\beta[K\kappa+\frac1N\sum_xC_x(v_x)]}$. The dispatch of year $x$ then has the coldness $\beta/N$: the more years, the worse every single one is run, without limit. So the dispatch needs a temperature of its own, $\beta_v$, that does not depend on $N$, and the capacities see its free energy averaged over the years, $e^{-\beta_k[K\kappa+\frac1N\sum_xF_x(\kappa)]}$, i.e. $\prod_xZ_x^{r/N}$: law A (docs/system/ensemble.md §3). *Rule:* what is decided before the weather is known has the temperature of the capacities; what is decided after it has the cold one of the dispatch, in each year.

**What this says about the stored energy at the cuts.** Three consistent readings:

| | stored energy at the cuts | temperature | law |
|---|---|---|---|
| after the weather, perfect foresight | one path per year | dispatch | A; solved for (§36.5) |
| before the weather | one schedule for all years | capacities | B with $\frac1N\sum_x$ over the years; a rule curve that every year has to meet |
| step by step, next week unknown | a rule: value of stored energy as a function of the level | nested, one average per week | multistage; no foresight; needs a value function in some 3 500 levels |

**Law B with a path of its own for every year is not among them, and it fails:** each path would enter with the weight $r/N$, its slack in its own year grows like $N/\beta_k$, and with many years the stores are run at random. For one year ($N=1$, all that is built) this does not show. *So law B is only of use as the second row,* and there the weeks bring a further gain: given $(\kappa,\sigma)$ the average over years splits into one average per calendar week, and only the weather of each week by itself counts. Its price is rigidity: every year has to meet the same levels, which makes storage worth too little.

**Consequence.** The form that fits the ensemble as it is meant is law A with the energies solved for, X68. X69 stays as a measurement of how far the two laws are apart in one year; it no longer decides on the use of law B.

## 36.8 Cuts in space
*14:31. The owner: "Could boundary variables work for spatial structure, too?" Counted with `check_space_cuts.jl`; nothing built.*

**Yes, and exactly in the same sense.** Given the capacities, two regions touch only through the lines between them. With the voltage angles at both ends of these lines held (for a controllable link: its flow), the flows across are known and the regions are independent. That is at most two numbers per cut line and time step. Capacities do not stand in the way: a capacity ties all hours together, but at one place, so a cut in space never goes through one. By §36.7 these numbers belong to the dispatch: solved for, not sampled.

**The cuts are small.** Lines hit (parallel ones counted once; halves by the second eigenvector, so an upper bound for the best cut):

| nodes | lines | stores | largest cut, 2 regions | largest cut on the way to 16 | all cuts, 16 regions |
|---|---|---|---|---|---|
| 40 | 83 | 129 | 8 | 8 (8 regions) | 34 (8 regions) |
| 256 | 484 | 631 | 10 | 10 | 82 |
| 1 730 | 2 553 | 3 664 | 13 | 17 | 125 |

**Which cut first?** A cut in time costs one number per store, 3 664; a cut in space 13 to 26 per hour. They are equal for blocks of 140 to 280 hours. So: *first weeks, then regions within a week*, where both interfaces have some thousand numbers, which is a dense matrix a card handles easily. Shorter blocks should be cut in space rather than in time. 52 weeks times 16 regions are 832 blocks of about 108 nodes and 168 hours.

**Where the hard event sits.** The stiff gas direction of the full grid (H113) has the same sign at all 1 721 units: the system as a whole is short. Half of it is in 69 units, 80 % in 200; three of the 16 regions hold 57 %, eight hold 95 %, five nothing. So the event is sharp in time (one week of 52) and broad in space (about half of the regions): most of the gain of blocks with steps of their own comes from time, space adds perhaps a factor of 2 there. *Not measured:* Newton steps by region.

**What may go wrong.** Between regions without congestion prices are equal and the coupling is stiff: with angles held each region pretends to be on its own, and the outer steps have to undo it. Where a cut line is at its limit the flow is known and the regions are nearly independent. Whether the outer steps stay few is the same question as in time (X68) and probably harder. The present solver already uses 16 to 64 zones, but as an approximation inside the linear solves.

**Order of work:** only if the cut in time passes X68 (b).

## 36.9 Boundary variables and multilevel Monte Carlo
*14:48. The owner: "Can we relate the boundary variables approach to a generalized multi level monte Carlo? Or is it conceptually different?" Theory only.*

**Different in principle.** Multilevel Monte Carlo (Giles, Acta Numerica 2015, [talk](https://people.maths.ox.ac.uk/~gilesm/talks/ICM_18.pdf); several directions at once: [multi-index, Haji-Ali, Nobile, Tempone](https://arxiv.org/abs/1405.3757)) writes $E f_L=E f_0+\sum_lE[f_l-f_{l-1}]$: a chain of *approximations of the whole*, and the differences are cheap because they vary little. Boundary variables split *one* model into *parts*, exactly, by conditional independence; there is no coarse model and no difference.

**Where they meet already:** multilevel integration in lattice field theory. Thick time slices with the fields on their boundaries held are independent, each is averaged by itself, and an outer average runs over the boundaries (Lüscher and Weisz, *Locality and exponential error reduction in numerical lattice gauge theory*, JHEP 09 (2001) 010; with fermions [Cè, Giusti, Schaefer 2016](https://arxiv.org/abs/1601.04587)). Its large gain there comes from *products* over slices. Our force is a *sum* over weeks, so that gain does not carry over. Two other things do.

**(1) Effort by week.** With the energies at the cuts given, $F=\sum_wF_w$ with independent errors. $n_w$ rounds in week $w$ at cost $c_w$ give the variance $\sum_w\sigma_w^2/n_w$; best is $n_w\propto\sigma_w/\sqrt{c_w}$, the rule of multilevel Monte Carlo with weeks for levels. Against equal effort (equal $c_w$) the gain is $B\sum\sigma_w^2/(\sum\sigma_w)^2$. If one week of 52 made 98 % of the variance, as it does of the *change* of the force along the gas direction, this would be 13. Whether the *noise* of the rounds is shared out like that is not measured. The energies at the cuts fluctuate a little as well (dispatch temperature); this needs an outer average or stays in the held correction.

**(2) Levels by week.** $F=\sum_w\bigl[F_w^{\text{coarse}}+(F_w^{\text{fine}}-F_w^{\text{coarse}})\bigr]$, coarse = 3 h steps or fewer nodes. The difference is measured now and then and held, as the correction of the rounds is today (34 §34.3); for each week by itself, with a rate of its own: calm weeks seldom, the scarce one always. That is a multi-index scheme whose indices are resolution in time, resolution in space *and the block*; the blocks make it possible to choose the level locally. It would repair what failed in §36.2 (old forces of the easy weeks kept): the coarse model carries the smooth change. *Not checked:* how small the differences are. A daily model cannot see batteries.

**Applied to the force, not to the results.** Multilevel schemes for whole chains need coupled chains with different targets. A force made of coarse part and held difference needs none, and the theory of the held correction covers it.

**What is known.** Weekly blocks linked by storage levels: Benders methods, [Jacobson et al. 2023](https://arxiv.org/abs/2302.10037), [Sasanpour et al. 2025](https://arxiv.org/abs/2508.10789). Conditioning on boundary states in time series: blocked particle Gibbs. Control variates for large data: above. Eliminating time blocks in a Newton step: standard in optimal control (block tridiagonal systems). *Not found in a short search:* reading a planning model as a tempered posterior with the weeks as data, and the observation that the stiff direction of the design space is a single event.

## 36.10 A year with steps of different length
*30 December 2026, 16:08; measured in X70 (40 nodes hourly, H108's recorded capacities). Derived, not reviewed.*

**The mixed year.** A few weeks keep hourly steps, elsewhere $|B|$ hours form one step: means of demand and availability, and every limit of the long step counts $|B|$ times. It is the same model with other snapshot weightings.

**Prop. 131.** (a) Averaging the flows over the long steps and keeping the level at their beginnings maps every feasible dispatch of the hourly year to a feasible one of the mixed year that costs no more. So the least cost of the mixed year is a lower bound. (b) Without limits on levels, the value at the centre $\Phi(\kappa)=\min_x\beta\,c^\top x-\sum\log u$ obeys
$$\Phi-\Phi_{\rm mixed}\ \ge\ J=\sum_a\sum_B\sum_{t\in B}\bigl(\log\bar u_{a,B}-\log u_{a,t}\bigr)\ \ge0,\qquad J\approx\tfrac12\sum\bigl(u_{a,t}/\bar u_{a,B}-1\bigr)^2,$$
with the distances $u$ of the hourly centre. Limits on levels add terms of either sign.
*Proof.* (a) All limits are linear in $x$ and the data, charging losses are concave and enter as several linear limits, costs are linear or convex. (b) Insert the averaged hourly centre into the mixed problem; Jensen for the logarithm. $\square$
*That averaging gives a lower bound is [known](https://arxiv.org/abs/2510.09357), by the same inequality.*

**What it says.** The difference of the two *forces* is the gradient of $\Phi-\Phi_{\rm mixed}$ in $\kappa$. It is large only where a distance varies within a long step by as much as its own size, that is where a limit is met in some hours of the step and not in others, and it moves only if that changes with the capacities. This is the scarce week, and little else.

**Measured** (six recorded steps; error in widths, root mean square over 217 capacities / largest along the sum of a kind; pairs 20 steps apart; the hourly force itself changes by 1.3 to 2.4 / 22):

| elsewhere | no week hourly | 3 weeks, chosen at the last measurement | 5 weeks | 1 week, chosen from all measurements so far | share of the steps with 5 weeks |
|---|---|---|---|---|---|
| 2 h | 0.11 / 0.4 | 0.035 / 0.34 | **0.024 / 0.13** | 0.029 / 0.18 | 0.55 |
| 3 h | 1.72 / 20 | 0.058 / 0.26 | 0.051 / 0.26 | 0.064 / 0.27 | 0.40 |
| 4 h | 1.79 / 21 | **0.077 / 0.24** | **0.073 / 0.23** | 0.086 / 0.32 | 0.32 |
| 6 h | 1.87 / 22 | 0.17 / 0.61 | 0.15 / 0.56 | 0.19 / 0.59 | 0.25 |
| 24 h | 2.01 / 23 | 2.0 / 23 | 0.41 / 2.1 | – | 0.13 |

- **The week must be remembered.** At step 1 400 week 4 was only third in the list and at 1 420 it was everything. With one or two weeks chosen at the last measurement the error is 1.7; with one chosen from all measurements 0.06. *(This way of choosing was tried after the numbers were seen.)*
- **The difference does not wander.** Its change after 5, 20, 40 and 80 steps is 0.05, 0.06, 0.06, 0.06 (3 h, 3 weeks). It is a constant with some noise around it, so it can be measured seldom, late, or averaged over measurements.
- *Without any correction* the mixed year is off by 0.12 (3 h, 3 weeks) and 0.16 (4 h), mostly in the batteries, about one width along their sum. It is a good model by itself; the 3-hour year alone is not: 0.15 at most steps, 1.75 where gas is short.

**In the sampler.** $F(\kappa_n)=F_{\rm mixed}(\kappa_n)+\hat d(\kappa_n)+\bigl[F_{\rm rounds,\,hourly}-F_{\rm mixed}-\hat d\,\bigr](\kappa_m)$, $m$ the last step with rounds: the held correction of 34 §34.3 with the centre of the mixed year in place of the hourly one. No new kind of error, the law stays that of the hourly year. *Estimate for the full grid* (H109: 656 s a step with rounds, 70 without; time in proportion to the steps, not measured): 27 s without rounds, so 58 s a step at $M=20$ in place of 99, 40 s at $M=50$. As the difference does not wander, the hourly rounds could also run on a second card at their own pace while the chain goes on: 27 s.
*Open:* memory (72.7 GB are in use; the factors of a second system do not fit beside them on one card); other weeks may become scarce elsewhere in the capacities, which the next measurement shows only afterwards; one system, one year, one run.

**For studies with PyPSA** this is a recipe of its own: run coarse, let the force say which weeks need hours, and get the error in every capacity with it. Critical periods at hourly steps are [known](https://hal.archives-ouvertes.fr/hal-03100309), chosen by hand there; so are [flexible steps](https://research.tudelft.nl/en/publications/fully-flexible-temporal-resolution-for-energy-system-optimization/). *Not found in a short search:* the choice by the force, and the held difference.

**Noise of the rounds by weeks:** no gain worth having (X70 (a), 256 nodes daily: a quarter of the rounds at best). It comes from the whole year, except along the stiff direction, where one day of week 4 makes 87 %.

## 36.11 One block for the scarce hours
*30 December 2026, 16:36. Observed on two rounds of the full grid at hourly steps (H112, big's start and its step 41; the eight slowest directions of the solver, `campaigns/H112/slow41.jl`). The remedy was measured the same day (X72): it works, see the end.*

**What makes the round slow.** The first round at step 41 takes 386 iterations, at step 0 it takes 96.

| | step 41 | step 0 |
|---|---|---|
| slow values below 0.03 / 0.1 / 0.3 | 17 / 31 / 55 | 3 / 6 / 13 |
| where the eight slowest sit | all in hours 534 to 593, the scarce January week | spread over the year |
| what they are | stores passing energy to each other, sum over the stores 1 % of the amounts moved | – |
| stores holding 90 / 99 % of them | 31 / 116 of 3 664, in different blocks and parts of the grid | – |

In scarce hours any change of the *sum* of the stores is dear, because every unit runs near its limit. A store alone therefore looks stiff, and its step in the solver is small. A swap between two stores leaves the sum alone and is cheap, but the solver sees it only if both stand in one block. More labels for parts of the grid do not help (386, 371, 316 iterations with 2, 4, 8 per block): a label moves a group *together*, the slow directions move stores *against* each other.

**The remedy.** Let $R$ pick the unknowns of a set $J$ of stores in a window $W$ of hours. Add their exact inverse to the preconditioner $P$: $P'=P+R^\top(RSR^\top)^{-1}R$.

**Prop. 132.** Let $\mu_1\le\mu_2\le\dots$ be the eigenvalues of $PS$, and let every combination of the first $m$ eigenvectors have at least the share $c^2$ of its energy ($S$-norm) in its projection on the window. Then no eigenvalue falls, the largest rises by at most 1, and
$$\mu_1(P'S)\ \ge\ \frac{c^2\,\mu_{m+1}}{1+c^2+\mu_{m+1}} .$$
*Proof.* With $A=S^{1/2}PS^{1/2}$ the new operator is $A+\Pi$, $\Pi$ the orthogonal projector on the range of $S^{1/2}R^\top$; the first two claims are Weyl's. Let $x=u+v$, $|x|=1$, $u$ in the span of the first $m$ eigenvectors of $A$ and $v$ orthogonal to it. Then $x^\top(A+\Pi)x\ge\mu|v|^2+(c|u|-|v|)_+^2$ with $\mu=\mu_{m+1}$. If $|v|\ge c|u|$ this is at least $\mu c^2/(1+c^2)$. Otherwise it is a form in $(|u|,|v|)$ with the matrix $\begin{pmatrix}c^2&-c\\-c&1+\mu\end{pmatrix}$, whose smaller eigenvalue is at least determinant over trace. $\square$

So the slow directions of the window are gone at once, and what remains is the next slow one of the *rest of the year*. For that to help, the window must hold nearly all of the slow ones; the eight seen it does. Of the other 47 below 0.3 nothing was known when this was written; the measurement below says that they sit there too, or do not matter.

*Toy* (`check_window_block.py`: 24 stores, 120 hours, ten of them scarce): 64 iterations without scarce hours, 110 with them, 75 with the block; more labels change nothing (110). The bound gives 0.024, the value is 0.050.

**Finding window and stores without naming either.** The solver has the energy of every store alone, in every hour. Take the rise over the store's own median of the year, on a logarithmic scale (`check_slow_window.jl`):

| | step 41 | step 0 |
|---|---|---|
| 72 hours with the largest mean rise: begin, rise | hour 524, 1.85 | hour 8 150, 0.74 |
| next window apart from it | 0.65 | 0.68 |
| share of the eight slowest directions in it | **1.00, each** | 0.00 to 0.04 |

At step 41 the window stands out and holds everything; at step 0 none stands out and none is needed. The rule: *build the block if the best window rises at least twice as much as the next one.* Other averages (median, share of stores with a tenfold rise) find the same window. For the stores, the largest rise within the window: the first 400 hold 90 %, the first 800 hold 99 %. *(Rule and measure were chosen on these two rounds, so they fit them by construction.)* No kind of unit is named; that nearly all of these stores are batteries is a result.

**Cost** (counted, not measured), 72 hours:

| stores | energies among them | factor | memory, double precision |
|---|---|---|---|
| 400 | as many grid solves as 3 iterations | 1e10 operations | 0.2 GB |
| 800 | 7 iterations | 9e10 | 0.7 GB |
| 1 720 | 14 iterations | 9e11 | 3.4 GB |

Once a round, against 290 iterations more than at step 0.

**Measured** (X72, `campaigns/H112/window41.jl`, job 4215194; first three rounds from one centre each):

| stores in the block | iterations at step 41 | seconds a round | building |
|---|---|---|---|
| none | 386, 430, 453 | 20.2, 21.9, 23.1 | – |
| 400 | 182, 171, 187 | 12.3, 11.8, 12.7 | 0.18 s |
| **800** | **98, 116, 122** | **8.9, 9.7, 10.2** | 0.26 s |
| 1 720 | 92, 101, 97 | 9.4, 9.8, 9.9 | 0.71 s |
| *step 0: none / 800 built all the same* | 96, 93 / 95, 93 | 8.5, 8.4 / 8.8, 8.7 | 0.26 s |

A scarce week now costs the solver little more than an ordinary state (8.9 to 10.2 s against 8.4). Of the 9 s a round 4.6 are the set-up of the solver, so further gains lie there. The ways to the centre take about 5 iterations for each system and need no block.

**Several scarce weeks.** "Twice as much as the next window" fails if two weeks are equally scarce: neither gets a block. One block alone would not do either. *Toy* with two scarce times: 117 iterations without a block, 132 with one, 73 with one for each. The proposition covers this: $S$ couples only neighbouring hours, so windows with at least one hour between them are orthogonal in energy, the projectors add up to one projector, and the largest eigenvalue still rises by at most 1 (by at most 2 if windows touch).
*Better rule:* build a block for **every window whose mean rise is at least 1** (the stores' own energies 2.7 times their medians of the year), the best first, without overlap, as many as fit. At step 41 (1.85, next 0.65) and step 0 (0.74) this decides as before. The threshold is set low on purpose: a block too many costs about 0.2 s, a missing one 11 s a round. *Built (850cd7b), at most 4 windows:* step 41 as before; with the threshold forced down to four windows the first round again takes 98 iterations, in 9.6 s. At 40 nodes hourly the forces with and without differ by 0.003 widths and nothing is saved. No real state with two scarce weeks has been met yet.

*Known:* overlapping blocks added up are Schwarz's method; a coarse space from slow eigenvectors is standard (GenEO, deflation). Here the slow ones are many but close together in time, so a block is cheaper than their vectors: it needs no eigenvectors and stays right when the state moves within the window.

## 36.12 What the prototype says: the weeks are not worth it as a method
*30 December 2026, 18:02. X68 and X69, built and run by a subagent (`theory/prototype_weeks/`, all tables in its README); I read the code and computed the main numbers of X69 again from the saved chains, with the same results. CPU only, 40 nodes daily and hourly, 256 daily.*

**The centre of the year from the centres of the weeks (law A, §36.5): right, but dearer.** Work in Newton steps of a year, one full step for every outer step included, mean over the ways that arrived, 40 recorded steps (20 at 40 nodes hourly, 20 at 256 daily); today's way 9.4, or 5.9 ended early as in 34 §34.12:

| | 12 blocks | 52 blocks |
|---|---|---|
| as X68 has it | 1.64 times today's, 37 of 40 arrive | 1.97, 34 |
| full step first, blocks only near their centres (tried after the first numbers) | 1.07, 33 | 1.33, 32 |
| ended early, today's way too (tried after) | 1.04, 40 | 1.83, 39 |

The bar was one half. The blocks alone, without the outer steps, already take more than today's whole way (11.6 against 9.4).
*Why:* I had counted on few outer steps and on most weeks being done at once. The outer steps are few (3.9 with 12 blocks), but after each of them all blocks have to find their centre again, with 3 steps of a year in the mean, and Newton's method on the whole year does the same work without fixing the levels in between. What makes a way long is not one bad week that could be left to itself: easy ways miss the bar as clearly as hard ones.

**Law B, the stored energy at the cuts sampled (§36.6): a law of its own, and no faster** (40 nodes daily, 2 runs of 3 000 steps each):

| | 12 cuts against law A | bar |
|---|---|---|
| cost above the optimum | 15.0 ± 0.6 % larger (6.03 against 5.24 bn EUR a year) | 25 %: met |
| sums of the kinds, in spreads of A | onshore wind +0.56 ± 0.08, H2 −0.29 ± 0.08, the rest within 0.27 | 0.5: missed, within the error |
| 90 % time of the capacities | 1.05 times | 1.5: met |
| slowest seasonal sum (hydro) | 5.8 times | 3: missed |
| Newton steps | 0.77 times | a third: missed |

The seasonal curve of hydro is flatter (3.3 to 19.7 TWh under A, 6.8 to 17.4 with 12 cuts). With 52 cuts the two runs disagree on gas by 3.2 GW, ten times their errors: not mixed, no statement on that law.
*Limits:* one step size, no test against a known law, both 12-cut runs start near the best shares, hydro has only 11 of its times in a run.

**Decision.** The weekly solver and law B are dropped as ways to a faster sampler. What stays of this chapter: the price of a cut and what a week earns (§36.2, §36.3), the year with steps of different length (§36.10, X71), the block for scarce hours (§36.11, in use), and law B as a *model* of limited foresight (37 §37.1, parked): there its extra cost of 0.8 bn EUR is a result, not an error.

## 36.13 Short windows from the slow directions
*30 December 2026, 19:19. Observed on one round of the full grid at hourly steps (start E68, step 121, after 35 rounds; X73). The remedy was tested and dropped: the windows do not last (end of the section; X74).*

Within a step the rounds get dearer: 114 iterations in the first from the centre, 235 in the 36th, with the block of §36.11 in use. The 16 slowest directions of that round:

| | value | where | what |
|---|---|---|---|
| 1 | 0.00095 | one hour of the scarce week | a battery against the H2 store of the same node |
| 2, 3 | 0.003, 0.005 | 4 and 12 hours, most in the last week of the year | a few batteries against each other |
| 4 to 9 | 0.006 to 0.022 | 18 to 128 hours in several places | 22 to 85 stores, mostly batteries |
| 10 to 16 | 0.026 to 0.06 | 200 to 400 hours over the year | 100 to 180 stores, reservoirs among them |

A pair at one node swaps energy without any line, so nothing stiff sees it. The solver does not either: of 2 191 pairs of stores at one node only 58 stand in one block.

**Few directions, many iterations.** With $m$ values below the rest $[a,b]$ the number of iterations is at most
$$m+\tfrac12\sqrt{b/a}\,\Bigl(\ln\tfrac2\epsilon+\sum_{j\le m}\ln\tfrac b{\mu_j}\Bigr)$$
(known; polynomial with the $\mu_j$ among its roots). Here $b=5$: with $a=0.06$ the slowest direction may cost up to 39 iterations, the ninth 25. As a bound this is generous (all together it gives more than was seen), but it says what to go for: the *slowest nine*, not more stores in one window. Conjugate gradients on the measured values, without the nine, need well below half the iterations; at big's step 41 the same estimate was too good by a factor of 1.5 (64 against 98 seen), so some 130 to 140 are to be expected here.

**Windows from the directions themselves.** Hours where the nine slowest have energy, a few hours joined to one window, in each the few stores that take part:

| | windows | hours in all | stores in one | share of directions 1 to 8, 9 |
|---|---|---|---|---|
| in use: largest rise | 1 | 72 | 800 | 0 to 0.16, 0.06 |
| the same hours, all stores | 1 | 72 | 3 664 | 0 to 1.0, 0.26 |
| **from nine directions** | **64** | **503** | **2 to 57** | **0.93 to 1.0, 0.81** |
| from fourteen | 128 | 1 237 | 2 to 89 | 0.95 to 1.0, 0.92 |

The 64 windows need as many grid solves as 0.6 iterations and hardly any memory. Prop. 132 holds for them as it stands, as they are apart in time; where they meet the large window the largest value rises by at most 2.

**Not known: do they last?** The weights of the limits are drawn anew in every round. The same stores come back in several directions (battery 963 in 2, 3, 4; 771 in 7, 8, 9), which speaks for it. An exact block is also more robust than a vector kept from an earlier round: it is solved with the energies of the round, only *where* it stands is old.
*Finding them* costs one more solve: conjugate gradients run twice from the same start give the slow vectors in the second pass, nine numbers per store and hour (1.2 GB in single precision) in place of all steps of the solve.
*What it is worth:* 100 iterations are 4.5 s of the 15 s of a late round; over a chain with rounds in every 20th step 5 to 9 s of 51 s a step. Useful, not decisive. No unit type is named.

**Outcome (30 December, 20:52, X74): they do not last.** Where the list was made it does what it should: 134 iterations for 221. Eighty steps later nothing is left. Within one step a list from round 5 saves 30 % in rounds 1 to 3 and 8 % after round 35. So the place of the slow directions is not a property of the hours and stores alone, it moves with the weights drawn in the rounds. That the same stores come back in several directions of *one* round says nothing about the next. A new list in every fifth round costs a solve each time, a fifth of all iterations; if every round then saved as much as the one the list was made from (39 %), 19 % would be left. That is the best case, not tested, and below what was asked. Dropped.
