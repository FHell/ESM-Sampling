# 37. Explorations: limited foresight and local decisions; and the plan for the standard law
*30 December 2026, 14:55. The owner: "So a principled version that also roughly models limited temporal foresight and local nature of (capacity) decisions would be very interesting. Let's record these ideas as explorations and for now we focus on how to leverage them for laws that are closer to standard analysis done using PyPSA Europe." §37.1 and §37.2 are recorded, not worked on. §37.3 is the plan. Paper only, not refereed.*

## 37.1 Exploration: limited foresight in time
**Principle** (36 §36.7): the temperature belongs to the stage of a decision, and what is not known yet is averaged over. Taken week by week: at the start of week $w$ its weather is known, the later one is not. With the stored energy $s$ and the value of what comes after,
$$V_w(s)=\mathbb E_{x_w}\Bigl[-\tfrac1{\beta_v}\log\int e^{-\beta_v[C_{x_w}(v)+V_{w+1}(s')]}dv\Bigr],\qquad \rho(\kappa)\propto e^{-\beta_k[K\kappa+V_1]},$$
$s'$ the energy left by $v$. One averages the logarithm at every stage, as law A does once. $V_w$ is convex in $s$ (partial minimisation and averages keep it so); its slope is the value of a stored MWh. Cold dispatch gives multistage stochastic planning, solved for reservoirs by stochastic dual dynamic programming; a law over capacities on top of it I have not seen, without a search made for it.
**A rough version, cheap:** every week is dispatched by itself against a given price curve for stored energy, per store and date, that does not know the weather to come. Consistent if the curve is the mean, over the weather, of the price that comes out. Then the weeks run one after the other and no year is ever solved as a whole.
**What it would show:** the capacity needed because nobody sees the scarce week coming. Law A fills every store before it. *Needs weather, which was parked until 31 December 2026;* one year alone cannot tell known from unknown.

## 37.2 Exploration: local decisions on capacities
**Law A already has a local reading.** The force on capacity $i$ is $r$ times its own rent minus its own cost: what an investor sees who takes prices as given. The capacity step is: follow your own profit, with noise. In a potential game such noisy responses have the Gibbs law of the potential as their stationary law (Blume; [review and mixing](https://arxiv.org/abs/1212.1884)), and with price takers and perfect competition the total cost is the potential, as the market equilibrium is the least-cost system. *So "near-optimal for the planner at temperature $1/\beta_k$" and "each investor follows its own profit with noise of size $1/\beta_k$" are the same law.* Assumptions: price takers, the mean rent over the weather known, the same noise in euros for all.
**What changes the law:** (a) noise that differs by place or kind: no potential in general, the stationary law has no closed form, the sampler still runs; (b) investors who judge by few weather years: the scatter of the rents they saw *is* a temperature, so $\beta_k$ would follow from the weather and the pace of building and need not be chosen (speculation, the most interesting one here); (c) aversion to risk: rents of scarce weeks count more or less; (d) regions that plan for themselves with the flows at their borders given (36 §36.8): a game that need not have a potential.

## 37.3 The plan: the standard law
**What standard PyPSA-Eur studies do**, and what the cuts give for each:

| standard | here | what the cuts give |
|---|---|---|
| perfect foresight over one year, stores closed in a ring | law A | energies at the cuts solved for: same law, weeks apart (X68: right, but 1.0 to 2 times the work; dropped) |
| least total cost, central planner | cold limit of law A | the same solver, with the capacities free, is an optimiser |
| near-optimal alternatives within $\varepsilon$ of the cost | law A at a mean excess of some 7 to 8 % (5.5 of about 70 bn EUR) | more steps for the same time |
| yearly limits (CO₂, line volume, fuel) | CO₂ by a price or a tuned cap | one number each: they join the interface as a price; the weeks stay apart |
| fewer hours, segments | hourly is the goal | coarse and fine per week, with the error measured (36 §36.9) |
| sensitivity to weeks and years | – | share of every week in every capacity (Prop. 129) from one run |

**What exists.** [PIPS-IPM++](https://arxiv.org/abs/2412.07731) splits energy system LPs into time blocks with linking variables and constraints by a Schur complement inside an interior-point method, on many cores; about ten times faster than a general solver is reported ([Wetzel et al. 2025](https://elib.dlr.de/222279/); 16_optimiser.md). *So splitting the linear systems by time is not new.* Ours to show: blocks with *steps of their own*, since one week needs 5 to 23 and the others 1; thousands of centres one after the other, each close to the last; the law and not only the optimum.

**Order.**
1. X68: weeks with their own steps, energies at the cuts solved for. *Decides whether 2 is built.* **Done 30 December: no gain, 2 is not built on it (36 §36.12).**
2. The same on a card, beside the long hourly run, never in its way. *Dropped with 1.*
3. X70: is the noise of the rounds, and the difference between 3-hourly and hourly forces, as concentrated in few weeks as the force? Can be measured now, whatever X68 says. *Done:* the forces yes (36 §36.10; X71 would try it in a chain); the noise no.
4. Regions within weeks (36 §36.8), if 1 holds. *Does not.*
