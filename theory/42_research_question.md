# 42. A research question for a long run: what is fixed, and where, when Europe has to get through once-in-a-century weather?
*1 January 2027. The user: "Figure out a research question that is a gap in the published literature that we can answer with a long multi-gpu run on our efficient sampler." and "Working at high resolution also should count for something." Searches of one afternoon, no proof of absence. Nothing here has been run for it; not refereed.*

## 42.1 The question
**When one common European power system has to get through once-in-a-century weather, which parts of it are fixed, how much and *where*, and which remain a free choice, if the grid is resolved down to its 1 730 nodes and every hour?**

Three parts, each can come out either way:
1. *Is security additive?* Does a higher level of security only add backup, or does it also narrow the choice among wind, sun, batteries and hydrogen?
2. *Is the danger shared?* Are the same years dangerous to all systems of nearly equal cost, and do such systems still differ in how much load they lose?
3. *Where does security stand?* Is the backup for rare weather tied to few places behind bottlenecks, and how much of that does a coarse grid hide?

## 42.2 What exists, and the gap
| work | weather years | grid, time step | near-optimal systems | level of security varied |
|---|---|---|---|---|
| Grochowicz et al. 2023 | 41; each by itself, then intersected; *one* joint optimum (134 GB, 35 h) | one node per country (some two), 3 h | yes, 5 sums, per year | no |
| Gøtske et al. 2024 | 62, each by itself | 37 nodes, 3 h, all sectors | no | no (100 000 EUR/MWh) |
| Grochowicz, Bloomfield, Victoria 2025 | 80, each by itself | 90 nodes, 1 h | no; *"It is likely that near-optimal solutions exist which exhibit less variability in back-up capacities"* | no |
| Göke et al. 2024 | up to 16 climatic years jointly (Benders) | 4 countries, 1 h | no | no |
| Schmidt 2025 | 35 jointly | 3 single nodes, 4 h | no | no |
| Kebrich et al. 2026 | 40, repaired one after another | Germany, 38 nodes | 40 extreme points, "did not explicitly perform" MGA | no |
| Bernecker et al. 2026 | synthetic worst cases | 50 nodes, 4 h | no | a sensitivity: steps at 5, 15, 80 % of the load for 1 000, 3 000, 12 000 EUR/MWh, and lower |
| Dubois, Ernst (Liège) | not stated in what I read | 100, 200, 400 nodes; 6, 4, 2 h | least capacities for near-optimality | no |
| Frysztacki et al. 2021 | years and time step not in what I read | 37 to 1 024 nodes; coarse grids 23 % too cheap | no | no |
| G-ORACLE 2026; cutting planes for MGA 2025 | one | 34 nodes, 3 h; 26 zones, 1 h | yes, the method is the point | no |

*Read how:* the first, third, fifth and sixth rows largely in full, the others in part (Bernecker from its text by keywords), from summaries or search excerpts (Frysztacki). **Not found:** near-optimal systems of one common system over many years taken jointly; how that set changes with the level of security; whether equally cheap systems differ in their danger; any of it above some 100 nodes at hourly steps.

*Why others stop there:* one linear programme over all years grows with their product (134 GB for 41 years at one node per country and 3 h). In the law $\prod_yZ_y^{r w_y}$ (38 §38.1) the years meet only in the capacities: each has its own dispatch, on its own card or in turns on one (docs/gpu_sampler.md, X77), and hands over one vector of forces per step. Memory per card does not grow with the number of years.

## 42.3 What we already see
- **Resolution is as large an effect as security.** Same weather (2013), same total slack ($n/\beta_k=5.5$ bn): full grid (H112, two far starts, which agree; *running, not judged*) against 40 nodes (H118): cost 76.7 against 71.6 bn, gas **75 against 65 GW**, batteries 86 against 68, offshore 2 against 7, onshore 174 against 184, solar 469 against 438. Once-in-100-years security was worth about 5 GW at 40 nodes (40 §40.8). So that number cannot be trusted from a coarse grid.
- **Equally cheap systems are not equally safe.** Eight systems at 40 nodes, cost in 2013 within 1.2 % (71.3 to 72.1 bn): over 86 years they leave 28 to 60 GWh a year not served. The cheapest one in 2013 is the least safe.
- **The danger is shared.** Two of them have at least 8, in the mean 9.1, of their ten worst years in common.
- **Places are freer than sums.** On the full grid a sum varies by 0.5 to 2 % (offshore 9 %), a single capacity by some 75 %. *Careful:* that is a property of the law in 8 688 dimensions, not of feasibility. **Freedom is therefore to be stated as a cost:** what it costs at least to insist on 10 % less of something, or on none of it in a place. The law gives this from its fluctuations (41 §41.2) and, far out, from runs with a pull.

## 42.4 The run
**Few weighted years for 86** (`scripts/check_few_years.jl`): non-negative weights that give every kind its mean income and the mean energy not served at 3 or 4 systems use 22 or 29 years. At the systems not used in the fit gas income is off by 0.11 or 0.06 of its cost (24 years at random: 0.24), every other kind by about 0.01 or less, cost differences between systems by 0.02 to 0.03 bn. The weights come from results of the energy model, as the user wants, not from a measure of weather.

| stage | what | cards (estimates) |
|---|---|---|
| 0 | H112 passes (rule of the project: no really different years before) | – |
| 1 | 40 nodes, **all 86 years jointly**, prices of load not served 3 000, 13 000, 50 000; two far starts each, 3 000 steps | 20 to 35 GPU-days; 1 to 2 days on 24 cards |
| 1b | one of them with the weighted years only: do they give the same law? | 1 to 2 GPU-days |
| 2 | full grid: weather of the chosen years at 1 730 nodes; trial with 4 years, 50 steps: memory, time, arrival | some GPU-days |
| 3 | **full grid, some 24 weighted years, two levels of security, two far starts:** 4 chains, each on one node with 4 cards, 6 years in turns on each card | **4 × 4 cards for 5 to 8 days, 80 to 130 GPU-days** |
| 4 | systems drawn from stage 3 through all 86 years and the synthetic ones at fixed capacities: shortage, place, dangerous weather | some 10 to 30 GPU-days |

*Basis of stage 3:* steps without rounds take 21 to 55 s on the full grid, mostly about 30; a measurement with rounds about half an hour; each year measured once in 80 to 160 steps, since the noise of the mean force falls with the number of years; 1 500 to 2 000 steps from settled one-year states. Main memory about 12 GB a year. Nothing new has to be built for one node with 4 cards; years over several nodes would be new.

**Decision after stage 1:** if the three levels give the same law but for a shift of the backup, and the coarse grid's shortages are all regional and none local, stage 3 is still the test of part 3, with one level only.

## 42.5 Predictions, before any of it
| | prediction | how sure |
|---|---|---|
| A | stage 1: from 3 000 to 13 000 EUR/MWh the sums of onshore wind and sun move by less than one spread, the firm capacity (gas and hydrogen) by 3 to 8 GW | 70 % |
| B | stage 1: among systems of the joint law the energy not served still varies by a factor of 1.5 or more between the 10th and the 90th of 100, and any two share at least 7 of their ten worst years | 65 % |
| C | stage 1b: every sum within half a spread | 65 % |
| D | stage 3: the full grid needs at least 8 GW more firm capacity than 40 nodes at the same level | 70 % |
| E | stage 3: half of the firm capacity added for security stands in less than 15 % of the nodes | 55 % |

## 42.6 What could spoil it
- *The many years may be one result less:* if A to C come out as predicted, part 1 is a clean but plain statement ("the mix is free, security is a separate bill"). It is useful because politics argues about exactly that.
- Electricity only, lines fixed, no outages, a year foreseen perfectly, gas with today's fuel and CO₂ price as the main backup. A referee will ask for a climate-neutral backup fuel: one more arm in stage 1 with the dearer fuel (X84's factors). Lines that can grow would be new work.
- The record's 86 years hold a handful of decisive ones (1941, 1987). The synthetic years are harsher by a factor of two in gas income (40 §40.8), so the level "once in 100 years" keeps an error of some GW.
- Different years on the full grid have never been run; arrival of a year's first dispatch failed in a few two-price cells.

## 42.7 Weighed and not chosen
- *Hydrogen against gas under uncertain prices, full table:* open in the literature too, but 41 §41.8 answers the regret question with a few hundred dispatches; a long run of the sampler is not needed.
- *New compound weather as the main subject:* the weather model is the weak link and would carry the result.
- *What a coarse grid hides, one year:* falls out of H112 by itself (§42.3, first point) and could be a short paper before the long run.
