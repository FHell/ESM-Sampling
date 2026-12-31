# 38. Pieces: several weather years, a year cut over several cards, all sectors

*Begun 31 December 2026, 08:45. The user, the same morning: "With the electricity only system basically established, weather and all technologies are on the table again." Before that they had said yes to building "independent and linked pieces", tested on copies of the fixed year and on small electricity systems, and to the four questions of §38.5. Runs with really different years and with a sector model wait until H112 has passed. Not refereed.*

**In short.** Weather years are bound by time, sectors by memory. Both need the same thing in the code: a problem made of pieces. Years meet only in the capacities. Parts of one year meet in the storage levels at the cuts as well. For parts of one year on several cards nothing new has to be proved: the same linear algebra, split. For parts that take turns on one card the number of passes decides, and the first answer (X68) is that this costs 1.6 to 2 times the work for the centre and that some ways do not arrive; for the solves of the rounds see §38.4a. *Reviewed the same morning ([review 23](reviews/23_held_forces_pieces.md)), corrections marked.*

## 38.1 The law with several years
$Y$ years, $Z_y(\kappa)$ the integral over the dispatch of year $y$ at the inverse temperature $\beta_v$, $\beta_k=r\beta_v$ (36 §36.1 for one year). *Definition:*
$$\rho_Y(\kappa)\ \propto\ e^{-\beta_kK\kappa}\prod_{y=1}^YZ_y(\kappa)^{r/Y}.$$
1. *It is the law asked for.* For $\beta_v\to\infty$ at fixed $\beta_k$ it becomes $\exp(-\beta_k[K\kappa+\frac1Y\sum_yQ_y(\kappa)])$: capacities near the optimum of capital cost plus **mean** dispatch cost over the years. That is what the second temperature is for.
2. *The force is a mean.* $\partial_{\kappa_i}\log\rho_Y=-\beta_k\,[K_i-\frac1Y\sum_y\varrho_{iy}]$, $\varrho_{iy}$ the rent of $i$ in year $y$: today's price sum. A year gives one number per capacity and takes the new capacities, nothing else.
3. *Equal years change nothing.* $Z_1=\dots=Z_Y$ gives today's law exactly. With the exponent $r/Y$ the slack that the many coordinates of a year give to a capacity does not grow with $Y$ either. This is the test in X77.
4. *Conditions:* the same capacities are feasible in every year (load can be shed, so they are); no limit runs over several years, such as one CO₂ budget for all of them; and every year closes its own storage balance. A level carried from year to year makes the years one long year with cuts (§38.3).

## 38.2 What $Y$ years cost
Let $e$ be the size of what the scatter of one measurement (rounds) leaves in the held force of a year. The years' rounds are independent, so the held force of the mean has the error $e/\sqrt Y$. What it adds to the heat and to the variance of the capacities is of second order, $\sigma^2E(\Delta z)^2/2\gamma H$ for the heat (34 §34.14), so it falls like $1/Y$ at the same time $M$ between two measurements of a year. With holds $YH$ in place of $H$ it is no larger than for one year with $H$: $E(\Delta_{YH}z)^2\le Y^2E(\Delta_Hz)^2$ (Minkowski), and the same for the variance (proof in review 23). So a year may be measured up to $Y$ times more rarely *at equal scatter*. **But the runs show that scatter is not the larger part** (review 23): the measured work is negative, and scatter can only add. The part that changes with the capacities is common to all years, does not average out, and its error in the variance grows with the hold up to $\delta/c$. It sets the end, and it is judged by the spread $w(1+\frac1{\gamma H})$, not by the heat.
- *Centres:* times $Y$. On the full grid 20 to 40 s per year and step (H112, first steps).
- *Rounds:* between constant and times $Y$; after the correction above rather the latter, until measured. Measured in turns (year $y$ at the steps $\equiv yM/Y$) they also come evenly.
- *Ten years on the full grid,* 1 500 steps, estimated: about 12 days on one card if all is multiplied, 7 if the rounds stay constant; on ten cards about a day.
- *Kept per year between its turns:* the state, 2 to 5 GB, in main memory (33, "what multiplies with weather years"). The peak on the card stays.

**Not every year at every step?** Reusing old forces of the easy parts failed for weeks (36 §36.2: 0.4 to 0.5 widths off after one step at 256 nodes). A forecast, linear in the capacities, with a held remainder has worked for the difference rounds − centre and for hourly − mixed year. Whether it works for the whole force of a year is question 2 in §38.5.

## 38.3 One year cut into linked pieces
**(a) On several cards at the same time: no new mathematics.** In an iteration of the solver the step solves are local in time; the chains (blocks of stores, coarse chain) are block tridiagonal along the year. A card eliminates its part of a chain down to the two ends; what is left is a ring with as many links as cards. The answers are those of the undivided solve up to round-off, so are the iterations, and the rounds stay exact for any accuracy of the solves (Theorem 30).
- *Exchanged per iteration:* the levels at the cuts, some hundred numbers per chain and level of the elimination, a few sums. Tens of kilobytes against an iteration of about 60 ms: not what decides (estimate).
- *Price:* the elimination towards two ends fills one more matrix per step and chain in the part of it that is not already done so for the parallel form.
- *Memory per card:* $1/P$ of all arrays with a time index, plus that filling: X78 expects 0.60 and 0.35 for 2 and 4 cards.
- *Not local* (review 23): the shift of a store's whole level path in a round needs the smallest room of the store over the year, two numbers per store collected over all cards before the draw.

**(b) In turns on one card.** Every iteration needs all factors, so iterating over the year means moving about 40 GB each time: far too slow. A piece has to be solved to the end while it is on the card, and the pieces have to be brought together by an outer loop.
- *Known (X68, 36 §36.12), Newton's method on the energies at the cuts, 40 and 256 nodes:* about 4 outer steps with 12 pieces, 6 with 52; 1.64 and 1.97 times today's work, at best 1.04 with a full step first, but that one needs the whole year at once. So: **memory for 1.6 times the work**, with few large pieces.
- *Open:* the same for the linear systems of the rounds. Question 1 in §38.5.

## 38.4 How large are all sectors?
PyPSA's example network with carbon management (`data/raw/carbon_management.nc`; `scripts/check_sector_count.jl`), 91 nodes with electricity:

| per node | our electricity model | all sectors |
|---|---|---|
| variables per hour | 5.3 (after the balances are used up) | 109, or 86 after 24 balances |
| free capacities | 5.0 | 100 |
| stores | batteries, hydrogen, pumped, hydro | 14 |
| networks | electricity | also gas, hydrogen, CO₂ |
| limits over the whole year | none (CO₂ has a price) | 4: CO₂, biomass, sequestration, volume of lines |

- **16 to 20 times the variables.** In proportion more than 1 TB for 1 730 nodes hourly, 16 to 20 cards, or about 100 nodes hourly on one card. My guess of the morning, 5 to 10 times, was too low.
- 40 % of the variables are local heat (boilers, heat pumps, tanks of a node). They touch only their node and can be eliminated there: work and memory grow with their number, not with the network's fill.
- Three more networks: the cut of a region then goes through four networks, the dense parts of the factor grow by up to the square of that. This is the dear part.
- This is the fullest version of PyPSA-Eur. A leaner choice of sectors is a decision of the user.

## 38.4a Passes of a linear solve over linked pieces
*Question 1 of §38.5. Lemma and small check, 31 December, 08:51. Not refereed.*

Let $S$ be the matrix of a solve on the store levels of the whole year, $R$ the restriction to the levels at the cuts, $S_c=(RS^{-1}R^\top)^{-1}$ the matrix that is left when everything inside the pieces is eliminated.

**Lemma 134.** *Let $P$ be symmetric and positive with $c_1P\le S\le c_2P$ on the whole year. Then $c_1P_c\le S_c\le c_2P_c$ with $P_c=(RP^{-1}R^\top)^{-1}$.* So conjugate gradients on the cuts, preconditioned by $RP^{-1}R^\top$, need at most $\tfrac12\sqrt{c_2/c_1}\,\ln(2/\tau)$ passes for the error $\tau$, whatever the number and length of the pieces.
*Proof.* $e^\top S_ce=\min\{x^\top Sx:\ Rx=e\}$, and the same for $P$. The minimum is monotone in the matrix and scales with it. $\square$

- *What it is good for:* a preconditioner that is known without any solve inside the pieces and does not get worse with more of them. The inside of a piece is exact, so in truth fewer passes are needed than iterations for the year: only what crosses a cut is left.
- *The simplest choice:* $P$ = every store by itself, its energies in every step with the other stores held (today's solver has these numbers). $RP^{-1}R^\top$ is then one small ring per store.

**First check** (`scripts/check_cut_system.jl`; 40 nodes daily, 117 stores, step 1005; right side as in a round; passes until the error is 10 / 1 / 0.1 % in the norm of the matrix):

| preconditioner | 2 pieces | 4 pieces | 12 pieces |
|---|---|---|---|
| diagonal | 2, 18, 23 | 3, 33, 43 | 8, 67, 162 |
| every cut by itself, exactly | 2, 17, 22 | 3, 31, 37 | 6, 60, 145 |
| every store by itself, exactly (needs the solution) | 1, 3, 4 | 1, 3, 5 | 2, 7, 10 |
| **every store by itself, known beforehand** | – | **1, 3, 6** | **2, 8, 11** |
| **the stores of a node together, known beforehand** | – | **1, 3, 5** | **2, 5, 8** |
| the pieces' own inverses, averaged | 14, 33, 46 | 18, 55, 72 | 20, 59, 180 |
| the exact matrix of 20 capacity steps before | 51, 119, 179 | 49, 130, 204 | 77, 197, 308 |

The coupling *along the year* decides, not that between the stores at one cut.

The lemma holds for everything built from the year's own numbers; how large $c_2/c_1$ is, it does not say.

**Predictions for the harder systems** (before the jobs; known beforehand, by stores, passes to 1 %): 40 nodes hourly (step 1420, a scarce week): at most 5 with 2 and 4 pieces (70 %), at most 10 with 12 (60 %). 256 nodes daily (step 1098): at most 6 with 2 and 4 (60 %), at most 12 with 12 (60 %). By nodes never worse than by stores (80 %).

**Outcome** (job 4224426, 08:51 to 09:02). Passes to 10 / 1 / 0.1 %:

| | 2 pieces | 4 | 12 | 52 |
|---|---|---|---|---|
| 256 nodes daily, stores one by one, known beforehand | 1, 5, 8 | 2, 8, 14 | 2, 10, 19 | |
| – stores of a node together | 1, 4, 7 | 1, 7, 11 | 2, 9, 15 | |
| **40 nodes hourly, scarce week**, stores one by one | 4, 9, 13 | 9, **30**, 43 | 12, **36**, 57 | 11, 43, 96 |
| – stores of a node together | 3, 8, 12 | 6, 18, 30 | 10, 30, 47 | 9, 32, 66 |
| – exact matrix of every store, and of every cut (not known beforehand) | 2, 4, 6 | 3, 6, 8 | 4, 8, 11 | 4, 11, 20 |
| 40 nodes daily, stores one by one | 1, 3, 5 | 1, 3, 6 | 2, 8, 11 | 2, 7, 14 |

*Predictions:* hourly wrong in all three (at most 5, 5, 10; found 9, 30, 36). 256 nodes: right with 2 and 12, wrong with 4 (8 for at most 6). By nodes never worse: right.
*Reading.* At daily steps the coupling along the year is all there is, and it is cheap to have. At hourly steps in a scarce week the stores of *different* nodes swap energy with each other, as in 36 §36.11, and a cut there sees it. With exact numbers of both kinds, along the year and across the stores of a cut, 4 to 11 passes are enough; so what is missing is a cheap form of the second.
**So today:** linked pieces in turns are no good way at hourly steps (each pass builds the helpers of all pieces anew, about 5 s on the full grid, beside its solves). *Next:* all stores in a window of hours around every cut, exactly (the block of 36 §36.11), added to the chains.

## 38.5 Questions, in this order
1. **How many passes do linked pieces need for a linear solve?** *First answer in §38.4a.* The system for the levels at the cuts: its condition with a preconditioner made of what each piece knows alone, and how that depends on the number and length of the pieces and on seasonal stores.
2. **A few years anew at every step, the others forecast.** Which error does a linear forecast leave, how often must a year be renewed, and what heat does it bring? The theory of the held correction carries over; the size is open.
3. **Limits over the whole year.** Few rows that touch all hours and nodes: as a correction of low rank in the solver cheap; as a direction of the law possibly slow (all emitters exchange with each other over the year). Between pieces they are one more shared number each.
4. **Review:** done for Prop. 133, 34 §34.3, §38.1 to §38.3, Theorems 105 and 123, Props. 126 to 132 ([review 23](reviews/23_held_forces_pieces.md)): no formula wrong, several readings corrected. Open: Theorem 104, Lemmas 110 to 121 and 125, §38.4a.
