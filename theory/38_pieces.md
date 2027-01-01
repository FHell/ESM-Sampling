# 38. Pieces: several weather years, a year cut over several cards, all sectors

*Begun 31 December 2026, 08:45. The user, the same morning: "With the electricity only system basically established, weather and all technologies are on the table again." Before that they had said yes to building "independent and linked pieces", tested on copies of the fixed year and on small electricity systems, and to the four questions of §38.5. Runs with really different years and with a sector model wait until H112 has passed. Not refereed.*

**In short.** Weather years are bound by time, sectors by memory. Both need the same thing in the code: a problem made of pieces. Years meet only in the capacities. Parts of one year meet in the storage levels at the cuts as well. For parts of one year on several cards nothing new has to be proved: the same linear algebra, split. For parts that take turns on one card the number of passes decides, and the first answer (X68) is that this costs 1.6 to 2 times the work for the centre and that some ways do not arrive; for the solves of the rounds see §38.4a. *Reviewed the same morning ([review 23](reviews/23_held_forces_pieces.md)), corrections marked.*

## 38.1 The law with several years
$Y$ years, $Z_y(\kappa)$ the integral over the dispatch of year $y$ at the inverse temperature $\beta_v$, $\beta_k=r\beta_v$ (36 §36.1 for one year). *Definition:*
$$\rho_Y(\kappa)\ \propto\ e^{-\beta_kK\kappa}\prod_{y=1}^YZ_y(\kappa)^{r/Y}.$$
1. *It is the law asked for.* For $\beta_v\to\infty$ at fixed $\beta_k$ it becomes $\exp(-\beta_k[K\kappa+\frac1Y\sum_yQ_y(\kappa)])$: capacities near the optimum of capital cost plus **mean** dispatch cost over the years. That is what the second temperature is for.
2. *The force is a mean.* $\partial_{\kappa_i}\log\rho_Y=-\beta_k\,[K_i-\frac1Y\sum_y\varrho_{iy}]$, $\varrho_{iy}$ the rent of $i$ in year $y$: today's price sum. A year gives one number per capacity and takes the new capacities, nothing else.
3. *Equal years change nothing.* $Z_1=\dots=Z_Y$ gives today's law exactly. With the exponent $r/Y$ the slack that the many coordinates of a year give to a capacity does not grow with $Y$ either. This is the test in X77. *Passed on 31 December (H117):* two copies give the one-year law within 0.028 spreads for every kind.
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

## 38.4b The year in turns: exact rounds with the cuts moved
*31 December, 09:16. Not refereed. Replaces the passes of §38.4a for the rounds.*

A round need not solve anything over the whole year. **A sweep:** hold the levels at the cuts (set 1) and make rounds in every piece by itself; then hold the levels in the middle of the pieces (set 2) and make rounds in the pieces between those. A piece stays on the card for all its rounds of a half sweep, so what is moved between memory and card is small against the work.

**Prop. 135.** *Let $\pi$ be the law of the dispatch at given capacities. (a) Every half sweep keeps $\pi$, with exact draws in the pieces as with any rounds that keep the piece's law at held levels. (b) With exact draws the levels at set 1 form a reversible chain with the factor $\rho^2$ per sweep, $\rho$ the maximal correlation of set 1 with set 2. (c) For a Gauss law with the matrix $H$ on both sets $\rho^2=\lambda_{\max}(H_{11}^{-1}H_{12}H_{22}^{-1}H_{21})$, and $c_1P\le H\le c_2P$ gives $1-\rho_H\ge\frac{c_1}{c_2}(1-\rho_P)$. (d) For one store with the stiffness $a$ of its level in every step and $b$ of the change between steps, pieces of $2n$ steps: $\rho=1/\cosh(n\theta)$ with $2\cosh\theta=2+a/b$, for $n$ in the inside of a long chain.*
*Proof.* (a) Given the held levels the law is a product over the pieces, as every limit belongs to the steps of one piece. (b) The two half sweeps are the conditional expectations given set 1 and given set 2; the chain on set 1 is $E_1E_2E_1$, its norm on functions of mean zero is the squared maximal correlation. (c) For Gauss laws the maximal correlation is the largest canonical one; $1-\rho=\min_x x^\top Hx/(x_1^\top H_{11}x_1+x_2^\top H_{22}x_2)$, numerator and denominator each within $c_1,c_2$ of those of $P$. (d) Set 1 held, the mean of the level between two of them solves $b(2x_t-x_{t-1}-x_{t+1})+ax_t=0$, so at distance $n$ from both it is $(e+e')/(2\cosh n\theta)$; the alternating pattern in $e$ gives zero, the constant one the largest value. $\square$

- *Reading of (d):* $1/\theta\approx\sqrt{b/a}$ is how far a level reaches. Pieces much longer than that forget in one sweep. A store whose level is almost free (large reservoirs) reaches over the year: $\rho\to1$, whatever the pieces.
- *Such directions need a move of their own.* The sampler has one: the shift of a store's whole path. It needs two numbers per store from every piece.
- *For the centre* the same turns are a known method (alternating Schwarz), with the same $\rho^2$.

**Check** (`scripts/check_alternating_cuts.jl`; Gauss law with the matrix at the centre; exact draws in the pieces assumed). 40 nodes daily, step 1005; $\rho^2$ per sweep, sweeps to 1 %:

| pieces | turns alone | + shift | + every store's own chain | + both |
|---|---|---|---|---|
| 2 | 0.9997 (5 of 234 above 0.9, all reservoirs) | **0.029, 1** | 0.62, 10 | 0.019, 1 |
| 4 | 0.9999 | 0.74, 15 | 0.82, 23 | 0.63, 10 |
| 12 | 1.0000 | 0.996 | 0.89, 38 | 0.87, 32 |

**Predictions for the harder systems** (before the job; 40 nodes hourly at the scarce step 1420, 256 nodes daily at step 1098): 2 pieces with shift at most 0.3 in both (65 %); 4 pieces with both at most 0.8 in both (65 %); 12 with both at most 0.95 in both (60 %).

**Outcome** (job 4224477, 09:16 to 09:29). $\rho^2$ per sweep, sweeps to 1 %:

| | pieces | turns alone | + shift | + chains | + both |
|---|---|---|---|---|---|
| **40 nodes hourly, scarce week** | 2 | 0.993 | **0.13, 2** | 0.70, 13 | 0.11, 2 |
| | 4 | 0.9995 | 0.81, 22 | 0.71, 13 | 0.65, 11 |
| | 12 | 1.0000 | 0.994 | 0.96, 113 | 0.93, 62 |
| 256 nodes daily | 2 | 0.9999 | **0.31, 4** | 0.26, 3 | 0.11, 2 |
| | 4 | 1.0000 | 0.95, 97 | 0.75, 16 | 0.75, 16 |
| | 12 | 1.0000 | 1.000 | 0.96, 127 | 0.96, 126 |

*Predictions:* 2 pieces with shift at most 0.3 in both: wrong, just (0.31 at 256 nodes). 4 with both at most 0.8: right. 12 with both at most 0.95: wrong at 256 nodes (0.96).
*Reading.* The swaps between stores in the scarce week, which spoilt the passes of §38.4a, reach over hours only and are forgotten within a piece. What is slow is always the same: large reservoirs, whose level is nearly free over the year. With **two** pieces their common shift takes care of that. With four and more the slow water moves between pieces need a move for every store's chain, and even then it takes some ten sweeps.

**With the shift as the sampler has it** (09:33; the table lets the inside of the pieces follow the shift at once, the real move shifts the whole path as it stands): two pieces 0.07 (40 nodes daily), **0.14** (40 hourly), **0.38** (256 daily), so 2 to 5 sweeps to 1 %. Four pieces 0.96, 0.81 and 0.99: no good.

**So: two halves of the year.** Half the arrays with a time index on the card, exact rounds, no iteration between the halves; or a card for each half, with nothing exchanged inside a half sweep. In 100 rounds there is room for ten half sweeps of ten rounds. *Limits of this:* Gauss law at the centre, exact draws in the pieces, two sizes; the number grows with the grid (0.07 to 0.38 from 40 to 256 nodes daily), the full grid is not known. For more than a factor of two the linked pieces of §38.3 (a) stay the way. The test is X79.

## 38.4c Limits over the whole year
*31 December, 09:18; question 3 of §38.5. Not refereed. Check of the last formula: `scripts/check_year_budget.py`.*

A limit $g_l\cdot x\le G_l$, $l=1..L$, touches all hours and nodes: a cap on CO₂, biomass, sequestration. $L$ is about 4.

**(a) In the solver it costs almost nothing.** With the weight $h_l$ of the limit the matrix becomes $S+GhG^\top$.
**Lemma 136.** *If $c_1P\le S\le c_2P$, then $\min(c_1,1)\,(P+GhG^\top)\le S+GhG^\top\le\max(c_2,1)\,(P+GhG^\top)$.* (Add the same positive matrix to all sides.) With $Q=P^{-1}$, all that is ever used, $(P+GhG^\top)^{-1}=Q-QG(h^{-1}+G^\top QG)^{-1}G^\top Q$. So: $L$ applications of today's preconditioner per set of weights, an $L\times L$ matrix, and no more iterations than the bound has today.

**(b) For the capacities every binding limit is one stiff direction more.** Let $Q_\lambda(\kappa)$ be the least cost with a price $\lambda$ on the limited amount $E$, and $Q_G=\max_\lambda(Q_\lambda-\lambda G)$ that with the cap. Where the cap binds,
$$Q_G''=Q_\lambda''+\frac{e\,e^\top}{|\partial_\lambda E|},\qquad e=\partial_\kappa E\ \text{at a fixed price}.$$
*Proof.* $\partial_\kappa Q_G=\partial_\kappa Q_\lambda$ at $\lambda(\kappa)$, and $E(\kappa,\lambda(\kappa))=G$ gives $\partial_\kappa\lambda=-e/\partial_\lambda E$; $\partial_\kappa\partial_\lambda Q_\lambda=e$. $\square$ A price gives $Q_\lambda''$ alone. The step already treats one stiff direction by itself; a cap needs the same for $e$, which one solve gives. How stiff it is, only a sector model will tell.

**(c) In turns the limit is one more held number per piece.** Given its levels and *its share* $E_p$ of the limited amount, a piece is again independent of the others. The next half sweep has other pieces and frees the shares; the total moves by one line draw over all pieces along the answer to a price. For equal, independent quarters of the pieces and a fixed total
$$\rho^2=\cos^2(\pi/P)$$
for $P$ pieces: 0, 0.5, 0.93 for 2, 4, 12. *Proof.* Given set 1 the mean of a quarter is half its pair's sum, so both steps are $z_b=(y_b+y_{b+1})/2$ on a ring, with the factors $\cos(\pi k/P)$; $k=0$ is the fixed total. $\square$ Without held shares, by leaving the cap to an accept or reject at the end, it would not work: the total scatters by far more than its room below the cap.

So caps do not stand in the way of all sectors. Few pieces are wanted for them too.

## 38.4d A few years anew at every step, the others forecast
*31 December, 09:22; question 2 of §38.5. Not refereed. `scripts/check_years_in_turn.jl` on the four runs of H116 (40 nodes hourly, 1 500 steps each, the centre's price kept at every step); slopes from three runs, judged on the fourth.*

Every year gets its centre at every $A$-th step in turn, and a forecast from its last value in between. The check takes all years alike: that is the part of the error which does not average out. An error adds to $v^2$ in two ways: by its **work** on the chain's way (it lags behind, so it drives), and by its **noise** (power at the chain's frequency over $2\gamma$). The noise falls like $1/Y$ for years with independent errors, the work does not.

Into the sum of a kind, work and noise (limit so far 0.3):

| every $A$-th step, forecast | solar | onshore wind | batteries | gas |
|---|---|---|---|---|
| 2, held | **0.62**, 0.06 | 0.38, 0.04 | 0.20, 0.01 | −0.03, −0.05 |
| 2, own change and sums of the kinds | −0.01, 0.01 | 0.00, 0.01 | −0.03, 0.01 | −0.23, 0.46 |
| 5, held | **1.89**, 0.06 | **1.25**, 0.13 | **0.78**, 0.19 | −0.03, 0.66 |
| 5, own change only | **1.67**, 0.04 | **0.92**, 0.05 | 0.44, 0.10 | −0.05, 0.66 |
| 5, own change and sums of the kinds | −0.05, 0.18 | 0.00, 0.10 | −0.08, 0.15 | −0.66, **5.99** |
| 10, own change and sums of the kinds | −0.17, 0.71 | −0.05, 0.34 | −0.09, 1.98 | −0.78, **13.4** |

*Predictions* (before the run, singles at $A=5$): held about 0.2: right (0.17 + 0.03). A slope for every capacity about 0.1: too high ($-0.01$ + 0.02). A full matrix at most 0.03: **wrong**, it overfits rare scarce states (noise 6). The arm with the sums came after these numbers. The first two versions of the script were in error (factor of the capacity held along; slopes in the chain's coordinate) and are not shown.
*Reading.*
- Holding a year's price is out, even over one step: the sums of wind and solar are stiff, and a late force drives them.
- Seven numbers per capacity (its own change, the sums of the kinds) take the lag away for all kinds.
- What they leave is the price of the scarce hours, which no linear forecast knows. For gas a held value is better than a forecast one.
- *Taking for every group the better of the two on runs left out* (a rule chosen after these numbers), ten years with independent errors would stay below the limit at $A=5$: work at most 0.08, noise a tenth of 0.66 at most. That would save up to four fifths of the centres.
- *Not known from one year:* whether the errors of different years are independent, and how large the rare ones are; the noise of gas jumps about between the rows (0.46, 0.66, $-0.02$ held at $A=10$), so a few scarce states decide it.
- **So:** worth a test once really different years run, with every year at every step as the reference. Until then every year at every step.

## 38.5 Questions, in this order
1. **How many passes do linked pieces need for a linear solve?** *Answered: too many at hourly steps (§38.4a). For the rounds none are needed with two halves in turns (§38.4b).* The system for the levels at the cuts: its condition with a preconditioner made of what each piece knows alone, and how that depends on the number and length of the pieces and on seasonal stores.
2. **A few years anew at every step, the others forecast.** *First answer in §38.4d.* Which error does a linear forecast leave, how often must a year be renewed, and what heat does it bring? The theory of the held correction carries over; the size is open.
3. **Limits over the whole year.** *Answered on paper in §38.4c.* Few rows that touch all hours and nodes: as a correction of low rank in the solver cheap; as a direction of the law possibly slow (all emitters exchange with each other over the year). Between pieces they are one more shared number each.
4. **Review:** done for Prop. 133, 34 §34.3, §38.1 to §38.3, Theorems 105 and 123, Props. 126 to 132 ([review 23](reviews/23_held_forces_pieces.md)): no formula wrong, several readings corrected. Open: Theorem 104, Lemmas 110 to 121 and 125, §38.4a.

## 38.6 Which weather years are really different
*31 December 2026, 15:02. A look at data, no run (`scripts/check_weather_years.jl`).* The prepared files hold 22 years of hourly weather and demand, 2001 to 2022 (`model256.h5`, NASA POWER, demand from the load model). Demand less wind and solar over the whole region, with the mean capacities of a 256-node run (152 GW onshore, 544 GW solar, 2 GW offshore); no grid, no storage, no hydro. The largest mean over a window, GW, and the week in which the window begins:

| year | 1 day | 3 days | **7 days** | 14 days | 30 days | |
|---|---|---|---|---|---|---|
| 2007 | 180 | 175 | **167** (51) | 160 | 121 | the worst week, in December |
| 2022 | 182 | 175 | **164** (50) | 159 | 142 | December, and the longest |
| 2010 | 190 | 182 | **162** (1) | 151 (51) | 142 (48) | cold: the worst day, in January; a second time in December |
| 2003 | 183 | 179 | **160** (1) | 133 | 118 | |
| **2013** | 182 | 177 | **158** (2) | 153 | 129 | the year of all runs so far: rank 8 of 22 |
| 2018 | 167 | 158 | **147** (47) | 128 | 113 | mild |
| 2011 | 170 | 155 | **144** (4) | 142 | 124 | the mildest week |

- The worst week differs by 23 GW between the years, a third of the gas capacity of today's runs. So the years are not copies of each other: *at shared capacities the worst years should earn nearly all the income of gas, and the mild ones nearly none.*
- 2013 is a harsh year, but not the harshest. Capacities made for 2013 alone would probably be short in 2007 (not checked).
- It is a ranking by one number for a region without a grid. Long stores change it: for them the 14 and 30 days count, where 2022 and 2010 lead.

- *Checked against ERA5, 15:04* (the implementing session's idea; `model256_era5.h5` has four of the years). Worst 7 days, GW, NASA POWER and ERA5: 2010 162 and 160, 2003 160 and 159, 2017 159 and 158, 2013 158 and 153; the same order and the same weeks. 2013 from the network's own series: 156. So a year is uncertain by some 5 GW from the source, against 23 GW between the harshest and the mildest. 2007, 2022 and 2011 are not in the ERA5 file. Hourly sums over the region agree between the sources with correlations of 0.93 to 0.99 for wind and sun.

**Proposal, to be run only after H112 has passed** ([NEXT_EXPERIMENTS](NEXT_EXPERIMENTS.md), X81): the four years 2007, 2010, 2013 and 2011. Two scarce ones with the scarce week in different seasons, the known one, and a mild one that hardly earns anything and shows whether a year may be renewed rarely.

## 38.7 Expensive weather: many real years, the uncertain ones computed most often
*31 December 2026, 15:50. The user, on the plan of [32](32_weather_cost.md) §32.4: "Start preparing this". Preparation only; chains with different years wait for H112. Not refereed.*

**What changes against 32.** There the weather is a state of the chain and expensive years are drawn from a tilted law, whose means need weights. With a list of $Y$ real years that is not necessary: all years stand in the law $\rho_Y$ with their own weights $w_y$ (§38.1, $\sum w_y=1$), and "more often" is only a matter of *computing*. The law is untouched, there are no weights to carry along, and there is no way to the rare years to be found.

**Forecast and coin.** Every year has a cheap forecast $f_y(\kappa)$ of its rents (the learned line of 34, or §38.4d). In a step year $y$ is computed with probability $p_y$, independently, and the force uses
$$\hat\varrho=\sum_yw_y\Big[f_y+\frac{1_y}{p_y}(\varrho_y-f_y)\Big].$$

**Lemma 139.** *(a) $\mathbb E\,\hat\varrho=\sum w_y\varrho_y$ whatever the forecasts are. (b) Let $\delta_y^2$ be the mean square of $\varrho_y-f_y$ along a direction. The heat of the coins there is $\frac\epsilon{2\gamma}\sum_yw_y^2\frac{1-p_y}{p_y}\delta_y^2$. (c) At a given mean number $n=\sum p_y$ of years per step it is least for $p_y\propto w_y\delta_y$ (as long as none exceeds 1). Against equal $p_y$ the part with $1/p$ falls by the factor $1+\mathrm{cv}^2$, cv the coefficient of variation of $w_y\delta_y$ over the years.*
*Proof.* (a) $\mathbb E1_y=p_y$. (b) The coins are independent, so the variances add; for one coin it is the formula of 34 §34.3. (c) Cauchy–Schwarz: $\big(\sum w_y\delta_y\big)^2\le\sum p_y\cdot\sum w_y^2\delta_y^2/p_y$, equal for $p_y\propto w_y\delta_y$. Equal $p$ gives $\frac Yn\sum w_y^2\delta_y^2$, the best $\frac1n\big(\sum w_y\delta_y\big)^2$; their ratio is $1+\mathrm{cv}^2$. $\square$

- *So a year is computed as often as its income is **uncertain**, not as it is high.* The two go together: all of the variance of gas's correction sits in the three dearest weeks (34 §34.16). A mild year whose income a forecast knows is hardly computed, however much its wind and sun earn.
- *Several kinds:* $p_y\propto w_y\big(\sum_a\lambda_a\delta_{ya}^2\big)^{1/2}$ with $\lambda_a$ one over the allowed heat of kind $a$. The $\delta$ are learned during the run, from the same differences that correct the forecasts. No rule names a technology or a year. A floor under $p_y$ keeps a year that becomes scarce from being overlooked.
- *Held in place of kicked* (34 §34.3): year $y$ every $M_y$ steps, the difference held. If it changes like a random walk, the mean square error is $\sum w_y^2\delta_y^2M_y$ up to a factor at the cost $\sum1/M_y$: the same rule, $M_y\propto1/(w_y\delta_y)$. The lag of §38.4d remains and has to be tested.

**Who pays: the law of the driving events.** In every state year $y$ has the incomes $I_{aw}(y)$ by kind and week, as recorded since today. Their means times $w_y$ are the law $\rho^R$ of 32 §32.4 (1): which week of which year pays which euro of capital cost. *These are means over states, not incomes at the mean state* (16:15): the income of gas is convex in the capacities, $\mathbb E\,I(\kappa)-I(\mathbb E\kappa)\approx\frac12\mathrm{tr}(I''\,\mathrm{Cov}\,\kappa)>0$; at the mean of the 40-node runs it is 0.19 of the capital cost, in the mean over states 0.66 (implementing session). By the dilation the sum over all of them is the capital cost less one unit of noise per capacity; for gas a quarter is missing at today's temperature, so rare backup wants a colder arm.

**How much hangs on one year.** Only 22 or 85 years are known; how would the capacities differ with others?

**Lemma 140.** *Let $f$ be a function of the capacities. Moving weight to year $y$, $w\to(1-\eta)w+\eta e_y$, changes its mean at the rate*
$$J_y=r\,\mathrm{Cov}\Big(f,\ \log Z_y-\sum_{y'}w_{y'}\log Z_{y'}\Big).$$
*Proof.* $\log\rho_Y$ is linear in $w$ with the coefficients $r\log Z_y$; differentiate the mean. $\square$
- *From one run:* $\log Z_y$ up to a constant is, to the accuracy of the centre, the value of the centre's own problem in year $y$, whose slopes are the centre's prices, plus the constant income of the correction times $\log\sum\kappa$. No additional solve.
- *An error bar for the choice of years:* if the years are $Y$ independent draws from the climate, the variance of $\mathbb Ef$ from having these and not others is about $\frac1{Y^2}\sum_yJ_y^2$ (infinitesimal jackknife). It is large exactly where one or two years carry a capacity, that is for the rare events. *This is the number that says whether 22 years are enough.*
- $J_y$ for gas is the "capacity built for this year" of 32 §32.4 (4), to first order.

**More real years.** The cluster holds ERA5 from 1940 to 2025 (23 of the years tested, January and December of the four variables). An event of once in 16 years is seen once or twice in 22 years, about five times in 85. So the first step to rare events needs no weather model. *Caveats:* the climate has warmed, so old winters are colder than today's (their demand comes from the temperature); before 1979 there are no satellites in the analysis; the power curves are fitted to 2013. An extract of the region takes 0.67 GB a year (measured from the four present years), some 57 GB for 85. They can be made again at any time, so `/p/tmp` is the place, not the project's disk with its 0.2 TiB of room.

**What it costs** (from H118: 0.78 s a centre, 8.6 s with rounds at 40 nodes hourly; full grid 38 s; estimates):

| | per step, all years | 1 500 steps with one measurement per year in 100 steps |
|---|---|---|
| 40 nodes hourly, 22 years | 17 s | 9 hours on one card |
| 40 nodes hourly, 85 years | 66 s | 35 hours on one card, 9 on four |
| full grid, 22 years, all | 14 min | 15 days on one card, without the measurements |
| full grid, 22 years, five drawn per step | 3 min | 3.5 days, without the measurements |

*So at 40 nodes nothing has to be drawn:* all years in every step, the exact reference. Drawing is for the full grid and is tested against that reference first (X82).

## 38.8 Synthetic years: many drawn once, the expensive ones kept with weights
*31 December 2026, 16:03. The user: "Also, I don't mind if the weather model isn't fantastic." So years from the weather model of [docs/system/weather_model.md](../docs/system/weather_model.md) may stand beside the real ones. On paper, with one small calculation; not refereed.*

**The scheme.** The weather model draws whole years exactly and cheaply, independent of each other. So no chain has to move the weather, which was the hard part of every earlier plan.
1. Draw $N$ years once (say 1 000).
2. Give each a score $s_i>0$ from the energy model, best the $S$ of §38.9.
3. Keep about $Y$ of them (say 30), year $i$ with probability $\pi_i=\frac Y2\big(\frac1N+\frac{s_i}{\sum s}\big)$ (at most 1), and give it the weight $w_i\propto1/\pi_i$.
4. The kept years form the list of §38.7. From here on nothing is new.

**Lemma 141.** *Let $g(\omega)$ be any function of a year, for instance the income of a capacity at fixed $\kappa$. (a) $\frac1N\sum_{\rm kept}g(\omega_i)/\pi_i$ has the mean $\mathbb Eg$ over the weather model, whatever the scores are. (b) If every year is kept by its own coin, the variance from keeping is $\frac1{N^2}\sum\frac{1-\pi_i}{\pi_i}g_i^2$. With $\pi$ as in step 3 its bound $\frac1{N^2}\sum g_i^2/\pi_i$ is at most twice that of keeping by chance and at most twice that of keeping by the score alone, for every $g$ at once.*
*Proof.* (a) $\mathbb E1_i=\pi_i$ given the years, and the years are draws from the model. (b) Independent coins; $\pi_i\ge\frac12\frac YN$ and $\pi_i\ge\frac12Ys_i/\sum s$ as long as no $\pi$ is cut at 1, and where it is cut the year contributes nothing. $\square$

- *Half by chance, half by score* protects what the score does not know: no weight exceeds $2/Y$, so an ordinary year never dominates the income of solar.
- *A comb in place of coins:* lay the years end to end, *in the order of their scores*, with lengths $\pi_i$, and keep those hit by a comb with teeth at distance 1 and a random start. The probabilities are the same, so (a) holds, and exactly $Y$ years are kept, spread evenly over the scores. If $g$ follows the score, almost no error is left, where coins leave $1/\sqrt Y$.
- *A wrong score costs accuracy, never correctness.* Scores are taken at fixed capacities; if the capacities move far, score again.
- The weights are divided by their sum, so that they add up to one year. That bias is of order $1/Y$.

**How good must the score be?** Error of the mean income of a rare backup, 500 years scored, chances as in step 3, comb in the order of the scores (`scripts/check_kept_years.py`, 5 s; made-up incomes; *16:06: replaces a first table that had another mixture than step 3*):

| income over the years | kept | by chance | score exact | score wrong by a factor 1.6 | by 2.7 |
|---|---|---|---|---|---|
| spread by a factor 2.7 | 30 | 23 % | 2 % | 8 % | 15 % |
| by 4.5 | 30 | 52 % | 2 % | 9 % | 18 % |
| one year in 16 pays | 30 | 66 % | 2 % | 7 % | 14 % |
| one year in 16 pays | 10 | 125 % | 7 % | 17 % | 32 % |

With coins the same lists have 15 to 20 % even for an exact score, with a comb in random order 7 to 15 %.

So a score right to a factor 1.6 is good enough. *At 40 nodes the score can be the thing itself,* the income of the centre at fixed capacities: some 0.8 s a year from a warm start, 1 000 years in a quarter of an hour to an hour of one card (estimate). For the full grid the 40-node income of the same year may serve as score; a table of prices (Lemma 110 of 32) is cheaper still and probably not needed.

**What the weather model has to get right.**

**Lemma 142.** *If no store carries energy from one stretch of the year to the next, or the stretches meet at fixed prices, then $\log Z_y=\sum_b\log Z_{yb}$ over the stretches $b$. The law of the capacities then depends on the weather only through the law of the single stretches, not through how they follow each other. In particular all ways of putting together new years from stretches of $Y$ real years give the same law as the $Y$ years themselves.*
*Proof.* The program splits, so $Z$ is a product. $\log\rho$ contains $\mathbb E\log Z_y=\sum_b\mathbb E\log Z_{yb}$; the mean over all combinations of a sum is the sum of the means. $\square$

- *So a shuffled history adds nothing,* except for what lasts longer than a stretch: seasonal stores (hydrogen, reservoirs).
- A weather model is needed only for **single weeks worse than any seen**: their depth, length, extent and how often they come. The rest of a synthetic year can be poor. That is a small demand on the model, and one that can be checked on weeks: 22 years have some 200 winter weeks.
- It does have to be checked. The model has four regimes and a memory of one step at the coarse level, noise that is Gaussian given the regime, inflow constant. I expected it to make long lulls too rarely.

**First check of the model, 16:06** (`scripts/check_synthetic_weeks.jl`, one minute; 40 nodes, daily steps, 22 real years against 440 synthetic ones in 20 lists of 22; demand less wind and solar over the region, GW, mean capacities of H118; no grid, no storage):

| window | median year, real | synthetic | spread over the years, real | synthetic | worst of 22 years, real | synthetic lists: median (lowest to highest) |
|---|---|---|---|---|---|---|
| 1 day | 180 | 175 | 6 | 12 | 189 | 200 (184 to 217) |
| **7 days** | 157 | 147 | 8 | 10 | **169** | **167** (156 to 186) |
| 14 days | 145 | 136 | 11 | 10 | 160 | 159 (146 to 173) |
| 30 days | 126 | 124 | 8 | 9 | 140 | 141 (129 to 163) |

- *The worst week in 22 years comes out right, for 7 to 30 days.* The lulls are not too short.
- *An ordinary year is too mild,* by 10 GW in its worst week, more than 22 years leave open (about 2 GW), and single days are too extreme. In such weather gas would earn its cost in too few years.
- *A simple repair, without a new model:* the chance of every synthetic year gets a factor $u_i$, so that the worst weeks fall into, say, four classes as often as in the real years; above the worst class the model alone speaks. Then $\pi_i\propto u_i$ and $\propto u_is_i$ in step 3 and $w_i\propto u_i/\pi_i$; Lemma 141 holds for the corrected law. Not done yet. *16:25, after the first screening (X82):* the worst week of the region is a poor guide to what gas earns (rank correlation 0.47 over the 22 years), so the classes should be made with the incomes of the centre, not with the worst weeks.
- *Caution:* the model was fitted to the same 22 years, and the region as a whole is one number: nothing is shown about grid bottlenecks, nor about weeks beyond the worst seen.

**Real and synthetic years are not mixed silently.** The real years remain the main list. The synthetic list is a second answer beside it, valid as far as the weather model is; its check is how it does on weeks and on the income of gas against 22 real years (85 if ERA5 comes).

## 38.9 How much a year or a week matters: a measure from the energy model alone
*31 December 2026, 16:28. The user: "We don't want a simple weather measure. The measure should be derived/learned from the results of the energy model." So no window of wind and sun, neither as a score nor to sort years into classes (as I did in §38.6 and in prediction 2 of X82). Not refereed.*

Let $\rho$ be the law with weights $w$ and
$$\varphi_y(\kappa)=r\Big(\log Z_y(\kappa)-\sum_{y'}w_{y'}\log Z_{y'}(\kappa)\Big)-\text{its mean over }\rho,\qquad S_y=\mathrm{sd}_\rho(\varphi_y).$$

**Lemma 143.** *(a) For every quantity $f$ of the capacities the influence of year $y$ (Lemma 140) is $J_y(f)=\mathrm{Cov}_\rho(f,\varphi_y)$, so $|J_y(f)|\le S_y\,\mathrm{sd}_\rho(f)$, with equality for $f=\varphi_y$. (b) Moving weight $\eta$ to year $y$ changes the law by the relative entropy $\frac12\eta^2S_y^2+O(\eta^3)$. (c) Let years be kept by independent coins with probabilities $\pi_y$ and weights $w_y/\pi_y$, brought to sum 1. To second order the mean relative entropy between the law of the kept years and the full one is $\frac12\sum_yw_y^2\frac{1-\pi_y}{\pi_y}S_y^2$. At a given mean number of kept years it is least for $\pi_y\propto w_yS_y$ (as long as none exceeds 1).*
*Proof.* (a) Lemma 140 and Cauchy–Schwarz. (b) $\log\rho$ is linear in $w$, so along the line the relative entropy is half the variance of the direction. (c) The kept list has the weights $w_y(1+a_y)$ with independent $a_y$, mean 0, variance $(1-\pi_y)/\pi_y$. Bringing the sum to 1 changes $\log\rho$ to first order by $\sum_yw_ya_y\varphi_y$, as $\varphi$ is taken against the mean year; the mean of its variance is $\sum w_y^2\mathrm{Var}(a_y)S_y^2$. The minimum is that of Lemma 139 (c). $\square$

**In words.** $S_y$ is the largest shift, in units of its own spread, that a year can cause in *any* result about the capacities. It has no threshold, no window, no chosen variable, and it is the right score for keeping years. It is the Fisher information of the list of years.

**What it is made of.** To first order in $\log\kappa$, with $\Delta I_i(y)$ the income of capacity $i$ in year $y$ less that in the mean year, in units of the noise,
$$S_y^2\approx\Delta I(y)^{\sf T}\,\mathrm{Cov}_\rho(\log\kappa)\,\Delta I(y):$$
what the year pays to every capacity, weighted by how freely these capacities move together in the sampled law. A euro paid to a capacity that is held tightly counts little.

- *Events:* the same with the incomes of one week, or of any stretch (Lemma 142), says how much the law would change without that week. So the driving events are found by leaving out, not by looking at the weather.
- *Matters and expensive are two questions.* A mild, windy year can have a large $S$ too: it pushes the capacities down. The sign is in $J_y$: $J_y(\sum\kappa_{\rm gas})$ for the backup, $J_y(K\kappa)$ for the total capital cost. "Who pays" remains the income itself (32 §32.4 (1)). All three come out of the same dispatch.
- *From a run:* $\log Z_y$ up to a constant is the value of the centre's problem, recorded for every year; $S_y$ is the standard deviation of its difference from the mean year over the states. No extra solve. *17:28, after the first use (X82):* 16 states are too few for this, and the form in $\log\kappa$ above is off by a factor 2. Better in the capacities themselves: $\varphi_y\approx\overline{\Delta s}(y)\cdot\kappa$ with the mean price difference from a few states and $\kappa$ over all recorded states of the run.

**Learned for years that were not computed.** The dispatch of year $\omega$ is $Q(\kappa,\omega)=\max_{p}p^{\sf T}b(\kappa,\omega)$ over price patterns $p$ (Lemma 110). Every dispatch that is computed gives one such pattern, that is, one learned way in which weather costs money: which hours, which places, which stores. The largest value over the patterns learned so far is a lower bound for the cost of any other year and at the same time an estimate of its incomes. It costs one pass over the data and gets better with every computed year. So this is a learned measure whose features are the model's own prices. How good it is is not known (32 §32.2 was stopped before its result). At 40 nodes it is not needed, a centre costs 9 s; it is for the full grid or for many thousands of years.

## 38.10 Drawing expensive weeks directly from a simple weather model
*31 December 2026, 19:47. The user asks for "sampling expensive weeks/years using a simple (e.g. Gaussian mixture weather model in PCA space) weather model". On paper, with one small numerical check; not implemented, not refereed.*

**The model.** A stretch of weather (one or two weeks) at all nodes, hourly: demand, wind, sun, some 23 000 numbers a week at 40 nodes. Less the mean of the season it is $x=Uz+\text{rest}$, $z$ of some 20 to 50 coordinates, $z\sim\sum_k\pi_kN(\mu_k,\Sigma_k)$, the weights $\pi_k$ by season. The rest is taken from a real week of the same part $k$. Data: 1 144 weeks from 22 years, 4 472 from 86.

*Which coordinates?* The first principal components are the directions in which the weather varies most, not those in which it costs money. So the basis $U$ gets the price patterns of the energy model first (below), then principal components for what is left.

**The score comes from the energy model and is linear.** A dispatch gives prices $p$ for every node and hour. At these prices the cost of any other stretch is at least $p^{\sf T}b(\omega)$ (Lemma 110 of 32), and this is linear in demand and availability, so $S(z)=a\cdot z+b$ with $a=U^{\sf T}(\text{prices}\times\text{capacities})$. Several dispatches give several patterns $S_1,\dots,S_m$: several ways to be expensive.

**Lemma 144.** *(a) The law $\propto\rho(z)\,e^{\lambda S(z)}$ is again a Gaussian mixture: the same covariances, means $\mu_k+\lambda\Sigma_ka$, weights $\propto\pi_k\exp(\lambda\,a\cdot\mu_k+\frac{\lambda^2}2a^{\sf T}\Sigma_ka)$. Let $\Lambda=\mathbb E_\rho e^{\lambda S}$, known in closed form. (b) Draw a share $\alpha_0$ of the stretches from $\rho$ and shares $\alpha_j$ from the laws tilted by $\lambda_jS_j$. With the weights $1/(\alpha_0+\sum_j\alpha_je^{\lambda_jS_j(z)}/\Lambda_j)$ the mean of every function is that under $\rho$, exactly, whether the scores are good or not. No weight exceeds $1/\alpha_0$. (c) Within part $k$ the most likely stretch with score $s$ is $\mu_k+\Sigma_ka\,(s-S(\mu_k))/(a^{\sf T}\Sigma_ka)$.*
*Proof.* (a) Complete the square in every part. (b) The weight is $\rho$ over the density drawn from. (c) Least Mahalanobis distance on a plane. $\square$

- *(a)* **Expensive weather can be drawn directly,** without a chain, without rejection and without drawing thousands of years first. §38.8 needs a score for every year drawn; here the dear ones come out by construction.
- *(c)* gives a picture: the typical Dunkelflaute of a given severity, as the energy model sees it, with its extent and length.
- The score only steers. If a stretch turns out harmless in the dispatch, it counts with its small weight and nothing is wrong.

**Check** (`scripts/check_tilted_mixture.py`; three parts, two coordinates, a backup paid by 2.5 % of the weeks, true income only near the score). Error of its mean income:

| weeks computed | plain draws | half of them tilted, $\lambda=1$ | $\lambda=2$ |
|---|---|---|---|
| 30 | 139 % | 55 % | 32 % |
| 100 | 78 % | 30 % | 18 % |
| 300 | 46 % | 17 % | 10 % |

**From weeks to the law.** *(Superseded by §38.11: the user does not want weeks with fixed prices at the ends, and the example there shows that they underpay the backup.)* By Lemma 142 the law needs only the mean of $\log Z$ over single stretches, if they meet at fixed prices of stored energy. So a list of weighted stretches replaces a list of years, in $\sum_iw_i\log Z_i(\kappa)$, and is drawn once at the start.
- *What this gives:* winter weeks where they count instead of whole years with 40 idle weeks.
- *What it costs:* the price of stored energy at the ends of a stretch must come from a run over whole years, by season. For batteries that is harmless, for hydrogen and reservoirs an approximation: a week cannot find the store empty because of the month before. Reports on *seasonal* storage need whole years.
- *An event longer than the stretch is cut.* Two weeks rather than one.

**Against the weather model that exists** (`src/weather.jl`): that one is also a mixture of Gaussians, with four regimes and memory from day to day, in a spatial basis instead of principal components, and it draws whole years. A tilt has a closed form there too, given the regimes, but not in one line. For weeks the simple one is better: it can be read, fitted in minutes, tilted exactly. Its weakness is the same: Gaussian parts decide how bad the worst week is.

**What is missing,** in this order: (1) hourly prices per node from a dispatch, for a few states and years (not recorded so far); (2) the fit, with the test that counts: weeks of the model against real weeks *in the income they give in the dispatch,* not in their weather; (3) the dispatch of single stretches with given prices at the ends; (4) then the list of stretches in the sampler, after H112.

## 38.11 The full law with sampled weather: whole years with events put in, or weeks with consistent ends
*31 December 2026, 19:54. The user: "I want to look at the full models law but with appropriately sampled weather. Not necessarily individual weeks, unless we can use the distribution of the storage at the start (and end) of the week in a self consistent way." On paper, with one exact example; not refereed.*

The goal is $\rho(\kappa)\propto e^{-\beta_kK\kappa}\exp\big(r\,\mathbb E_\omega\log Z(\kappa,\omega)\big)$, $\omega$ a whole year from the weather model, all stores running through it. Both ways below have exactly this law as their aim.

### A. Whole years, expensive events put in
The weather model for a year: stretches $z_1,\dots,z_{52}$ with parts $k_w$ that follow a Markov chain with the season (memory), $z_w$ Gaussian given $k_w$, as in §38.10. A **year with an event** $(j,w)$: the stretch $w$ is tilted by the price pattern $S_j$, everything else follows the model.

**Lemma 145.** *(a) The law $\propto\rho(\omega)e^{\lambda S_j(z_w)}$ of whole years is drawn exactly: the parts by one pass forward and one backward along the chain, with the factor $\Lambda_{jk}=\mathbb E[e^{\lambda S_j}|k]$ at $w$; then $z_w$ from the shifted Gaussian, all other stretches as always. (b) Draw a share $\alpha_0$ of plain years and shares $\alpha_{jw}$ of years with the event $(j,w)$. With the weights $1/(\alpha_0+\sum_{jw}\alpha_{jw}e^{\lambda S_j(z_w)}/\Lambda_{jw})$, $\Lambda_{jw}=\mathbb E_\rho e^{\lambda S_j(z_w)}$, every mean over years is exact and no weight exceeds $1/\alpha_0$.* *Proof.* (a) Given the parts, the stretches are independent, so the factor touches one of them. (b) As Lemma 144 (b). $\square$

- The kept years with their weights are the list of §38.7. **Nothing in the sampler changes; the dispatch is that of the full model.** The error from having these years and no others is measured by Lemma 140.
- One event per year is tilted, not all 52 weeks: tilting everything makes the weights useless.
- Memory by the parts and, if wanted, by a linear memory of $z$ that is the same in all parts; with a different one in each part there is no closed form.
- *Cost, estimated:* 40 nodes, 30 years: some 23 s a step, 1 500 steps in about half a day on one card, measurements included. Full grid, 30 years: some 19 minutes a step if all are computed; with five drawn per step (Lemma 139) 3 minutes, and the measurements come on top, days on four cards.

### B. Weeks alone, with consistent ends
A year is a chain in time: with $Z_w(s,s')$ the partition function of week $w$ from the levels $s$ of all stores at its start to $s'$ at its end, $Z=\int Z_1(s_0,s_1)\cdots Z_{52}(s_{51},s_{52})$. Let $\alpha_{w-1}(s)$ be the product of all weeks before, integrated, and $\gamma_w(s')$ that of all weeks after.

**Lemma 146.** *Let the weather of different weeks be independent given the season (or: given the parts, which are then carried along). (a) Given the whole weather, the dispatch of week $w$ has the law $\alpha_{w-1}(s)\,Z_w(s,s')\,\gamma_w(s')$, normalised. (b) $\alpha_{w-1}$ depends only on the past, $\gamma_w$ only on the future. So the mean income over all years is*
$$\mathbb E\,\partial_\kappa\log Z=\sum_w\mathbb E_{\alpha\sim A_{w-1}}\,\mathbb E_{\omega_w}\,\mathbb E_{\gamma\sim\Gamma_w}\big[\text{income of week }w\text{ under }\alpha Z_w\gamma\big],$$
*the three drawn independently, where $A$ and $\Gamma$ are the laws of the two end functions up to a factor. (c) They are fixed by themselves: $A_w$ is the law of $\alpha Z_w$ with $\alpha\sim A_{w-1}$ and fresh weather, once around the year; likewise $\Gamma$ backwards.*
*Proof.* (a) Integrate out everything else. (b) Independence. (c) Definition. $\square$ (For a sequence of years without end; PyPSA closes the year on itself, which for stores that carry energy over years is another convention.) *Forgetting:* if the products over some weeks are bounded above and below, the end functions forget their start exponentially (Birkhoff's contraction), so $A$ and $\Gamma$ exist, are unique and are found by a population of samples.

**What "self consistent" has to mean.** The thing to be carried from week to week is not the distribution of the level but the pair of *end functions*: how likely each level is from the past, and how valuable it is for the future. The level's distribution is their product, and it *knows* the week: before a lull the stores are filled. Drawing levels from their distribution without regard to the week is wrong by a lot.

**Exact example** (`scripts/check_consistent_weeks.jl`, 10 s: one place, one store, one backup, days as steps, weeks independent given the season, transfer matrices). Income of the backup per year:

| store | whole years (truth) | **end functions from other years** | one fixed price of stored energy per week of the year | the same with 1, 3 weeks of margin | levels drawn from their distribution |
|---|---|---|---|---|---|
| 2 days | 28.3 | **28.4 ± 0.7** | 25.3 | 29.0, 29.1 | 48.6 |
| 2 weeks | 33.2 | **33.2 ± 0.3** | 27.3 | 27.7, 28.5 | 57.4 |
| 5 weeks | 16.3 | **16.1 ± 0.4** | 10.1 | 10.3, 10.0 | 34.3 |

- The consistent form is right for every store. Fixed prices underpay the backup by 10 to 40 %, *so §38.10's way from weeks to the law is not good enough,* as the user suspected. Margins do not repair it for long stores.

**What it would buy.** The expensive weeks are computed, not the 40 ordinary ones around each of them: a hundred weeks cost as much as two years. Every past goes with every future. A week of the full grid needs a fiftieth of the memory.

**What is open.** In the example an end function is a table of 41 numbers. In the model it is a function of the levels of all stores, some 80 at 40 nodes and thousands on the full grid. Natural candidate: a quadratic form, that is a price of stored energy for every store and how the prices change with the levels; the factors that the solver builds along the year contain just this at the present state. Whether a quadratic form is enough where stores run empty, which is where the scarcity is, is not known. The end functions also change with the capacities and have to be renewed along the run.

### Recommendation
**A first.** It is the full law without any approximation in the dispatch and needs no new code in the sampler, only the weather. B is the way to many hundred expensive weeks on the full grid; its first test is the real years at 40 nodes at fixed capacities: weeks with quadratic end functions from other years against whole years.

## 38.12 Extreme weeks are thresholds, and a policy that lowers demand in them
*31 December 2026, 20:04. The user, on the first numbers with the repaired demand: "We eventually want to model things like a policy that forces a demand reduction at some extreme weeks." Recorded for later; on paper, not refereed, nothing built.*

**What the numbers show** (H120, 22 years at 16 states of the 40-node law, fixed capacities, the centre; [X82](NEXT_EXPERIMENTS.md)). In week 50 of 2022 gas earns about 420 EUR per kW in nine states, less than 60 in five, and 270 and 310 in the other two; its capital cost is 57 EUR per kW and year. The price of demand not served is 3 000 EUR/MWh, so 420 EUR per kW is that price for some 140 hours: one shortage, spread by the stores over the whole lull. The eight states with less than 64.4 GW of gas all have it in full, five of the eight above do not; the spread of gas in the law is 1.2 GW. So such a week is a threshold in capacity *and* in demand: a few GW decide whether it costs nothing or pays for seven years of gas.

**Three forms of the policy.** Demand $d_{nt}$, reduction $v_{nt}\in[0,x\,d_{nt}]$ with the share $x$.

| form | what it adds | what it means for the sampler |
|---|---|---|
| (a) *called by price*: every MWh not used costs $p$, below the 3 000 of today | one unit per node and hour with a limit, like a small power plant | nothing new |
| (b) *with a budget*: at most $B$ MWh a year, or so many hours | a store per region that starts full and is never refilled | nothing new; one more long store |
| (c) *by whole weeks*: a share $u_w\in[0,1]$ of week $w$ is called, then $v_{nt}=u_w\,x\,d_{nt}$ in all its hours, at a cost per call, $\sum_wu_w\le m$ | one variable per week that touches 168 hours at all nodes | a week's variable behaves like a capacity: one more row in the border of each week; the count of calls is again a store |

**Lemma 147.** *In all three forms (i) the law of capacities stays log-concave, and (ii) with $\Delta_y(\kappa)=\log Z_y^{\text{policy}}(\kappa)-\log Z_y(\kappa)$ the law with the policy is the law without it times $\exp(r\sum_yw_y\Delta_y(\kappa))$; to first order a quantity $f$ of the capacities moves by $r\sum_yw_y\,\mathrm{Cov}(f,\Delta_y)$.*
*Proof.* (i) The added limits are linear in all variables together, so the joint density stays log-concave, and so do its marginals (Prékopa). (ii) Definition of the two laws; then Lemma 143's expansion. $\square$
- So a first answer needs no new chain: the centre at the recorded states with and without the policy, for the few years that matter. If the exponent varies by more than about one over the states, a chain with the policy is needed.
- $\Delta_y$ also holds the volume of the added variables. It hardly depends on $\kappa$ where the policy is not called, and only differences over $\kappa$ count.

**What "forces" can mean.** (a) to (c) call the reduction where it is worth most. A rule that acts by itself is different:
- *Rule on the weather* (a list of weeks): changed data, nothing else. The list should come from the model's own prices in a run without the policy, not from wind and sun.
- *Rule on the state of the system* ("when the stores are below a third, demand falls by $x$"): the set of allowed dispatches is no longer convex, and neither the centre nor Lemma 147 (i) covers it. In the form of §38.11 B, one week after another, it would be natural.

**Two cautions.** (1) *Foresight.* The dispatch of a whole year knows the lull in advance and saves its calls for the worst week. A real authority does not; budgets and calls by weeks are therefore overrated. §38.11 B with an averaged future instead of the true one is the way to a shorter sight (another law, 37 §37.1). (2) *The value of demand not served* is an input: $p$ and the 3 000 EUR/MWh decide how much gas is built for such weeks, and with thresholds this strong they matter more than most cost data. Demand that is only moved and comes back is a store, not a reduction.

**First test, cheap, later** (after H120's offsets and years, fixed capacities, the same states): demand lower by 5 % at all nodes in the ten dearest weeks of the 22 years. 5 % is some 11 GW in December 2022, as much as the irregularity of demand that made the shortage.

## 38.13 Adequacy and the impact of extreme events
*31 December 2026, 20:06. The user: "using this setup of events in the context of a perfect foresight model we could do adequacy and extreme event impacts, too." On paper with one exact example; not refereed; nothing built.*

**Adequacy.** For a system $\kappa$ and a year $\omega$ let $U(\kappa,\omega)$ be the energy not served. Wanted: its mean over the weather, $\mathbb E_\omega U(\kappa,\omega)$, for *every* system of the law, not for one.

**Lemma 148.** *Let $\kappa_1,\kappa_2,\dots$ be recorded states of a chain and $\omega_1,\dots,\omega_Y$ years with events, drawn by §38.11 A independently of the chain, with weights $W_y\le1/\alpha_0$. Then $\frac1Y\sum_yW_yU(\kappa_i,\omega_y)$ has the mean $\mathbb E_\omega U(\kappa_i,\omega)$ for every $i$, and variance at most $\mathbb E_\omega U^2/(\alpha_0Y)$. The law of the capacities is not touched.* *Proof.* Lemma 145 (b) for fixed $\kappa_i$; $\mathbb E_q[W^2U^2]=\mathbb E_\omega[WU^2]$. $\square$
- So adequacy is a calculation *after* the run, at recorded states, with years the capacities have never seen. That matters: a system judged on the years it was built for looks too safe.
- The result is a distribution over near-optimal systems: which of them, at nearly the same cost, are safe, and what they have in common. A standard studied in advance ("at most so much energy not served") can also enter the law as a limit or a price.
- Years with events are the efficient ones here even more than for the capacities, because nearly all years contribute nothing.

**Impact of one event.** The same years with and without the event, or with the event at another time, strength or place, at the same capacities: extra cost, energy not served, prices, stores before and after. The mixture gives the probability with it, *as good as the weather model's tail, which is its weakest part.* For a named event (December 2022) no probability is needed.

**Three things to settle first.**
1. *Hours of shortage are not defined by costs that are linear.* The energy not served in a lull is; when it falls within the hours linked by stores is free. The law spreads it over all of them: in December 2022 the shed price holds for some 140 hours. A standard in hours (three hours a year) needs a rule for how shortage is spread. Energy not served has no such problem.
2. *The centre's constant surplus.* Each node and hour carries about $1/(3000\,\beta_v)\approx0.09$ MWh of demand not served that is only the temperature, at 40 nodes some 30 GWh a year (estimated). Known and nearly constant, so it can be taken off, but it is as large as the standards themselves.
3. *Foresight.* The dispatch knows the lull and fills the stores. Its cost is a lower bound for every way of running the system without that knowledge.

**How much shortage does foresight hide?** Exact example (`scripts/check_foresight_shortage.jl`, 8 s; the systems of §38.11, 60, 60 and 40 years). The same capacities and weather, knowing the year, only the week that begins, or only the day; beyond that the expected value of stored energy for the season is known. Energy not served, against that with full knowledge:

| store | knows the week | knows the day | days with shortage (year, week, day) |
|---|---|---|---|
| 2 days | 1.9 ± 0.2 times | 3.8 ± 0.5 times | 2.0, 2.5, 2.9 |
| 2 weeks | 1.05 ± 0.01 | 1.2 ± 0.1 | 2.3, 2.5, 2.5 |
| 5 weeks | 1.1 ± 0.04 | 1.5 ± 0.2 | 1.1, 1.2, 1.2 |

- Small for the long stores, because an operator who knows the season keeps them full; large for the short one, which can be empty on the wrong day. *I had expected about a factor 2 for all, from the column "levels drawn" of §38.11; that was wrong, a store is not run blindly.*
- One place, made-up numbers, an operator who knows the statistics perfectly: a direction, not a size for Europe. For the real model the two dispatches would give a range, not strict bounds: a real operator has forecasts beyond a day, but knows the statistics less well.

**What the model lacks for adequacy.** Outages of plants and lines (nuclear, hydro and thermal plants have constant availability), bad hydro years, reserves, and at 40 nodes most of the grid's bottlenecks. Outages are one more random input: independent, or with a common cause as in France in 2022, they join the mixture of §38.10 as further parts, with exact weights.

**Asked for now** (cheap while H120 runs): demand not served per node and hour and the store levels at the start of each week, beside the hourly prices.

## 38.14 The weather model as built: whole years from weeks, with events at the energy model's prices
*31 December 2026, 22:54. The model of §38.10 and §38.11 A for whole years at 40 nodes, hourly. Written and checked against the real weeks; no dispatch of a synthetic year yet. Not refereed.*

**The model** (`scripts/weather_model.jl`; fit 20 s, `fit_weather.jl`). A week is demand, onshore, offshore and sun at all nodes and hours, 23 016 numbers in GW at the law's mean capacities, weeks aligned by weekday, less their season (three harmonics). Coordinates $z$: first six price patterns of recorded dispatches, then principal components, 30 in all, together 0.68 of the variance. $z_w=\varphi\,z_{w-1}+e_w$, $e_w$ from a mixture of three Gaussians with shares by season. The rest comes from a real week of the season that is near in $z$. The irregularity of demand (own less modelled 2013) comes from a week of 2013 at most three weeks away, *anew for every week, so years no longer share one.* Wind is not cut at its limits but mapped, per node and season, to the distribution of the real hours, then the region's total likewise; the sun by a factor.
- Number of parts by left-out years (22 years of NASA POWER): log-likelihood per week for 1, 2, 3, 4, 6 parts −38.5, −37.5, −37.5, −37.7, −38.1.
- Weeks remember little of the week before, beyond the season: correlations of −0.2 to 0.3.

**Lemma 149** (events when weeks remember). *Let $s_{jw}(z_w)=b_{jw}+a_j\cdot z_w$ be the cost of week $w$ at the prices of pattern $j$, $F=\sum_{jw}e^{\lambda s_{jw}}$ and $N=\mathbb E_\rho F$. (a) $\Lambda_{jw}=\mathbb E e^{\lambda s_{jw}}=e^{\lambda b_{jw}}\prod_{i\ge0}\mathbb E\,e^{\lambda(\varphi^ia_j)\cdot e_{w-i}}$, each factor a sum over the parts in closed form; $N=\sum_{jw}\Lambda_{jw}$. (b) The law $\rho F/N$ is drawn exactly: $(j,w)$ with probability $\Lambda_{jw}/N$, then every $e_{w-i}$ independently from its mixture tilted by $\lambda\varphi^ia_j$. (c) With a share $\alpha_0$ of plain years the exact weight is $1/(\alpha_0+(1-\alpha_0)F/N)\le1/\alpha_0$.* *Proof.* $a_j\cdot z_w=\sum_i(\varphi^ia_j)\cdot e_{w-i}$, the $e$ are independent, and $\rho F$ is the sum of the $\rho e^{\lambda s_{jw}}$. $\square$ So the season in which an event falls, the pattern and the build-up in the weeks before come out by themselves. *As built:* every pattern has its own $\lambda_j$, a strength in spreads of its score in winter, and the same share of the events, $F=\frac1J\sum_j\sum_we^{\lambda_js_{jw}}/N_j$: a shortage at 3 000 EUR/MWh would otherwise drown all other patterns. The lemma holds term by term.

**Checks.**

| cost of a winter week at the prices of the dearest recorded week of 2013, bn EUR | real, 22 years | model, 100 years (two seeds) |
|---|---|---|
| median; 95 %; 99 % | 7.4; 11.6; 12.4 | 7.2; 11.6 to 11.7; 12.9 to 13.1 |
| dearest week of a year, mean and spread | 11.8 ± 0.6 | 11.7 to 11.9 ± 1.0 to 1.2 |
| dearest of 22 years | 12.8 | 13.6 to 14.3 |
| demand less wind and sun, winter hours, 99 and 99.9 %, GW | 205, 221 | 206 to 207, 226 to 227 |
| onshore, mean over the year, GW | 57 | 56 to 57 |

- *Faults:* the worst weeks are 7 to 12 % too dear and vary twice as much from year to year as the real ones, and the highest hours of demand less wind and sun are some 5 GW too high. §38.12 shows what a few GW do, *so the model probably pays gas too much; prediction 15, made before, allows a factor 1.5 and may fail for this reason.* Small steps at the ends of the weeks. An event of more than two weeks comes out only by chance.
- These scores say how well weeks are drawn, not how dear a year is. That is for the dispatch.

**What events buy** (`check_weather_model.jl`; a payment that begins at a score reached in one year of ten; 100 lists of 30 years each; mean weight 1.00 ± 0.01 in all). Error of the mean payment from one list:

| 30 years | plain | half with events, strength 2 | 3 | 4 | 0.7 with events, 3 |
|---|---|---|---|---|---|
| error | 74 % | 39 % | **25 %** | 41 % | 21 % |

Strength is counted in spreads of the score in winter; 3 is taken, half and half. 30 such years are worth some 260 plain ones *for a payment that follows this score;* for shortages in the full dispatch it will be less.

**With the prices of the shortages** (1 January, 00:14): six patterns, week 50 of 2022, weeks 2 and 1 of 2003, 1 and 2 of 2010, 4 of 2013. The checks as above, with these and two more: the dearest of 22 years 3 to 11 % too dear for the three shortages; the error of a rare payment from 30 years 71 to 74 % plain, 29 to 37 % with half of them events (now spread over all patterns). 60 years are drawn; their dispatch at fixed capacities against the real years is the next step (X82 g1, predictions 15 and 16).

**Second version, 1 January, 03:08** (after the first 11 plain years of the first version had gone through the dispatch: six of them paid gas 2.5 to 5 times its cost, of the 22 real years with one irregularity three). *The fault* was not in the lulls but in their sharpest hours. The hourly prices show shortages of 60 hours with demand up to 285 GW, pumped storage half full at their end, a part of them at single nodes: power was missing, not energy. The scores above, sums over a week, could not see it. *The remedy:* demand, per node and for the region, and last the region's demand less wind and sun, hour by hour, are mapped to the distribution of the real hours of the season, as the wind was. Yearly highest values, mean over the years and 90 % quantile, GW (`check_weather_peaks.jl`):

| demand less wind and sun | 1 h | 6 h | 24 h | 60 h | 168 h |
|---|---|---|---|---|---|
| real, 22 years, irregularity drawn | 230, 238 | 216, 225 | 186, 195 | 180, 191 | 160, 168 |
| first version | 239, 252 | 224, 235 | 191, 203 | 180, 197 | 156, 170 |
| second, two seeds | 227 to 230, 236 to 237 | 216 to 219, 225 to 226 | 185 to 187, 199 | 174 to 178, 191 to 194 | 153 to 155, 167 to 171 |

Single hours beyond the real 22 years no longer occur before the irregularity is added; longer stretches beyond them do. The exact weights are untouched, since the mapping is the same for plain and event years.

## 38.15 Finding new expensive weather, across scales
*1 January 2027, 08:41. The user: "The point of the weather distribution is that its support is a bit wider than the historical record and we can explore expensive weather close to real weather. Do we have a setup that can discover novel compound weather that is challenging? Including situations that occur across scales e.g. combine seasonal patterns with intense weeks?" On paper, with two small checks; not built.*

**What the model of §38.14 does and does not do.**
- *Within a week, yes, in part:* new combinations of regional wind, sun and demand, and calm spells of days beyond the record. Single hours stay within the record by construction, and the finest part of every week is that of a real week.
- *It looks where shortages are known:* the events are tilted along six recorded price patterns. A new kind of shortage appears only by chance.
- *Across scales, no.* An event is one week. And the slow part of the weather is **narrower than the record, not wider:** spread over the years of the mean of demand less wind and sun over 1, 4, 13, 52 weeks, model over real 0.93, 0.84, 0.82, 0.73 (30 synthetic against 22 real years, each ratio good to some 15 %).
- *Water is missing:* the inflow to reservoirs is constant in the network model, so a dry year does not exist.

**Lemma 150** (a year's prices bound every other year). *At fixed capacities let $v(b)=-\log Z(b)$, $b$ the net load of all nodes and hours. $v$ is convex, its slope is $\beta p(b)$ with $p$ the mean prices, so $v(b')\ge v(b)+\beta\,p(b)\cdot(b'-b)$ for every pair of whole years. The same holds for the centre, with its own value and prices.* *Proof.* $Z(b)$ is the integral of a log-concave function of $(x,b)$ over $x$ (Prékopa); the slope of the limits' positions is their mean price. The centre's value is the minimum over $x$ of a function convex in $(x,b)$. $\square$ The prices of a whole year hold what every store does in it: a calm October is dear in them if a January empties the store. **So the whole-year price pattern is the measure across scales,** and it comes from the energy model alone.

*Check* (`scripts/check_weather_cuts.jl`, 43 synthetic years, one set of capacities): no bound is violated. They are far from tight (at least 8 bn EUR below, where the years differ by 2.9 bn), since the hours of two years do not fit together; but the best bound from the other years **ranks the years like their true value, 0.90; with the dearest week of each pattern alone 0.62.** Most of what the single week misses lies in the other 51. *Added 08:51:* that holds for the cost of dispatch. **For what backup earns the single week is the better score** (0.77 against 0.61), so both kinds of pattern are needed: [40](40_expensive_weather.md) §40.4.

**What to build.**
1. *Events over a whole year.* $s_j=b_j+\sum_wa_{jw}\cdot z_w$ with the slopes of all 52 weeks is still linear in the independent $e$, so Lemma 149 holds as it stands: closed form, exact draw, exact weights at most $1/\alpha_0$.
2. *A slow part of the weather:* a few numbers per season and year, drawn first, shared by all nodes, fitted to the real anomalies over 4 to 52 weeks; also Gaussian, so also in closed form. Needed before any statement on seasons. Its width is known from few years only, so it should be tried at the real width and somewhat above it. ERA5's 86 years help here.
3. *The search.* Draw years along the known patterns, dispatch them, take the prices of those that came out dearer than their bounds suggest (less the usual gap) as new patterns, draw again, until no new pattern appears. Because every dear place is a maximum of a convex function under a Gaussian's penalty, there are many of them, and each start finds its own: $z=\mu+\lambda\Sigma\,\nabla v(z)$ at its end. Weights stay exact in every round, so nothing found distorts the law.
4. *How far from real weather:* for every find its likelihood under the model beside that of the real years, the nearest real spell at each scale (week, month, season), and what the energy model pays for it.
5. *Inflow as weather,* before statements on dry years.

The search needs dispatches at fixed capacities only, some minutes a year on a card at 40 nodes, so it is not bound to H112.

## 38.16 Third version of the weather model: 86 years, today's climate, memory, events of whole years
*1 January 2027, 09:28. Steps 1 and 2 of §38.15's list. Built and compared with real weather; no dispatch yet. Not refereed.*

**How much slow weather is there?** (`scripts/check_slow_weather.jl`, ERA5 1940 to 2025.) Correlation of demand less wind and sun with itself one, two, three weeks later: 0.28, 0.07, 0.03; beyond that within the error (0.015). A slow part with a memory of 4 to 40 weeks explains 5 % of what is left at lags 5 to 20. **Real seasons are sums of nearly independent weeks with a memory of two or three.** The second version lacked that memory (0.16 after one week), since each coordinate remembered only itself. So §38.15 was wrong in its remedy: not a separate slow part is missing but the weeks' influence on each other. A dark autumn before a hard January is mostly chance, and a model with the right weeks draws it with about the right frequency.

**What is new** (`fit_weather_2.jl`, 1 minute; `weather_model.jl` still draws the same years from the old fits, weights equal to the last digit).
1. 86 years instead of 22; 40 coordinates, four parts (log-likelihood on left-out years −48.6, −47.4, −47.0, −46.9, −46.9 for 1, 2, 3, 4, 6 parts).
2. *Climate:* demand moved to 2025 by its linear trend, −8.4 ± 1.2 GW in winter over the 86 years, the same from 1940, 1960 or 1970 on: warming. Wind and sun are not moved: the winter wind's trend is +5.7 ± 2.8 GW from 1940 but −1.0 ± 5.6 from 1970, the sun went down and up again.
3. *Memory* as a full matrix, one for weeks 44 to 10 and one for the rest. Explained of a week's variance along the price patterns, on left-out years: 19 %, before 3 %.
4. *A slow part in winter* is foreseen, with a width one can set. At the real width it is not distinguishable from chance, so none is used.
5. *Patterns* from the eight years that pay most or fail deepest (1985, 1963, 1968, 1997, 1969, 1987, 1941, 1960): of each its dearest week **and its whole year.**
6. The correction to the real hours is made with years whose mean is the model's own, which takes 2 to 3 GW of chance out of the winters.

**Lemma 154** (events of a whole year). *Let $x_w=\Phi_wx_{w-1}+e_w$ with independent $e_w$ from mixtures, and $s=b+\sum_wa_w\cdot x_w$ the cost of a year at the prices of another one. With $t_w=\Phi_{w+1}^{\sf T}t_{w+1}+\lambda a_w$ backwards from the last week, $\mathbb E\,e^{\lambda s}=e^{\lambda b}\prod_w\mathbb E\,e^{t_w\cdot e_w}$ in closed form, and $\rho\,e^{\lambda s}$ is drawn by tilting every $e_w$ by its $t_w$. So a year may have several kinds of event in its mixture, single weeks and whole years, with exact weights at most $1/\alpha_0$.* *Proof.* $\lambda\sum_wa_w\cdot x_w=\sum_wt_w\cdot e_w$ by the recursion; the rest is Lemma 149. $\square$ $t_w$ is the worth of a change of the weather in week $w$ for everything after it.

**Finished weather against the real years moved to 2025** (`check_weather_levels.jl`; without the irregularity of demand; highest mean of a year, median | 90 % | 98 %, GW):

| demand less wind and sun | 1 h | 24 h | 60 h | 1 week | 2 weeks | 4 weeks | 13 weeks |
|---|---|---|---|---|---|---|---|
| real, 86 years | 224, 238, 244 | 179, 188, 197 | 173, 184, 191 | 153, 163, 170 | 141, 153, 158 | 125, 142, 147 | 106, 118, 121 |
| model, 172 years | 224, 236, 243 | 181, 194, 202 | 173, 187, 196 | 149, 166, 172 | 137, 154, 161 | 123, 137, 149 | 104, 117, 122 |

Spread of a year's mean 4.3 | 4.4 GW (second version 0.73 of the real one). Dearest week at the eight recorded prices: within 4 % up to the 98 % quantile. *Left:* January and February differ a little less between years than they did (12.8 against 15.1 ± 1.2 GW).
**What events buy:** error of a payment that begins where one year in 50 does, from 60 years: plain 100 to 145 %, half with events 37 to 58 %, seven in ten with events 35 to 61 %, about alike for weeks and years.

**After the dispatch, 1 January, 11:41:** predictions 24 and 25 wrong, 26 right (NEXT_EXPERIMENTS X82 (h); theory/40 §40.8). Gas earns twice what the real years pay, and the events do not make its error smaller than that of the 86 real years. 1 000 drawn plain years against the real ones, highest 60-hour mean of demand less wind and sun at 90, 95, 98 %: 185 to 187, 190 to 193, 194 to 196 GW against 184, 187, 191; over one week 164 to 166, 167 to 171, 169 to 175 against 163, 167, 170. *The table above showed it before the dispatch; I did not read it as the warning it was.* What the events do buy grows with the rarity: for "more than a day at 5 %" the 80 years are worth as many plain ones at today's backup, twice as many at 10 GW more, 4 times at 20, 9 times at 30.

*Still missing:* inflow as weather; the loop that takes new patterns from drawn years; a measure of the distance to real weather. *Its support is wider than the record by combination, not by more extreme single hours* (those stay within the real ones by construction).

## 38.17 Learning from finished years where to draw
*1 January 2027, 10:00. After the dispatch of all 60 years of the second version. Not refereed.*

**Scale the weights.** Their mean over a list is 1 only on average (here 0.98), and left as they are their scatter enters every result: onshore wind, 0.99 in every plain year, came out as 0.97 ± 0.08. Divided by their mean: 0.99 ± 0.01. The same holds for a list of years in the sampler, where the sum of the weights is the strength of the whole weather term: **weights of a list are to be scaled to the mean 1.**

**Lemma 155.** *Let years be drawn from $\rho\,q_\alpha$, $q_\alpha=\sum_k\alpha_kF_k$, $F_0=1$, $\mathbb E_\rho F_k=1$. The variance of the weighted mean of $x$ is to leading order $\frac1nV(\alpha)$, $V(\alpha)=\mathbb E_\rho[(x-m)^2/q_\alpha]$, convex in the shares $\alpha$. From years drawn with any other shares $\alpha'$ and weights $W=1/q_{\alpha'}$, $\frac1n\sum_yW_y(x_y-m)^2/q_\alpha(\omega_y)$ is an unbiased estimate of it for every $\alpha$ at once.* *Proof.* $1/t$ is convex and $q_\alpha$ linear; change of measure. $\square$ So shares and strengths are learned from what the energy model returned, without a new dispatch, and the results stay exact whatever was learned.

**Result** (`scripts/learn_events.jl`; $x$: income of gas). Error of the mean from 60 years: plain 0.20; half with events of strength 1, 1.5, 2, 2.5, 3: 0.19, 0.17, 0.16, 0.15, 0.15; the best shares 0.14. **A flat optimum: strength and share hardly matter, the score does.** 1.8 times fewer years than plain ones, not the 9 times that a payment following the score would give (§38.14). One year, 5047, carries 55 % of the error: gas 10 times its cost at weight 0.7, *not foreseen by any of the six patterns.* That is the case for step 3 of §38.15: its prices are a new pattern. The third version (§38.16) has patterns of eight other years and whole years; whether it foresees better is prediction 25.
