*Review by a fresh referee, 1 January 2027. Read: 44 (all, §44.7 and §44.6 in detail), 43 §§43.2 to 43.5, reviews 24 and 25, `check_growing_start.py`, `check_own_flows.py`, `sectors/README.md`. Formulas re-derived by hand; own small checks at the end. "Proved", "checked" (numbers) and "suspected" are kept apart. Theorems 170 and 172 were not done again, only their use.*

# Review 26: from a cold start, the voltage law at a price, two stages

## Verdicts

| statement | verdict | one line |
|---|---|---|
| Theorem 182, law and number of single draws | **correct** | every step re-derived; small conditions to add (finding 8) |
| Theorem 182, "on $M$ processors … $(\ln)^{d+1}$ steps" | correct, **proof incomplete** | as written it gives $(\ln)^{2d+1}$; repair in two lines (finding 1) |
| Use of Theorem 172 in it | correct | one $K$ for all $\mu_i$, $K\ge2$, rate 1 per variable, $e^{-t/K}$ in $L^2$: all right |
| "Side by side": exactly the same law | correct | if the balances are numbered colour by colour; wording to mend (8) |
| Corollary 183 | **correct**, constants included | but the sentence about a rim does not follow from it as it stands (finding 6) |
| "What it covers" | **too wide** | buses of all Europe (oil, methanol, CO₂ in the air) are not covered (finding 2) |
| The same | **also too narrow** | hard power limits can stay, reservoirs without pumps are in (finding 3) |
| "Excess some $\frac1{\beta p}$" | plausible, checked; **the reason given needs a condition** | proof below for a higher price (finding 4) |
| "The work is $(NT)^{1+c'}$" on grids with long links | **wrong as a statement of use** | $c'$ is 1 for practically every grid (finding 5) |
| "In time the length is a number of store durations" | **wrong** | it grows like the *square* of the duration (finding 7) |
| Table against `check_growing_start.py` | confirmed | says nothing about maps or about time; "like its root" does not hold on (finding 7) |
| Corollary 174 and its use in §44.7 | correct | length of the meshes must be bounded too (2); remarks of review 25 not yet in the text (9) |
| Lemma 181 (1), (2), recursion, formula with free capacities | **correct** | checked on 300 random cases; two sentences around it too strong (finding 10) |

## §44.7: what was pressed on and holds
- *One $K$.* For single moves $C_j=4w_j^2\exp(\beta|c_j|w_j+\sum_{a\ni j}\mathrm{osc}V_a)$ and $L_j\le\beta|c_j|+\sum_{a\ni j}\sup|\partial_jV_a|$. Both only grow when terms are added, every partial sum is convex, the walls stay. So the $K$ of the full sum serves every $\mu_i$ (and every law with some variables held, which finding 6 needs). Theorem 172 is $\mathrm{Var}u\le K\,\mathcal E(u)$ for the generator $\sum_j(\mathbb E_j-1)$, hence $\mathrm{Var}P^tf\le e^{-2t/K}\mathrm{Var}f$. $u\in L^2$ is enough. $K_j=2(1+L_j^2C_j)\ge2$.
- *Density.* Each $\mathbb E_j$ is a projection in $L^2(\mu_i)$, so $P_B^t$ is its own adjoint and the density after $t$ is $P_B^tf$. $\min f\le1$ gives $f\le e^\omega$. (Sharper: $\mathrm{Var}f\le\sinh^2\frac\omega2$.)
- *Ways and clocks.* A difference on $S_i$ needs a ring outside $B$ and then rings at $k\ge r$ neighbours in turn; the last $r$ of them are one of $sD^{r-1}$ ways. The mean number of increasing $r$-tuples of rings is $t^r/r!$ also if a way visits a variable twice. So the bound holds (checked on 8 flows: true difference 400 to $4\cdot10^5$ times smaller).
- *Sum.* Second term $\le(\delta/M)^{2e^2}$, since $\omega\le e^2\omega$; first term $\delta/M$; half the sum is below $\delta/M$.

## Needs repair

**1. The time on many processors.** One colour: $t\,b\,r^d$ draws in each ball. With one processor per balance that takes $\mathcal O(\ln^{d+1})$ per colour, times $\mathcal O(r^d)$ colours: $\ln^{2d+1}$. The claim needs the draws *inside* a ball side by side as well. *Repair:* a draw has to wait only for earlier draws of its neighbours and itself. A chain of $k$ draws that wait for each other somewhere in the grid has probability at most $n(D+1)^{k-1}t^k/k!$, so with probability $1-\delta$ none is longer than $e^2(D+1)t+\ln\frac n\delta$, $n$ the number of variables (per colour; for all colours together one more logarithm of $r^d$). With one processor per *variable* of the active balls, $\mathcal O(M)$ in all: $\mathcal O(\ln)$ per colour, $\mathcal O(\ln^{d+1})$ in all, **with high probability.** Write it in.

**2. What is not covered: a bus for all of Europe.** Theorem 182 needs bounded $s$, $D$, $\omega$. By 43 §43.2 oil, methanol and CO₂ in the air have *one bus each for all of Europe*: one $V_a$ with $\mathcal O(N)$ variables, and everything is everybody's neighbour. Theorem 172 does not mind (slopes per variable stay bounded), so **"the class of Theorem 172" is not the class of Theorem 182.** "Any number of carriers" is therefore wrong for the sector model as it is. *Repairs:* such a bus at a price (another law, Lemma 165); or a bus per region with pipes of finite width between neighbours (then local, with the width in $\omega$).
- To be assumed as well: meshes of bounded length (Corollary 174 does not need it, here it enters $s$, $D$ and $\omega=\beta p_c\sum_{l\in c}x_lF_l$); a bounded number of $V_a$ per variable (for the colours; terms with the same $S_a$ can be merged).

**3. What is covered and is not said.** Let the *balance of the level* give way instead of the power limit. Variables charge $h\in[0,\bar h]$, release $r\in[0,\bar r]$, level $x\in[0,E]$, a box with **hard** limits; one more term $\beta(p_xz^++q_xz^-)$, $z=x_t-kx_{t-1}-\eta h+\frac r\eta-\text{inflow}$: convex, four variables. All assumptions hold (proved, same words as for a bus).
- This is what the sector model does already where a store hangs on a bus of its own, since every balance there has ways out at a price (`sectors/README.md`, `ways_out`). So for it "hard power limits: open" is not an obstacle.
- In this form (and in the one with a soft power limit) *reservoirs without pumps, inflow, standing losses, charging not available at every step, a given first level* are covered too: a level goes to $E$ alone, no neighbour has to help. The exclusions of §44.5 do not apply to single draws with soft balances.
- The form in the text softens **both** limits of the release. $r<0$ is taking from the bus through the release side: it fills the store at $\frac1\eta$ per MWh. That has to be said, and priced.
- Price of the level's balance: a MWh from nowhere in the store is worth up to $\eta p$. With $p_x=p$ it costs hardly more than not serving load; take $p_x\ge2p$.
- In both forms $\omega$ and $K$ contain $e^{c\beta pE}$ with the *energy* of the store, not its power: local, but for a seasonal store the worst number in the note.

**4. The excess over the power limit.** *"A further MWh never pays"* is a statement about the multiplier of the limit. With $q$ the price of the dump it is at most $p+\frac q{\eta^2}$ (the energy may have to be got rid of by charging less). So with $2p$ it is right if $q<\eta^2p$; always for a free dump.
*For the law* it is plausible: exact sums for one store (48 or 72 steps, hard charge, unit, $\beta p\bar r=5$ to 30, $\frac E{\bar r}=1.5$ to 16, $\eta=0.6$ and $0.95$, $q=0$ and $0.3p$) give $\beta p\times$ mean excess of 0.02 to 0.86 at the worst hour. At a price of $1.2p$, $2p$, $4p$: 0.64, 0.26, 0.07.
*A proof for a higher price $c$* (mine, seen by nobody). Take the move for the mean rooms of Corollary 171, $a_s=\frac12(1+\frac P{8E})^{-|s-t|}$ towards $\frac E2$ and $\tilde h$. It uses only the box, so also here $R_s\in[\frac7{16},\frac9{16}]\eta P$: no excess grows, and $e_t$ falls at the rate $w_t\ge\frac7{32}\eta P$, $w_t\le\frac12(\bar r+e_t)$. With $B=\frac12+\frac{8E}P\ge\sum a_s$ and $q\le p\le c$, $V$ falls at least at the rate $\beta(c-p)w_t-\beta p(\bar h+\bar r)B$ where $e_t>0$. From $\int\psi(e_t(S_\theta x))e^{-V(S_\theta x)}J_\theta\le\int\psi(e_t)e^{-V}$, $\psi\ge0$, $\psi(0)=0$, at $\theta=0$:
$$\kappa\,\mathbb E[\psi w_t]\le\mathbb E[\psi'w_t],\quad\kappa=\beta(c-p)-\tfrac{32B}{7\eta P}\bigl(2+\beta p(\bar h+\bar r)\bigr)\ \Rightarrow\ \mathbb E\,e_t\le\frac{32}7\,\frac{\bar r}{\eta P}\,\frac{\mathbb P(e_t>0)}\kappa\ \text{ if }\kappa\eta P\ge\tfrac{32}7 .$$
So for $c\ge c_0p$, $c_0$ a local number (some 300 for a store of 4 hours), the mean excess is a few $\frac1{\beta p}$ at most, whatever $N$ and $T$, and it goes to 0 like $\frac1{\beta c}$. (Checked by sampling in 40 small cases: $R_s$, the rate, the inequality.) With $2p$ it stays "checked, not proved".

**5. Grids with long links.** $c'=c\,e^2DK$ when a ball has $e^{cr}$ variables. As $K\ge2$, this is below 1 only for $c<\frac1{15D}$. A ball never has more than all variables, so the work is at most $(NT)^2\ln$, and that *is* the bound in this case: nothing is gained over a cold start. Say so.
- *The same for maps of any real size.* Smallest possible $K=2$, $D=10$, $\omega=10$, $M=10^8$, $\delta=0.01$: $t=56$, $r=4\,100$. Every ball is the whole map (some 200 steps across at $10^4$ nodes) and most of the year. The theorem is a statement for $\sqrt N\gg r$, $T\gg r$. "The constant" says "nothing can be used"; the sentence in bold, "has the answer yes", needs "as a statement about growth" beside it.

**6. A region with a rim.** Corollary 183 bounds covariances; that a region computed with a rim is right needs one step more. *Repair:* switch off the $m$ terms at the outer edge one by one. Each changes $\mathbb Eg$, $g$ on the region $A$, by $\mathrm{Cov}_{\mu_i}(g,f_i)$ with $f_i=d\mu_{i-1}/d\mu_i\le e^\omega$. So the law on $A$ is wrong by at most
$$m\Bigl(e^{\omega/2}e^{-2r/(e^2DK)}+4(|A|+s)e^{\omega}e^{-r}\Bigr)$$
for a rim of $2r$, and the same for given values at the edge instead of none ($K$ holds with variables held). $m$ is the edge *times the steps of the year*: the width needed grows with its logarithm, and with that of $|A|$, not with the continent.

**7. What was measured.**
- The quantity is right: for $t\to\infty$ the error is the distance of the laws of the two outermost flows. Rerun at price 3: same numbers. Finer flows (161 values instead of 41) change it by 20 % at most.
- *"About like its root":* at prices 30 and 100 the fall per step is 1.45 and 1.36. The length is 0.6, 1.0, 2.0, 2.7, 3.2 at 1, 3, 10, 30, 100: it levels off.
- A line has a finite length at every price, so this test cannot fail. It does not support the theorem's case, a map; there §44.6's own table (crowding doubles with the side at $L=10$, $q=30$) warns of much longer reach. Units are at their cheapest in the script, not drawn. Say both.
- *Time.* One store, a day's rhythm in the load, power 1, soft limits, length from the second eigenvalue of a day's transfer matrix: $E=16$, 32, 64 h gives 26, 101, 402 hours at price 1, 54, 251, 1 083 at price 3 (138, 850 for the first two at 10). That is $E^2$: a level half full wanders. So "a number of store durations" holds for day stores only; a store of 100 hours already reaches over months, a seasonal one over more than the year. (Checked for a store alone; with others at the node suspected to be shorter.) For cutting the year into pieces (36) this is the number that counts.

**8. Small additions to Theorem 182 and its proof.** $r$ rounded up to a whole number; $D\ge1$, $\delta\le1$; $n$ draws for the start; $M$ counts meshes and soft stores too. "Without neighbours in common contact": what is used is that what one step changes (up to $r-1$ steps away) is not read by the other (up to $r$): a distance of $2r$ is enough. Number the balances by colour *before* defining $\mu_i$. Then no term of another balance of the colour enters a conditional law, and the law is exactly the same.
- §44.3, row "start": what is closed is the cold start of *single draws* for a neighbouring law. As a start for the rounds of Theorem 169 it would need a bounded density of that law against $\pi$, which grows with $NT$. Say that it is another sampler.

**9. §44.6.** Nothing wrong found beyond review 25; its remarks are not in the text. The line "not refereed" can go. "$e^{4\beta p_cx_lF_l}$" holds for $k=2$ and equal prices, in general $e^{2\beta x_lF_l\sum_{c\ni l}p_c}$. "Level off, *as they must*": they must at some size, the bound does not say at 32². "A bounded number of sweeps" lacks "from a warm start". In §44.7 only $K$ and local terms are used, not the mean rooms: that use is right.

**10. Lemma 181.** (1), (2), the recursion, $Y$, the two positive terms for the capacities, "as built" ($e=\varphi K+(f-g')/h$, $F_a-J_a/h_a$): all right (proved by block elimination; $300$ random cases, error at the conditioning).
- *"No temperature in it":* true if $\|D\|$ and the rows of $E$ are bounded. Elimination with the largest entry per column does not bound $E$ (only $2^{n-1}$). Exchanges that enlarge the volume give $|E_{ij}|\le1$; else print $\max|E|$, as is done. $C_B$ regular needs every level to be movable by flows of $N$: fixed levels must be out.
- (1) is about $VQV^\top$. What is factorised is $W'_t$, and for it there is no bound; the text says so only after the table. Put it into the lemma.
- *"Every subtraction left takes the smaller share from the larger"* is not true in general. In $g_b=\rho_b-H_b\delta_b$ many loose levels together can take all but $\frac1{1+n_b}$ (at most three digits, no temperature). In $\delta_a=H_a^{-1}(\rho_a-g_a)$ two tight levels tied stiffly to each other lose without a bound. In a pair with pivots down to $10^{-14}$ this cost some $10^{-6}$ in the first pass and nothing after the second. So mend the sentence, not the code.

## Known or new? (from memory, not looked up)
The pieces are standard, the combination is short but not empty. *Corollary 183* is the classical "a gap gives exponential decay of correlations" for local dynamics: Holley and Stroock (1976, $L^2$ theory for the stochastic Ising model), Stroock and Zegarlinski (1992), Martinelli's lectures (1999); for quantum systems Hastings and Koma (2006). It should carry these names. *Theorem 182:* besides those named, Feng, Guo and Yin (perfect sampling from spatial mixing) and, for the same plan with quantum Gibbs states, Brandão and Kastoryano (2019, built up patch by patch from decay of correlations). I do not know it for kinked convex energies on boxes, with the gap from walls. New is that input (Theorem 172), as the note says.

## What I computed
Own code, numpy, two threads, some 45 s in all with the reruns; not kept in the repository.
- *Reruns:* `check_growing_start.py 3` and `check_own_flows.py`: as in the notes.
- *Excess:* transfer matrices over level and charge, 42 cases and three prices. *Proof of finding 4:* 40 random cyclic stores of 2 to 5 steps, $4\cdot10^5$ points each: $R_s$ never outside, rate never below its bound, left side at most 0.81 of the right.
- *Reach:* 12 random lines at prices 10, 30, 100 with 41 and 161 values. *Length in time:* eigenvalues of a day, one draw of the load.
- *Wandering bound:* 8 flows with 5 values, exact, $t$ up to 1, $r$ up to 4. *Lemma 181:* random matrices and the tied pair.

*Not checked:* the constants of Theorems 170, 172; Corollary 183 by numbers; the real cuts and the costs in (i); `check_voltage_price.jl`.
