# 12. The sparsity structure with capacities

2026-12-23. The project owner asked: *capacity limits bind an investment to all time steps, so the sparsity is not just a clean grid in space and time, right?*
Status: right. Notes 01 to 11 hold the capacities fixed; this note says what changes without that. Props. 9 and 10 are proved here, read by nobody else; §12.4 rests on small exact examples (`scripts/check_hub.py`, 10 s). Nothing was run on the real model.

**In short.**
- Each investable capacity is a **hub**: local in space, connected to every time step. The graph is (grid) × (cycle of steps, plus one hub per capacity).
- Counting arguments survive: a hub can be written as a store whose level never changes, and then the structure is a space-time grid again, with 5.5 more variables per node and step.
- Elimination: the capacities go last and add about 10 % to the height of the tree.
- Mixing is where the hub bites. Capacities and dispatch drawn in turn need of the order of $T$ or more rounds. If the dispatch follows the capacity with the right weights, the number of steps no longer grows with $T$ except like $\log T$, in the examples.
- The hub does not break the $TN\log TN$ rule: $O(N)$ capacities times $T$ steps is $O(TN)$. What can break it is how far the response spreads in the grid, the old open problem C.

## 12.1 What couples what

| coupling | reaches | in this model |
|---|---|---|
| balance, voltage law, AC lines | neighbouring nodes, one step | clean |
| DC links | distant nodes, one step | 8 at 40 nodes, 27 at 76: the grid is not quite planar |
| stores | one node, neighbouring steps, and the year closes to a cycle | clean, a cycle in time |
| **capacities**: $p_t\le k$, charging and releasing $\le k$, level $\le hk$; wind and solar as $\text{availability}_t\cdot k$ in the balance | **one node, all steps** | 219 at 40 nodes, 431 at 76, about 5.5 per node |
| CO₂ | all nodes, all steps | only a price, so no coupling. A hard cap would be one hub over everything |
| line expansion | two nodes, all steps | not in the model, but a typical use of PyPSA: [13](13_line_expansion.md). With fixed impedances one more hub per line; with impedances that follow the capacity no longer a linear program |
| several weather years | all years share the capacities | the hubs then connect the years too; given the capacities the years are independent |

Two facts make this structure tempting. **Given the capacities**, the steps are linked by stores only. **Given the dispatch**, all capacities are independent, one number each. So both halves are easy. §12.4 shows why taking them in turn is slow all the same.

As a matrix: block-tridiagonal in time (cyclic), with a border of $N_K$ columns for the capacities, an arrow. This is the structure Benders decomposition uses.

## 12.2 Counting arguments survive

**Proposition 9.** Let the dispatch have at most $q$ variables per node and step and $q_K$ capacities per node. If dispatch and capacities together represent the counterexample body of 08, Theorem 9 in $n$ dimensions, then $n\le9N(q+q_K)$, whatever $T$.

*Proof.* Replace $k_i$ by copies $k_{i,t}$ with $k_{i,t+1}=k_{i,t}$, and let step $t$ use its own copy. The solutions are the same, and every equation and limit now contains neighbouring steps only. Fold the cycle, so that steps $t$ and $T+1-t$ share a site: range 1 in time, at most $2N(q+q_K)$ variables per site of the time axis. Apply the proof of 10, Prop. 7 to cuts in time: the slab holds $|S|\le2N(q+q_K)$ variables, and $n\le\frac92|S|$. $\square$

- So capacities do not open the door for that construction either. As in 10, this disposes of one construction; it does not prove that the rest is harmless.
- *Correction to 10 §10.1:* the remark there forgot that the year is a cycle. The bound is 9, not $\frac92$, times the variables of a step.
- The copies explain the hub: **a capacity is a perfectly stiff store**. Its value must agree over the whole year, so no move that is local in time can change it.

## 12.3 Elimination

Order: inside a step first, then the store levels by bisection in time, **capacities last**. Every cut in time now holds $2N_s+N_K$ numbers. In 10, Theorem 11 (a statement about the graph only, so it holds as it stands)
$$h\le h_{\rm step}+N_s(\lceil\log_2T\rceil+1)+N_K .$$
- At $T=365$: 219 on top of 2 106 at 40 nodes, 431 on top of 4 374 at 76. The stores remain the larger part.
- Cost of a factorisation: $O(T(N_s+N_K)^3)$, linear in $T$ as before.
- *Dense directions:* a capacity at the top of the tree moves the whole year at all nodes, $O(TN)$ entries, so all of them cost $O(TN\,N_K)=O(TN^2)$ per pass. That is the same class as the stores: within the relaxed scaling rule, outside $TN\log TN$. They should be solved for when needed, not stored.
- *What is unavoidable is less:* a capacity must touch its own $T$ limits. For all capacities that is $N_KT=O(TN)$. If the response at each step stays within a halo of bounded size, the whole pass is $O(TN)$. Whether it does is problem C of [HANDOVER.md](HANDOVER.md).

## 12.4 Mixing

**Proposition 10.** Draw in turn the dispatch given the capacities and the capacities given the dispatch, both exactly. For every capacity $k$: $\ \mathrm{gap}\le\mathbb E\,\mathrm{Var}(k\,|\,\text{dispatch})/\mathrm{Var}\,k$.

*Proof.* The chain of the capacities is reversible with Dirichlet form $\mathbb E\,\mathrm{Var}(f|\text{dispatch})$. Take $f=k$. $\square$

**How small this is.** One unit with a gain of $\lambda$ per MW and step over its partner, capital cost $a=\lambda n_p$, so that the unit is scarce in about $n_p$ steps. One temperature.
- *Given the dispatch*, $k$ exceeds the largest output by an exponential amount: standard deviation $1/(\lambda n_p)$. One step out of $T$ suffices to block it.
- *On its own*, $k$ feels the load curve: with $\rho$ steps per MW near $k$, the variance is $1/(\lambda\rho)$, and $\rho=T/D$ for loads spread evenly over $D$.
- The ratio is $n_p^2\lambda/\rho$, for a base unit ($n_p=T/2$) $\ \lambda DT/4$.

**When the dispatch follows.** Move $k$ by 1 and the output of step $t$ by $w_t$. With distances $u_t$ to the capacity and $v_t$ to the limits of the partner, the best weights are $w_t=v_t^2/(u_t^2+v_t^2)$: steps where the unit is scarce follow fully, idle steps not at all, the few in between partly. The room is $1/\sum_t\frac1{u_t^2+v_t^2}$. Only the steps that are about to change sides limit it. These are the directions of 10, Theorem 11.

Below: rounds of drawing in turn (the inverse of Prop. 10), and $c(k)=\mathrm{Var}k/\mathbb E\,\text{room}^2$ of 11 §11.5 with the dispatch held and following. $D=10$ GW, $\lambda=0.1$/MW.

| load | $T$ | $n_p$ | spread of $k$, MW | given the dispatch, MW | in turn | $c$, held | $c$, following |
|---|---|---|---|---|---|---|---|
| even | 50 | 25 | 35 | 0.40 | 8 000 | 11 000 | 0.9 |
| even | 365 | 183 | 17 | 0.05 | 92 000 | 137 000 | 2.0 |
| even | 3 200 | 1 600 | 5.6 | 0.01 | 800 000 | 1 260 000 | 3.4 |
| even | 50 / 365 / 3 200 | 3.3 | 35 / 17 / 5.8 | 3.0 | 136 / 30 / 4 | 120 / 28 / 5 | 0.8 / 1.8 / 2.5 |
| flat | 50 / 365 / 3 200 | $T/2$ | 0.6 / 0.08 / 0.01 | 0.4 / 0.05 / 0.01 | 2 | 5 | 2.1 / 2.3 / 2.3 |
| flat | 50 / 365 / 3 200 | 3.3 | 3.0 | 3.0 | **1** | 8 / 57 / 483 | **7 / 51 / 432** |

- With following, $c$ grows like $\log T$ where the load varies.
- *The exception is the last row:* a flat peak, and a capacity paid for by a few scarce steps. All $T$ limits then stay equally close, and the hub behaves like the stiff store of 11 §11.2. The cure is the same: the plain draw of $k$ alone is perfect there.
- **In every row one of the two draws, alone or with following, has a number of at most 3.4.** So a sampler should have both. That is an observation on 14 cases, not a theorem.

**Capacities that compete must follow each other.** Two equal units, even load, the contrast $k_1-k_2$ (cheap to move, as between two technologies of similar cost):

| $T$ | spread, MW | $c$, both capacities and the dispatch follow | $c$, one capacity at a time, dispatch follows |
|---|---|---|---|
| 50 | 850 | 6.6 | 150 |
| 200 | 460 | 8.8 | 290 |
| 800 | 240 | 9.9 | 410 |

So the border is not a set of separate hubs. Neighbours that can replace each other have to be moved against each other, over several distances in space.

## 12.5 What this means for the theorems and the sampler
- *One temperature:* capacities and dispatch are one linear program, and all limits are linear in both. Theorems 7, 8 and 11 hold for them together (with a density that vanishes at the limits). Problem A of the handover, the flat density, needs one more kind of extra draw: the plain draw of each capacity.
- *The sampler as built* has two temperatures, and the capacities follow an averaged gradient. The hubs are then outside the dispatch, whose structure is the clean one. They come back in the question how the dispatch follows a capacity step, and there §12.4 says: neither holding nor full following, but the weights above. The averaging error is still open (problem D).
- *At one temperature the capacities hardly move:* 17 MW of 5 GW in the example. The wide spread of capacities in the ensemble comes from its second temperature.

## 12.6 Open
1. A bound on $c$ with both draws, for one capacity and a general load curve. The example suggests $C\log T$.
2. How far the response to a capacity reaches in the grid (problem C).
3. Stores as hubs: $k$ limits power and, through $hk$, the level at every step. Not in the examples.
