# 13. Line expansion

2026-12-23. The project owner, on [12](12_sparsity.md): *line capacity expansion is a typical use case for PyPSA.* Note 12 only says that it is not in the model.
Status: Prop. 11 is short and proved here, read by nobody else. The examples are one triangle of lines, solved exactly (`scripts/check_lines.py`, 2 s). Nothing was run on the real grid. That the limit becomes a fixed one on the angles was known in the project ([formulations.md](../docs/system/formulations.md) §3).

**In short.** There are two different problems, and the choice between them belongs to the project owner.
- **Impedances fixed** while the capacity varies, as in each single solve of PyPSA: still one linear program. A line is a hub like any other, and note 12 applies unchanged.
- **Impedances that follow the capacity**, the physical case: *at given capacities* the dispatch is exactly the problem of notes 01 to 11, so nothing proved there is lost. But dispatch and capacities together are no longer convex, and there can be several separate optima.
- With the project's two temperatures this moves the whole difficulty into the capacity chain, which has no time dimension.

## 13.1 Impedances fixed
$|f_{lt}|\le k_l$ is one more limit repeated over all steps. The hub sits on an edge, touches two nodes, and stays local in space.
- Numbers of hubs with all lines and links expandable: 306 instead of 219 at 40 nodes, 588 instead of 431 at 76.
- A limit on the total line volume, usual in PyPSA-Eur studies, is one constraint over all line capacities. It contains no time step: one more number at the top of the tree, or a price.
- DC links have no voltage law. For them this is the whole story.

## 13.2 Impedances that follow the capacity
A line of length $\ell_l$ has a reactance proportional to $\ell_l/k_l$. With the utilisation $\varphi_{lt}=f_{lt}/k_l$, in suitable units,
$$\varphi_{lt}=\frac{\theta_{it}-\theta_{jt}}{\ell_l},\qquad|\varphi_{lt}|\le1,\qquad\text{node }i\text{ loses and node }j\text{ receives }k_l\varphi_{lt}.$$
**The capacity has left the limits.** It now stands in the balances of its two end nodes only, where wind and solar capacities stand, with an "availability" $\varphi_{lt}$ that the dispatch chooses. The product $k_l\varphi_{lt}$ is what is not linear.

**Proposition 11.** Let $V(k)$ be capital plus least operating cost, $\pi_{nt}$ the prices (times the hours of the step).
1. At given $k$ the dispatch is a linear program on the unchanged grid, with limits on the angles that do not contain $k$. At given angles the rest, capacities included, is a linear program too.
2. $\displaystyle\frac{\partial V}{\partial k_l}=\text{capital}_l-\sum_t\varphi_{lt}\,(\pi_{jt}-\pi_{it})$, wherever $V$ is differentiable.
3. In the ensemble at given $k$, with measure $d\theta$ and the unserved load priced, the same holds for the free energy with the mean over the dispatch, and there is **no boundary term**.
4. $V$ is convex in the capacity of links and of lines that lie on no cycle, and in a common factor on all lines of a meshed block.

*Proof.* (1) By inspection. (2) Envelope theorem: $k_l$ occurs in two balances per step and nowhere else. (3) The domain of integration does not depend on $k$; differentiate under the integral. (4) On a cycle the voltage law reads $\sum\pm\ell_lf_l/k_l=0$. Without a cycle there is none, and flows and capacities form one linear program. With $k_l=\kappa k_l^0$ on the whole block the factor $\kappa$ cancels, and again everything is linear in $(f,\kappa)$; the least value of a linear program is convex in its parameters. $\square$

- In the injection measure add $T\log\det L_{\rm red}(k)$ to the log-density (formulations.md §3); its derivative is known in closed form.
- *What is not convex* is only the product of a change of capacity ratios within a mesh, a change of angles, and a price difference over the line. Without congestion there is no price difference.

## 13.3 Two optima, on three lines
Direct line AB (500 km, 1 GW), detour A–C–B (275 km each), AC with 1 GW; CB is expandable from 1 250 MW. In 5 000 hours B imports from A, in 1 200 hours C imports from B.
- A stronger CB draws more flow through the detour. That overloads AC and *lowers* what can be sent from A to B: Braess's paradox.
- In the other hours CB is what limits C.

| line CB, MW | yearly cost, MEUR |
|---|---|
| **1 250** (as it stands) | **669.7**, a local minimum |
| 1 980 | 678.7, the top between |
| **4 240** | **653.5**, the best |

As a transport model, and with a common factor on all three lines, the same case is convex, as Prop. 11 says.

**So the older remark that this bilinearity is "harmless for a sampler" (`docs/archive/sampling_formulations.md` §2) does not hold in general.** Conditional draws remain exact, but the density can have separate peaks. How much that matters is a question of temperature:

| | $1/\beta$ | height of the top above the poorer optimum, 9 MEUR |
|---|---|---|
| dispatch temperature, default $\beta_v=4\cdot10^{-5}$/€ | 25 000 € | 360 units: never crossed |
| capacity temperature, default $\beta_k=4\cdot10^{-8}$/€ | 25 MEUR | 0.4 units: not noticed |

- *At one temperature*, with $\beta_v$, Theorems 7, 8 and 11 fail for dispatch and capacities together, and any local move of the capacity can be stuck for good.
- *With two temperatures* only humps of several times 25 MEUR matter. Humps of many lines can add up, so this has to be looked at on the real grid.
- With whole circuits instead of continuous capacities, finding the optimum is NP-hard (Moulin, Poss, Sagastizábal 2010, abstract only). So nothing like a general $n\log n$ theorem can be expected at low capacity temperature. For continuous capacities I know of no such statement.

## 13.4 PyPSA's own procedure
`optimize_transmission_expansion_iteratively` solves with fixed impedances, sets the reactances from the new capacities, and repeats (read in the installed version). In the example above it finds the better optimum from all four starts tried.

*It does not solve the problem with following impedances in general.* Its condition is that the capital cost equals the shadow prices of the line's **own** limit. In Prop. 11 (2) every step with a price difference counts, whether the line is full or not. So it never extends a line beyond its own peak flow. But a larger line can pay because it draws flow away from a congested neighbour. Same triangle, AC with 3 GW, only the hours with 5 GW of demand at B:

| | line CB, MW | yearly cost, MEUR |
|---|---|---|
| optimum | 3 670 | 686 |
| end of the iteration, from all four starts | 2 455 | 750 |

At that end the true cost still falls by 67 000 € per MW and year. The case is constructed to show the effect. In a German case study Neumann and Brown 2019 found such heuristics within 1.5 % of an exact formulation with discrete circuits. They argue that a converged sequence of linear programs satisfies the optimality conditions. That needs the full linearisation, including the change of the impedance, which the update leaves out.

## 13.5 What it means for the sampler
- **Dispatch:** nothing changes. Clean grid, the capacities are constants.
- **Capacity step:** the score of a line is $\sum_t\varphi_{lt}(\pi_{jt}-\pi_{it})$, from the prices at its two ends. Planning by gradients of this kind exists (Degleris, El Gamal, Rajagopal 2024): local optima, with bounds on the gap from a convex relaxation.
- **Following a capacity step is easier than for a unit:** hold the angles. All limits and the voltage law stay satisfied at every step, and only the balances of the two end nodes change, $2T$ numbers. Units at these nodes or an exchange across the line take that up, with the weights of 12 §12.4.
- **Everything computed from the impedances has to be renewed after a capacity step:** the angle patterns of pairs, joint exchanges and loops. The impedances are the same at all time steps, so this costs $O(N^2)$ once for $O(N)$ dense patterns, not once per step. For $T>N$ that is within $O(TN)$.

## 13.6 Open
1. **How rough is $V$ on the real grid?** Descend with the slope of Prop. 11 from far-apart line capacities on the 40-node grid with a few dozen steps, and compare the end points and the humps between them with $1/\beta_k$. Minutes of small linear programs. Not run.
2. A bound for the capacity chain if $V$ is convex up to an error $\Delta$: the simple one loses $e^{\beta_k\Delta}$ with $\Delta$ summed over all lines. Wanted: only the humps within one mesh count.
3. The averaging error of the two temperatures (problem D of the handover), now for a landscape that is not convex.
