# 4. What stands between the proofs and the real target

The target at fixed weather and capacities is $e^{-\beta C}$, $C$ piecewise linear and (nearly, §4.3) convex, with Kirchhoff's voltage law on a meshed grid, storage losses and walls of 3 000 EUR/MWh. §4.1–4.3 are obstructions to proving mixing, §4.4 to
turning a proof into $TN\log TN$ *operations*, §4.5 concerns the rest of the ensemble.

**Later the same day:** [08_full_model.md](08_full_model.md) goes round §4.1–4.3 by a small change of the ensemble, a factor that vanishes at the limits. Then the whole dispatch mixes in $O(TN\log^2TN)$ draws, with constants free of the network and the temperature. Without that factor the obstructions below stand, and 08 Theorem 9 shows that they are real for linear programs in general. §4.4 and §4.5 are untouched.

## 4.1 Hard walls against overlapping moves (an obstruction of the method)

Both halves of the proof of Theorem 1 split the transport step $z=T(x)-x$ into pieces $\delta_j$ along the moves, and they ask for different splittings.

- *Entropy half.* It needs $\delta_j=A_jz$ with fixed matrices $A_j$: only then do the Jacobians combine (Step 4).
- *Energy half, at a wall.* $x$ and $T(x)$ lie inside the box, and $x+\delta_j$ must do so too, for every $j$. That holds if the splitting is **sign-consistent** (conformal): no piece moves a coordinate against $z$ or further than $z$. Such a splitting depends on the signs of $z$, so it is not linear.

For disjoint blocks the restriction $\delta_j=z_j$ is both. That is why Ascolani, Lavenant and Zanella can allow kinks that lie inside a block. For overlapping directions no linear splitting is sign-consistent, not even for one energy balance: the uniform pair splitting moves
$x_i$ by a multiple of $z_i-z_j$, so a unit at its lower limit with $z_i>0$ is pushed below it by every partner with $z_j>z_i$. The curvature $\kappa$ is the price for paying these violations with a smooth penalty.

For one energy balance the *statement* is nevertheless true (02 §2.1, by a coupling), so here the method fails and not the sampler. Wanted: an entropy argument for state-dependent, sign-consistent splittings. The discrete theory (02 §2.2) is one, but only where the
exchange property holds, which leads to §4.2.

## 4.2 Kirchhoff's voltage law on a mesh (an obstruction of substance for pairs)

**Worked out in [05_joint_exchanges.md](05_joint_exchanges.md).** Result: the obstruction belongs to the pair exchanges, not to the target. With joint exchanges that hold the binding lines, $n\log n$ is proved at low temperature away from degenerate steps. Steps near a change of basis: [06_near_degenerate.md](06_near_degenerate.md) (solved for one critical wall that all units press on, and for units of equal cost without lines; open in general). For smooth walls the choice of basis removes the network from the bound (05, Theorem 6).

Put gas outputs and line flows side by side: the possible changes form a subspace $W$, and every limit is a box on one coordinate. Every $z\in W$ is a sign-consistent sum of *elementary vectors* of $W$, those of minimal support (Rockafellar).

- **Transport network** (conservation only): the elementary vectors are exchanges between two units along a path, and loop flows. So between any two feasible dispatches there is always a feasible pair exchange or loop flow towards the other. This is what the exchange property, M-convexity and Theorem 2 rest on.
- **With the voltage law on a mesh** there are more: exchanges among $r+2$ units that hold the flow on $r$ lines fixed. When $r$ lines bind, pair exchanges can all be blocked while such a joint exchange is open.

Then not only the proof fails. At low temperature the law concentrates at a corner of the feasible set, where it looks the same at every $\beta$ up to scale, and the speed of pair exchanges depends on how the corner's edges lie to the moves; a sharp corner can make it arbitrarily slow. `check_blocks.py` has a small instance with
$D\cdot$gap = 0.036 where a transport network guarantees 1 (the median over the instances is 1.0, so such corners are not typical there). A theorem for the real grid must therefore contain a geometric constant of the network, or allow moves of more than two units. The second way is taken in 05. Circuit imbalance, a natural candidate for the constant, is a worst case over all bases without a useful bound (05 §5.2). At 76 nodes 2 to 13 of 130 lines are within 5 % of their limit in a step.

## 4.3 Smaller obstructions

- **No curvature.** A piecewise linear cost has none between the kinks, so the floor $H$ of Theorem 1 is zero. A small quadratic cost repairs it at the price of a changed target (admissible: ensemble.md §3.1 calls the density a modelling choice). A proof without it replaces the curvature floor by the covariance, with
  Klartag 2303.14938: done for the relaxation time in 08, Prop. 6.
- **Storage losses.** In Theorem 2 the number of blocks is no longer conserved. For Theorem 1 the round trip has a kink at zero power (charging and discharging lose differently), so a storage exchange with its gas follower is a bent line in the coordinates in which a gas exchange is straight; the theorem covers straight ones only. With the kink rounded the bend is
  bounded, so I expect a constant factor, not proved.
- **The cost is not quite convex.** In a step with surplus, more injection costs the dump price (5 EUR/MWh), so losses are welcome there and the kink of a store at zero power points the wrong way (slope $-5\eta^-$ to $-5/\eta^+$). It is weak, of the order $10^{-3}$ per MW after $\beta_v$ against 2.9 for a wall, but every result
  here assumes a convex $C$.
- **Stores without a unit at their node that can follow**, and pinned gas units (a third of the unit-steps at 76 nodes run below 1 %): the splitting of 01 §1.4 (d) uses the follower.
- **The regularity step of Theorem 1** has to be written out, and the proof read by someone else.

## 4.4 From draws to operations

By 01 §1.6 a budget of $O(\log N)$ dense draws per step cannot relax the coarse modes with single pairs, whatever the target. Three ideas, none built:

- *Only the lines that can matter.* An exchange moves at most the free width of the two gas units. A line whose slack exceeds that times its transfer factor cannot bind: skip it. How many lines remain per draw is not measured.
- *Response-shaped cells* (03 §3.3) whose halo grows with the cell: $O(\log N)$ work per step and node, 1–3 sweeps in the proxy. To prove it, one needs the decay of the localised response, as in the theory of localised multigrid bases, uniformly in the binding lines.
- *Langevin with a fast solver.* A preconditioned gradient step moves every scale at once for one near-linear Laplacian solve per step. Chen et al. 2408.13115 bound its bias per coordinate without a factor of the dimension, for smooth, strongly convex targets.

Theorem 2 has the same problem: a step weighs all partners.

## 4.5 Beyond fixed weather and capacities

- **Weather** moves by a process of its own that keeps its prior, whatever the dispatch does (ensemble.md §4), so it needs no convexity (and has none: the joint law of weather and dispatch is not log-concave). What is needed is that the dispatch keeps up with a weather change: a bound on relaxation, as above, plus one on how far a change throws it.
- **Capacities** follow their own temperature, $\beta_k\ll\beta_v$. With the physical reference measure (the one in `configs/`) their marginal is log-concave as far as the cost is jointly convex in capacities and outputs in MW: integrating out the dispatch keeps log-concavity. In the utilization measure the term $-n\log k$ is added, which is not convex in the
  right direction. The sampler does not run a Gibbs step on a joint density; it follows a noisy gradient averaged over the dispatch. So Theorem 1 does not apply; what is needed is an averaging argument (dispatch relaxed between capacity steps, error of the averaged score) and a preconditioner for the capacity marginal. One capacity couples all $T$ steps, so arguments
  from sparse interactions do not apply either.

## 4.6 A question left by the runs

Loop draws let the cost at 76 nodes fall by 10 million EUR in 200 sweeps, not finished (03 §3.4). Where does it level off, and do loops explain all of its slow part? A prediction, made before the diagnosis on the real states: [07_dump_exchange.md](07_dump_exchange.md).
