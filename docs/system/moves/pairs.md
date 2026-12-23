# Pair moves: balanced shifts between two units

Pair moves shift injection between two units so that the nodal residuals stay fixed inside
the boxes. This document covers the same-node pair, the cross-node pair with global flow
re-routing, its localized versions, and the storage–generator pair across two steps. The storage pairs
across nodes (`sxpair`, `sxlong`), which use the localized re-routing templates of `xloc`, are in
[storage.md](storage.md). See [README.md](README.md) for the other families.

## `pair`: two units at one node

**Direction.** A node $n$ and two distinct units $u_1, u_2$ at it, uniformly; their
utilizations change by $\Delta\omega_1 = t/\kappa_1$ and $\Delta\omega_2 = -t/\kappa_2$, so
$t$ MW of injection move from $u_2$ to $u_1$. The node residual is unchanged while both stay
in their boxes.

**Selection.** Units and $\kappa = Ak$ depend on $(k,x)$ only; the move is skipped if
$|\kappa_i| < \kappa_{\min}$. **Compensation.** None needed. **Cost.** Two unit terms and
one balance term. **Use.** Re-dispatch between technologies at a node (merit order) near
equilibrium. Rate 0.25. **Device:** `:pair`, every pair of dispatchable units at a node, masked
where $\kappa < \kappa_{\min}$.

## `xpair`: two units at different nodes

**Direction.** Nodes $n\ne m$ in the same AC component, one unit at each, injection $+t$ at
$n$ and $-t$ at $m$ as for `pair`, and the angle change $\Delta\theta = t\,L^{+}(e_n - e_m)$
that re-routes the flow through the network ($L$ the line Laplacian), so every nodal
residual is unchanged. The re-routing is solved with sparse Cholesky factors of the grounded
Laplacian per component (`GridSolver`).

**Cost.** The angle change is dense: every line of the component, $O(N)$ per move. Rate 0.03.
**Device:** missing; to be replaced by local re-routing templates.

## `gpair` and `rupair`: gas exchanges between any two nodes

**Status: missing** in the sampler: the kernels exist in array form (`device/src/gpair.jl`, test
`device/test/test_gpair.jl`) and are not scheduled or compiled. Models without line and link losses only.

**`gpair`.** One step, the gas units of two nodes $n\ne m$ drawn uniformly: $+t$ MW at $n$, $-t$ MW at $m$, the
flows re-routed by fixed columns (angles $L^{+}(e_n-e_m)$; a node of another AC component through a link that leads
towards the reference component, by a fixed way over several links if there is no direct one; the first link is drawn
without looking at the state). Nodal residuals are unchanged while both units
stay in their box. Jacobian 1; the exact draw is over the whole line, with all kinks of the line limits.

**`rupair`.** The line of `upair` ([storage.md](storage.md)) with the gas unit of any node $m$ as follower, its power
re-routed to the storage node at both steps. The invariants are $y_m - j/\kappa_m$ and the flows minus the
template times $j$; a shear, Jacobian 1.

**End kinds** (option `kinds`). Each end is the gas unit or the node's residual (no unit follows: dump or
unserved load takes the change), drawn with probability 1/2 without looking at the state; `rupair` can take an
independent node and kind for each of its two steps (`follow = :free`). At a residual end the utilization is itself
the invariant; the Jacobian stays 1.

**Cost. Status: deviation** from the scaling rule: $O(N\log N)$ per draw; with a draw per node and step,
$O(TN^2\log N)$ per sweep (`rupair` in addition the $O(T)$ range scan of `upair`).

## `gnear`: gas exchanges with a near partner

**Status: missing** in the sampler: the kernel exists in array form (`device/src/gnear.jl`, test
`device/test/test_gnear.jl`) and is not scheduled or compiled. Models without losses only.

**Selection.** The node $n$ uniform over the gas nodes, one of the cells of the node tree that contain $n$ with
probability $\propto 1/\text{size}$, the partner uniform in that cell; drawn without looking at the state.
**Direction.** That of `gpair`, with the flows re-routed on the cell and one line hop around it (zero angle change
outside); the gas units of the ring nodes take what leaks. Cells across AC components use the global move of `gpair`.
**Compensation.** None (a fixed direction). **Cost.** $O(|D|\log|D|)$ per draw, $|D|$ the domain;
$O(TN\log N)$ up to logarithms per sweep at one draw per node and step.

## `gcell`: tilt exchange of gas between two halves of a cell

**Status: missing** in the sampler: the kernel exists in array form (`device/src/gcell.jl`, test
`device/test/test_gcell.jl`) and is not scheduled or compiled. Models without losses only.

**Direction.** One step, one internal cell of a fixed binary tree over the nodes: the gas units of one half gain $E$
MW in total, those of the other half lose $E$, each half by one common shift of the logits of its utilizations. Only
units strictly inside their box take part. The flows follow by a fixed linear operator (the whole component, or the
cell with a halo of one line hop or of half the cell's extent (`grown_halo`), where the gas units of the ring take what leaks). **Compensation.** The log-Jacobian
$\sum_i\log w_i-\log W$ per half, $w_i=\kappa_i y_i(1-y_i)$, $W=\sum_i w_i$. **Draw.** Slice sampling on the
interval of feasible $E$. **Cost.** $O(TN\log N)$ per sweep with the local operator below a bounded number of
global top cells; $O(TN^2)$ with global operators.

## `gloop`: loop flows over the DC links

**Status: missing** in the sampler: the kernel exists in array form (`device/src/gloop.jl`, test
`device/test/test_gloop.jl`) and is not scheduled or compiled. Models without line and link losses only.

**Direction.** One step, one independent loop of the graph whose nodes are the AC components and whose edges are the DC
links (a fundamental cycle basis; a link inside one component is a loop by itself): $t$ MW over one link, back over the
others and the AC lines, with the angle change that carries the links' injections. No unit output and no nodal residual
changes. **Compensation.** None (a fixed direction). **Draw.** Exact over the part of the line on which every link of the
loop is within its capacity, with the kinks of the line limits; a state outside stays.
**Cost.** $O(L)$ per draw, every loop once per step: $O(TKL)$ with $K$ loops (7, 22, 3 at 40, 76, 256 nodes).
**Status: deviation** from the scaling rule if $K$ grows with $N$; it then needs a local return or a bounded number of
loops per step.

## `xloc` and `xlocc`: localized cross-node pairs

**Direction.** A node $n$ uniformly, a partner $m$ uniformly among the nodes within
`xloc_partner_hops` hops (default 1), one unit at each, injections $\pm t$ as for `xpair`.
The re-routing is solved only on the ball $B$ of nodes within `xloc_ball_hops` hops of $n$ or
$m$ (default 0: the pair only), with zero angle change outside $B$:
$L_{BB}\Delta\theta_B = e_n - e_m$. Every node of $B$ keeps its residual; a small dipole leaks
into the first layer of nodes outside $B$. The templates (partners, ball angles, leak nodes
and their requirement changes) depend only on the network and are built once
(`xloc_directions`). If $B$ is the whole component the exact global re-routing is used.

**Compensation.** `xloc`: none, the leak goes into the residuals of the leak nodes. `xlocc`:
the leak is compensated share-preservingly at every leak node, with the Jacobian step.

**Cost.** The lines of the ball and its boundary; at 256 nodes 4.7–8 times more mixing per
microsecond than `xpair`. Rates `xlocc` 0.08, `xloc` 0.04. **Device:** missing (planned as
local re-routing templates).

## `spair`: storage–generator pair across two steps (SoC form)

**Direction.** A node $n$, one of its storage units and two of its units $u_1$, $u_2$. The
state of charge at instant $\tau$ rises by $t$ (as a fraction of $hk$), which is extra
charging in step $\tau-1$ and less net withdrawal in step $\tau$; unit $u_1$ covers it at
$\tau-1$ with $\Delta\omega_1 = \kappa_s t/\kappa_1$ and unit $u_2$ gives way at $\tau$ with
$\Delta\omega_2 = -\kappa_s t/\kappa_2$, where $\kappa_s = kh/\Delta t$. Efficiencies are
left to the cost, so the direction does not depend on $v$.

**Compensation.** Unit rule. **Cost.** A linked two-step move: two storage terms, two unit
terms, two balance terms. Rate 0.3 in the SoC form. **Device:** `:spair`, with the units of
each site chosen on the host.
