# Review of 31 §31.23 (Lemma 65, Prop. 66; Props. 63, 64)
2026-12-26, one reviewer with fresh eyes, text and script only. Shortened; what was done about each point is in brackets.

**Result.** No error of sign or factor. Lemma 65 and Prop. 66 are right for smooth $u$, and complete for simple polytopes with the repairs below. The main trouble: a store violates the hypothesis of Prop. 66 outright, and several summary sentences claimed too much.

| | verdict |
|---|---|
| Lemma 65 (a) | right, on every polytope. The fact that was missing: $w_a\tau n_a/u_a$ is a column of a weighted least squares inverse, bounded for all weights (Dikin, Stewart, Todd), so $\tau n_a=O(u_a)$, $p_a$ and $\|H\|$ are bounded and the flux vanishes |
| (b) | right |
| (c) | right; "all bounded $g_a$" is too weak, $g_a$ must have an integrable derivative ($C^1$ up to the walls is enough) [corrected] |
| Prop. 66 | algebra right, also if only some limits have a variable. With weights: $g_a=-w_a$, condition $w_a(2s_a-\ell_a)\ge\delta-Cw_au_a$, same bound [added] |
| existence of $u$ | a logarithmic solution exists at a wall; take the one of finite energy. For simple polytopes put $u_i=\lvert z_i\rvert^2$ near a face: $L$ becomes elliptic with smooth coefficients, the walls get codimension 2, ordinary regularity applies [added]. Non-simple polytopes: not shown |
| $c_p\le4$ for intervals, simplices, products | right for the flat law; sharp for every polytope with a facet in $G$ ($h=u^{-s}$, $s\to\frac12$). With costs $\delta=1$, $C=0$ does not carry over [corrected] |
| Prop. 63 | formula right; for a general $\varphi$ the smooth $u$ must be enough to determine $L$ |
| Prop. 64 | algebra right, given (H) and the regularity of $\psi$ |

**Counterexample to the hypothesis of Prop. 66.** $k$ changes with rooms $e_i\ge0$ and the level limit $\sum e_i\ge0$ ("from the start to full in exactly $k$ steps"). At $e_i=r$: $2s-\ell=(2-k)/(1+\omega)$ for the level of weight $\omega$, at every scale $r$. So for $k\ge2$ no $\delta>0$ works. "Full to empty in $k$ steps" fails too, and so do the tips of pyramids over a hexagon or a 12-gon. [31 §31.24]

**Too strong in the text** [all corrected]: "like a logarithm" is the *square* of one, about $2(\ln(1/d)/\pi)^2$; "the truth is 3 to 5" and "$K/c_p\le1.24$" rest on values below 4 that have not converged; averaged ratios of 1.9 to 3.6 for the store are lower bounds of a number that is at least 4, so **they say nothing**; costs have not dropped out of Prop. 66; the gap $\lambda_1$ enters as well; nothing supports "several stores and a grid need nothing new".

**Not checked:** regularity on non-simple polytopes and of $\psi$; the runs `plane`, `trial`, `line`, `formula`.
