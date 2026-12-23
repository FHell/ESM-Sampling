# Review 1: check of the critical proofs

2026-12-23, by a referee without part in the work. My list of weak points was made before opening HANDOVER §3.

## Verdicts

| result | verdict | decisive point |
|---|---|---|
| Theorem 7 (08 §8.3) | **correct** | needs two unstated hypotheses: $P$ has an interior, $\pi$ is integrable |
| Theorem 8 (08 §8.4) | **correct** | needs $k_a\ge C\log(m/\delta)$ at *every* limit, $C\approx675$ |
| Corollary with weights (11 §11.3) | **correct alone** | does not combine with Theorem 8 at the recommended weights (problem 1) |
| Theorem 11 (10 §10.3) | **correct**; the operation count drawn from it is **wrong** | factorisation left out (problem 2) |
| Theorem 1 (01) | **correct after a repair**, given here | the cited regularity result is for another map |
| Theorem 13 (15) | **correct after a repair** of assumption 3 | but assumption 2 can never hold for the rounds (problem 4) |
| Prop. 14 (15) | (a) **wrong as stated** for hard limits; (b), (c) correct where (a) holds | a direction that does not move the limit misses its share |
| Theorem 9 (08 §8.5) | **correct** | bounds the relaxation time of random scan with fixed probabilities, no more |
| Theorem 12 (14) | **correct** for $d\ge2$ | at $d=1$ the bound reads 0; write $\max(1,\log d)$ |
| README verdict, row 1 | **holds only with qualifications** | problems 1 and 3 |
| README verdict, row 2 | **operation count wrong** | problem 2 |

## Problems, most serious first

**1. The headline is not proved for the recommended weights.** README row 1: "any positive weight per limit will do (11)". It will do for the corollary, not for the count of draws. The corollary sets $k_a=\kappa b_a$ and gives $1+\kappa$ rounds. Theorem 8 needs $k_a\ge C\log(m/\delta)$ for each limit, because its step (2) locates every distance by its own $r_a$. Together $\kappa\ge C\log(m/\delta)/\min_ab_a$, so the proved count is
$$O\big(TN\log^2(TN)\cdot\max(1,1/\min_ab_a)\big).$$
With $b_a=2/T$ on level limits that is a factor $T$ more.

*The loss is real for this algorithm.* Take $T$ copies of one limit $u\ge0$ on a half line, weight $2/T$ and parameter $k$ each. Their Gamma variables add up to one with parameter $kT$, and by the sharpness remark of 08 the norm of a round is exactly $kT/(kT+2)$: $1+kT/2$ rounds.

With $b=2$ everywhere the count is proved, but 11 §11.2 calls that ensemble wrong for stores. With $2/T$ the stores are as open as at $b=0$: they need the extra draw along the level shift, and with it the unproved inequality of HANDOVER §4 A.
*Repair:* put $1/\min_ab_a$ into the row and drop "any positive weight will do".

**2. The operation count of Theorem 11 omits the factorisation.** 10 §10.3 and README row 2 give $O(TN\,N_s\log T\log^2TN)$ operations, "a factor $N_s$ outside [the rule] in space". $M$ depends on $x$, so every round needs a new Cholesky factor, $O(TN_s^3)$ by the note's own table (08 §8.6), and $O(\log TN)$ rounds are needed. That adds $O(TN_s^3\log TN)$. For $N_s\propto N$ it is of order $TN^3$: a factor $N_s^2$ outside the rule, and outside the relaxed $N^2T$ as well. README itself says $TN^3$ just below the table. The "$O(n+m)$ per level" also presupposes $W$ formed and stored ($nh$ numbers). The number of parallel steps is right, except that $h_{\rm step}$ is dropped.
*Not affected:* the number of draws. This is about scaling; at the sizes of 10 §10.4 the factorisation need not dominate.

**3. "Independent sample" is weaker than it sounds, and the first one costs more.**
- Theorem 7 bounds correlations: after $R$ rounds any two square-integrable functions of start and end have correlation at most $(k/(k+b))^R$. That, or total variation from a start *with bounded density*, is what $R=(1+k/b)\log(C/\epsilon)$ gives. A previous sample, once known, is a point and has no bounded density.
- Independence in total variation needs one more logarithm. For $n$ independent half lines ($b>3$), with $\varphi$ the normalised eigenfunction $1/u$, $n^{-1/2}\sum_i\varphi(x_i)\varphi(x_i')$ has mean $\sqrt n\,(k/(k+b))^R$ for the chain, 0 for independent pairs, and bounded variance. So $R\gtrsim\frac kb\cdot\frac12\log n$, and with $k\sim\log n$ this route costs $n\log^3n$.
- The *first* sample takes $O(\sqrt n\log n)$ stages (08 §8.4), so about $n^{3/2}\log^3n$ draws. README does not say so.

*Repair:* state "per sample with correlation $\epsilon$, after a first sample of $\tilde O((TN)^{3/2})$ draws". For averages over a run that is enough.

**4. An entropy version of Theorem 7 does not exist.** 15 §15.6 (5) names it as one of two ways to link capacities and dispatch. It is impossible for every $b,k>0$. One limit, $\pi\propto u^be^{-u}$, $\mu_\epsilon$ uniform on $[\epsilon,2\epsilon]$: $\mathrm{KL}(\mu_\epsilon|\pi)=(b+1)\log\frac1\epsilon+O(1)$. A round multiplies $u$ by at most $G'/G$, two Gamma variables whose laws do not depend on $\epsilon$. Testing with $-(b+1-\eta)\log u$ (Donsker–Varadhan) gives $\mathrm{KL}(\mu_\epsilon P|\pi)\ge(b+1-\eta)\log\frac1\epsilon-C_\eta$ for every $\eta>0$. The ratio tends to 1. By quadrature, $b=2$, $k=8$: 0.84, 0.92, 0.96, 0.98 at $\epsilon=10^{-2},10^{-4},10^{-8},10^{-16}$, where $\chi^2$ contracts by 0.64.
So assumption 2 of Theorem 13 fails for exact rounds with any $q<1$, also at $b>0$. Only the $\chi^2$ route is left, and there the jump is harder to bound. No effect on the dispatch count; Theorem 13 has no bearing on the hard-limit ensemble until this is solved.

**5. Prop. 14 (a) is false "for every direction".** Dispatch $(p,q)\in[0,k]\times[0,1]$, cost 0, $d=e_q$: $Z_d=1$, so $s_d=0$, but $\partial_k\log Z=1/k$. In "$Z=\int Z_d\,dx_\perp$; differentiate" the range of $x_\perp$ depends on $k$.
*Repair:* require that $d$ moves every limit that contains $k$. For the yearly score, use a block with one line per step. With priced limits, or a density that vanishes at the limits, (a) holds as written. The use in §15.4 (the unit's own line) satisfies the condition, so its numbers stand.

**6. Theorem 13, assumption 3.** The proof uses $e^x\le1+x+0.72x^2$ for $x=\langle X,X'\rangle/2\eta\le1$ with $X=\eta r(s-b)$. The assumption $\eta r^2|s|^2\le2$ bounds $s$, not $s-b$, and allows $x$ up to 4. Example: $s=\pm R$ with $\eta r^2R^2=2$, $\mathbb P(s=-R)=0.01$: the left side is $4.6\cdot10^{-3}$, the claimed bound $1.1\cdot10^{-3}$.
*Repair:* assume $\eta r^2|s|^2\le\frac12$.
Also, the boxed count in §15.3 drops the term $\eta r^2S/4$ of (i). In full it is $\frac{2\tau R_s}{\epsilon^2}(R_f+\frac{r^2R_s}4)$, which is not zero for exact following ($R_f=0$) with the held score.

**7. Constants.** Step (2) of Theorem 8 needs $k\ge\frac{18^2}{0.48}\log\frac{4m}{q}$ with $q\sim\delta^2$. For 76 nodes and 2 920 steps ($m\approx5\cdot10^6$, $\delta=10^{-3}$, $b=2$) that is $k\approx2\cdot10^4$, $10^4$ rounds and some $4\cdot10^6\,n$ draws per relaxation time. README warns of a useless constant for Theorem 1 but not here. "5 rounds at $k=8$" holds for exact rounds only.

**8. Theorem 1, regularity.** ALZ Prop. 5.9 is about Knothe–Rosenblatt maps on a cube. Theorem 1 uses optimal maps, so it cannot be "taken over".
*Repair, without approximation.* If $\mathrm{KL}(\mu|\pi)<\infty$, $\mu$ has a density and second moments, and $U$ grows at most quadratically (the $V_j$ span), so all integrals are finite. $T=M^{-1}\nabla\varphi$ with $\varphi$ convex. Take $s<\lambda$. On a coset of $V_j$, in the coordinate $\zeta=L_j^{1/2}\xi$, $T_j$ is the gradient of
$$\psi=\tfrac12|\zeta|^2+s\big(\varphi-\tfrac12|\cdot|_M^2\big),$$
and $\psi-\frac12(1-\frac s\lambda)|\zeta|^2$ is convex because $sE_j^\top ME_j\preceq\frac s\lambda L_j$. So $T_j$ is injective with Lipschitz inverse, and McCann's change of variables holds with Alexandrov's second derivatives. Step 4 is needed only almost everywhere. Let $s\to\lambda$. $\square$ Theorem 8 is then fully covered: its potential is $C^2$ and it starts from a Gaussian.

**Small points**
- 08 §8.5: Gu et al. assume a *bounded* polytope (their §2.3). The dispatch is unbounded (shed and dump together). Cut with one more limit and let it recede: $16(m+1)$.
- 08, "In short": "every sampler made of exact line draws needs at least $n^{3/2}/16$ draws" claims more than Theorem 9, which covers random scans with fixed probabilities. Line draws inside rounds, or choices that depend on the state, are not covered.
- For $b>0$ the target depends on how the program is written: a redundant or repeated limit changes it.
- README row 1 says the changed density was accepted; HANDOVER §2 says this is superseded and the linear density stays. Rows 1 and 2 then describe an auxiliary ensemble, not the project's.

## Against the author's list (HANDOVER §3)

- *On it, and sound:* the three steps of Theorem 7, step (2) of Theorem 8, equal depth in Theorem 11, Theorem 9.
- *On it, now closed:* regularity of Theorem 1.
- *On it, but aimed at the wrong place:* small weights. The corollary is safe at $2/T$; Theorem 8 is what fails.
- *Not on it:* problems 1 to 7. HANDOVER §4 B and D touch 1 and 4 as open questions, without saying that the count fails or that the entropy route is closed. The weak spots are where results are joined, not inside the main proofs.

## What was done

- **Re-derived in full:** Theorems 1, 7, 8, 9, 11, 12, 13, the corollary, Prop. 14, Props. 5 and 6, the excess-cost identity, the warmness of the cooling stages.
- **Opened:** Gu et al. (Def. 2, Prop. 1, Fact 2, Lemma 3, Remark 2, Lemma 26: as quoted, except boundedness; their Prop. 1 with Fact 2 gives Theorem 7 for integer $k$), ALZ (Lemma 2.2, Remark 5.6, Prop. 5.9), Klartag (Theorem 1.2, for $n\ge2$).
- **From memory, not opened:** Brascamp–Lieb, Hansen–Pedersen, McCann, Talagrand; Kalai–Vempala only as quoted by Gu et al.
- **Computed** (1 s, one thread): the entropy ratios, the example of problem 6, and Theorem 7 on five awkward cases ($b=0.05$ with and without strong cost, unequal weights, duplicated and nearly parallel limits). No violation; the duplicated and nearly parallel ones reach the bound.
- **Not checked:** corollaries (a) to (f) of 01, Prop. 7, Theorem 10, Prop. 8, 10 §10.4 to 10.6, the tables of 11 and 15, Props. 12 and 13, Daitch–Spielman, Stoltz–Vanden-Eijnden.
