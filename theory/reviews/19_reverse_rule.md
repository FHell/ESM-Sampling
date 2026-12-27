# Review 19: the reverse rule (31 §31.40)
2026-12-27, one fresh-eye reviewer, told to break it; every step derived again by hand, light numerical checks. Read: 31 §31.40 at commit a2a7930 and Theorems 35, 36.

**Verdict: Theorem 98 is correct.** No error breaks the result. All three gaps are filled in §31.40.

| part | verdict |
|---|---|
| (1) symmetrisation, (2) formula, (3) four signs | correct, also for $l=i$, parallel edges, bridges in all four positions; $l=0$ needs no case of its own |
| (4) integration | correct; no decay of $p$ is needed. *Gap:* the class of smooth weights and the limit were not named. Repaired |
| Corollary, Lemma 97 | correct. The 4 for two limits is loose: about 2.02 numerically |
| Lemma 97b | correct for fixed total demand. *Gap:* with a free first or last level that level takes part of the MW. Repaired, $\le1$ is enough |
| what follows for $\lambda$ | *Gap:* the power limits of stores were in no group, and they can crowd (a relay of stores through time: all $2n$ power flows equal). Repaired |
| setting | *Wrong as written* for stores with a power limit: they need a node of their own per step. The theorem covers that unchanged. Repaired |
| not covered | missing were free capacities, units that are not convex, conversion. Added |

*Counterexamples:* none on 689 networks of 3 to 5 nodes, random skewed weights with walls, all points and triples. These, like ours, use whole-number flows, which the proof does not cover: they support a neighbouring statement.
*Not checked by the reviewer:* the claim about the voltage law (§31.7). Not in the review: §31.41 and §31.42.
