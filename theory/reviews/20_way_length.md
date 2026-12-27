# Review 20: crowding is a way length (31 §31.42)
2026-12-27, the reviewer of [review 19](19_reverse_rule.md), told to break it. Read: §31.42 at commit 6b17703, Theorems 35, 37, 96. All repairs of review 19 are proper.

**Verdict: Theorems 101 to 103 are correct.** All points below are worked into §31.42.

| part | verdict |
|---|---|
| Theorem 101 (all edges of a node together) | correct. *Three small gaps:* bounded boxes first; $k$ a cut vertex; the case where all flows are fixed. Repaired |
| Theorem 102 (simple paths), also for a fixed flow | correct |
| Theorem 103 (crowding is a way length) | correct. *Gap:* the choice of the cycles is not unique, any will do. *Wrong:* that the factor in front removes idle limits; it did not for those passed on the way. **Better weights, by the reviewer:** $\lambda\le\max_e\langle\sum_{a\text{ on }C}\mathrm{Var}u_a/\bar u_a^2\rangle_e$, without the 2, an equality for a chain of equal flows. In 9 911 random laws the sum over a row is 1.13 times $\lambda$ on average, 1.95 with my weights |
| Theorem 37 on every network | true; reason completed (two couplings to and from ground) |
| what it says about growth | *too strong as written:* Theorem 96 needs all limits, not those with a variable, and stores without loss; and that the way is a matter of local data is open |
| hydrogen | *too strong as written:* "has to slow down", "has to cure it" do not follow from an upper bound, and conversion losses are outside the setting |

*Check:* 60 random rising sets each on random laws with 4 nodes: no violation of Theorem 101. Whole-number flows, a neighbouring statement.
