# Recovered text of the other session: the part across steps

Not written by the theory session. Word for word the section the other session was appending to `docs/move_ladder.md` §14 on 2026-12-23 at 18:25, when the project folder stopped accepting files; its commit was killed. Taken from its saved conversation. Links are relative to `docs/`. Delete this file once the section is in `docs/move_ladder.md`.

---

### The part across steps (2026-12-23, evening)
`device/scripts/year_lp.jl`, logs and the energies of the optimum in `results/diag76/`. MEUR, means of 4 chains.
- **Pumped storage carries most of it.** Putting only the pumped stores' schedule of sweep 2 000 into the state of sweep 562 lowers the optimum by 76 of the 107 (the other way round 82), reservoir hydro 23 (26), batteries and hydrogen 2 to 4 together. The multi-TWh shifts of the large hydro units are nearly free of cost.
- **Over weeks**: of the change of the storage exchange, the periods from 7 to 30 days count most (36 alone), then those above 90 days (21), below 7 (12) and 30 to 90 (12); the bands do not add up exactly.
- **Distance to the optimum of the whole year** (stores free, with the network): 745–756 at sweep 562, 638–650 at sweep 2 000; 274–301 at 40 nodes. In units of the thermal value of the storage coordinates 0.34, 0.29 and 0.26–0.28. If 0.27 were the equilibrium at 76 nodes too, some tens of MEUR would remain; that compares two different systems.
- **`:upair` moves little**: 90 % of its draws shift less than 1 GWh, at 76 as at 40 nodes (93 %). For pumped stores the energy box stops the line most often (51 %), for hydro a gas unit at zero (36 %) or no exchange at all (57 %). These statistics do not differ enough between 40 and 76 nodes to explain why 76 is slower.

**Against the prediction** (`theory/09_stores.md` §9.3, committed before this result): pumped stores at least 60 %: holds (71 to 77 %). The export zone (nodes 71 and 4, counted from 1) at most 15 %: holds (10 of 104, from node prices times change of exchange, computed separately). Largest stores at nodes 70, 5, 1, 27: 70, 5 and 27 are
the three largest (22, 21, 16), node 1 is seventh. Days to weeks for the pumped stores: holds. Its mechanism (the unit that sets the price is elsewhere because of congestion) is neither confirmed nor refuted: typical draws look alike at both sizes, and the few very slow stores it names were not examined one by one.
Correction to its count: `:upair` moves 15 of the 43 pumped stores, not 8 (its limit is lower than the 100 h assumed there).

**Consequence.** A better pair in time would have to follow the price-setting units through the network and include the short pumped stores. It is not built for now: the test of the modified density ([barrier_test.md](barrier_test.md)) comes first, whose directions contain that move.
