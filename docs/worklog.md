# Work log

What was done, by date, with the commits, and the open to-dos that have not been tackled yet.
Design-level open problems are in [system/roadmap.md](system/roadmap.md), experiments in
[experiments.md](experiments.md) and campaigns in [campaigns.md](campaigns.md); this file is the running record of the work and its
concrete next steps. Update it at the end of every work session.

## 2027-01-01 (login01)
- H112: the big start stopped itself at step 1304; replay (`off1304.sbatch`, branch `h112diag`), cause (round-off at one balance and hour), answers as two numbers built (`two=1`), tested and the run continued from 1284 (gpu_sampler.md; off1304.txt, two1304.txt, room1286.txt). Afterwards: the two-card test passed (4236569), pushed; the continued chain measured step 1304 with every round finished.
- H121: the 22 real years with drawn demand read (`campaigns/H121/drawn.txt`): gas 0.55 +- 0.22 of its capital cost, other kinds unchanged; the corrected synthetic years run (4231573).
- H120: 86 years of ERA5 screened (`campaigns/H120/era5.txt`). H121: the first 30 synthetic years (`campaigns/H121/synthetic.txt`).
- H112: E68 stopped at 1653 and goes on from 1633 with two numbers; 5 of 6 side checks each, look at 790 counted steps: every point but the open fourth holds (campaigns.md).
- H123 (X84): price points one after another, settled by the rule so far (`runs/H123/steps_*.txt`).
- S0 and S1 of the sector model (`sectors/`): reader, checks against HiGHS, centres with everything free solved step by step through time on a card; 8, 24 and 168 steps, rule of S1 met (E114); cost of a draw (E115); state kept during a run; second stage for levels at their limits (theory/43 §43.5 (i)), which ends the slow repeated solves at 168 steps.
- Sector data for 2013 (`sectors/data/`): the downloads are complete; PyPSA-Eur's own rule for line ratings leaves 138 lines in the north empty and takes hours, so `line_rating.py` replaces it (weather read once; sunshine and sun's position filled north of 65 degrees only where the rule has nothing).
- Lessons: cuSOLVER's `potrs` failed twice (code 6) in the solves of all steps side by side, once with a full card, once with 10 GB free: not explained; with `home=1` these solves are not on the card. Read why a job failed before sending it again.
- To do: 90 regions and 2013 through `build_year.sbatch 90`, then 150; the year's factor on main memory or sparse; S2 after a word with the theory session.

## 2027-01-02 (login01)
- S1, the whole year: a factorisation takes 225 to 250 s and 32 passes were needed in the first step; cause: the small curvature of loose flows, taken out by the passes, adds up over the time. Kept in the step instead (`near=1`, proposed by the theory session); more solves a step (`fixes=`) and single passes for them (`rough=1`) save 40 % of the matrices at 24 steps (sectors/README.md).
- Lesson: the number of Newton steps grows with the length (8, 24, 168 steps of the new network: 97 over four temperatures, 110 and over 160 to one): take a year's time limit from a measured count.
- S1, the whole year started: a step 246 s in place of 400 s. What it was: a search on one thread with a boxed variable (minutes a step at 70 million limits), 32 BLAS threads (a product of a pass 10 ms in place of 0.7), copies to main memory with the card waiting, a bounds check that waits for the card on every block. Lesson: time the parts before changing them; reusing memory, my first guess, gave nothing at 168 steps.
- H123: points 17, 18 and 20 to 28 within the limits.
- H112: look at 1000 counted steps: points 1, 2, 3, 5 hold, 4 not resolved for gas (campaigns.md).
- The whole year ran out of 900 GB after 60 steps: matrices of changing size were not given back to the system; `MALLOC_MMAP_THRESHOLD_` in `net.sbatch`, memory printed at every step; it now levels off at 680 GB. Preempted at 07:20 together with E68 of H112 (at 2080); both go on.
- X84's 30 points are settled and evaluated (theory/NEXT_EXPERIMENTS.md). X85 prepared as H124: `reprice.jl` takes factors for single capacities (`each=`), widths and spreads know another r. First the two starts at the true costs, the draws only if they agree.
- Where the time of the year's factorisation goes (theory: about half of the dense part is not arithmetic): `sectors/scripts/split.sbatch` measures it on 168 steps with CUDA's profiler; result to come.
- To do before the next whole year: print per step the limit that sets each of the two step lengths (kind, index, its product over the mean; theory/43 §43.5 (k)); fill the sunshine north of 65 degrees (S5).
- H123: all 30 price points settled at the first try; 31 and 32 (comparisons) and the evaluation at five gas costs wait for a card.

## 2026-12-30 (login01): moving capacities at hourly steps
- X52 judged: the full grid at hourly steps with fixed capacities mixes, 17.5 rounds (gpu_sampler.md; point 4 met only in its changed form).
- H108 (X62 a), 40 nodes hourly with moving capacities: the starts agree, 27 and 31 steps; every point met but the heat along the sums of gas and battery, which the run cannot resolve.
- H109 (X62 b), the full grid hourly with moving capacities: start and first centre found, `curvature.jl rhs=` for widths from 224 solves; the rounds need tolerance 0.03 there. Timed steps to follow.
- X63: the measured correction held between counted steps with rounds (`hold=`, a0b4c3c); H110: every 5th step passes and replaces the coin, every 20th misses narrowly. `hpc/new_campaign.sh` pins the main clone's commit, not that of the worktree it is called from: check the pinned commit.
- H107 (E94) judged: the full grid at daily steps mixes with rounds in one step of five, every point met; but one gas direction is integrated beyond stability (eps omega 6.6), in H102 too; not the coin.
- To do: give that direction its own width, learned from the forces of the run, and make eps omega of the leading direction a point of every rule from now on.
- H109 done: 656 s a step with rounds, 70 s without on the full grid at hourly steps; the long run H112 is planned, arrival at eps 0.05 (squared velocity of H109 1.24, above 1.15).
- H111 (X64) judged: rounds in every 20th step pass every point; `learned=level` and M = 20 are the default.
- H113: the unstable direction of H107 given a width learned from the forces; H114: the early end of the ways in a chain passes every point.
- H113 (E99) judged: the direction learned from the forces repairs H107's gas direction (squared velocity 1.09 in place of 8.65). The judge said MISSED on point 2; its test took directions from the steps it judged. Test directions on the other run from now on (`campaigns/H113/cross.jl`).
- H112: the arrival broke at step 41 in both starts. The cap was 400 iterations: E68 lost 2 solves, big 33 of 41, and the prices of a solve that is cut off mean nothing but went into the mean. Now left out and counted; a residual above 10 widths, or fewer than half of the rounds left, stops the run unsaved (exit 4); `cgmost=`. 23 earlier runs checked: 3 such solves in one step of H107, prices normal there.
- H112 started again at 16:20 with a cap of 1 200. Why big's solves need four times the iterations at step 41 (`campaigns/H112/solver41.jl`, `slow41.jl`): not the capped limits, not the labels (learned anew 364 in place of 386, those of E68 513), hardly the parts of the grid (8 in place of 2: 316). The eight slowest directions are batteries of different blocks within 60 hours of the scarce January week. Remedy (X72, theory/36 §36.11): `barrier/gpu/src/window.jl`, exact blocks of 800 stores over every window of 72 hours whose store energies have risen by at least 1 (logarithm): 98 iterations in place of 386, 8.9 s a round in place of 20.2; `window=800` of `capacity_chain.jl`, off by default, used in H112 from step 61 on (17:54).
- H102 (E89, X53) judged: the full grid at daily steps mixes with rounds in every step, all six points met; same sums as H107 within 0.21 spreads. The gas direction's fault is in it as well.
- H112, arrival: block 1 and block 2 (steps 101 to 200) not arrived; in block 2 gas alone still drifts (-3.4 and -3.1 spreads, limit 2). The arrival's rule was changed at 19:26, before steps after 160 were looked at (X65, "Point 1 changed"); `campaigns/H112/{spread.py,arrival.jl,again.sbatch,law.sbatch}`.
- X74: short windows from the slowest directions as further blocks (`Shorts` in `barrier/gpu/src/window.jl`, `given=` of `window`): at step 121, where the list was made, 134 iterations in place of 221; at step 201 nothing is left. A list made at round 5 of step 201 saves 30 % of the iterations in rounds 1 to 3 (243 for 347) and 8 % in the three after 35 (644 for 699): the rule (20 % over the step) is missed, dropped; the code stays, off.
- X71 prepared: a year with 3-hour steps but for five weeks as the system of the ways (`barrier/gpu/src/mixed.jl`, `test/mixed.jl`). 40 nodes hourly: 0.42 of the time of a way; force off by 0.09 to 0.14 widths, its change from step to step 0.05 to 0.08. Full grid: `campaigns/H112/mixed_big.sbatch`.
- X71: the mixed year in the chain (`mixed=`, `MixedSteps`); full grid: a way in 34 s in place of 80 to 91, the difference of the forces nearly constant. H115 judges the law at 40 nodes, against rounds in every step.
- H112, arrival: block 3 (steps 201 to 300) stands in both starts (gas +1.98 spreads in E68, limit 2; -0.27 in big), so both have arrived; 224 products for new widths and the stiff direction from the records of step 301, started 21:48.
- H115, task 3 stopped at step 160: the hourly way of a step with rounds, 20 steps long there, ran away and a kernel threw; `short_way!` now takes that as a failed set-up and the long way follows (`test/kernel_exception.jl`).
- H115 judged (`campaigns/H115/verdict.txt`): rounds in every 20th step pass every point at hourly steps, 40 nodes; the mixed year is put aside (watch halved M in one run, batteries' heat not decided).
- H112, phase 2: arrival ended after block 4 (steps 411 and 401); new widths, eps 0.1, old labels (new ones need 3 and 31 % more iterations); 100 uncounted steps since 23:30. The watch no longer judges the first five measurements (`shares.jl`; false alarm in both arrivals).
- H116 (X75) judged: rounds in every 50th step, 20 used, pass every point at 40 nodes hourly; the default after H112.
- H112: both starts passed the 100 uncounted steps (`campaigns/H112/uncounted_{E68,big}.txt`: halves within 1.31 and 0.89 spreads, squared velocity 0.979 and 0.969, eps x frequency x rho 0.51 and 0.56); the count of 1 500 steps runs since 31 December, 01:20 and 01:22.
- Ways ended early in steps without rounds (`rough=`, theory/34 §34.12), built and judged way by way (`campaigns/H112/early_rule.jl`).
- To do: `shares.jl`, empty the watch's window at the end of the first steps and let it act from 10 changes on (theory session; after H110).
- H112, night to 31 December: count from 01:20; side checks of its own useless (first rounds from a centre not shortened; found by the theory session); repaired and moved to other cards (`side.sbatch`), checked at 40 nodes: same bits of the chain. They show that rounds 34 to 41 have not arrived on the full grid; point 4 missed (`campaigns/H112/verdict_first.txt`). Second count with 80 + 20 rounds, M 50, from the states reached, since 07:42 (`long.sbatch`); `hold` may change on a restart, keeping what was learned (`long_test.sbatch`). E68 was preempted twice in the night, about 30 minutes lost.
- X77 (branch `years`, merged): the capacity chain takes a list of weather years (`barrier/gpu/src/years.jl`), in turns on one card or one card each; tests (a), (b) passed, H117 submitted.
- H112, second count: M 50 failed its test at step 813 (gas 1.8 spreads off the long checks), so M 20 stays. In such steps the scarcest week in January is scarcer from the first round on, i.e. by the capacities; two jobs look at step 813 (`jump.sbatch`, `again813.sbatch`).
- H112, second count, 31 December: both starts missed their first 100 uncounted steps (big offshore wind -3.02 spreads, E68 gas +2.21, limit 2; `uncounted_long_{big,E68}.txt`); no count begun, second blocks run. Rule: the count of a start begins after its first block within every limit, at most three blocks (`campaign.toml`, long_blocks; `judge.jl blocks=`). Cause by the theory session: the switch to 80 + 20 rounds dropped the learned slopes; later switches keep them. Second blocks within every limit in both starts (largest shift 0.73 spreads); the counts run since 14:08 and 14:10, E68 993 to 2492, big 904 to 2403, with the income by week and seven side checks each, 6 hours apart; judge with blocks=2,2.
- H112, step 813: 160 further rounds of the same chain keep the gas value (-4.87 spreads). That does not tell a real price from a slow chain, so a check from the centre with other random numbers was made (`fresh=`, `fresh813.sbatch`): -4.85. The price is real: a short, very scarce state (week 4 carries 92 % of the income of gas), no bad measurement.
- H117 (X77 (c), (d)) judged: two copies of the year with their own random numbers pass every point (sums within 0.028 spreads, side checks at most 0.08); X77 is done, really different years wait for H112.
- X80, stage 1 (merged): income by week and kind in every record and side check; same bits with and without. Its bit test in a full-grid step with rounds found a crash from X77 in a log line that only `window=` reaches (fixed, f7b60d1d): tests at 40 nodes need the full grid's options, `window=20` among them.
- X80, stage 2 (merged): `alone=FROM:EVERY`, the learned line without a held value; H118 judged the same day (E104): no limit missed, prices and temperature hold, the weeks of gas open. Two of four runs have gas 2.1 and 2.6 % off, so gas is the kind to watch.
- X78 (merged 2026-12-31, E107): one weather year over two or four cards of a node, `split=P` of `capacity_chain.jl`: 0.51 and 0.28 of one card's memory, 0.59 and 0.41 of its time on the full grid; equal to one card to round-off, one card keeps its bits (job 4226987). Not run yet: a long chain on several cards.
- Merged 2026-12-31 (`alone=FROM:EVERY:half`, plain-number tests pass; chain test at 40 nodes hourly, 100 steps, job 4225876, passed 2026-12-31: the force of every step is the least-squares fit of the recorded measurements to 1.2e-6 widths, 26 of 26 checks, and a run in two goes has the same bits as one in one go); before the first run with several years (theory session, 13:15): the learned line from the later half of all measurements, never fewer than 8, one in 100 steps, every one enters; used less measured before it enters is the blind check, limit 2 % on its mean for every kind (`theory/scripts/check_line_memory.jl`; chosen after seeing H118 and H111, so its first run is its test). Reason: the two runs with gas beyond 2 % are those from the start big, whose early measurements stay in the mean for ever.
- X81/X82, preparation (no chain with different years before H112 has passed): `model40_power.h5` and problem files of all 22 years are made, same limits in all; H119 screens them. ERA5 1940 to 2025 is cut into `/p/tmp/hellmann/esm/era5` (the user, 2026-12-31: "Yes. Go ahead without getting back to me please."; 55 GB, may go once nothing else is to be made from it), and `model40_era5.h5` is built from it (`prepare_data.sh era5long40`, 16:57; every calibration within 0.005; over 2013 against NASA POWER, whole region: onshore 0.948, offshore 0.877, solar 0.995). The modelled demand turned out too smooth (theory session, 17:05: highest hour of 2013 249 GW for the network's 256; gas earns 0.10 of what it earns in the network's 2013), so `scripts/own_load.py` adds the irregularity of the network's own 2013 to every year (`model40_{power,era5}_own.h5`). H120 screens the 86 years so repaired at 8 recorded states and the 22 of NASA POWER at 16 (X82 f). No chain with modelled years before this repair. `model256_era5_comparison.csv` made again from the present base file (16:08): correlation of ERA5 and POWER over 2013, offshore +0.950 (the old table said -0.76), onshore 0.949; `model256_era5.h5` itself was right.

## 2026-12-28 (login01): capacity steps at 256 nodes, first GPU test
- H86 (capacity steps at 256 nodes) runs calmly after two false starts (H84, H85: widths from the model law far too large for units that earn nothing).
- X39c (H83) judged: with `thin=6 kw=72` at 256 nodes × 3 h the starts agree and hydrogen levels are 3 times faster, but the scores 1.55 times slower in seconds: off at 3-hour steps.
- E79: one solver iteration on an H100 is 7.9 (libraries only) to 9.0 times as fast as on 32 cores (`gpu_trial/`, barrier_test.md). The user approved the full GPU work the same day: plan in gpu_sampler.md (E81).
- E80 (X46): option `levels` in `barrier/src/cg.jl` and `stage_c.jl`, the solve on the levels alone, off by default (ea67bfe); paired runs 4179849, 4179866.
- H82b stopped without arriving, its capacities taken for tests; H87: first state at 1 730 nodes × 3 h.
- E80, first pairs: no round lost, 0.50 to 0.85 of the time, but 9.1 % more iterations at 40 nodes hourly: not the default yet.
- E81, G1 (`barrier/gpu/`): set-up and solve of a round on one H100 in 1.01 s; own kernels for the steps, cuDSS measured at full size (gpu_sampler.md).
- E81, G2: the whole round on the card, 1.1 s at 256 nodes × 3 h, 0.44 s at 40 nodes hourly; same decisions as the CPU from the same numbers.
- H87 ended after the 200 steps allowed for the plain centre; H87b with 600 and progress in the log.
- E80: only the coarse chain in single precision broke rounds at 40 nodes hourly (theory session); in double the solve holds.
- E80, second build: the coarse chain of `levels` in the difference form (`DiffRing`), matrices in single, vectors in double; second pairs with new seeds submitted.
- E80: second pairs meet the rule at every size; `levels` is the default of `stage_c.jl` (0.49 of the time per round at 40 nodes hourly).
- Code checkouts of H71, H72, H79, H80, H82, H82b, H83 and E80 removed (records and data stay).
- E81, G4: the full grid on one card, daily 1.01 s per round, hourly (synthetic) 20 s and 64 GB; smaller sizes 15 % faster.
- E82: labels of their own for few stores (theory's X48) meet the rule, 0.54 of the time per round: default `single=auto`. `levels` now needs `tiny` (E80 had not tested it without).
- E81: step solves in layers and block energies per group of limits (theory/33 §33.7, §33.8): a round at 1 730 nodes hourly (synthetic) 8.0 s and 46 GB with own labels.
- E81: coarse energies on the card 0.5 to 0.6 of before at 1 730 nodes (hourly round 16.8 s, synthetic); own labels read from records; a kernel for step solves in few layers 2.2 times faster, not in use yet.
- H88: the chains on the card agree with those on the CPU (rule met at every point; resolution 0.05 to 0.3 annual capital costs per node), 2 500 rounds in 18 minutes.
- E81, G3: chains on the card with records and restarts, 0.43 s per round with output at 40 nodes hourly; rule 4 of H88 made precise before its first round (gpu_sampler.md).
- The plain centre is searched with a falling aim (`plain_centre` in `volumetric.jl`; theory, X47): 20 instead of 51 steps at 40 nodes daily; theory measured 59 instead of 180 at 1 730 daily. Same centre within the tolerance.
- E81: all factors with twice the digits, products with S by groups: 6.0 s per round at 1 730 nodes hourly (synthetic), 2.4 s at 3 h.
- E83: the search for the centre has a coarse space in its solves (theory/33 §33.10): 3 to 8 iterations per solve in the passes instead of up to 95 at 256 nodes daily. H87d: the first state at 1 730 nodes × 3 h with it; H87b and H87c stopped.
- E81, G4b: the search for the centre on the card: 703 s at 1 730 nodes × 3 h with the real capacities, the same centre as the CPU's at four smaller settings.
- E81/E84: start B on the card; labels learned in real rounds (`learn.jl`), first 200 real rounds at 1 730 nodes × 3 h at 7.7 s each; campaign H90 (two starts, 2 500 rounds) with its rule before the data.
- E81: new test of the coarse energies (theory/33 §33.14) and `digits=0.1`: a round at 1 730 nodes × 3 h 5.2 instead of 7.9 s, same iterations and decisions.
- H91: the full grid at hourly steps: problem file, centre on one card in 1 485 s and 56 GB; fewer zones and more own labels: 3.8 s and 20.5 GB per round at 3 h.
- H91: 60 rounds of the full grid at hourly steps on one H100: 17.9 s per round, 50 GB.
- H92: capacities corrected by their rents at 40 nodes hourly: one swing, not settled after 6 corrections; not used on the full grid (8591753).
- H93 (X50): k 42 instead of 38 at 40 nodes hourly: correlation times 0.83 of before, rule met; H94 repeats it at 256 nodes × 3 h.
- New threshold for capped limits on the card (theory/33 §33.17): the full grid hourly runs 60 rounds with at most 12 a step instead of 116; the iterations still rise (to 254); `thin` makes over half of that (H96).
- X50 confirmed at 256 nodes × 3 h (H94), X51 (alpha 0.93) holds at 40 nodes hourly (H95): together 0.6 of the old correlation times there. H97: X51 at 256 × 3 h; H98: the full grid hourly without `thin`, k 49.
- X51 confirmed at 256 nodes × 3 h (H97): with X50 the correlation times are 0.58 of H80's, the scores' 90 % quantile 14.3 instead of 23.4 rounds. H99, the control of X52: 15.5 rounds at 40 nodes hourly; without `thin` a round takes 0.72 of the time there with the GPU solver, so `thin` is not used in new chains.
- **H86: the capacities mix at 256 nodes (daily, fixed weather) in no more steps than at 40; all six points of X17.**
- H98: 300 rounds of the full grid hourly at 15 to 19 s; 38 solves off their tolerance, a condition dropped afterwards because it had no ground (gpu_sampler.md); goes on as chain A.
- Blocks from nodes tested, no gain (theory/33 §33.21); start B of X52 to be pushed by the 3-hour states of H90 A (`push_problem=`). 07:55: H90 B (round 1 870), H98 A (about 540) and the search for start B preempted, submitted again.
- **H90: the full grid (1 730 nodes) mixes at 3-hour steps at fixed weather and capacities, 24.8 ± 0.4 rounds for the slowest tenth, no more than with daily steps** (gpu_sampler.md).
- **G5: the capacity steps run on the GPU**, 3.7 s a step at 256 nodes daily instead of 57 s on 32 cores (gpu_sampler.md); merged from branch g5.
- X56: capacity steps 1.5 times as long hold at 256 nodes daily with H86's widths (300 steps), twice as long do not.
- To do at the end of H102: the spread of the gas sum over all judged steps against 29 to 40 (sum of capacity over w; gpu_sampler.md, X53); the hydrogen sum beside that of the next full-grid run (H107).
- To do before the hourly grid: relax 8 or 10 in the steps with rounds in place of a larger share (three quarters of the squared hydrogen residual are the noise of the five rounds).
- H105: the hydrogen shift of X58 is only in part calm 9 (0.05 of 0.12 spreads); the full grid starts with `share=0.2`.
- X60: a thicker wall at zero for wide capacities (`wall=0.25`, H106): less heat, same sums, no fewer steps; used from the next full-grid run on. To do, optional: X61, widths once from the first 300 steps.
- **X52: the full grid (1 730 nodes) mixes at hourly steps at fixed weather and capacities, 17.5 ± 0.3 rounds for the slowest tenth (40 nodes: 15.5), 308 s per independent draw on one H100** (H98, H100; gpu_sampler.md).
- H102 start big stopped on a way whose matrices passed Int32; fixed (24ec94f), it fell back at step 547 and goes on.
- To do for the next chain with X58: its means begin anew after the arrival (e.g. at step 100); in H107 the hydrogen prices of steps without rounds are 0.7 to 0.8 % too high.
- The short way ends its solves by what a step gains, with guard and early end; the ten slowest ways of H102 take 82 s in place of 377; shortened first rounds bring c* from 35-38 to 27 on the full grid (gpu_sampler.md). H107 uses both.
- X58 built and tested at 256 nodes (H103): rounds in one step of ten, 0.58 s a step; one point missed (hydrogen, a matter of the seed). H104 with four pairs of seeds: X58 is taken, `share=0.1 calm=20 relax=5` is the setting for new capacity runs at 256 nodes daily; hydrogen is shifted by 0.1 of its spread.
- X57: the short way to the new centre on the GPU, 6 steps and 1.5 s instead of 70 and 17.6 s on the full grid daily; in H102 (X53, full grid daily with moving capacities, running).
- H101: eps 0.15 with the chain's own widths up to 25 w passes the six points at 256 nodes daily; default from now on.
- X53 prepared (starts, curvature, timing at 1 730 nodes daily); held back because the prices need more than 15 discarded rounds there (`quiet_calm.jl`).
- X54: 6 discarded rounds are enough after a capacity step at 256 nodes daily, not 20; alpha = 0 at first or alpha 0.93 do not help. H100: third search for start B far enough (19.7), chain B running.
- Start B of X52 too near A (11.9 of its spreads, 18.2 asked), not used; H100 pushes harder, with A's own states. `quiet=` (alpha = 0 in the first rounds) for later chains.

## 2026-12-27 (login01): hourly steps
- H71: 40 nodes × 8 760 hours mixes from two starts; 1.28 ± 0.12 times the rounds of daily steps. X39 start A (256 nodes × 3 h, 64 zones) done in 8.4 h without a lost round; start B running.
- H72: hourly with `thin=6 kw=72` meets the rule of X34; hydrogen levels 6.4 times faster in rounds.
- With the present solver the hourly rounds take 7.7 s (73.7 iterations) instead of 17.7 (246); with skipping 9.9 s, so the scores in seconds would sit at the limit of the rule (1.50 ± 0.12). With blocks chosen anew 7.5 and 8.2 s (ratio 1.09, 1.20 allowed): `thin=6 kw=72` is the default at hourly steps.
- The search for the limits to skip: 0.39 instead of 16.2 core-seconds per hourly round, same decisions.
- H82: trial of the capacity solver at 1 730 nodes × 3 h good (0.58 s per iteration, 91 GB), the long solve started. `near_optimal.jl zones=`: coarse space of the levels, 1 380 instead of 2 000 and more iterations in the late solves at 256 nodes × 3 h; off by default.
- Capacity solver, late solves (barrier_test.md, "The capacity solver at 1 730 nodes × 3 hours"): solves to 1e-2 instead of 1e-3 take the same steps with a fraction of the iterations; the coarse space projected instead of added (`way=projected`) takes 152 instead of 1 226 iterations to an error of 1e-3 at 256 nodes × 3 h; coarse vectors from eigenproblems per block did not pass. Whole run at 256 nodes × 3 h: 12 868 instead of 82 642 iterations, 3 382 instead of 11 698 s, same cost. The long run at 1 730 nodes goes on with it (H82b).
- Keeping the factors over several steps of the capacity solver costs more iterations than it saves; not built (barrier_test.md). Its steps grow with the size (55, 146, 549 daily): cooling does not help; more correctors per matrix (theory session) need 192 instead of 556 steps at 1 730 nodes daily but can stall; with a cure 193 steps, on one node only 3.7 % fewer seconds than the present solver: not built.
- **X39 done (H80): 256 nodes × 3 hours mixes from two starts, scores 23.4 ± 0.5 rounds against 23.6 with daily steps.**
- X39c (H83): the same with `thin=6 kw=72` submitted. `stage_c.jl` counts the limits without a variable that a move puts below 0 (`gauss.unseen`); `thin_time.jl thin=Z,KW` times both arms from one record.
- H84 (a261387): capacity steps at 256 nodes, daily, widths and direction from the solver's centre (`widths_from_curvature.jl`), first steps slow (`slow=`); stopped at step 7 for widths too wide at zero; H85 in its place with shortened widths, ε 0.07 and looser solves for the centre (35 instead of 86 s per step). H85 stopped at step 103 (five wind units that earn nothing far too wide); H86 with theory's corrected widths, checked first with `check_widths.jl`. Rule in barrier_test.md, X17 at 256 nodes.
- Coarse chain with `thin`: its cheap set-up was never used, the reference energy was a median of mostly zeros (`usual` in `cg.jl`); X44 in barrier_test.md. To do: `q` as a matrix, one width per column, before 1 730 nodes (theory/27 par. 27.11).

## 2026-12-26 (login01): solves that end at a wrong answer
- Capacity solver at 1 730 nodes: 12 instead of 122 to 153 GB; the temporary arrays belong to the task, results the same to the last bit (524226c).
- Three causes of refused rounds in a row found on kept states, each with a cure that passed its paired test and is now the default of `stage_c.jl`: `anew` (X41, H76), `soft` (X40, H75), `sums` (X42, H77); barrier_test.md, "Solves that end at a wrong answer" (0adacfd, a16595e, bce0e67). H71 and H72 run on in their pinned code without them.
- H74 (near-optimal capacities, 256 nodes at 3-hour steps) done in 3.2 h; H79: a first state and the scan of the zones, then X39.
- X43 (H78): row sums in the chain of the coarse vectors (`zsums`), default wherever `split` is on; no lost round known that the four cures leave.
- X44 (H81): energies of the coarse chain by the forces (`forces`), 7 to 9 % less time per round at 256 nodes × 3 h, 1 % elsewhere; default wherever `split` is on.
- X39: start A with 16 zones needed a median of 168 iterations (120 allowed) and was stopped at round 100 by its rule. X39b (`zones_time.jl`, 11 settings on two states): 64 zones, blocks of at most 16; larger blocks save iterations but cost more time per iteration. `stage_c.jl from=` goes on from a record in its burn-in with other blocks and zones. H80 running with that.
- **To do:** why a block of 64 to 256 stores costs twice the preconditioner time per iteration at 2 920 steps (chains with full blocks, `DenseRing`); 1 730 nodes use blocks of 256.
- Code checkouts (`campaigns/<id>/code`) of the 41 finished campaigns H31 to H70 and H74 removed for the quota of the project; data, run indices and archives stay. The commit is in each `campaign.toml`; back with `git worktree add --detach <dir> <commit>` and `hpc/prepare_env.sh <dir>`. H26 (never marked done), H71, H72 and H79 are still there.

## 2026-12-25 (login01, night): towards the full grid
- E71 (X26) adopted: blocks of at most 16 stores by coupling, 57 → 22 iterations at 256 nodes (c6a7c88). E73 (X25b, H53: 256 nodes × 3 h at 45β, both starts) running.
- E75 (X28, H54, 9e296cc): near-optimal capacities at 256 nodes in 7 minutes, 3.02 % above the reference; good by its rule.
- E74 (X17, moving capacities at a fixed weather year, 40 nodes): rule stated, code in work (`barrier/src/longstep.jl`).
- The PyPSA-Eur build without clusters (`esmall`, 1 730 nodes; `hpc/prepare_data.sh pypsaall`, standby, a few minutes) is there: 1 730 nodes, 2 549 lines, 3 684 stores, connected through the 4 DC links (1 721 + 9 nodes without them); limits 492 MW to 16 GW, susceptances over a factor 1 800, against 410 at 256 nodes. Five offshore platforms are nodes without an onshore region (patch); a line from a bus to itself is left out (`prepare_data.py`). Still to do before any long run: problem file with capacities from the solver of E75 (no reference LP at this size), 100 rounds at 38β.
- `model40_series.h5`, `model256_series.h5`, `modelall_series.h5` (`hpc/prepare_data.sh series`, job 4159972): the three sizes by one recipe for E76. The other 256-node files lack a Swiss reservoir plant of 2 180 MW and its inflow (0.4 % of the load, found by the theory session); they stay as they are for the campaigns that read them.
- X25b: the far start from line draws was refused completely (0 of 90 rounds) and stopped; the old tilted start fails in the cold as well. New start from a cost tilted along the slow contrasts (`contrasts`, `pushed`, `stage_c.jl push=`; H55 trial, H56 start B). For X29: choose the signs of the tilts so that correlated contrasts do not cancel.
- X17 built (`longstep.jl`, `capacity_steps.jl`, `capacity_table.jl`); prices straight out of a centre are 3 to 13 % of the capital cost too high, so 20 rounds are discarded and a side check inside the run is being added before the campaign.
- X17 in log κ after a pilot in which capacities near zero were thrown far (d1c4468); H57 submitted. E76: `extract_series.jl` and `fix_capacities.jl` make the problem files without the reference LP; 40 nodes of the new series need 33 iterations with blocks by coupling.
- C, D, E of the preparation for the full grid done: the solver picks the time steps for the blocks (`every=pick`), signs of the tilted start (`signs=auto`), `size_test.jl`.
- H57 (X17 in log κ, ε = 0.1): step, prices and sums right, 25 of 219 single capacities do not agree (exchange of gas between nodes). Next step built (209a33e): a width of its own for the sum of gas, coordinate linear above 1/(rβK), exact reflections (`drift!`); H62 running.
- H58, H59, H61: near-optimal capacities at 40, 256 and 1 730 nodes by one recipe (56, 146, 549 steps). On the way: nodes without stores (`store_homes`), the elimination order of equal steps computed once, `near_optimal.jl from=`. H60: the 40 nodes mix, 90 % quantile 20.4 ± 2.6 rounds; 256 nodes mix as well, 24.2 ± 2.3 (ratio 1.19, limit 1.7); 1 730 nodes from start A (H61) running.
- X25b judged (H53, H56): 256 nodes at 3-hour steps mix from both starts, 90 % quantile 35.0 ± 5.5 rounds against 46.3 ± 6.8 at daily steps.
- X32 (H63 to H66): zones of the grid as a coarse space (12a63b9), a parallel dense factor for large blocks of stores (`DenseRing`, b982dc2); at 1 730 nodes groups of 256 from all steps with 16 zones take 30 iterations and 10.3 s, the run H61 without them 258. Setting for start B; solver tuning ends there.
- H62 (moving capacities, a width for the sum of gas): its rule is missed, but chains that mix would often miss it at 900 steps. H67 (465fc22, judged above): 3 000 more steps with the stiff direction learned from earlier runs (`capacity_direction.jl`), rule tested on synthetic chains first; running.
- Nothing in a move, a solver or a width may depend on the name of a unit type (theory/30 §30.11). `prepare_data.py --network` stops on unit types it does not read. Left: the common width of the gas units in `capacity_direction.jl` and `capacity_steps.jl`.
- Correlation times: `scores_c.jl tau=ends` (an estimate from both ends that does not react to single spikes) beside `tau=lag`.
- CPU memory and speed of `barrier/` (ebdf109 to 79cf01d): at 1 730 nodes 25 instead of 156 GB and half the time per round, states the same to the last bit; a ring block that does not factor no longer stops a run (barrier_test.md, "Memory and speed").
- X36 (tiny rooms as a correction, `cg=(; tiny=true)`) built, off by default: cures the kept solve of H68 and needs no dense answers, but its rule is missed (iterations +15 % between separate runs at 1 730 nodes; −3 % from the same states, a comparison added afterwards). barrier_test.md, X36.
- X36, second test: all three points of its rule hold (iterations per accepted round 0.78, seconds 0.57, broken solves 3 instead of 46; barrier_test.md, X36). Taken: `stage_c.jl tiny=auto`, on from 1 000 nodes on. **To do**, after H69: 100 paired rounds at 40 nodes and 3 hours; same iterations within 2 % where nothing breaks, then the threshold goes. Solves at 400 iterations that break off with both preconditioners (cause open).
- Margin of the skipping rule (E77): `thin=6 kw=72` has 0.060 instead of 0.143 of the rounds with missed limits at `5, 50`; its capacity scores are measured in H69 before any hourly run uses it. Some solves at 3-hour steps run out of digits, probably at `dump_branch` limits with very little room; one is kept to test X35 on (barrier_test.md, end of X34).
- **To do:** solves that break off after 1 to 5 iterations at 3-hour steps (51 of 2 500 in H68 Athin): not reproduced, cause unknown; `thin_check.jl dump=DIR` keeps the state before the next one.
- H67: the capacities mix at a fixed weather year (40 nodes, daily steps), all points of the rule met. H68 (X34): levels of hydrogen 3.6 times faster (181 → 50 rounds), capacity scores 1.56 to 2 times slower in seconds (1.5 allowed): not taken with 5 and 50; both arms mix from two starts.
- Hourly run (H69) stopped after 297 rounds: k = 36 below the formula (38), and solves breaking off from round 200 on. Again as H71 with k = 38 and `tiny=on`; `stage_c.jl` warns when k is too small (barrier_test.md, last section).
- H69 at 3 hours: `thin=6 kw=72` meets the rule of X34 and is taken for hourly runs (H72). `tiny=on` for the hourly runs: 46 broken solves without, none with.
- **X29 done (H61, H70): the grid without clusters (1 730 nodes, daily steps, fixed weather) mixes; 90 % quantile of the capacity scores 26.4 ± 0.5 rounds against 19.1 at 40 nodes, compatible with logarithmic growth; 3.1 s per round** (barrier_test.md, last section).
- X38 (option `split`: coarse vectors per block and zone): hourly rounds at 40 nodes in 0.60 times the time with 0.32 times the iterations; default of `stage_c.jl` at steps of 3 hours and finer. Daily at 1 730 nodes 0.96 times, one unfinished solve against none, to be judged (barrier_test.md, X38).
- H69 (E78) set up: 40 nodes at hourly steps without skipping, and `thin=6 kw=72` at 3 hours; rules and predictions in barrier_test.md, last section, before the data.
- H61 start A complete: refused after a refusal 0.142 ± 0.019, far enough from 0.2 that k stays.
- **To do:** `take!` (`barrier/src/cg.jl`) rewrites the scores z only for alpha > 0. Right as long as alpha is fixed for a run (it is everywhere, checked); before anyone mixes plain rounds (alpha = 0) into a run with reflections, z has to be rewritten after every accepted round, else the next reflected round is biased (theory/31 §31.15). Do it when the file is touched for X35.
- **To do:** X35 (implied `dump_branch` limits skipped, theory/NEXT_EXPERIMENTS.md) after X34 (H68).
- **To do:** `free_system` (`barrier/src/capacity.jl`) starts with 1 000 MW unserved at every node whatever its size; a share of the node's load would save steps at 1 730 nodes (about a factor of 2 in a test of the theory session, theory/28 §28.5). Only when another large problem is prepared anyway.
- **To do:** the reference LP (`src/lp.jl`) lets reservoirs absorb power, so its optimum is a lower bound only.

## 2026-12-24 (login01, night): the new rounds on grids, on the real 40 nodes, and with cheaper directions
- E52 / H33 done: passes flat within the errors in T (64 → 1 024) and N (16 → 256) at $k=4$; on one step the choice of $k$ explains the earlier growth ([barrier_test.md](barrier_test.md)).
- E51 stage C / H34 done: the real 40 nodes × 24 h arrive from both far starts within 58 rounds; gas, dump and slightly the hydro contrast differ from the present sampler, probably because stores can burn energy in this form (7.15 TWh). The form without burning is being built.
- E53: X3 and X4 fail with followers within two hops (9dbd39c, 2db17c1); X5 built instead (c80010d, `barrier/src/local.jl`): directions of single steps plus one yearly chain per store node with followers anywhere. 0.45 instead of 5.1 s per round at 40 nodes, 2 to 8 s at 256.
- H35 submitted (bbffe27): the real 40, 76, 256 nodes × 24 h and 40 nodes × 3 h from far starts, and the synthetic grids, with these directions.
- The form without burning built (475b9c7): at 40 nodes dump and hydro contrast agree with the present sampler, gas is 0.011 % above it. H36 (this form at 40, 76, 256 nodes and at 3 h) and H37 (the present sampler started from its states, 12d6a10) submitted.
- H37 at 40 and 76 nodes: the present sampler, started from states of the new rounds, stays at their level (cost within 0.013 and 0.024 %); the small rest fits the device's soft walls. The far start of H32 at 76 nodes had not arrived.
- E55, the worst ratio $C(V)$ (`barrier/scripts/worst_ratio.jl`): at most 5.5 on the grids up to 4 096 steps and 2.2 on the real 40 and 76 nodes; no growth in N, slowing growth in T. H35's amendment (16 × 4 096): passes compatible with logarithmic growth over a factor 64 in T.
- E54, the capacity scores (`barrier/scripts/scores_c.jl`): evaluated at 40, 76 nodes and 3 h, 256 nodes waits for H36.
- E56 / H38 (d53eb46): a reach drawn at random per store node, against followers anywhere; running.
- E57 (`device/scripts/score_noise.jl`): on recorded states with moving capacities the own-line score is only 1.5 to 3 times quieter for scarce gas, 8 to 12 times for wind and solar; the states lag behind their capacity step.
- E58 / H39: the new rounds at the capacities of the reference LP, where gas is scarce. All real systems before had ample gas. In a 40-node trial both far starts arrive within about 60 rounds.
- E54 at 256 nodes: the scores mix there too. E56 / H38 judged: random reach fails its rule. H37 complete at all sizes (cost confirmed, 3 h and the hydro contrast at 256 nodes just outside their limits). H37, H38 collected.
- E58 / H39 so far: at optimal capacities the scores mix at 40 and 76 nodes; the slowest total needs about twice the passes.
- E59 (`barrier/scripts/far_moments.jl`): far moments meet their rule with 8 common responses per region (work of the chains 0.19 of followers anywhere). E60 / H40 (do these directions keep the passes) is paused before any run: the theory session's round with a Gaussian second step (theory/22, X13) needs no directions and goes first as E61.
- E61 / H40: rounds with a Gaussian second step (theory/22) built (`barrier/src/gauss.jl`, 23df111); about 80 % of the draws accepted at $k=30$ on the real 40 nodes from arrived states; 32 runs submitted. The kink of the form without burning is treated exactly by drawn limits. Far starts need a damped warm-up (to be built).
- H39 at 76 nodes complete: at optimal capacities the slowest of the five needs 35 ± 23 and 37 ± 9 passes (ample capacities 17), all scores of both seeds agree between the far starts.
- H40 so far (seed 1): at $k=34$, $\alpha=0.85$ the slowest of the five takes 14 ± 7 rounds (burning) and 23 ± 7 (without), as the line draws, at 0.9 s per round and 94 % accepted. The damped warm-up works from tilted centres and fails from the old far starts.
- E62 (`barrier/scripts/coupled.jl`): two chains with equal random numbers come close at $k=34$ (0.3 standard deviations) but do not meet, since about every 12th round only one of them accepts; $k=40$ running. H41 (warm-up from tilted centres, and these pairs) submitted; its two pair lines crashed on an argument and were rerun by hand (4154569).
- E63 / H42 (346f16a): limits of store levels that the other limits imply get no variable; 0.885 instead of 0.945 accepted in trials. Submitted.
- The 20 random directions of all tables since stage C consist of voltage angles only (their nominal scale is far below their spread); they say nothing on levels or outputs.
- E64 stated: conjugate gradients in place of the factor of the year, for 76 and 256 nodes; being built.
- Way of working (user, 2026-12-24): new moves are first put to the theory session, which decides on priorities; this session tries handcrafted ideas, implements and runs the large experiments.
- H32 judged: all exchange arms of the present sampler fail the growth rule from 40 to 256 nodes (move_ladder.md §16). E48 closed.
- H40, H41 judged: at 40 nodes the Gaussian rounds need as many repetitions as passes of line draws; tilted starts with a damped warm-up arrive.
- H39 judged: at optimal capacities the capacity scores mix at 40, 76, 256 nodes and at 3 h; the pumped storage contrast is 2 to 5 times slower than with ample capacities, growth undecided.
- E64: solve by conjugate gradients built (`barrier/src/cg.jl`, 1b2f2ef). H43: refusals from round-off gone, 0.27 s per round at 40 nodes. Trials at 76 and 256 nodes: 15 and 18 iterations, 0.59 and 2.4 s on 4 threads.
- E62 / H44, H46: the random pairs in time keep coupled chains 0.2 standard deviations apart. Without them both pairs of chains meet in every coordinate in the burning form (rule of X15 met at 40 nodes); without burning the medians meet, the largest differences do not.
- H36 judged on four seeds: growth in N and T compatible with logarithmic on the real grids. H42 judged: implied store walls bring nothing at daily steps.
- E65 / H47 submitted: Gaussian rounds at optimal capacities (40 nodes, daily and 3 h), implied store walls at 3 h. Old runs (`phs_modes.jl`): the slow pumped storage contrast is that of single large stores, which move nearly independently.
- H45 at 40 nodes: the random pairs in time are needed (pumped storage contrast 28 rounds with them, 127 without). H48 prepared: all sizes with the pairs, ample and optimal capacities; E66 (correlation times from pairs of chains, `memory_pairs.jl`).
- E67, X22 (independent draws from centres with random weights, `volumetric.jl draws=`, `draws_compare.jl`): not adopted by its rule. Storage contrasts agree after 10 exact rounds, the total cost is 1.6 spreads off (0.5 after 30 rounds); a draw costs about 14 rounds at 256 nodes. docs/barrier_test.md, last section.
- H45 complete (Gaussian rounds without the pairs in time): capacity scores grow 1.24 ± 0.03 times from 40 to 256 nodes and 1.03 ± 0.03 times from 24 h to 3 h, compatible by the rule (corrected below); the pumped storage contrast needs 92 to 324 rounds. E68 (near-optimal capacities from our own solver, X19): rule stated, code in work.
- H48, ample capacities: 34 s per independent state at 256 nodes on 16 threads; with the pairs in time the capacity scores grow 1.61 ± 0.05 times from 40 to 256 nodes (without 1.24), driven by the node prices. **Correction:** the score times were cut off at 50 rounds; with a sufficient window (`scores_c.jl window=5`) the growth in N is 1.37 ± 0.13 without and 1.92 ± 0.13 with the pairs, none in T. H47: implied walls at 3 h not used. E69 (H49, 256 nodes × 3 h) in work.
- E70 (H51, X25), growth at constant coldness: rounds 1.37 times from 40 to 256 nodes, as before; iterations per solve 13 → 65, above the limit, so the preconditioner (X26) comes next. H48 at optimal capacities recorded (E65: slow pumped store not cured). E68 at 100β (H50). E69 runs once at 45β (X25b), after X26. Then X17, X28.
- E72 (H52, X27): starts from a centre replace the line draws (`stage_c.jl init=lewis own=on`), arrival within 125 to 154 rounds at 256 nodes. E71 (X26): larger blocks of neighbouring nodes do not cut the iterations; blocks of stores by coupling in work. `LOSS` 1e-9 in the preconditioner.
- E68, 40 nodes: near-optimal capacities in 35 s (`barrier/src/capacity.jl`), cost 5.2 % above the optimum at β, 0.58 % at 10β. **To do: `src/lp.jl` lets reservoirs take in and lose power (eta_in = 0, `pp` bounded by the rating only); bound `pp` by 0 there, solve the references again, see how far the optimal capacities of H39 move.**
- H48 interim: mean correlation time over all coordinates flat from 40 to 256 nodes and from 365 to 2 920 steps (E66); levels of pumped storage grow 2.2 times in N; at optimal capacities the largest pumped store is slow (135 rounds), not cured. E67 (X21, the volumetric centre): fails by its rule, but cheap and a good start.
- Capacity scores at 40 nodes mix with the new rounds and pairs (90 % of τ below 16 rounds, ample capacities).
- H48 at 40 and 76 nodes complete: scores mix in about 15 rounds (90 %) at ample and optimal capacities; the pumped storage contrast is not cured at the optimal ones (133 rounds against 28).
- **Open:** H48 (main arm), H47 (lines 1 to 4, 9 to 12), H45 (Gaussian rounds without pairs over 40, 76, 256 nodes and 3 h; running), judge H35 (1 024 × 64); then the Gaussian rounds at optimal capacities, where the pumped storage contrast is slow.

## 2026-12-23 (login01): file limit of the project folder
- From about 18:20 no new file could be created under `/p/projects/coen` ("No space left on device"): the group folder held 20 971 505 files, 15 below 20 × 1024 × 1024, presumably its limit (`df -i /p/projects/coen`); this project held about 290 000 of them.
- Removed at the user's request: Reactant's GPU autotuning cache (124 782 files of 90 bytes in `env/julia_depot/scratchspaces/3c362404-…/xla_persistent_cache_0_0_438/`; rebuilt by the next GPU compiles, 17 s instead of 10 s until then) and the code checkouts `campaigns/⟨id⟩/code` of the finished campaigns H0 to H30 except H26 (about 41 000 files).
  To get one back: `git worktree add --detach /p/projects/coen/esm/campaigns/⟨id⟩/code ⟨commit⟩` with the commit of `campaigns/⟨id⟩/campaign.toml`, then prepare it (hpc.md §6). H21, H24, H25 are the local branches `cpu-variant/⟨id⟩`.
- After the space was free again, `results/` stayed locked on login01 and `archive/H32/` on compute nodes until about 19:57: a few operations that were creating a file at 19:11 did not return and held the locks of their folders, each on its own machine. It cleared by itself. The missing archive copies and ledger lines of H31 and H32 are made up (`hpc/repair_archive.sh`); checked at 20:01: all 34 finished runs complete.
- **Still so:** csp14c06 and csp14c07 are draining since 18:37 ("Kill task failed", jobs of another project); the group's space is at 49.74 of 50 TB (soft limit).

## 2026-12-23 (login01): the move ladder on the real grids, H31, H32
- H31 done and judged (move_ladder.md §15): flat in T, not shown in N; the cost is not in equilibrium at 76 and 256 nodes.
- Loop flows drawn once per step (`device/src/gloop.jl`), halo growing with the cell, H32 prepared and submitted (all 28 lines; 13–18 this evening).
- The slow cost at 76 nodes (move_ladder.md §14): 37 % within the steps, 63 % across; of the latter about three quarters are pumped storage, mostly over 7 to 30 days (`device/scripts/step_lp.jl`, `year_lp.jl`).
- E51 (a density that vanishes at the limits, barrier_test.md §5): prototype `barrier/`, stages A and B done and checked (510e467, e6f5049). The present density ($b=0$) keeps its place as main arm (user); with the computed directions its cost relaxes in 4 to 7 passes at every size.
  Store levels need random pairs of steps besides (597c448: R 1.2 and 1.6 over a factor 64 in T); $b=2$ is fast but pins the seasonal level, $2/T$ is slow.
- Stage C (the 40 nodes × 24 h of H31/H32): settings and rules stated before its data (b2a8b45); the code is being built.
- After the outage: `hpc/repair_archive.sh` made up the archive copies and index lines of 15 finished runs of H31 and H32; none missing now (that closes the open point of the section above).
- **Open:** judge H32 (256-node exchange arms still running); E51 stage C, the grids in space (below, barrier_test.md §5), then grid × time; the space of the project folder (49.74 of 50 TB, shared with the group).

## 2026-12-23 (login01): theory of n log n sampling
- Literature (`literature/`, 38 papers) and theory notes (`theory/`): entropy contraction for Gibbs steps along arbitrary directions, with it $TN\log TN$ draws for the dispatch with smoothed, strongly convex terms;
  hard walls covered for loss-free transport networks only; the real target (hard walls with the voltage law and storage losses) is open.
- The theorem's constant computed for the exchange arms of move_ladder.md §13 (E50) points to loop flows through the DC links as the slow part of the line export; confirmed with a loop draw at 40 and 76 nodes.
- Kirchhoff's voltage law (`theory/05_joint_exchanges.md`): a formula for when pair exchanges are slow; joint exchanges that hold the binding lines (from the simplex tableau) mix in $O(n\log n)$ draws at low temperature with hard walls, voltage law and losses,
  as long as no price-setting unit or further line is near a limit. Paper work only, one exact three-unit check.
- Joint exchanges judged in the quadratic proxy on the 40- and 76-node grids (05 §5.7): slowest mode at most 10 sweeps at 76 nodes against more than 10⁴ for pairs with every loop drawn singly; as dense as pairs over the whole grid. The basis has to follow the widths (Theorem 6).
- Steps near a change of basis (`theory/06_near_degenerate.md`): the simplex basis can lose a factor $n$; one balance with hard walls at its limit relaxes in four sweeps for all capacities, costs and temperatures under a sign condition (Theorem 5); bases that adapt to the state are covered if held for a few sweeps.
- Correction: the templates' loops are 9 of the 22 independent ones at 76 nodes (1 of 7 at 40); the loop results of `theory/03` hold the other links fixed.
- Prediction for the slow cost at 76 nodes, before its diagnosis (`theory/07_dump_exchange.md`): within the steps, DC links behind tight AC lines, few steps; and the joint exchange defined ready to build.
- The full dispatch as one linear program (`theory/08_full_model.md`): with a factor in the density that vanishes at every limit, $O(TN\log^2TN)$ line draws per independent sample, whatever the network, the losses and the temperature; without it some linear programs need at least $n^{3/2}/16$. Based on a method of Gu, Shi, Tian, Yang (October 2026). One linear solve per round; near-linear cost with the voltage law is open.
- Prediction for the slow cost across steps at 76 nodes, written before the measurement of the other session (theory/09, commit bfd9b91): the pair in time stalls where the own gas unit does not set the price; mostly pumped stores. Joint move with the stores defined; not to be built for now.
- **Decided (user, 2026-12-23): "I accept the modified density."** The ensemble may contain the factor (distance to each limit)^b (theory/08 §8.2). Not yet in `docs/system/` or the code. **Superseded the same day (user):** "I heavily lean towards keeping the linear density and treating the alternative as an analytical regularisation for now." The ensemble stays as it is.
- On the user's two questions (theory/10): the counterexample is dense and cannot be drawn sparsely in low dimension; larger blocks do not rescue the old density; with the new one, whole levels of directions along an elimination tree can be drawn at once, exactly. One factorisation of the year: 2·10⁹ operations at 76 nodes, 5·10⁹ at 256 (365 steps, hydro and pumped stores).
- Capacities and weather under the new density (theory/10 §10.6): normalisation p^b(1−p/k)^b for power boxes; no outer step makes the dispatch infeasible if the unserved load is integrated out and utilisations are held; a response step instead of the repair pass (proposal, untested).
- Is the new density needed? Not shown (theory/11). At 40 nodes the deciding number c(f) is 0.9 to 3 for the seasonal contrasts, gas, dump and cost (b = 2 would force it below 0.5): harmless. It is 88 for the mean hydro level, for which an extra draw exists (theory/11 §11.5, `theory/scripts/check_needed.py`). b = 2 on every level limit would pin the seasonal storage; the theorem also holds with one weight per limit. Prediction for E51 and objections to its plan: theory/11 §11.4, written before any result.
- **Decided (user, 2026-12-23):** E51 also runs the new method with the present density (b = 0), on the small systems and at 40 nodes ("I think yes to your last question").
- **Decision needed (user):** weights and β of the new density, if it is adopted; recommendation 2 on power, line, link, shed and dump limits, 2/T on store levels, β ≈ 2·10⁻⁴.
- **The theory session is closed** (user, the same day: two sessions had become confusing). `theory/` and `literature/` are free for the remaining session; entry point for mathematical work: [../theory/HANDOVER.md](../theory/HANDOVER.md).
- Resumed the same day as purely mathematical work (user). Sparsity with capacities as variables (`theory/12_sparsity.md`): each capacity is a hub over all time steps, local in space. Counting arguments and elimination survive (about 10 % more tree height); drawing capacities and dispatch in turn needs of the order of $T$ rounds or more, with the dispatch following in the right weights the number grows like $\log T$ in small exact examples. Corrected: a factor 2 in the remark after Prop. 7 (`theory/10`).
- Line expansion (user: a typical use of PyPSA; `theory/13_line_expansion.md`): with fixed impedances the lines are further hubs; with impedances that follow the capacity the dispatch at given capacities is unchanged, but the cost over the capacities is not convex (two optima on a triangle). PyPSA's iteration can stop at a point that is not optimal (constructed case, 9 % above). **On the 40-node grid** (48 steps, three variants, eight far-apart starts each): one optimum, no humps; PyPSA's iteration ends 35 to 270 MEUR a year above it (0.04 to 0.2 %). Impedances frozen at the optimum charge roughly a fifth too much for leaving it. The user keeps both versions.
- The capacities' Langevin step (user's question; `theory/14_capacity_chain.md`): with relaxed dispatch and a convex cost its relaxation time is the widest valley over the step, squared, up to $\log N$, without $T$; for the NL/DE solar block that gives about 2 000 steps, measured 1 930 (H28). The dispatch has to follow a capacity step, otherwise lag and a one-sided error.
- Sweeps per capacity step and the score along the response (user's request; `theory/15_lag_theorem.md`): convergence theorem with explicit constants for discrete steps and kinked costs (jump of the dispatch, share the sweeps remove, noise of the score); averaging the score over a line the sampler draws from is unbiased and never noisier. On four recorded 40-node states the score in use has a noise of 2.3 capital costs per gas unit and state, the one averaged over the unit's own line 0.01 (median; gas hardly scarce there). Not built.
- Three independent reviews of the theory (user's request; `theory/reviews/`): (1) the theorems hold, several claims made by joining them did not and are corrected (draw count with small weights, operations, first sample, no entropy version of Theorem 7); (2) sparsity: exact steps plus one yearly chain per store node, proved loss factor, which grows from 40 to 76 nodes; (3) a sampler without a chain, independent draws plus one convex solve, in another ensemble, with the free energy of the capacities in closed form; cost and gas agree with the flat law on four recorded 40-node days, line flows are narrower. Open: capacity scores of a whole year against the equilibrium run.
- Next steps for theory and experiments (user's request; `theory/NEXT_EXPERIMENTS.md`): five approaches ranked, experiments X0 to X9 with set-up, cost, prediction and rule stated before the data. X0 is urgent: the 40-node test of E51 (stage C) keeps only its last state, X2, X8 and X9 need its states.
- Fourth review, on systems too large for a linear program (user's request; `theory/reviews/04_beyond_optimisation.md`): sampling the whole dispatch is no easier than solving it roughly (proved); the capacities can be had from a coarse model plus one correction per block. Checked: its test in time was 24 times too cold, and at our temperature the version proposed is off by 7 to 43 % for gas on one node; with coarse prices instead of merged variables at most 5 % (once 12 %) (`theory/scripts/check_zoom.py`).
- E51 stages A and B against the prediction of the theory (`theory/11_weights.md` §11.4, Outcome): right for $b=2$ on every limit, wrong for the short store at $b=0$ (needs random pairs of steps) and for the recommended weight $2/T$ (slow).
- The solver inside the sampler as an optimiser for capacity expansion (user's remark: generic solvers such as Gurobi fail at the largest sizes; `theory/16_optimiser.md`, belongs to P7): with free capacities the closed free energy gives a feasible answer whose own prices prove a gap of at most $n/\beta$ (proved; one node, up to 34 560 variables, `theory/scripts/check_optimiser.py`). New would be the linear algebra, not the outer method; whether it scales is experiment X10. A specialised solver exists (PIPS-IPM++).
- How large $k$ must be (after the first results of H33; `theory/17_choice_of_k.md`): for linear observables a fixed $k>8$ bounds the loss from small Gamma variables at every size (Prop. 16, proved here), so no $k\sim\log n$ for that reason; $k\le4$ can cost a power. For all functions open. Tested on the kept states of H33 (17 §17.4): loss at most 3.4 at $k=8$ from 16 to 1 024 nodes, up to $10^5$ at $k=2$; the constant of conjecture A for the worst linear function is 1 to 2 without growth; in measured passes $k=4$ is the fastest (15.6 to 28.0).
- After E53 (directions within two hops fail; `theory/18_reach.md`): eliminating every step exactly and keeping one chain per store node solves the whole year in 20, 44, 45 iterations at 40, 76, 256 nodes (to 1e-6), with a proved bound that contains no $T$ (Prop. 17); it replaces the preconditioner of X4, X8 and X10. The far part of the store directions has small rank per region (four common responses); a sketch of cheap exact draws from it.
- What the solvers teach the sampler (user's question; `theory/19_solver_ideas.md`): one Hamiltonian trajectory for all coordinates per round, with the round's own matrix as mass, is exact and needs no far directions; about $n^{1/4}$ solves (11 to 33 for 10⁴ to 10⁶ limits). Toy grid of one step, 16 to 1 024 nodes: 90 to 96 % accepted, 10 to 40 rounds, means as plain line draws. No time, no stores yet: proposed as X11 with prediction and rule.
- Two proofs (user's request; `theory/20_trajectory_theorem.md`, `theory/21_one_store.md`). (1) A round by one trajectory for all coordinates needs $\tilde O(n^{1/4})$ solves on every polytope, also at $b=0$. (2) One store at $b=0$, constant price: rounds independent of $T$ and store size if the level limits get Gamma variables at one step only; other prices computed. The conjecture with uniform pairs of steps is false when few steps are free. Proposed: X12, a draw of a store's whole path. `theory/20` §20.4: which moves suit a GPU.
- Both proofs refereed by an agent without part in the work (`theory/reviews/05_proof_check.md`): the theorems are correct. Repaired around them: the path draw needs a random lattice width and must be drawn between the rounds (X12, arm 3 amended before any data); the store theorem covers free ends, not yet the cyclic year; $\max(1,1/b)$. Cost of a linear solve added, theory and counts (`theory/20` §20.5). For the measuring session: `barrier_test.md` §5 explains the slow arm with $2/T$ by its Gamma variables; exact rounds would have τ of at most 9 there, so it is the one pass of draws.
- Rounds with a Gaussian second step (`theory/22_gaussian_rounds.md`): another law for the auxiliary variable of each limit makes the whole dispatch Gaussian given these variables. One solve per round, exact for the present density, no line draws, no trajectory. Toy grids up to 256 nodes: cost and gas in 3 to 6 rounds with reflections; store levels need shift and pairs besides. Proposed as X13, before more work on far directions. With voltage law, stores and time (up to 100 nodes or 384 steps) 5 to 50 rounds without visible growth, given one shift of each whole level per round; the kink of the form without burning becomes one more wall per store and step (§22.8, exact).
- Review of Theorem 16 (`theory/reviews/06_gaussian_rounds.md`): correct; the number of refusals was wrong ($k\approx28$ to 30 at $10^5$ limits, 47 at $10^9$, not 20 and 40), inexact solves need a residual in the test (now Prop. 19), the table for one store came from too short chains. All repaired in note 22; the measuring session was told before its long runs (E61).
- Solver without a factor of the year on toy networks (`check_cheap_solver.py`): 20 to 60 iterations per round up to 4 096 nodes or 128 steps. Far starts for E61: centres of tilted costs, arrival within 33 rounds.
- Prices from the solve (`theory/23_prices.md`, Prop. 20): quiet scores for all capacities at once, also scarce ones; a gap $n/\beta$ to the optimum for free; momentum in the capacity step. Proposed as X14.
- Theorem 21 (`theory/24_memory.md`): at the present density the number of rounds is bounded without $T$ if the stores forget within a window; first such bound with stores on a grid. Seasonal stores and space stay open. On toys the number of rounds does not depend on the temperature up to 100 times colder, the solver's iterations do (26 to 72).
- Joint blocks for the stores of a small region halve the solver's iterations or better (`theory/22` §22.9). Starts that get stuck (E61 and here): cause and a damped warm-up (§22.5).
- Capacities as further coordinates of the same draw (`theory/23` §23.5): at one temperature 20 to 35 rounds, no growth from 12 to 192 steps on toys, states within 0.1 % of the optimum at a colder temperature. Two chains with the same random numbers meet in every coordinate (`theory/25`); proposed as X15.
- Review 07 (`theory/reviews/07_prices_memory.md`) of Props. 18 to 20 and Theorem 21: the statements hold (Theorem 21 for the open year after a repair); wrong were the table of store memory (script error, replaced: about 0.3 E² steps at a flat price), the Langevin time in the comparison with momentum (4/(Jr), not 2/(Jr)), and several summaries in 22 to 24. All corrected.
- **Walls that are implied need no variable** (`theory/26`, Props. 22, 23): exact, 1 to 5 % of the store walls keep a variable, the half-year contrast falls from 30 to 56 to 12 to 18 rounds on toy networks and no longer grows with the horizon. Proposed as X16.
- Lost acceptance at colder temperatures and long years was round-off; solving for the change of the state and one or two refinement steps cure it (`theory/22` §22.10): 0.96 accepted at 1 000 times the present β. Budget at N = T = 10 000 in the same note.
- **Capacities at their own temperature by few long steps** (`theory/27`): 100 to 500 rounds per independent state on toys for β_k/β_v from 1e-2 to 1e-4, right against a law known by quadrature up to steps of 0.2 widths. Longer steps hit the wall where supply stops covering the peak and heat the chain without refusals; alarm: the mean squared velocity must be 1. Proposed as X17.
- **Why the coupled chains of E62 stop at 0.3** (`theory/25` §25.5): the kink of the form without burning pushes them apart when one charges and the other releases (toy: 1e-14 without it, 0.7 to 1.3 with it), and one-sided refusals. X15 amended: form that can burn.
- **Slow flows over DC links** (`theory/26` §26.6): many limits of similar room hold a circulation; one exact draw per link and step cures it on a toy grid (28 to 2 rounds). Proposed as X18, only for free line or link capacities.
- **Free capacities in the cheap solver** (`theory/28`, `scripts/check_capacity_solver.py`): a tile's capacities in one block with its store levels, conjugate gradients instead of a dense border; 11 to 16 iterations up to 256 nodes on toys (separate blocks: 154 at 144 nodes), about 50 at a gap of 1 % to the optimum, 160 at 0.1 %. Proposed as X19: near-optimal capacities at 256 nodes in minutes.
- Review 08 (`theory/reviews/08_skipping_long_steps.md`) of Props. 22, 23 and the estimates of `theory/27`, `theory/18` §18.1: the propositions hold after small repairs; wrong were the bound for averaged prices after the drag (27 §27.2) and a sentence on the pattern of the factor (18 §18.1; the counts stand). Corrected.
- Outcomes entered in `theory/NEXT_EXPERIMENTS.md`: X15 met at 40 nodes in the burning form (H46), X16 dropped at daily steps (H42; once more at 3 h). Prediction for H47 (rounds at optimal capacities) written before its data.
- **Correlations of every quantity from pairs of chains with equal random numbers** (`theory/25` §25.6, Prop. 25, `scripts/check_memory_bound.py`): an equality that needs no meeting; one pair of 200 rounds gives the mean relaxation time of all coordinates within 3 to 12 % on toys. Proposed as X20 for the growth from 40 to 256 nodes and from 365 to 2 920 steps.
- **The dispatch without mixing** (`theory/29`, Props. 26, 27, `scripts/check_price_function.py`): the volumetric centre, one convex problem, gives means, spreads and capacity prices of the dispatch on toys to about 0.1 spreads and a few percent; centres with random weights give independent draws with a known density, 4 to 6 solver steps each from 9 to 196 nodes and 24 to 1 536 steps. Not refereed, not tried on the real system. Proposed as X21 and X22, before more long runs at large sizes.
- **The drag of the long capacity steps replaced by a primal–dual jump** (`theory/27` §27.5, `check_capacity_network.py ... pd`): 7 to 10 rounds per step from 9 to 100 nodes instead of 8 to 20, same law.
- **Referee report on Props. 24 to 27** (`theory/reviews/09`): all hold after small repairs, one side claim of 26 was wrong; repairs taken in. **Independent draws of capacities and dispatch together** by conjugate gradients (`theory/29` §§29.4, 29.5): 100 to 160 iterations per draw from 25 to 256 nodes and 24 to 384 steps, cost right to 1 to 2 % of its excess over the optimum (toys).
- **Better weights for the centre and the draws** (`theory/29` §29.8, Prop. 28, `check_weight_exponent.py`): leverages in the metric w^e/u^2. Exponent 0.35 cuts the error of the total cost from up to 1.05 to at most 0.24 spreads on the toy grids; exponent 1 for the capacities gives the averages of a capacity law much hotter than the dispatch. Independent weights lose spread along valleys made of many small kinks. X17, X21, X22 amended before their data. The slow pumped store is not held by scarce partners (both of the theory session's explanations refuted).
- **Exact weights** (`theory/29` §29.9, Prop. 29): the mean of a flat law is the centre with weights mean price × mean distance (in [0, 1], sum n); it explains the best exponents, 0.35 for the centre and 0.5 for draws (`check_weights_network.py`: draws on toys up to 10 750 variables off by at most 0.2 spreads in cost and contrasts, no spread lost). E67 recorded: on the real 40 nodes the centre is a start, no check, because a local error of 0.003 to 0.01 per variable adds up over the year. X22 runs with exponent 0.5.
- **Theory session, 2026-12-24, night (theory/29 §29.10, theory/NEXT_EXPERIMENTS.md):** outcome of X22 recorded (independent draws on the real 40 nodes: store contrasts and spreads right at once, total cost only after about 50 rounds; a draw at 256 nodes costs 14 rounds): starts, not a replacement of mixing. The growth of the cost offset over the first 10 rounds needs no hidden slow quantity: fast parts that are too low vanish first. New: draws for the form without burning, walls of the kink given the state and then a draw between them, checked on one store against a transfer matrix (`theory/scripts/check_kink_draws.py`). X23 stated with predictions and rule: such starts at the optimal capacities, where one pumped store takes 133 rounds.
- **Theory session, 2026-12-24, late night (theory/22 §22.11, `theory/scripts/check_momentum_gain.py`):** what the reflections of the Gaussian rounds gain. With the right memory (alpha about 1 - 0.85/sqrt k, so 0.85 at k = 34 is right) the price of a safe accept test is sqrt k, not k. A slow store bounces inside a cage after about three rounds, on a toy and in the recorded series of H45, H47, H48 alike; more memory does not help it. The growth of the capacity scores in H45 (1.24 in N, 1.03 in T) continued to N = T = 10 000 gives about 50 rounds, an extrapolation by a factor 40 in N. (Corrected in the next entry.)
- **Theory session, 2026-12-24, 22:00 (theory/30, theory/NEXT_EXPERIMENTS.md §3b, theory/22 §22.12):** the theory of the sampler as it runs is now in one note, `theory/30_current_sampler.md`: target, one round, proof that it is exact with any solver accuracy (Theorem 30, tested against quadrature), what is proved and what is only measured about its speed, cost, sizes. *Correction:* the growth of the capacity scores reported before (1.24 in N, "about 50 rounds" at 10 000 nodes) had its correlations cut off at 50 rounds; it is 1.4 in N, none in T, some 60 to 80 rounds at 2 810 nodes (extrapolated). *Temperature:* all growth runs kept beta per euro, so larger systems were 6 to 8 times warmer per variable; at a fixed relative gap the coldness per variable is the same at every size (Prop. 31). *New goal of the project owner:* the full unaggregated PyPSA-Eur grid at hourly steps, at fixed weather. Counted: 1 730 nodes (setting `all`) or 2 810 (raw), 0.9 to 1.5e8 coordinates, 40 to 76 GB per round. Steps X25 to X31 stated with predictions and rules; first X25, growth at constant coldness.
- **Theory session, 2026-12-24, 22:15 (theory/28 §28.3):** why the capacity solver (E68) stood still at 100 beta: its solves stop on a plateau, and a relative accuracy of 0.1 lets one limit take the whole error. With `tol=1e-3` the 40 nodes at 100 beta arrive in 146 steps (8 minutes, 4 threads), 0.06 % above the optimum. Lowering the temperature in stages does not help. X24 at today's beta is dropped in favour of X25b (256 nodes at 3 h, 45 beta, after X25).
- **Theory session, 2026-12-24, 22:45 (theory/28 §28.3):** the slow part of the capacity solver in the cold (blocks computed twice for lost digits) is mostly unnecessary: with the threshold `LOSS` at 1e-9 instead of 1e-6 it is 3.8 times faster at 40 nodes and 10 beta, with the same iterations and result. Tried on a copy; the change in `barrier/src/cg.jl` is left to the measuring session.
- **Theory session, 2026-12-24, 23:00 (theory/NEXT_EXPERIMENTS.md X17):** moving capacities at fixed weather go ahead, first at 40 nodes, after X27. The project owner left the decision to this session ("Take a decision for me, best judgement"). Scope, temperatures, starts and an absolute rule are written there; no stochastic weather, larger grids only after the rule is passed.
- **Theory session, 2026-12-24, 23:30 (theory/27 §27.1, NEXT_EXPERIMENTS X17):** the width of a capacity defined before the data of X17, on the measuring session's question: square root of (spread of the capacity / spread of its force), at most 2 / |mean force| and a third of the range. The second term is new: for a capacity at a bound a width of 10 spreads doubles the mean (one coordinate, `check_width_bound.py`); on the 9-node toy the problem does not occur and the term changes nothing. A cap by the spread seen so far makes the capacities stick. With wide bounds single units are too hot at 0.2 widths, so X17 runs 0.1 first.
- **Theory session, 2026-12-24, 23:45 (theory/18 §18.5, NEXT_EXPERIMENTS X25, X26):** outcome of X25 judged: coldness costs no rounds, the iterations at 256 nodes fail the rule. Cause found on systems extracted from the end states: the slow directions of the solver are exchanges between reservoirs of a few places in one to three steps, which regions by hops cut apart. Stores grouped by coupling, at most 16: 24 iterations instead of 68 at 256 nodes, 19 and 17 at 40 and 76; larger hop regions and a second level do not help. To be confirmed in the sampler (X26). New: `extract_levels.jl`, `check_regions.py`.
- **Theory session, 2026-12-24, 23:55 (NEXT_EXPERIMENTS X27, X25b):** X27 judged: arrival from the centre at 256 nodes after 125 and 154 rounds, on the line of the rule (150), strictly not met, used all the same in place of the line draws. Starts of X25b fixed: A centre, B far start; from rung C on the centre of a tilted cost as the far start.
- **Theory session, 2026-12-25 (theory/18 §18.5, NEXT_EXPERIMENTS X26):** X26 recorded as passed (21.9 iterations at 256 nodes in the sampler). For larger grids: the groups can be chosen from some 24 steps picked by the solver's own soft directions, two solves, as good as all 365 at 40, 76 and 256 nodes; evenly spaced steps are a matter of luck below some 90 (24 to 42 iterations with 46). `check_regions.py few`.
- **Theory session, 2026-12-25 (NEXT_EXPERIMENTS X28, X29):** X28 recorded as good by its rule (256 nodes 3.02 % above the reference in 411 s; revised time prediction wrong). For rung C the settings are fixed; the missing piece is a PyPSA-Eur build with `clusters: all`, which can start at once.
- **Theory session, 2026-12-25 (NEXT_EXPERIMENTS X29):** data of the 1 730 nodes compared with 40 and 256: totals agree, but the 256-node files lack a Swiss reservoir plant of 2 180 MW (0.32 h of storage, dropped by the 0.5 h filter of `prepare_data.py`). Suggested: reservoirs with less than one step of storage become run of river, at every size. X29 compares 40, 256 and 1 730 nodes by one recipe.
- **Theory session, 2026-12-25 (theory/29 §29.11, NEXT_EXPERIMENTS X25b, X29):** second start in the cold defined: centre of a cost tilted mildly along the slow contrasts themselves (seasonal contrasts of the stores, gas between parts of the grid). At 40 nodes × 24 h, 4β they start 6 to 13 spreads out on opposite sides with 0.88 to 0.96 of rounds 1 to 50 accepted, and return as fast as the correlation time inside the chains says. Price contrasts cannot be started apart by any tilt tried. The old tilt (`tilted`) put both sides on the same side for the reservoirs, and its store part is a third of what its docstring says.
- **Theory session, 2026-12-25 (theory/27 §27.8, NEXT_EXPERIMENTS X17):** moving capacities: three price rounds straight out of a centre are not enough on the real grid (E74's trial: prices 3 to 13 % of the capital cost too high, always the same way). That amounts exactly to wrong capital costs (Prop. 33) and no check inside the chain can see it. Now 20 rounds are thrown away first, and a side check at fixed capacities measures what is left; rule and predictions changed before the campaign's data.
- **Theory session, 2026-12-25 (theory/27 §27.9, NEXT_EXPERIMENTS X17):** single small stores were thrown far away in the trials. Near zero the law of a capacity goes like κ^(rT) (Prop. 34; 0.365 here, 0.40 seen), and steps in κ fail there at every length (mean 9 to 44 times too large against an exact law); steps in log κ are right to 0.2 %. X17 now steps in log κ with symmetric clipping; the moved state is dropped after its pilot. The go test failed by its letter (squared velocity 1.69 on the way from a start near zero); shown to be drift, rule amended before the campaign.
- **Theory session, 2026-12-25 (theory/18 §18.6, NEXT_EXPERIMENTS X29):** the 40 nodes of the new series are 1.3 times harder for the solver than X25's at the same accuracy, with the same kind of slow directions. An extra exact solve in the hard steps gains no more than groups of 32; not built. The 256 nodes go on.
- **Theory session, 2026-12-25 (theory/27 §27.10, NEXT_EXPERIMENTS X17):** H57 judged: step, prices and sums right, but the two starts disagree on 25 of 219 single capacities, so the rule is not passed. Cause: only the sum of the gas capacities is held firmly (one direction of the force, 93 % gas), exchange between nodes is almost free, and one width per capacity makes it crawl. Proposed: a width of its own for the gas sum and a coordinate that is log κ near zero and κ above; on a surrogate with the sizes of the records 26 to 36 steps instead of 111, independent of the number of units. Rule and predictions for a second run written before data.
- **Theory session, 2026-12-25 (theory/28 §28.5, NEXT_EXPERIMENTS X17, X28, X29):** H62 checked and agreed (H57's runs had different seeds after all). X28 at 1 730 nodes recorded as good (3.79 % above the bound, 102 minutes). Its 549 Newton steps: starting prices are not the cause; the start's 1 000 MW of unserved load per node explains a factor of 2 of 10, the rest is open. Limits for X29 in rounds, from H60: 51 compatible, above 82 fails.
- **Theory session, 2026-12-25 (theory/30 §30.4, NEXT_EXPERIMENTS X29):** H60 judged compatible with logarithmic growth (ratio 1.19 ± 0.19 from 40 to 256 nodes). Its single scores with 300 to 400 rounds are spikes near the ends of a run that the estimate from lag differences takes for a correlation without end: 36 and 57 rounds at most by the usual estimate. Quantiles unaffected. Expectation for 1 730 nodes written before its first round: 25 to 40 rounds. With the repaired estimate (`tau=ends`) the ratio is 1.24 ± 0.11; it decides at 1 730 nodes (compatible up to 48 rounds, failure above 76).
- **Theory session, 2026-12-25 (theory/18 §18.7, NEXT_EXPERIMENTS X32):** the 274 iterations at 1 730 nodes come from many small stores that share one price, a mode no small group can hold (my prediction of 50 to 75 was wrong). Proposed: groups of at most 64 and 16 zones of the grid as a coarse space, one vector per zone and step, used as deflation; 12, 13 and 15 iterations at 40 and 256 nodes (year) and on the 48 exported steps of the 1 730 nodes, instead of 42, 41 and 40 with the present groups. The whole year at 1 730 nodes is untested. New: `check_coarse.py`.
- **Theory session, 2026-12-25 (theory/18 §18.7, NEXT_EXPERIMENTS X32):** X32 judged: not enough by its rule (107 iterations at 1 730 nodes with groups of 64 and 16 zones, 45 with groups of 128). What is left are large stores that the groups separate. Proposed for H65: all 222 reservoirs and pumped stores in one group, no choice of steps needed; on the 48 exported steps as good as groups of 128.
- **Theory session, 2026-12-25 (theory/30 §30.11, NEXT_EXPERIMENTS X33):** rule from the project owner: a new unit type must not break anything; learned tuning is fine. Search for names of unit types: the round, the solver and the single widths have none; the width for the gas sum (H62) and my group of reservoirs and pumped stores do. The gas direction can be learned from an arrived run (overlap 0.94 with the sum); the named group is withdrawn as a rule. `prepare_data.py` leaves out unknown generator types without a message. X33 adds two unit types as a test.
- **Theory session, 2026-12-25 (theory/31, NEXT_EXPERIMENTS X34):** new handle on the rounds at the flat density: at most e·k·Λ rounds, Λ the largest eigenvalue of the correlations between the limits (Theorem 35); bounded for one balance with any units (36), trees of lines and one store with any prices if level limits get no variable (37). Refereed (theory/reviews/11): theorems right, several conclusions around them corrected; the bound can be a factor T too large, and the measured number is a lower bound and a diagnosis only. §31.6 (same day): with idle limits and rare events left out, the norm at the actual law is bounded up to logarithms by λ and by how many limits bind together (none seen above the noise on H60, except the shift of reservoirs); open is one conjecture on the tilts that occur (they lower the norm for one store). Refereed (reviews/12), wording corrected. The conjecture of Kannan, Lovász and Simonovits is reported proved (arXiv, October 2026). Measured on saved runs (H45, H47, H48, H51, H60): the number orders the relaxation times of the store levels, no growth from 40 to 256 nodes. New: hydrogen levels slow down at finer time steps (120 → 300 rounds from daily to 3 h at the same coldness per coordinate, 860 warm); skipping implied level limits brings 860 to 44. X34 tests that before hourly runs. §31.7 (same day, not refereed): one step on a grid with loops; with the voltage law, equal costs and lines far from their limits the number grows like N (Prop. 40, counterexample computed up to 576 nodes), without the voltage law it stays below 1 (measured only); on the real grids of 40, 256 and 1 730 nodes the formula gives 0.2 to 1.6, no growth. X25b recorded as passed, H67's thresholds and first findings entered. §31.8 (same day, refereed, theory/reviews/13; corrections worked in, also to §31.7): the conjecture of §31.6 is not needed; with linear costs and the theorem of Kannan, Lovász and Simonovits the law splits in one step into Gaussians cut by the limits (Theorem 41), and the rounds are bounded up to logarithms by the crowding number times the size of the groups of limits near at the same moment (Theorem 43). Not shown: that these numbers stay small in large systems. Counted for seven whole years at 40 nodes (H60): groups of at most 8 limits (the kink of one node), except one reservoir near empty for weeks in two states (24, 125). §31.9: the crowding number of the whole year and grid together, measured by time scale with pooled frequencies: 4 to 6 at 40 nodes, 4 to 9 at 256, no growth seen, except seasonal motions (reservoirs 194; the rest not settled at 256 nodes). Extension (not refereed): only limits with a variable count. §31.10 (not refereed): the same holds inside a group of near limits (Lemma 44): 6 and 8 instead of 24 and 125 in the two states with long spells of an empty reservoir, if its levels are thinned; finer time steps then add nothing to the bound from the levels. §31.11 (refereed twice, reviews/14, corrections worked in): the rule that chooses the variables anew in each round (theory/26, `thin.jl`) is now inside the theorem, a limit counts by how often it is named; counted on saved states at 40 nodes with one set of weights: crowding number of the worst reservoir 234 → 0.9, hydrogen 8.0 → 1.2 (judged), year and grid about 4 in every band and 8 at the worst single step, at most 8 limits really named in a group (7 of 125 in the longest spell). §31.12 (Prop. 49, refereed, statement repaired): the Gaussian step with its test instead of an exact draw costs at most a factor 2 if k, kw and z² grow like ln m (order only, no useful number at k = 32); about one visited state in a thousand of the real runs refuses most draws, without effect on the speed. §31.14 (Prop. 50, refereed): solves stopped early cost a factor 2 at an absolute error of 1/ln(rounds); acceptance formula erfc(ε/2√(1+α)), checked. §31.15 (Prop. 51, refereed): with one plain round (no reflection, fresh variables) in 50 the bound covers the sampler with reflections, shifts, pairs and CG, at a factor 200 and for linear costs (kinks without burning open); costs a few per cent in a toy; `take!` in cg.jl would have to rewrite the scores also at alpha = 0. §31.16 (Theorem 53, not refereed): the crowding number of one store's levels is bounded by a constant for any prices, size, length of the year and time step, with weights that follow the store's own random motion; computed exactly, at most 2.5 in a search for the worst; with the same weights far limits count only logarithms (Lemma 54). H68, start A: the margin thin = 5 is too small at 3-hour steps (a limit left out is missed in 7 % of the rounds, counted 0.077 against 0.072 in the run); thin = 6, kw = 72 is the next to try (NEXT_EXPERIMENTS, X34). §31.13: the same rule for the 2^s dump limits of a node (X35 in NEXT_EXPERIMENTS): crowding number judged at 40 nodes: bands about 4 → below 2, worst single step 7.9 → 2.6; at 256 nodes the fast bands 3.6 → 1.2, the slow ones not resolved; the other conditions of Theorem 47 still hold in the counts; on a one-node toy the dump relaxes about twice as fast, exact. The margin 6/72 halves the refusals; X34 itself missed its rule (scores 1.5 times slower with 5/50), so skipping is not taken for the hourly runs yet. §31.17: why a solve of H68 broke off (limits with almost no room take the digits of five steps; tested on the kept state); the skipping rule X35 is no cure; Lemma 55 brings such limits in as an exact small correction (400 iterations without result → 147, no dense answers), proposed as X36. §31.18: one store followed along the year (Props. 56, 57): the conditions on groups, far limits and rare states are gone, left is one number per scale, computed (at most 9.3) but not proved bounded for all prices; first numbers for stores with losses. §31.19: for several stores on a grid an exact balance along the year, nothing multiplies up per step (Prop. 58, checked numerically); the inequality that turns it into a bound holds without obtuse angles (Prop. 59) and fails step by step in general; a conjecture for the whole year as one polytope was refuted on 2026-12-26 in its first form (free metric), open with the covariance. Hourly run H69: $k$ was below the formula, one law for limits below 0 over seven runs. X36 judged (option taken from 1 000 nodes on), H67 judged (capacities mix, 40 nodes, daily). X37 (2026-12-26): why solves take more iterations at finer steps (swaps between groups of stores at one price), and the cure: one coarse vector per group and zone, 244 → 41 to 71 iterations at hourly steps, 40 nodes; 28 → 21 at 1 730 nodes daily (18 §18.8, Prop. 61). To be built and timed: X38. X29's reading by the measuring session checked with other estimators: same verdict. Rounds that no solve gets right: cause found (threshold for tiny rooms too low for heavy limits), six kept rounds solved with a threshold by weight (31 §31.20); X39, X40 with rules and predictions. X40 (b) judged: holds. Two more causes of such stretches: drift of the solver's running product (found by the measuring session, bound checked, 31 §31.21, X41) and the levels' ring losing the stores' own energies beside a stiff step; an elimination that carries the row sums cures it, 441 → 23 iterations (31 §31.22, Prop. 62, X42). X40, X41, X42 judged: all hold. The same cure for the coarse chain solves the hourly round that was left, 400 unfinished → 60 iterations: X43, judged: holds (3 lost rounds of 100, then 0). X39: the capacity mix against the daily problem recorded before its data (batteries 67.7 GW against 15.6). §31.23 (Props. 63, 64): the wall terms of the proof are gone in a metric that fades at the walls; what is left is one inequality in one variable and the rare states. Lemma 65, Prop. 66: the same without curvature, an explicit bound (4 for the flat law on intervals, simplices and products), too large at almost parallel walls. Refereed (theory/reviews/15): the mathematics stands, several summary sentences corrected (values below 4 say nothing). §31.24, Prop. 67 (not refereed): one store with weights that follow its scale, nothing grows with its size at typical states; the corner "full to empty in exactly k steps", where it failed, is cured by moving a limit's share of the balance instead of its room (§31.25, Prop. 68, closed form for any k; chains of such corners by a search, not proved). §31.26: the same for a whole store, constant at most about 27 for stores of 3 to 40 steps, no growth (searched, not proved). §31.27: the gap of the operator behind it, for any system from the crowding number (Prop. 69, no use for large stores), for one store at every size and length (Prop. 70, Lemma 72, proved); no crowding of the levels at rare states with weights at the store's own pace (Lemma 71, proved). §31.28: that condition at states of the real runs, for every limit (up to 10 million): every one has a good multiplier (value at most 7.7 at 1/eta = 20), but chosen at that state, so not yet the constant of a bound (second review, theory/reviews/16; the numbered statements stand, some with added conditions, summaries corrected). §31.29: one matrix inequality per state (Prop. 81, not refereed) in place of conditions per limit, no crowding factor; a fixed formula satisfies it at the kinks of a node with up to 3 lossy stores, another at a store's run from full to empty; its constant with the plain multiplier is 200 and 32 at two real states; one formula now covers kinks, runs and chains of runs, but fails at two almost parallel walls that cross (as neighbouring levels of a large store), where the averaged inequality itself shows nothing above 4 to 6.4 in the plane (lower bounds, `check_polygon.py`); for two such walls, and for any number of independent near limits, it is now proved with a constant independent of slopes and sizes (§§31.30, 31.31, Props. 82, 84, not refereed), and limits far apart do not add up (§31.32, Prop. 85, not refereed), and a store at full power next to its limit costs only a logarithm of its size (§31.33, Prop. 88, not refereed); for any system with costs the inequality holds for all limits not tied by others of comparable or smaller room, and for one tie (§31.34, Props. 89, 90, not refereed), and with one direction per limit it holds at every exact corner whatever the ties and for one store completely, every state and any length of the year (§31.35, Prop. 91, Theorem 92, refereed, theory/reviews/17) and for a grid with links over a year with constants that do not contain its size (§31.36, Theorem 93, useless as numbers; one step of the first version was wrong, found by the referee: the constants grew with the hours of storage per step; new steps leave a logarithm, refereed, theory/reviews/18; with the voltage law the constants also contain the size of groups of nodes joined by full lines, §31.37, Theorem 94, refereed and repaired, measured at most 14 nodes at 1 730; mean rooms are local (§31.38, Lemma 95), so for grids with links the crowding number bounds the relaxation constant from both sides up to local constants and a logarithm (Theorem 96, refereed); open: the crowding number itself, rare large groups, reservoirs); capacity solver (28 §28.7): projecting the coarse part, proposed here, is built in by the other session; whole run at 256 nodes × 3 h 11 698 → 3 382 s with looser solves; more labels are never worse if projected (Lemma 86), so one label for the whole grid cannot beat one per block in the spectrum, against my prediction; number of steps (28 §28.8): more correctors per matrix halve them (145 → 73 at 256 nodes) but cost seconds there, the large start shedding is not the cause; one pair of runs at 1 730 nodes agreed, rule and predictions written before; a price is at most one over the mean room of its limit (Lemma 76); most of the predictions made on the way were wrong and are scored there. X44 judged: cheaper set-up of the coarse chain is the default. H71 (hourly, 40 nodes) read: mixes, 24.4 rounds; per k only 1.08 times daily steps; thresholds for H72 fixed before its data. H72 judged: rule met at hourly steps (hydrogen 272 → 42 rounds, scores 28.4 rounds, 1.25 times in seconds). X39: start A stopped by its rule (median 168 iterations); X39b decided: 64 zones, groups of at most 16 (7 % faster), runs again as H80. 2026-12-27: crowding does not grow from 40 to 1 730 nodes in blocks up to the whole grid and year (§31.39, a first evaluation to the contrary was wrong: divisors from the same states); an exact test of the sampler's law from saved states (`check_exact_lines.jl`), passed at all three sizes. *2026-12-27, evening:* X39 judged: 256 nodes at 3-hour steps need 23.4 ± 0.5 rounds against 23.6 daily, compatible with no growth in the steps (NEXT_EXPERIMENTS X39). Solver pair at 1 730 nodes complete: 192 instead of 556 steps, 8 336 instead of 9 202 s, seconds undecided; cooling out (28 §28.8). New in 31 §31.40, **Theorem 98** (refereed, reviews/19): on every network of links and stores without voltage law and losses, units, shedding and dump never rise together, so their crowding number is at most 2 per limit used, for any grid, year and costs; growth can come from links and stores only, at most the number of limits that a MWh passes on its way through lines and time, each counted by its closeness (§31.42, Theorems 101 to 103, refereed, reviews/20). X39c (second pair at 256 nodes × 3 h, implied level limits left out) agreed with rule and predictions, submitted as H83. 2026-12-27, evening: losses and conversion (31 §31.43): the reverse rule proved where the links form a tree (Theorem 104, not refereed), open for rings, tested on 18 million exact small cases without a violation (`theory/scripts/check_losses.py`). 2026-12-27, night: curvature over the capacities (27 §27.11): Theorem 105 (they only replace each other; not refereed), two parts $P+\mathrm{diag}(\nu/\kappa^2)$ confirmed on six fresh states of H67, widths and stiff direction from the solver's centre without a run (`theory/scripts/check_capacity_step.py … widths`), a step with the full metric tried on a model law and not recommended at 40 nodes. Corrected capacity solver at 1 730 nodes: 11.6 % fewer seconds on another node, side by side on one node only 3.7 %: no gain by the agreed rule, not built (28 §28.8). Losses in rings reduced to a comparison of two energies (31 §31.43, Prop. 108), still open. Curvature over the 1 344 capacities at 256 nodes and the present step on its model law: at the same $k/\beta_\kappa$ as H67 as many steps as at 40 nodes with one stiff direction, colder capacities run hot (27 §27.11, `theory/scripts/check_capacity_directions.sbatch`); widths for the real run handed over. 2026-12-28, 00:15: with the real friction a dozen wide wind units run hot at 256 nodes and shift the wind sums by up to 1.8 spreads, unseen by the mean squared velocity; corrected widths and two additions to the rule sent to H84 (27 §27.11). 02:15: the real cause, found with H85's records, was a cost term missing in my model law; with it the solver's centre alone gives 98 % of the real widths at 40 nodes within a factor of 1.5, no hot units at 256 nodes; new widths used by H86 (27 §27.11, last section). 2026-12-28, morning: which weather events drive the system cost, on paper only and parked (theory/32); a GPU speed test of one solver iteration with CUDA.jl, approved by the owner, specified with rule and predictions (NEXT_EXPERIMENTS X45) and asked of the implementing session. Same day: the solve of a round can run on the store levels alone (Lemma 112, NEXT_EXPERIMENTS X46, `theory/scripts/check_level_solver.jl`): the same 88 iterations on the state of E79, 9.4 → 5.2 s per solve with the coarse chain in single precision and one repair step; handed to the implementing session. X39c judged: hydrogen 3.1 times faster with implied level limits left out, scores 1.55 times slower in seconds, so off at 3-hour steps. Counts and choices for the GPU port at full size: theory/33. 2026-12-28, midday: why the solve on the levels broke rounds at 40 nodes hourly (E80): the coarse chain in single precision, which I had recommended from one state, not the solve itself; with it in double, or with matrices in single and vectors in double as differences, four pairs run cleanly (X46: 1.00 to 1.03 times the iterations; the difference form takes 0.42 to 0.46 of the time at 40 nodes hourly, 0.66 at 256 × 3 h). Lemmas 113, 114 on two smaller losses of digits (33 §§33.5, 33.6). The start: a falling aim finds the plain centre in a third of the steps and iterations at 40, 256 and 1 730 nodes daily (X47, `theory/scripts/check_centre_steps.jl`). *28 December, afternoon:* which small changes of the algorithm make the round faster on a card (33 §33.7, tests on the CPU): a few stores with labels of their own in the coarse space, learned in four rounds, take away a quarter to two thirds of the iterations (NEXT_EXPERIMENTS X48); a step's solve needs 5 passes in place of 235 at 1 730 nodes; cheap coarse energies with a second solve; old set-ups, kept vectors and one product per iteration fail. What several weather years would have to keep: 2 to 5 GB each. (On the card 8 to 10 layers turned out best, 7.9 ms per solve in place of 17.6; the own labels are the default since E82.) *28 December, 16:10:* the stores act on a step through one number per node (Lemma 118, 33 §33.8, `theory/scripts/check_node_form.jl`): 1 721 half solves per step in place of 3 664 for the block energies at 1 730 nodes, none of their own for the coarse energies, and four times fewer numbers in the products with the limits, with the same digits. Checked on the CPU, not built; expected for an hourly round on the card: 8 to 11 s in place of 16.8 s (an estimate). (Built the same evening: 16.8 → 10.0 s with 32 zones, 5.96 s with the new setting.) *28 December, 18:15:* the search for the start (33 §§33.10 to 33.13): the coarse space of the rounds in its solves, near the plain centre 1 to 4 iterations in place of 175 to 1 618, whole search with one pass 1 700 → 230 s at 40 nodes hourly, 1 911 → 371 s at 256 × 3 h, 396 → 259 s at 1 730 daily (built by the implementing session, E83); several solves per matrix halve the steps of the first pass and are for the card only; a start by cooling with damped rounds works from a far start but costs 4 to 6 times the solves; search and rounds fit one engine on the card. H87b's plain centre came after 331 to 339 steps (predicted 250 to 350). *28 December, 20:45:* HiGHS allowed the same error as our capacity solver (X49): level at 40 nodes daily; 3 to 7 times slower at 256 daily; at 40 hourly its interior point stalls at a gap of 20 %, 9 % dearer than ours; 256 × 3 h and 1 730 daily still run. The 10 to 13 h quoted for HiGHS at 256 nodes were for PyPSA's own program (ours: 1.1 to 1.9 h). How exact the coarse energies must be: Lemma 119 and a cheaper test (theory/33 §33.14). *28 December, 22:20:* X47 and X48 scored: the falling aim needs 101 to 110 steps at 1 730 nodes × 3 h against 331 to 339, as predicted; own labels are needed there and have to be learned in rounds (372 iterations → 75), my 60 to 200 without them was wrong. *28 December, 23:59:* 33 §33.16: labels learned from the chain's own state (Lemma 120): once, at a preset round inside the burn-in; the rise of the iterations in H90 A was one episode of 20 rounds, no trend. *29 December, 00:05:* 33 §33.15: the hourly centre scored against the predictions; what the rents say and which control is missing; a way to better hourly capacities by the rents (untried); predictions for the 60 hourly rounds of H91. §33.16: labels are added, not exchanged, and why. *29 December, 00:10:* 33 §33.15: the control gives a mark of about 1.6 for gas; correction of the capacities by the rents goes downhill, best mark is each unit's own value at 3 hours, test at 40 nodes hourly first (predictions there). *29 December, 01:55:* 33 §33.17: why the hourly trial capped over a hundred limits per step (my threshold measures by level energies, which `thin` removes); a better yardstick from the power limits (Lemma 121), tested at 40 nodes hourly and on the four kept hard rounds at 1 730 daily. *29 December, 01:55:* X49: HiGHS with 3 % allowed stalls at 1 730 nodes daily as well (16 608 s, 35 % above our cost, own gap 44 %); 256 × 3 h still running; two more runs with the scaling that HiGHS itself advises (4186011, 4186012). *29 December, 02:03:* 33 §33.18: refused draws follow one formula from 10 to 96 million limits (c = 0.22); refusals turn the motion back, so k about 4 higher should save some 20 % of the rounds (model; paired test X50 with predictions); own labels rather than zones hourly. The hourly trial scored: three of five predictions wrong. *29 December, 02:50:* 33 §33.15: H92 read: the 3-hour capacities cost 0.046 % more hourly at 40 nodes, 0.11 % by estimate on the full grid, so no correction; why the steps swung. X49: HiGHS with its own scaling advice stalls at 40 hourly again. *29 December, 03:18:* X50 holds at 40 nodes hourly (0.83 ± 0.05 of the rounds); 33 §33.19 and X51: with hardly any refusals a larger alpha should pay as well (rule and predictions stated). *29 December, 04:08:* X50 holds at 256 nodes × 3 h too, X51 (alpha 0.93) at 40 nodes hourly; why the iterations rise on the full hourly grid: the solver's blocks put stores of one node apart (205 of 238 nodes), and swaps between them become the slowest directions (33 §33.20, §33.21, commit 1212de6); rule and predictions for the long hourly chains: X52. *29 December, 08:23:* X49 closed: HiGHS with 3 % allowed is 2 to 10 times slower than the capacity solver at the larger systems and 4 to 9 % dearer at the three largest; it does not get there at 40 nodes hourly; at 1 730 daily it nearly does with the scaling it advises. H86 scored (27 §27.11: capacities mix at 256 nodes). X52: a wrong condition of mine replaced. The refused first rounds of the full grid explained (33 §33.22); merging blocks from nodes does not help (33 §33.21). *29 December, 10:49:* H90 scored (33 §33.23: the full grid mixes at 3-hour steps in no more rounds than daily; its point on unfinished solves missed by one start). X53 (capacities on the full grid, daily) and X54 (fewer rounds between two capacity steps) with rules and predictions; the errors of the prices after a jump sorted by the size of the capacity and measured in spreads of the sums (27 §27.8); widths from some 220 solves in place of one per capacity (27 §27.11; commits 24d29d6, e694d26). *29 December, 14:52:* faster capacity steps, asked for by the project owner. X54 scored (settings of X53 fixed), own form's curvature preferred, times along flat directions (27 §27.11). **The way to a new centre by full Newton steps on the curves s p = 1: 8 steps in place of 65 at 256 nodes** (27 §27.13, X57). **What the rounds add to the centre's price is nearly a constant per capacity: rounds in every tenth step are enough** (X55 met, 27 §27.12, X58). Two fresh reviewers (reviews 21, 22), their ideas sorted in theory/34; X56 decided (commits d65bb30, 0b1c175, 9c6c26f, d3ccdc3). Open: both savings at hourly steps, on the full grid and in a running chain. *29 December, 17:18:* why full Newton steps are allowed on the way to a centre: an exact formula for the error after a step (Theorem 123, 27 §27.14), and from it when a solve may stop (Corollary 124). With that rule the way arrives at 3-hour steps, where it had failed, and needs half the iterations on the full grid daily. X57 met on the card (implementing session), theory's part scored. Refused first rounds after a centre explained; shortening them in place of refusing settles the prices six rounds earlier, colder or warmer centres do not help (27 §27.15). A floor under the distances is exact and kept in reserve (Prop. 122, 22 §22.13). Law of the full grid from its curvature, widths from 224 columns in place of 8 688 (X53, X59). Seconds per step at hourly steps re-estimated, 80 to 260 (theory/34; commits 66755c8 to the one with this line). Open: the rule at hourly steps, shortened rounds on the full grid, hourly against daily widths (X59, running). *29 December, evening:* the way to a new centre ends as soon as it is inside all limits and the prices stand still; with the stopping rule 6 to 12 steps at 256 nodes daily, 1 730 daily, 40 hourly and 256 × 3 h, all ways arrived (27 §27.14). X58 after the pilot: the shared coin does not heat the sums, the correction gets a slope (27 §27.16); H103 missed by one point, four more runs with a rule fixed before (H104). X59 decided: hourly systems need their own widths, some 200 columns give them; at 40 nodes hourly the step may not exceed 0.1. Estimate for the full grid hourly 90 to 135 s a step (theory/34). Open: H104, the verdict of X52 (H98 against H100), H102. **29 December, 20:45:** X58 taken (H104, rule in NEXT_EXPERIMENTS); the shift of solar and batteries is what the errors of the prices with calm 9 let expect, that of hydrogen (+0.105 spreads, 0.6 % of the capacity) is not explained, H105 decides between calm 9 and the coin. New: the wall at zero is too thin for capacities whose width is many times its thickness, every bounce heats them (seen in H102, checked on one capacity against the exact law); remedy W = max(w, D/4) in the coordinate, same target (27 §27.17, X60 with predictions, H106 submitted by the implementing session). The ten slowest ways to a centre of H102 are made again on CPU nodes with both ends of the solves (`check_failed_ways.jl`). **29 December, 22:22:** H105: two thirds of the hydrogen shift come with X58 (prediction wrong), the full grid starts with rounds in every fifth step; heat of single units explains a third of it, the rest is open. H106: the thick wall cures the heat of the wide capacities; the rule is missed on its strict reading (1.033 against 1.03 in one run), used all the same as the target does not depend on it; no steps saved (prediction wrong), slow are the capacities whose width is too small for their spread, so X61: widths from the steps thrown away (optional). Slow ways of H102: with eta 0.3 and up to 80 steps all ten arrive, a guard by the estimate of V saves 23 % of the iterations on the five hardest (27 §27.14); being built. *30 December, 05:02:* X52 read and my predictions scored (33 §33.24): the full grid mixes at hourly steps with fixed capacities, 17.5 rounds against 15.5 at 40 nodes; point 4 of the rule holds in its second form only; iterations and seconds a round were predicted too low. H107 and H102 (moving capacities, daily) run on. *30 December, 12:57:* the user's question for further principled savings (theory/34). X62 (a) judged: 40 nodes hourly with free capacities mix by X53's points (1.9 and 1.5 s a step), one point undecidable. X63, the measured correction held in place of the coin's kick: every 5th step passes and replaces the coin, every 20th misses by 0.01 of a spread (batteries, hydrogen); my prediction for it was wrong. Cause found on the records (34 §34.11, `check_learned_form.jl`): the learned part was a straight line in a coordinate that runs to minus infinity at zero capacity, and its slope a tenth too flat; both mended for the live test X64 with fresh seeds. Tried and dropped for the way to the centre: a predicted start, distances of its own for small capacities, the bold branch of the weights, own steps for the few hard hours (34 §§34.4, 34.8, 34.9). Helper matrices renewed only where the matrix changed (34 §34.10): good at daily steps, at hourly steps three to four times the iterations; being looked into. 30 December, 13:41: X64 (learned part in log(1 + capacity/w), theory/34 §34.11) and X65 (full hourly run) set up; partial renewal not built (§34.10); steps of 0.15 stand in the full-size law (§34.13); early end of ways saves 43 % of the Newton steps at 40 nodes hourly (§34.12). New note theory/35: the upper bound inside the coordinate halves the 90 % time of single capacities in the model law, equal-force samples as starts, a free twin chain; full matrix as metric dropped. 30 December, 14:06: new note theory/36 and X68: with the stored energies at week ends as coordinates all weeks are independent, exactly; one week earns 80 % of the gas rent, two days make 97 % of the stiff direction at 256 nodes; only the hard week needs more than about one Newton step; reusing old forces of the easy weeks is refuted. Agreed with the implementing session: repair of the unstable gas direction from the second moments of the force. 30 December, 14:07: H107 and H111 scored in NEXT_EXPERIMENTS: H107 meets its rule but its gas sum is wrong (squared velocity 2.3 and 1.9), H111 passes with rounds in every 20th step. 30 December, 14:14: correction in theory/36: sampling the stored energies at the cuts would change the law of the two-temperature ensemble; they are to be solved for. X68 rewritten before any run as a solver by weeks. 30 December, 14:18: the owner accepts a changed law if it is a reasonable model: theory/36 §36.6 (law B, the plan includes the storage shares at fixed dates) and X69; a subagent builds a prototype at 40 nodes. The unstable gas direction of H107 comes to 98 % from week 4. 30 December, 14:36: theory/36 completed with the full grid: the stiff direction is week 4 at all three sizes (100, 99, 98 %); §36.7 (temperature by stage of the decision) and §36.8 (cuts in space: 13 lines halve the full grid). 30 December, 16:08: theory/36 §36.9 (relation to multilevel Monte Carlo) and theory/37 (explorations: limited foresight, local decisions; plan for the standard law), both on questions of the owner. X70: a year with 3 to 4 h steps and a few weeks hourly gives the hourly force to 0.05 to 0.07 widths once the difference is known, and that difference does not wander (§36.10, Prop. 131, `check_coarse.jl`); X71 proposes it for a chain. Price of the cut at 40 nodes hourly entered. The solar shift of H111 and H114 is one comparison, not two. For H112: labels of single stores to be learned anew after the arrival; cause of the failed step 41 of the second start proposed (labels learned while gas was plentiful, first scarcity at step 41), under test there. 30 December, 16:16: H113 evaluated: the learned gas direction is stable (1.10 ± 0.10), the gas sum's spread was twice too wide in H107, no second stiff direction. X70 (a): sharing out the rounds by weeks is not worth it. 30 December, 16:36: my explanation of H112's slow solves at step 41 (labels learned while gas was plentiful) was refuted by its own prediction (new labels: 364 of 386 iterations). The slow directions themselves (`campaigns/H112/slow41.jl`) are swaps between batteries of different blocks within 60 hours of the scarce January week; one exact block for 72 hours, found from energies the solver has, is proposed with a bound (36 §36.11, Prop. 132) and rule and predictions in X72. Built and measured by the implementing session the same afternoon (10e8c15): 98 iterations in place of 386, 8.9 s a round in place of 20.2; 4 of 5 predictions hold (400 stores are too few). The rule for the window is changed to one block for every scarce window (two equally scarce weeks, toy). 18:02: X68 and X69 (prototype by a subagent, now in `theory/prototype_weeks/`, code read and the main numbers of X69 recomputed by me): the centre of the year from the centres of its weeks is right but takes 1.0 to 2.0 times today's work (bar: half); the law with sampled stored energy at 12 cuts costs 15 % more excess, its hydro is 5.8 times slower and it takes 0.77 times the Newton steps (bar: a third). Both dropped as ways to a faster sampler (36 §36.12). 19:19: X73 (job 4216735): a lower threshold for the windows saves nothing; the later rounds of a step are dearer because of some nine directions, swaps of few stores within hours to days, which 64 short windows taken from them hold to 81 to 100 % (36 §36.13); X74 with rule and predictions asks whether such windows last from round to round. 19:24: the conditions of X65 for having arrived would have failed most chains in equilibrium (widths within 15 %: 57 to 80 % of the capacities outside; sums within one spread: 17 to 29 % of the blocks pass; H108, H113); changed before the block concerned was looked at. 20:34: H102 (X53) scored: the capacities of the full grid mix at daily steps with rounds in every step, 90 % quantile 17 steps; 5 of 9 predictions right. Against H107 (cheaper steps, same random numbers) all sums agree within 1.5 errors, step by step onshore wind is 0.23 ± 0.05 spreads apart. X74 so far: 134 iterations for 221 where the list was made, nothing 80 steps later. H113's evaluation used steps 101 on as its rule of 14:03 said, not a choice after the numbers. 20:52: X74 closed, short windows dropped (30 % fewer iterations in the first rounds of a step, 8 % after 35; at most 14 to 18 % over the step by estimate, asked were 20). X71: ways in the mixed year take 0.42 of the hourly time at 40 nodes (implementing session); answered how its difference is carried in the chain (two parts, the coarse one held without a slope). 21:11: Prop. 133 (34 §34.14): the heat of a held force is its work, exactly; on X64's four runs −0.0012 ± 0.0001 per capacity. Rule and predictions of H115 (mixed year in the chain, 40 nodes) entered before any run; the mean change of the held part, first meant as a test, cannot fail and was replaced. X71 on the full grid: ways in 0.37 to 0.43 of the time, predictions 3 and 4 right. 21:45: H112's block 3 stands in both starts (gas of E68 +1.98 of 2 spreads): arrived by point 1 of X65. H115, two of X's four runs: the difference of the mixed year puts 0.10 and 0.16 of heat into the batteries' sum (limit 0.05); a slope of each capacity's own would make it worse, so arm Y is withdrawn. X75 entered: rounds in every 50th step at hourly resolution. 22:16: the mixed year (X of H115) misses point 5, one run halved M down to 1: put aside. H112's new stiff direction checked against the forces of both runs: one direction, overlap 0.98 to 0.99 with both files, nothing near the limit of stability is left over. 23:07: both arrivals of H112 halved M at step 381 by a false alarm (the watch's window held the first measurements, 13 and 9 % beyond the limit with them, 0.2 % without); proposed that the watch begins at the 25th measurement, before the count starts. 23:46: H115 scored: rounds in every 20th step pass every point at hourly steps (largest shift 0.024 spreads), the ground of H112's count; Prop. 133 agrees with the heat measured in both arms. 31 December, 00:42: X75 (H116) passes: rounds in every 50th step at hourly steps, 40 nodes, largest shift 0.032 spreads; default for runs after H112. 00:49: H112's offshore wind differs by one site mainly, a noise excursion of the arrival that goes back; the recorded motion at full size is friction, force and unit noise (`check_motion.jl`). X66 not run now: at daily steps too few capacities sit at their upper bound to carry the slow times; the count's record decides. 01:30: H112's 100 uncounted steps checked from the records, all limits hold, the count of 1 500 steps runs in both starts. 02:23: H112's first two side checks are not usable, their rounds had not arrived (no shortening at the start in `side_check!`); reading of point 4 with repaired checks, and what follows a miss, fixed in X65 before any further number. 04:17: first repaired side checks arrive; hydrogen and batteries 0.2 to 1.3 spreads too dear in the count, because rounds 34 to 41 have not arrived on the full grid; remedy changed before the verdict to 80 + 20 rounds in every 50th step (X65). 05:59: second pair of side checks confirms the first; the held corrections put no heat into the sums (Prop. 133 on H112). 07:39: point 4 of H112's first count missed (hydrogen, batteries); restart with 80 + 20 rounds in every 50th step. 31 December, morning: H112's long run began at 07:42. X65: the late errors of the first count come from single measurements that had not arrived and were then held; the long checks agree to 0.1 to 0.3 spreads. A test on the uncounted steps now decides between rounds in every 50th and every 20th step; point 4 takes 6 checks per start. X76 (subtract the error of a short warm-up) tried on a new check and dropped. Decided by the user the same day: `clusters: all` (1 730 nodes for the ten countries) is the highest resolution studied; the raw grid with 2 810 nodes is dropped as a rung. 08:46: the user has put weather and all sectors on the table again; theory/38 (several years, one year over several cards, count of all sectors) and the work orders X77 and X78 for the implementing session. 09:05: review 23 of the newer results (no formula wrong, several readings corrected, among them: the heat of a held correction is not its error in the law); all held runs judged again by the spread, M = 50 stands; a limit for it added to H112's long run. theory/38 par. 38.4a: linked pieces in turns need few passes at daily steps, 9 to 36 at hourly ones.
  09:09: the test before M = 50 failed at the second measurement (E68 step 813, gas 1.8 spreads off the long checks), so the counted steps of H112 keep M = 20 with 80 + 20 rounds; a long check from that state is asked for, its reading fixed beforehand (X65).
  09:19: the year in turns on one card, with exact rounds in every piece and the cuts moved between half sweeps (38 §38.4b, Prop. 135; check `check_alternating_cuts.jl`, harder systems running); limits over the whole year on paper (§38.4c, Lemma 136): cheap in the solver, one stiff direction each, one held number per piece.
  09:22: many years with a few renewed per step (38 §38.4d, `check_years_in_turn.jl`): holding a year's price is out; own change plus sums of the kinds takes the lag away; the scarce hours' price stays unknown, so the saving can only be judged with really different years.
  09:33: the year in two halves with moved cuts holds on the harder systems (forgets all but 0.14 a sweep at 40 nodes hourly, 0.38 at 256 daily, with the sampler's own shift); four and more pieces do not (38 §38.4b). Experiment X79 for the implementing session, after X78 (a).
  09:56: long check at step 814: gas -7.38, by the fixed reading open; the replay of 813 decides (reading fixed). Holding a mean or median of the last measurements helps gas and hurts batteries, so nothing is changed; the counted steps of H112 may begin as planned (X65, `check_what_is_held.jl`).
  10:15: accuracy limits in terms of the law, agreed with the user (34 §34.15, Prop. 137): a constant price error is another capital cost; 2 % of it, 30 % variance, and the income by week. A line learned from 8 measurements apart and renewed every 200 steps is within that for all kinds but gas in single runs (2.5 %, `check_frozen_line.jl`). Experiment X80; H112 keeps its old limits.
  10:55: H112, big misses one limit of its uncounted steps (offshore wind); limits unchanged, count from the first block that passes, at most three blocks (X65; how often sound chains miss: `check_uncounted_limit.jl`).
  10:58: E68 misses its first block too (gas). Cause: the learned slopes were dropped at the switch to 80 + 20 rounds, hydrogen's and batteries' income was too low by 5 to 7 and 3.5 % for the first 20 steps in both starts; block 2 is a fair one (X65). `check_price_bias.jl` takes a first step per record.
  11:04: replay of step 813: the odd gas value stands over 160 further rounds (by the fixed reading real); gas earns 130 % of its capital cost there and 95 % one step later, so the state is odd, not the measurement. A check from the centre at the same capacities is asked for, reading fixed (X65).
  11:25: X80 (H118, submitted, no result seen): the implementing session's choices are as meant; added what an open limit means and that the noise in limit 3 is taken about a factor 1.4 too large (raw distances printed too).
  11:44: X77 passed in full (H117): one year entered twice, with rounds and held corrections of its own, gives the one-year law within 0.028 spreads; the errors of holding are independent between the copies. Really different years wait for H112.
  11:55: step 813 decided: from the centre with other random numbers the same gas price (-4.85 against -4.87), so the price is real. First income by week on the full grid: the plain centre is right to 2 % in the scarce week and too high by about one unit per limit and hour in the ordinary ones (theory/34 §34.16, Lemma 138); predictions from that for H118 in X80.
  12:50: H118's reference arm: gas's surplus of the centre is one unit per limit and hour in the ordinary weeks and varies only in the three dearest (B, C right); in the dearest week the centre is 16 % too high at 40 nodes, so A was wrong and this morning's 2 % holds for one state only. A constant income per kind, known after one measurement, holds the sums of all kinds but gas to about 1 % on records of 40 and 256 nodes (theory/34 §34.16).
  13:08: X80 judged (H118): prices and temperature hold with the learned line alone, the weeks are open for gas (not shown), nothing missed. Gas is off by more than 2 % in the two runs of one start, as old measurements stay in the mean; on records one measurement in 100 steps with only the later half kept brings gas to 0.9 % at 40 and 0.3 % at 256 nodes. Proposed for the runs with several years.
  14:10: H112: the second blocks of uncounted steps of both starts meet every limit (largest shift 0.58 and 0.73 spreads, squared velocity 1.00 and 0.99); the counts of 1 500 steps begin, one missed block per start to be reported.
  15:02: while H112 counts: a ranking of the 22 weather years in the data by their worst windows (38 §38.6; 2007, 2022 and 2010 are harsher than 2013), and a plan with predictions for a run with really different years (X81), not to be run before H112 has passed. Offshore wind has no slow mode: three of 188 sites carry about 80 % of its variance, by excursions of some 100 steps.
  15:50: the user: "Start preparing this" (sampling expensive weather). 38 §38.7: all real years stay in the law, the ones with uncertain income are computed most often (Lemma 139); how much the capacities hang on one year, and an error bar for the choice of years, from one run (Lemma 140). ERA5 from 1940 to 2025 lies on the cluster. Plan X82; data and a screening without a chain asked of the implementing session, chains only after H112 and X81.
  16:03: synthetic years on paper (theory/38 §38.8, Lemmas 141, 142): many drawn once, scored, the expensive ones kept with weights; only single weeks worse than any seen need a weather model. X82 (e) and three predictions on the present weather model, before the check.
  16:06: check of the weather model at 40 nodes, daily: worst week in 22 years right (169 GW real, 167 synthetic), ordinary years too mild (157, 147); two of three predictions wrong; repair by weights proposed (theory/38 §38.8). ERA5 1940 to 2025 is being cut out by the other session.
  16:15: X82, a second screening at 16 states beside the one at the mean capacities (income of gas at the mean state 0.19 of its cost, mean over states 0.66); rule and four predictions fixed before its numbers, after three trial numbers.
  16:25: X82 pass 1 judged: predictions 1 and 2 fail (five highest years 0.39 of the income of gas, rank correlation with the worst week 0.47); no window of the whole region names the years that pay. A subagent prepares a report on REMIND-type long time scales for the user.
  16:28: the user wants the measure of a weather year derived or learned from the energy model, no weather window. Theory/38 §38.9, Lemma 143: S_y, the largest shift a year can cause in any result about the capacities, from values the runs record; it is also the best score for keeping years. Predictions 8, 9 in X82.
  16:34: report for the user on REMIND-type long time scales (theory/39; written by a subagent, checked and corrected here; exploration, nothing planned). H112's first side checks in the counted part: all kinds within 0.3 % of the capital cost but gas (-2.7 % and +0.6 %); X78 on one card equals main bit for bit, full grid too (64.9 GB, 47.6 s a step).
  16:41: X78 (b) on two cards at the full grid within the limits (memory 0.51, time 0.59). X82 (f): the 86 ERA5 years are to be rated by the energy model at 8 states, three predictions before any number.
  17:11: X78 (b) passed on two and four cards at the full grid (memory 0.51 and 0.28, time 0.59 and 0.41 of one card); a suspected systematic difference is none. model40_era5.h5 with 86 years is built.
  17:13: the demand of all modelled weather years is too smooth (highest hour of demand less wind and solar in 2013: 239 GW in the network's series, 224 with POWER, 228 with ERA5), so gas earns a tenth in them; repair proposed, to be made before any chain with several years (X82).
  17:28: X82, second screening judged on its first pass: five of six predictions wrong; how much a year matters is best computed from mean prices and the recorded capacities; no passes with factors on the unrepaired demand; the 22 and 86 years with repaired demand (H120) wait for the user's word in the other session.
  17:35: both long runs of H112 were preempted (17:21, 17:23) and resumed at 17:33 by the implementing session; first counted measurements: the centre pays gas 10 and 11 % too much in the dearest week, my prediction was at most 6 % (theory/34 §34.16).
  19:47: expensive weeks from a Gaussian mixture, drawn directly by a tilt in closed form with scores from the model's prices (theory/38 §38.10, Lemma 144), asked for by the user; on paper, X82 (g).
  20:10: H120: NASA POWER with the repaired demand is done (gas 0.78 of the network's 2013, from three years); offsets of the demand's irregularity submitted for the theory session; the ERA5 screening replaced by one that also writes hourly prices per node (`screen_states.jl prices=DIR`), 86 years at 8 states
  19:54: the full law with sampled weather (theory/38 §38.11, Lemmas 145, 146): whole synthetic years with one expensive event put in and exact weights (recommended), or single weeks with end functions from other years' pasts and futures; in an exact example the latter is right, fixed prices of stored energy underpay the backup by 10 to 40 %, levels drawn from their distribution overpay it by 70 to 110 %.
  20:04: H120's 22 years with the repaired demand judged (theory/NEXT_EXPERIMENTS X82, predictions 13 right, 14 wrong by a hair): gas is paid by 2022, 2003 and 2010, single weeks are thresholds of a few GW, the choice of 22 years leaves gas uncertain by 0.9 of its spread; a policy that lowers demand in extreme weeks, three forms and what they need (theory/38 §38.12, Lemma 147; the user's wish, for later).
  20:06: adequacy and the impact of extreme events with weighted years, after the run and at recorded capacities (theory/38 §38.13, Lemma 148; the user's idea, for later); in an exact example knowing only the coming week instead of the year raises the energy not served 1.9 times for a store of two days, 1.05 to 1.1 times for stores of weeks.
  22:54: a weather model that draws whole years hourly at 40 nodes, plain or with an expensive event by the energy model's prices, with exact weights (theory/38 §38.14, Lemma 149; `theory/scripts/{weather_model,fit_weather,draw_weather,check_weather_model,check_weather_fields,prices_from_records}.jl`); winter weeks cost what the real ones cost to a few percent, the worst 7 to 12 % too much; next the dispatch of synthetic years at fixed capacities.
  1 January 2027, 00:14: H120's offsets judged (theory/NEXT_EXPERIMENTS X82): the irregularity of demand decides whether 2022 is dear at all, so it has to be drawn; energy not served is only some tens of GWh; 60 synthetic years drawn with the prices of 2022, 2003 and 2010 (`runs/H121/synthetic_60.h5`) for a screening at fixed capacities.
  1 January 2027, 03:08: the weather model's first years in the dispatch had too many shortages, from single hours that were too sharp; second version with demand and the hourly difference mapped to the real distribution (theory/38 §38.14), 60 new years handed over.
  1 January 2027, 03:51: 86 years of ERA5 judged (theory/NEXT_EXPERIMENTS X82, predictions 10 and 11 right, 12 wrong): the cold winters before 2001 pay gas five times as much as the years since; how much they count is the user's choice. Rule for going on with H112's big start after its stop at step 1304, fixed before the diagnosis.
  1 January 2027, 03:58: first 30 synthetic years against the 22 real ones: gas 1.11 ± 0.26 against 0.76 ± 0.39 (no verdict), batteries a fifth too high (first version, hours too sharp). Incomes of wind and solar in this night's ERA5 table corrected (they held the cost of dumping).
  1 January 2027, 04:44: cause of H112's stop at step 1304 confirmed in a small model (an answer held as one double cannot meet the tolerance where a balance is nearly met and the angles are large); conditions for the cure and rule for going on in theory/NEXT_EXPERIMENTS X65.
  1 January 2027, 05:05: why H112's battery correction is always measured below the value used: an error of holding it for 20 steps, about 0.18 spreads in the sum of batteries, below the limit (theory/NEXT_EXPERIMENTS X65, point 4; check_residual_sign.jl).
  1 January 2027, 05:45: the replay of step 1304 with two-number answers finishes every round; H112's big start goes on from 1284. One side condition (capacities at 1303 equal to round-off) relaxed after the result, with its reason (theory/NEXT_EXPERIMENTS X65).
  1 January 2027, 06:39: prediction 15 wrong: synthetic years of the first weather model pay gas 1.11 ± 0.26 of its cost, real years with drawn irregularity 0.55 ± 0.22; marks for the second version fixed before its numbers (theory/NEXT_EXPERIMENTS X82).
  1 January 2027, 08:22: second weather model against the real years: gas 0.57 ± 0.29 against 0.55 ± 0.22, all other kinds within 2 %, batteries 6 % too high (prediction 15' right, 15'' wrong; theory/NEXT_EXPERIMENTS X82). Years without a centre were the dearest ones; they are repeated, not left out.
  1 January 2027, 08:41: how to find new expensive weather across scales (theory/38 §38.15, Lemma 150): whole-year price patterns rank synthetic years 0.90 like their true cost, single weeks 0.62; the weather model is too narrow over months and seasons (0.73 to 0.84 of the real spread) and has no dry years.
  1 January 2027, 08:51: theory of expensive weather collected in theory/40 (cost of dispatch against payment to capacity against capacity built only for an event); whole-year prices rank the cost of dispatch best, the dearest week what backup earns.
  1 January 2027, 09:20 (the user: quantify the price of load not served, e.g. 5 % at most once in 100 years; literature; the weather and the cost at each level): theory/40 §40.6, §40.7, Lemmas 152, 153, `check_load_not_served.jl`, `check_security_levels.jl`. At 3 000 EUR/MWh more than 5 % is missing in some hour once in 7 to 8 years (ERA5, 8 systems); once in 100 needs 40 to 50 GW more if it holds for an hour, 6 to 8 for a day's mean. Proposed: two prices per node. Next: X83 with predictions 18 to 21, not started.
  1 January 2027, 09:28: third version of the weather model (theory/38 §38.16, Lemma 154; `fit_weather_2.jl`, `check_slow_weather.jl`, `check_weather_levels.jl`, `move_climate.jl`; `weather_model.jl` extended, old fits draw the same years): 86 ERA5 years moved to 2025 (demand only), memory as a full matrix by season, events of whole years. Real seasons are nearly independent weeks with a memory of two or three; no separate slow part needed. Finished weather within 1 to 4 % of the real years from an hour to a season. Two files handed over for dispatch at fixed capacities, predictions 22 to 26 in X82 (h).
  1 January 2027, 09:37: first dispatches with two prices read (theory/40 §40.8, `check_spread_shortage.jl`): 1985 stays at 5.0 % in all 8 systems with the same energy missing, so a limit on depth alone costs almost nothing; the requirement has to fix the duration, e.g. a day of 5 % cuts once in 100 years, some 20 GW and a price near 40 000 EUR/MWh. §40.6 corrected (6 to 50 GW; single nodes half dark). Predictions 27, 28 in X83.
  1 January 2027, 10:00: 60 synthetic years of the second version judged: prediction 16' wrong (error bar of gas 0.86 of plain for equally many years); weights of a list are to be scaled to the mean 1; best mixture learned from finished years (38 §38.17, Lemma 155, `learn_events.jl`): strength hardly matters, the score does. First weighted frequencies (40 §40.8): a day of 5 % cuts once in 17 years today, once in 100 with some 14 GW more, price near 50 000 EUR/MWh. Corrected: wind in the table of 40 §40.7 was 10 to 20 % too large (calibration applied twice in my script).
  1 January 2027, 10:12: H112 point 4, reading of the case between passed and missed fixed before the last three checks (X65); the batteries' known error of the price, 0.2 % of their cost, can be taken out after the run by weights (34 §34.17, `check_reweight_bias.jl`): 0.15 to 0.22 % of their capacity.
  1 January 2027, 10:20 (the user: near-optimal systems at different technology prices): theory/41, Prop. 156, `check_price_response.jl`. The dispatch part of the law does not contain the capital costs; elasticities read from existing runs agree between 40 and 1 730 nodes; 60 price points at 40 nodes would take some 17 hours of one card. Nothing started.
  1 January, 10:34: theory/41 §41.7, the sector model as the place for hydrogen against methane: yes for the question, the method is tested on electricity first; CO₂ rule as an axis, hydrogen turbines and converted pipelines missing in the example file.
  1 January, 10:43: X84, thirty price points at 40 nodes (agreed by the user), design, points and predictions before any run; theory/41 §41.8, least worst regret between two small linear programmes (Prop. 159), corners are enough for capital costs (Lemma 160), literature on regret and hedging.
  1 January, 10:53: theory/41 §41.9, what sampling and weather add to the question of regret: law of hedged systems with an explicit convex capital cost (Prop. 161, not run), weather laws as an axis (Lemma 162); over 86 years of ERA5 gas earns 38 % of its income in 5 years, hydrogen 13 % (`check_weather_ranks.jl`).
  1 January, 11:12: two prices for load not served (H122): 1941, 1963, 1987 pass 5 %, prediction 27 wrong; the filling of a spell with one price tells which years do (`check_spread_shortage.jl fill`, `depth`): 5 to 7.5 GW for the depth on unmoved ERA5, 0 to 2.5 in the recent climate, against 14 to 20 for the duration (theory/40 §40.8 corrected).
  1 January, 11:19: 86 real years with the demand of 2025: predictions 22 and 23 right (gas 0.62 of its cost; 7.0 % of the years pass 5 %); depth of 5 % once in 100 years met without more backup, a day of it needs some 9 GW (theory/40 §40.8); list for two prices: 1941, 1987, check 1985.
  1 January, 11:41: third set of synthetic years judged (80 years, H121): gas earns twice what the real years pay (prediction 24 wrong), its error is not smaller (25 wrong), bad season and bad week together occur (26 right) but are no more frequent among failing years than chance. A day of 5 % cuts once in 100 years: 9 to 19 GW, price 32 000 to 50 000 EUR/MWh (theory/40 §40.8). Five years asked for with two prices, predictions 39, 40.
  1 January, 11:47: evaluation of the price table ready (`theory/scripts/evaluate_regret.jl`); the two bounds of Prop. 159 made into a method that closes the gap with about as many dispatched systems as there are capacities (Lemma 163: one table for every capital cost; theory/41 §41.8).
  1 January, 11:51: predictions 35 to 37 right, 38 wrong (H122). More gas calculated (H121): 10 GW leave 1.0 of 41 GWh a year not served, where taking 10 GW off every hour said 8.3, since backup also fills the stores beforehand; so the requirement costs less than written this morning (theory/40 §40.8). Two small runs asked for, predictions 41 to 43.
  1 January, 11:57: X84's point 19 is not settled (hydrogen from 2.8 to 45 GW, its step width 4 to 5 times too small). Rule for the widths at other prices, spread ∝ sqrt(capacity / its cost), checked on two price points; tighter limit for settled (X84, `theory/scripts/check_widths.jl`).
  1 January, 12:12: prediction 41 right. In today's climate (86 real years) "more than a day of 5 % cuts at most once in 100 years" needs about 5 GW more gas and a price of load not served near 13 000 EUR/MWh, calculated (theory/40 §40.8; before 9 GW and 32 000, by subtraction).
  1 January, 12:34: research question for a long run on many GPUs proposed to the user (theory/42): what is fixed, and where, when one European system has to get through once-in-a-century weather, on the full grid. 22 to 29 weighted years stand for 86 (`theory/scripts/check_few_years.jl`). Nothing started.
  1 January, 12:57: five questions for the full system listed for the user (theory/42 §42.8), nothing started.
  1 January, 13:01: the user's variant "all sectors, high resolution, fixed weather" added to theory/42 §42.8 (sizes, closest work, what is missing), nothing started.
  1 January, 13:13: **new goal by the user: the study of places and alternatives (all sectors, fine grid, fixed weather); the proof a goal of its own.** Plan and split of the work: theory/43; factor of one step counted with all sectors (12 times the entries of the electricity model, `check_sector_fill.jl`).
  1 January, 13:19: **today's law pins the sum of a kind by counting alone** (relative spread at most 1/sqrt(places), Lemma 166), so the 0.5 to 2 % on the full grid say nothing about the system; corrected in 42. For the study of places hidden local costs drive the systems (43 §43.4); first test X85, predictions 44 to 48.
  1 January, 13:22: **the proof in one place (theory/44).** The study of places needs no mixing: independent draws, each with a certificate (Theorem 168). The rounds as one theorem up to the crowding number (Theorem 169). Both not refereed yet.
  *2027-01-01, 16:57:* **crowding is bounded for grids without the voltage law** (theory/44 §44.5: Theorem 170, Corollary 171; with it the number of rounds grows only with the logarithm of the size), single-variable draws in a bounded number of sweeps (Theorem 172), the law of capacities relaxes independently of its dimension (Theorem 173); not refereed; checks `check_local_bound.jl`, `check_own_walls.py`. Predictions 39, 42, 43 right, 40 wrong; "more than a day at 5 % at most once in 100 years" needs 5 GW (real years) to 10 GW (drawn years) more gas, price 13 000 to 17 000 EUR/MWh (theory/40 §40.8). Rule of S1 changed before its runs (theory/43 §43.2). *Open:* referee for 43 §43.4 and 44; voltage law; start file for X85; X84 and H112 evaluations.
  *2027-01-01, 17:20:* referee on theory/44 and 43 §43.4 ([reviews/24](../theory/reviews/24_own_walls.md)): the bound on crowding stands; Theorem 173 was wrong for "any linear model" and is repaired; the density that runs (price on the dump, no charging and releasing at once) is not log-concave and outside the proofs, with a free dump it is inside (Corollary 171 b); the certificate needs 2 to 4 M EUR, not 20; shares as intervals (Theorem 168 (5)). Voltage law at a price (44 §44.6): bounded, but at high prices still growing at 1 024 nodes. Input for X85 made, predictions for the sector rungs (X86). *Open:* fields of 31 §31.36 for the form with a free dump; growth with the strict voltage law at unequal costs.
  *2027-01-01, 17:57:* sector model, solving across the year (theory/43 §43.5): the first iteration counts are withdrawn by the session that made them, grouping by region and kind needs 700 to 1 400 iterations or does not arrive; the direct form with one triangle per step (Lemma 175) is the first choice, and on a toy single precision with two correction passes is enough (`check_two_partitions.py precision`). X86: 54 right, 58 and 59 wrong. *Open:* the same on the 8-step cut; a coarse space for maps above some 200 regions.
  *2027-01-01, 18:01:* **levels that are full or empty at a step may be left out of that step's triangle** (theory/43 §43.5 (c), Lemma 176: at most 16 iterations, proved; toy: a fifth to a third of the memory when the weights spread widely). Table of map sizes; capacities as the last block of the elimination. Predictions 61 to 63. *Open:* the share kept in the real model.
  *2027-01-01, 18:08:* **the year solved directly: the form and its digits** (theory/43 §43.5 (d)). The implementing session's finding (the matrix of the flows loses its positivity from 0.01 % on) rebuilt on a toy (`check_year_forms.py`): its new form with sums of positive matrices is right, in double; single precision, recommended at 17:56, is withdrawn. 22 GB at 90 regions; larger maps from main memory; time decides, and the free capacities cost more than the levels. *Open:* the same on the 8-step cut, time of a step on a card, number of capacities.
  *2027-01-01, 18:16:* **free capacities in the year's elimination by adding only** (theory/43 §43.5 (e), Lemma 177, `check_year_capacities.py`): as a difference the flat directions are round-off. The implementing session's test on the 8-step cut entered: the new form carries 0.001 % of the cost in double, single fails. Times with the counted 6 974 capacities and the measured speed: 17 hours for the study at 90 regions on a node, 8 days at 200. *Open:* the capacities' factor kept over several Newton steps.
  *2027-01-01, 18:29:* design of the implementing session for one step by a basis of its loosest flows checked (theory/43 §43.5 (f), Lemma 178, `check_step_basis.py`): formulas right to round-off against 60 digits, the loss of digits bounded at any temperature. Times corrected upwards: about a day for the study at 90 regions on a node, 4.5 days at 150, 11 at 200. *Open:* how sparse D is; the capacities' factor kept over several Newton steps.
  *2027-01-01, 18:42:* the capacities' factor kept over several Newton steps (theory/43 §43.5 (g), Lemma 179, `check_kept_factor.py`): renewed every fifth step 7 to 10 passes to 1e-2, hardly growing with the size; saves 1.7 times at 90 regions, 2.7 times at 250 (estimate). For later, when the plain form stands.
  *2027-01-01, 18:50:* the implementing session's solver for the year works on the 8-step cut with everything free; its three corrections entered in theory/43 §43.5 (two inversions do harm on the real cut, against my toy). New: the inverse of the capacities' matrix is the response of all capacities to all costs, at a centre and for small changes only (18:50: checked on a toy; at 0.01 % of the cost a surcharge of 1 % is already predicted 88 % wrong). Proposed order: 168 steps and the card before rounds; data for a whole year to be prepared.
  *2027-01-01, 19:04:* first times of the year's solver on a card entered in theory/43 §43.5 (three times slower than counted, and a sparse part of 8 to 10 minutes a year, nothing optimised); choices for the whole-year data commented (theory/43 §43.2): 3-hourly, room for onshore wind and line volume to be varied in the study.
  *2027-01-01, 19:26:* S1 passed on the small cuts of 8 and 24 steps, the 168 steps of the rule still running (X86, theory/43 §43.2); when a draw is finished (theory/43 §43.5 (h), Lemma 180): by each capacity's own uncertainty, not by the cost.
  *2027-01-01, 19:43:* referee on theory/43 §43.5 and the repairs of theory/44 ([reviews/25](../theory/reviews/25_year_and_repairs.md)): formulas stand; repaired: the steps' linear term in Lemma 177 (the code had it), closing the year costs n right sides, the capacities' matrix without the biomass limit does not say who steps in, memory and passes missing in the cost table (11 to 13 minutes a Newton step at 90 regions as it stands), Theorem 173 (b) needs ceilings on what links a place to others. Kept factor of (g) tried with always full stores (19:44, `check_kept_flat.py`): good while the weights change by a factor up to 2, not safe when some jump by 100.
  *2027-01-01, 21:47:* S1 judged passed (168 steps, gap within n/beta at three temperatures; theory/43 §43.2). Cause of the many passes at cold centres found on the real 8- and 24-step cuts: rounding in Q_t, added up in units of the levels, and in prices of tight limits. Cure: levels in units of the step's own loosest flows, tight limits by their prices (43 §43.5 (i), Lemma 181; `theory/scripts/own_flows_real.jl`, `check_own_flows.py`): at 0.001 % of the cost 4e-10 after three passes where the present form has 9e-4. Not refereed; free capacities on paper and toy only. Predictions 64 right, 65 wrong, 66 and 67 open.
  *2027-01-01, 21:53:* next draw from a warm start tried on a toy (43 §43.5 (j), `theory/scripts/check_next_draw.py`): no gain there, skipping the centres on the way saves a third. Two small runs on the 24 steps proposed (X86, predictions 68 and 69).
  *2027-01-01, 21:58:* the remaining passes came from the stopping test, not from the capacities (measured by the implementing session); 43 §43.5 (i) corrected, prediction 66 replaced by 70 and 71.
  *2027-01-01, 22:14:* warm start between draws settled (runs of the implementing session on 24 steps): no gain; straight to the last temperature 80 to 95 factorisations a draw (43 §43.5 (j)). Predictions 68 and 70 right, 69 wrong.
  *2027-01-01, 22:20:* 168 steps at 0.015 % with four forms of the elimination (own job, 12 min): tight limits by their prices is enough, two passes to 3e-9; own flows not needed (43 §43.5 (i) corrected; prediction 71 right).
  *2027-01-01, 22:49:* the user decided that the requirement for load not served counts depth and duration (theory/40); the weather test of the 30 mean systems of X84 is cut down to four systems, and only if the regret table needs it (theory/41).
  *2027-01-01, 22:58:* estimate for the study's 64 draws corrected to some 36 card-days at 90 regions (43 §43.5 (j)); data of the 90-region network and the yearly biomass as a falling level checked on paper (43 §43.2).
  *2027-01-01, 23:06:* the user agreed to the first whole-year centre of the sector model (90 regions, 2013, one preemptible card) before H112's verdict; predictions 72 to 76 written (X86).
  *2027-01-01, 23:23:* proof from a cold start (theory/44 §44.7, Theorem 182, not refereed): for fixed capacities, shedding, dump, store power and voltage law at a price, the law can be built up balance by balance in NT times a power of the logarithm, in few steps one after another on many processors; influence falls exponentially with distance (Corollary 183). Constants useless, growth proved. Exact check on lines (`theory/scripts/check_growing_start.py`).
  *2027-01-01, 23:35:* review 26 (theory/reviews/26_cold_start.md): Theorem 182, Corollary 183, Corollary 174 and the formulas of Lemma 181 correct; coverage corrected (a bus for all of Europe is not covered, stores with hard limits are, if the level's balance gives way at a price), reach in time grows with the square of a store's duration. Worked into 44 and 43.
  *2027-01-02, 00:15:* fewer and cheaper steps to a centre (theory/43 §43.5 (k)): corrections of centrality with the same matrix, 87 to 59 matrices on eight real steps; the helper solves need one pass only; why the year's first step took 32 passes (small curvature missing in the iterated system) and a repair; predictions 77 to 79 (X86).
  *2027-01-02, 00:43:* both tests of the 90-region network before the whole year have passed (8 steps, first 168 steps; implementing session), recorded in theory/43 §43.2; equal products at the start do not shorten the way to a centre (43 §43.5 (k)).
  *2027-01-02, 02:22:* the first whole-year centre of the sector model (90 regions) runs since 02:22 at the implementing session, 247 s a step, some 280 steps expected, limit 24 h; cost of a draw corrected to about 19 hours on one card (theory/43 §43.5 (j)).
  *2027-01-02, 09:59:* X84's 30 price points have settled; capacities by kind, predictions 31 and 32 wrong, 34 right (NEXT_EXPERIMENTS X84, `theory/scripts/x84_sums.jl`). The regret table waits for the dispatch at five gas prices.
  *2027-01-02 11:24:* theory/43 §43.5 (k): which products distance × price stay far above the mean in the whole-year run (single-site ceilings and one yearly limit, `who_is_far.jl`), and a gentler target for them, which makes the small cut worse (97 and 75 matrices against 87 and 59): not a remedy.
  *2027-01-02 11:27:* `theory/scripts/where_free.jl` (theory/43 §43.2): what a unit of capacity at every place misses of its yearly cost at the prices of a centre, checked on the 8-step and 168-step systems, for the first look at the whole year.
  *2027-01-02 13:54:* X84 evaluated (NEXT_EXPERIMENTS, theory/41 §41.8; `regret_bets.jl`): a hedge over the three prices gains 7 % of the worst regret, hydrogen's capital cost matters least, the price of gas most; predictions 29 (order), 33 right, 30, 31 wrong; the weather runs of four systems dropped.
- To do: joint exchanges with a local halo (they are dense as they stand); decide on a loop-flow family for the sampler; report the net export (lines and links) instead of `exph`; have the proofs of `theory/` read by someone else.

## 2026-12-22, evening (login01): fixed weather first; the move ladder
- The user put mixing at a fixed weather year before sampling weather years and cancelled the stochastic-weather runs: H30's two controls cancelled during
  start-up, the rest not submitted.
- H11's fixed-2013 runs read for mixing (E49): totals meet in 80–250 steps, coarse solar contrasts not converged.
- The move ladder started (E48, [move_ladder.md](move_ladder.md)): the tilt move and its prototype on flat slots.
- Real storage nodes and the meshed grid (move_ladder.md §8): the follower rule is what stops the sampler's long storage move within a node. Next: the gas-only pair move on the real
  40-node state.
- R0–R4 built, reviewed and measured (`ladder/`, move_ladder.md §7): mixing and cooling flat in size with the tilt moves. Next: the random-pair control in time, storage at real
  nodes, then the meshed grid (R5).
- The gas-only pair move on the real 40-node state (`device/src/upair.jl`, move_ladder.md §9): most of the way in 5–10 sweeps, then a plateau at −9.3 TWh (equilibrium −10.15) set by the rest of
  the state. Next: find the variables that hold it; long-range gas exchanges between nodes.
- Gas exchanges between nodes (`device/src/gpair.jl`: `:gpair`, `:rupair`; move_ladder.md §10) remove the plateau: seasonal hydro mixes at 40 × 24 h, fixed weather and capacities, also from far-apart starts. Open:
  the slow tail of dump, cost and PHS from the far starts; a form inside the scaling rule; larger N and T.
- Slow tail (move_ladder.md §11): under-used long PHS and gas against dump across steps; residual ends for the exchanges halve it, the rest is unexplained (0.1 % of the cost). One exchange per step suffices to
  equilibrate. Next: gas-only tilt cells.
- Campaign H31 prepared and submitted: meeting time of the far starts and τ against N (40, 76, 256) and T (24, 6, 3 h) (`campaigns/H31/`).
- Gas-only tilt cells on the real grids (`device/src/gcell.jl`, move_ladder.md §12): no replacement for the pair exchanges at 76 nodes (lines at their limit). Next: combinations inside the scaling rule.
- Exchanges inside the scaling rule (`device/src/gnear.jl`, move_ladder.md §13): local cells + near pairs + 4 pairs over the grid per step, within 1.4 of N pairs in τ at 76 nodes. Correction: τ from short runs was
  too low (also H31's estimator); the hydro τ grows about fourfold from 40 to 76 nodes even with N pairs. Next: H31's verdict, then 256 nodes from an equilibrated state.
- **Preemptible GPU jobs are allowed again** (the user, 2026-12-23; CLAUDE.md "Queues"). The exchange moves exist in array form only, so they
  need their compiled form before they can use a GPU: this is the next implementation step after the preparation of H32. The older runs that
  waited for the GPU queue (H21 line 3, H25, H30) sample the weather and stay stopped (fixed weather first).

## 2026-12-22 (login01): start pairs for the relaxation ladder; notes corrected
- **Campaign H30 (E47) prepared**, not submitted (`campaigns/H30/`). Built for it:
  capacity-only planted starts (`k:` entries of `replica_start_from`, `read_snapshot_capacities`;
  `device/test/test_replica_start_k.jl`), union groups, `--key` and the per-chain sweeps columns in
  `gap_relax.jl` (`--pool` now takes the mean sweeps per step over the runs: H28's pooled τ is 1 932 steps = 2 898 row
  sweeps, not 1 932; all other H28 numbers reproduce), `planted_check.jl` at every rung. Power (`campaigns/H30/power.jl`):
  for a two-basin observable like x, 8 or 16 chains over 3 000 steps cannot tell τ = 2 000 from 12 000 steps.
- **H30's primary estimator, versioned** (`scripts/replicas/start_memory.jl`, `start_memory_lib.jl`,
  `test/test_start_memory.jl`): the pooled memory with planted values from the source snapshot, referenced to the memory
  left after 100 steps (the first 10 steps lose a third of it), τ from the mean over the horizon, stratified
  delete-one-chain jackknife; a rung is judged against H28 by stretch tests (mean memory over H against H28's over H/F).
  H28 solar: τ 1 231 steps [636, 2 032] (from the planted state 891, unscaled 1 843); the single contrast's gap test
  carries no verdict. Power (`campaigns/H30/power_memory.jl`): 8 chains per rung separate flat from proportional to N
  in most draws at 256 nodes (57–99 %), not a factor 2; 76 nodes is not expected to decide.
- **Snapshots secured**: H21's snapshots at 76 × 24 h, 256 × 24 h and 40 × 6 h existed only on the purgeable scratch; copied to
  `$ESM_PROJ/archive/H21/<run>/snapshot_step{4460,4160,4460}.h5` (sha256 identical to the scratch copies).
- **Which coarse contrasts separate H21's chains** (`results/start_pairs/`, last 1 000 production steps, every net and country
  coefficient, chain means against the within-chain sd): at 40, 76 and 256 nodes daily the most separated one is solar and splits
  the low starts (chains 1, 3) from the high starts (2, 4): 40: c2#5 [−45, 6, −30, 4] GW, sd 4.7; 76: c1#3 [−62, −49, −67, −45], sd
  3.4; 256: c3#8 [−20, −6, −17, −5], sd 1.6. At 40 and 256 the separation is there from the first production steps, at 76 it is
  not ([−34, −44, −54, −23] there: a slow wander, not two basins). 76 also has one chain with a solar block of its own (c3#18: chain
  1 at 52 GW, the others −2 to 5). At 40 × 6 h no solar contrast is separated: that snapshot holds no start pair, so the T rung needs
  the daily run's capacities as starts.
- **"Flat from 76 to 256 nodes" (H21) is withdrawn**: `sep_tau.jl` centres every chain on its own mean. With the between-chain variance
  every solar relaxation time at 76 and 256 nodes is a lower bound (the run length), and the median split R-hat of the coarse solar contrasts is 1.28, 1.59,
  2.12 at 40, 76, 256 nodes (40 × 6 h: 1.26). At 256 nodes the c3#8 gap is not a memory of the low and high starts: near 0 over the
  first 1 000 steps, it opened to 12–15 GW afterwards (chains wandering apart, not two starts failing to meet).
- **Memory of the planted start, pooled over the coarse contrasts** (H28, `results/start_pairs/memory.{jl,txt}`): the regression of the state
  at step t on the source's start value over all contrasts of a carrier, 4 sources × 4 replicates, from step 0: solar τ ≈ 1 300 steps
  (jackknife ± a factor 1.27; the six 8-chain subsets 950–1 900), solar without c2#5 890, onwind 660 (factor 1.7), c2#5 alone 1 960 (scratch version; the versioned `scripts/replicas/start_memory.jl` gives solar 1 231 [636, 2 032]; H28's
  gap test 1 930 [650, 5 570]). Far tighter than one contrast: 8 chains per rung separate a flat τ from one proportional to N.
- **Next**: campaign H30 (E47), the start-pair relaxation test of H28 on the ladder, in preparation, to be judged by this estimator.
- Corrected: roadmap (H18, H19, H28 read), ledger rows E43, E45, E46, campaigns row H29 (all seven tasks done), and the copy of
  CLAUDE.md in `/p/projects/coen/esm/` (was the version of d1ea936).

## Status (2026-12-19, login01): H27, H28, H29 read; nothing running

**Start here.** No job, subagent or wake-up is in flight. To push (the user): `main` and the branches `cpu-variant/H21`, `H24`, `H25`.
Core dumps, deleted 2026-12-25 at the user's request (4.4–4.8 GB each): `$ESM_PROJ/campaigns/H26/code/core-*` (3), `/p/tmp/hellmann/esm/gcfix/r2-nogdb-eta01_s1-1-4069083/core-*`.

**Built since 2026-12-18** (commits on main): the missed-probe rule (`replica_probe_miss_max`, d3b38b4), npclip recorded by the device
driver (b63b853), planted starts (`replica_start_from`, `stream_seed`) and the gap estimator `scripts/replicas/gap_relax.jl` (2148b3c,
f7e8924), the window hold (`replica_window_hold`, ff2e252), the device code documented as the only production path of the replica
sampler, the src driver a regression reference (fe25cdd), the CPU profile job `device/scripts/cpuperf/` (d4579cf).

**Read** (campaigns.md H27, H28, H29; E43, E45, E46):
- **H28 (start-pair baseline, 40 × 24 h, default sampler with the window hold)**: the NL/DE solar gap closes, τ ≈ 1 930 steps
  (CI 650–5 570, 16 chains pooled; about 2 050 per-chain and 2 900 program sweeps), asymmetrically (NL-planted chains move to DE). The mode is not a hard trap; the slowest known coarse
  mode at 40 × 24 h relaxes in about 2 000 sweeps, 4–8× the within-basin sweeps per independent sample. The prediction (not met) failed.
- **H27 (pair step on the device)**: both η_p cross by dissolving the solar block, at 3–5× the cost per step and more sweeps per
  independent sample; rule 5 says shifted (onwind +22 to +28 GW in both seeds and both η_p), but the shift does not grow with η_p and
  H28 lies between control and pair lines, so the bias is not settled. Not usable as built.
- **H29 (CPU backend profile)**: 152 s per step at 32 cores (1.27× of 8 cores), an XLA flag 1.3×, 16 chains 1.55× per chain; about
  5–6× per node is reachable, still 30–80× an H100. The CPU backend is for tests and overflow.

**To do, proposed in order**: (1) the scaling of the start-pair relaxation in N and T: planted basins at 76 and 256 nodes and at
40 × 6 h (find the slow coarse mode of each rung in H21's records, a stage-1 run where no snapshot holds both sides), the same test;
(2) exactness of the capacity moves on a known density (the Langevin step and the pair step on a surrogate capacity potential, CPU,
minutes): settles whether the pair step is biased, and the unadjusted Langevin step's own bias at the adapted ε; (3) only then a
Metropolis-adjusted pair step if (2) shows a bias and (1) shows the coarse modes slow down with N.

## Status (2026-12-18, login01): everything that ran collected and read

**Start here.** Nothing is running or queued. The jobs of the handover below ended: the four CPU resumes (H21 line 3, H24
line 4, H25 lines 1, 2) reached their 7 d limit on 2026-12-11 with snapshots (the CPU variant of the device code runs 26–50 min
per step at 256 × 24 h and 40 × 6 h, about 6.5 min at 76 × 24 h: 20–50× the H100); H26 lines 1, 2, 6 finished on 2026-12-06/07.
Still to push (the user): `main` and the branches `cpu-variant/H21`, `H24`, `H25`.

**Built**: `scripts/replicas/snapshot_out.jl` (an `out.h5` for criterion.jl from the snapshot of a run stopped at its time limit;
data.md §8), `scripts/replicas/sep_tau.jl` (results/k_haar/sep.jl parametrised: sweeps per independent capacity sample),
`scripts/replicas/h26_read.jl` (H26's placement P and rule 5). Tables under `campaigns/<id>/criterion/`.

**Read** (campaigns.md rows H21, H24, H25, H26; E42, E43):
- **H21 line 3 (256 × 24 h, production 2 660 of 3 000)**: carriers met 6/6, 6 of 56 coarse coefficients unmet (solar c3, c4 at z 4.9,
  4.7). Sweeps per independent capacity sample 367–1 199 (none a lower bound), against 178–465 at 40 and 509–1 448 at 76 nodes
  (24 h): **flat from 76 to 256 nodes** (withdrawn 2026-12-22: the estimator misses contrasts in which the chains stay apart, see there) — the first evidence on the N axis that the mixing half can scale; the coarse solar contrasts
  still do not all meet at any N.
- **H24 line 4 (40 × 6 h, `:traj`, production 1 480 of 1 500)**: well mixed like H21 line 4 (largest coarse z 1.5); sweeps per
  independent sample 146–340 against 391–1 157 (different windows; `:traj` costs 57× per sweep at 6 h). `:traj` stays off.
- **H25**: not readable (baseline at production 230, `:traj` still in warm-up); the weather model is H21's (a valid replicate).
- **H26** (CPU driver, 40 × 24 h): the controls do not reproduce H21's 85 GW NL/DE block (a different separated solar country
  contrast, z 4.9 and 3.6). η_p = 0.04 (seed 2) moves the placement but is **clip-dominated (21–25 %) and shifted** (gas 226 against
  151 GW at 8.5 SE, onwind +43 GW): it does not work at that size. η_p = 0.01 has no data (GC defect).
- **CPU driver against device driver (E44, 2026-12-18; corrects the first reading)**: H26's "about 1 of 8 active" holds for some
  chains only: a trap of the shared host rules (`update_gate!`, `probe_candidate`, `adapt_step!` in src/replicas.jl, used by both
  drivers). A replica is released after a burst when its relaxation indicator passes `replica_gate_tol`, or at `replica_gate_max` = 30
  (60 after a regime-window burst, half the bursts) — but bursts come every 40 steps, so a window-burst replica is never released by
  the limit. If the operation kernel does not relax the dispatch within a burst interval (the CPU fine kernel at one sweep per step),
  only the non-window bursts release replicas, at step 30 of 40: about 1 of 8 active (measured 0.94–1.06). A probe needs 10 active
  steps, which then almost never occurs; without probes `adapt_step!` has no D̃ and never raises the sweeps per step: the chain stays
  at one sweep. The device's sweep relaxes fast enough (H21: 4.0–4.4 active at one sweep, 150 probes per chain), and the device code
  on CPU nodes (Reactant's CPU variant, H21 line 3, H25 resumes) behaves like the GPU (4.3–5 active). So the CPU/GPU difference is the
  src driver's frozen operation kernel against the device's families, plus a latent controller defect that any too-slow kernel
  triggers (also the device at larger T or N).

- **H26 GC crash (2026-12-18, subagent; `results/gcfix/`)**: reproduced once in 22 short runs on the standby queue (4069083, η_p = 0.01
  seed 1, csp14c01, 74 min, warm-up; 12 with the gdb listener and 10 without, none of the others crashed). Not the pair step: line 3
  died in the replica initialisation, identical for every η_p; crashes go with slow, contended runs (initialisation 2.5× slower in
  every crashed run). The four core dumps show the same object each time: the first slot of a 16 KB pool page whose header holds the
  GC's own free-list link, written after the slot was allocated and filled — the collector's sweep, not user code. The static audit
  (threaded loops, lazy caches, Core.Box captures, unsafe/ccall, @inbounds) found nothing memory-unsafe. Best explanation: a race in
  Julia 1.12.2's parallel GC under about 30 collections per second (52·10⁹ allocations in 74 min); `--gcthreads=1` avoids it at 3.8×
  the run time. Closed without a code change (the user: switch to the next line of work if not reproducible); a crashed CPU run is
  rerun from its snapshot. Lowering the CPU sweeps' allocation rate would help both crash risk and speed (structs of 672 and 288 bytes
  per move). Core dumps (4.4–4.8 GB each, deleted 2026-12-25): three in `$ESM_PROJ/campaigns/H26/code/core-*`, one in
  `/p/tmp/hellmann/esm/gcfix/r2-nogdb-eta01_s1-1-4069083/`.

- **Gate bound (decided by the user 2026-12-18, option 3)**: `replica_gate_max_window` = 60 exceeds `replica_burst_every` = 40, so
  after a regime-window burst a replica that has not relaxed by step 40 never enters the drift, and the bound that limits the gate's
  declared deviation (sampler.md §11.3) does not hold for half the bursts. Measured: 1–2 % of burst cycles never active on the GPU
  (H21 line 1, records every 10 steps), 1–52 % on the CPU driver (H26). Fix to build: after a window burst the replica's next burst
  comes no earlier than `replica_gate_max_window` + `replica_probe_win` steps later (a schedule from the replica's own window draws,
  still independent of the state); ordinary bursts keep `replica_burst_every`. H28's baseline runs with it.
  **Built (2026-12-19)**: `replica_window_hold` (default true; false = the old formula bitwise), a per-replica `next_burst` in
  `ReplicaSet` (`weather_schedule(ctl, it, j, R)`, `replica_weather!`; the device driver uses the same host function), in the
  replica snapshot (`chains/<c>/next_burst`; old snapshots rebuild it from the formula), fresh at planted starts; `check_gate` no
  longer warns for the default. Tests: test_replicas.jl (schedule, snapshot), device test_replica_driver.jl.

**To do, in order** (the user, 2026-12-18: back to the GPU driver; "the GPU and CPU version of the code really should be identical"): (0) the controller trap (E44): release by the limit before the next burst, and no probe for a whole interval counts as lag (raise the sweeps); (0b) one implementation: the CPU path runs the device code (Reactant CPU backend or the array form), the src replica driver kept only as a regression check (**documents and guard done 2026-12-19**; the CPU backend's speed: E46); (1) the H26 GC defect: **closed as a Julia 1.12.2 runtime defect, not fixed** (see below), then decide whether a smaller η_p (0.01, or a Metropolis-adjusted pair
step) is worth rerunning, given the clip and shift at 0.04; (2) the replica degeneracy (active ≈ 1 of 8) on the CPU driver against
the device runs; (3) H21 line 3 and H25 need 11 days and several weeks more on the CPU: wait for the GPU queue or settle a longer
run with the user; H24 line 4 has 20 steps left (not needed for the reading); (4) the 256-node point suggests the next scaling
question is T (a 76 × 6 h or 256 × 6 h rung) and the coarse solar contrasts at every N.

## 2026-12-19 (login01): the CPU path is the device code; why it is slow there (E46; by the implementation subagent)
- **One implementation (to-do 0b, documents and a guard)**: sampler.md §11 names the device driver as the one production path on
  both kinds of nodes and gives the src driver `run_replicas` a "Status: deviation" (frozen operation kernel and repair pass, E44;
  a regression reference, not for measurements); hpc.md §5 (CPU campaigns of the replica sampler: `device` mode with a cpu checkout;
  the `cpu.sbatch` row), roadmap.md §5, device.md (CPU-backend throughput). `scripts/run.jl` warns when `sampler = "replicas"`.
- **Where the time goes on the CPU backend** (40 × 24 h, 4 chains × 9 rows, every family, 4 cores by taskset): compile 20 min
  (operation 991 s); per step operation sweep 260 s (4 programs, one sweep per step), repair 62 s, everything else about 6 s (host
  3.6, redraw 1.5, rebuild 0.3, Langevin 0.14, download 0.07): 99 % in the sweeps, the host checkpoint below 2 %. XLA's process
  used 2–3.4 of its 4 cores; the 7-day CPU resumes used on average 9.9 of 48 cores (H25 line 1, 76 × 24 h) and 12.2 of 75 (H21
  line 3, 256 × 24 h, 48 min per step): the sweep is latency-bound (long chains of small gathers, sort networks and scatters over
  36 rows), so a run leaves most of a node idle. The plain array form is no alternative: single-threaded and allocation-bound
  (169 s per sweep for 2 × 3 rows warm; 1.4·10⁹ allocations and 29 000 collections at 4 × 9 rows before it was stopped).
- **Options, ranked** (expected gains to be confirmed by E46's job): (1) pack runs: one run uses about 10 cores, so request `-c 8`–12
  per run (or 3–4 runs per node): 3–4× node throughput, no code change; (2) more rows per program (chains per run): the ops are
  latency-bound, so 4× the rows should cost much less than 4× the time (job task 4); (3) XLA flags (concurrency-optimised scheduler,
  legacy runtime; tasks 6, 7): uncertain, likely below 2×; (4) fewer host checkpoints or `SYNC=0`: below 2 %, not worth it;
  (5) competitive with the GPU only through a CPU lowering of the same kernels (per-site loops threaded over rows, e.g. the raised
  fused kernels of device.md §7), a second implementation kept equal to the array form by tests: tens of times, large effort.
- **Prepared, not submitted**: `results/cpuperf/cpuperf.sbatch` (7 array tasks, 32 cores, `--time=03:00:00`, standby, csp14c08
  excluded) needs a cpu worktree: `ESM_REACTANT_VARIANT=cpu bash hpc/new_campaign.sh P_cpuperf`, then
  `sbatch --array=1-7 results/cpuperf/cpuperf.sbatch $ESM_PROJ/campaigns/P_cpuperf/code`.

## 2026-12-18 (login01): the start-pair mixing test; campaign H28 prepared (E45; by the implementation subagent)
- **Planted starts** (`replica_start_from`, device replica driver, host only; sampler.md §11.1, config.md): entries `"[<group>=]<snapshot>#<chain>"`
  cycled over the chains; a chain starts from that snapshot chain's replicas bitwise (k, dispatch, weather), with fresh adaptation and gates, at
  step 0; the group is the start kind. `stream_seed` (0: `seed`, bitwise the former streams) separates the streams from the model's seed, which
  fixes the weather model's EM fit and the temperatures and must equal the snapshot's. `device/test/test_replica_start.jl` (arrays, 58 checks,
  24 min): planted = source bitwise on the host, device download to 7e-14 (k) and 1e-15 (v); start at step 0; own resume; seed refused.
- **Estimator** `scripts/replicas/gap_relax.jl` + `gap_relax_lib.jl` (data.md §8): gap between the groups, log-linear rate above the noise,
  bootstrap over chains, met / not met with τ_lb, informative (z0 ≥ 2), crossings; `test/test_gap_relax.jl` (synthetic, seconds).
  `scripts/replicas/planted_check.jl`: x and basin per chain of a snapshot.
- **Input**: H21 line 1's snapshot still exists (`$ESM_SCRATCH/runs/H21/H21-rep40_24h-3658848_1/snapshot.h5`, production step 2 690; read by
  today's code; same model.h5 hash): chains 1, 3 at x = +0.95, +0.82 (NL), 2, 4 at x = −1.00, −0.84 (DE). Used as H28's input (no stage 1);
  a fallback stage 1 is written in `campaigns/H28/campaign.toml` ($ESM_SCRATCH is purged when inactive).
- `campaigns/H28/`: two lines (stream_seed 1, 2), 8 chains planted NL/DE/NL/DE…, 800 + 3 000 steps, ~4.5 h each, `--time=16:00:00`.
  Not created, not submitted; the pinned commit must contain the gate-bound change (sampler.md §11.3) the main session adds first.
  Smoke (arrays, 2026-12-19, results/h28_smoke): the H28 line-1 config with 4 chains, 2 + 10 steps, from the real H21 snapshot: the step-0
  snapshot has chains NL, DE, NL, DE at x = +0.953, −0.998, +0.819, −0.839 (= the source chains), ε fresh at 0.02; finished in 61 min (48 s
  per step on arrays); gap_relax.jl on it: x not met (z_end 21), solar c2#5 `nlde` informative, gap −47 → −40 GW in 12 steps.
  Tests: test_replica_start.jl (58 pass), test_gap_relax.jl, test_replicas.jl, test_moves.jl (883 pass, 3 broken as before) pass.
  The src/docs part of this work went into 2148b3c (swept in by a `git commit -a`); the rest is in the commit after it.

## 2026-12-18 (login01): campaign H27 prepared (the pair step on the device, E43; by the implementation subagent)
- The device replica driver records `npclip` (clipped pair drifts summed over the host checkpoint's interval, `replica_take_npclip!`; data.md); check in `device/test/test_replica_driver.jl` section F (arrays; the compiled program is unchanged).
- `campaigns/H27/`: six lines at 40 x 24 h (eta_p 0, 0.01, 0.04 x seeds 1, 2), H21 line 1's configuration, `campaign.toml` with H26's readouts and rules adapted; ledger row H27 (prepared). Not created, not submitted. `scripts/replicas/h26_read.jl` reads device records.

## Handover (2026-12-04, 23:35 CET, login01; the session was wound down at the user's request)

**Start here.** The focus is unchanged (CLAUDE.md "Design rules"). This note replaces the job lists of the status section below
(whose readings stand). No subagent is running, no watcher or scheduled wake-up is set, no Julia process of ours is on login01.
**Push** (the user): `main` (87 commits ahead of `origin/main`) and the branches `cpu-variant/H21`, `cpu-variant/H24`,
`cpu-variant/H25` (their commits 9d4cfc6, 10ed05c, 1e95233 are recorded in the runs).

**The GPU queue is oversubscribed; work goes to the CPU queue** (the user, 2026-12-04). (Lifted 2026-12-23: preemptible GPU jobs are allowed again.) The CPU option (c362c1a, hpc.md §3):
`ESM_REACTANT_VARIANT=cpu bash hpc/new_campaign.sh <id>` makes a checkout with Reactant's CPU-only build (its own first depot
`env/julia_depot_cpu`); device lines then run on `cpu_array.sbatch` in standby on the CPU backend. Device tests: `sbatch
hpc/jobs/devtest.sbatch <cpu checkout> <spec>`. New campaigns go to CPU where the measured rate fits 7 days.

**Jobs in flight** (all standby, requeued on preemption; logs `/p/tmp/hellmann/esm/logs/esm-arr-<job>.out`, run logs
`/p/tmp/hellmann/esm/runs/<campaign>/<run id>/run.log`; exclude node `csp14c08`, which failed "user env retrieval" for every job):

| job | what | state at 23:30 | next |
|---|---|---|---|
| 3825496_1, 3825497_2 | H25 (E42) both lines, moved from the GPU (preempted twice), resumed on CPU from warm-up steps 160 / 140 | running 1 h, compiled (operation 862 s), rate not yet measured | measure s per step from the snapshot lines; a line projecting beyond 7 days: `touch <rundir>/STOP` (snapshot, exit 75) and settle with the user. At the end `bash hpc/collect.sh H25`, rules of `campaigns/H25/campaign.toml` |
| 3825498_3 | H21 line 3 (256 × 24 h) on CPU, from production step 2 450 of 3 000 | running, compiled (operation 958 s) | as above; then `collect.sh H21`, `criterion.jl` (tables to `campaigns/H21/criterion/`), the N verdict of `campaigns/H21/campaign.toml`: the third point of the sweeps per independent capacity sample |
| 3825499_4 | H24 line 4 (40 × 6 h, `:traj` K = 256) on CPU, from production step 1 100 of 1 500 | running | as above; then `collect.sh H24` (the H24 row's line 4) |
| 3818362_1, _2, _6 | H26 (E43): control seeds 1, 2 and η_p = 0.04 seed 2 | warm-up step about 180 of 1 500, about 40 s per step | about 2–2.5 days; read by `campaigns/H26/campaign.toml` (rules 1–5) |
| 3822087 | H26 debug, η_p = 0.01 seed 1 short, `--gcthreads=1` | step 25 of 100 | see below |

**Open defect (first thing to do): H26's pair-step lines die of a GC corruption in Julia.** Lines 3, 4 (η_p = 0.01, seeds 1, 2) after
4 and 24 min, line 5 (η_p = 0.04, seed 1) after 1 h 41 min: "GC error (probable corruption)", signal 6 in the parallel GC mark loop
(logs in the run dirs). Both controls (η_p = 0) run; line 6 (η_p = 0.04, seed 2) still runs. The debug run with `--check-bounds=yes`
(3822086, 100 steps, η_p = 0.01, seed 1, 16 threads) finished cleanly: no out-of-bounds write was caught (bounds checks change the timing).
The suspect is a data race on the CPU driver's path with the pair step (faf7d03: `langevin_capacities` with `pair_eta`, the `npclip`
record, the step record), e.g. a shared buffer written from the threaded replica loop; or a Julia 1.12 GC defect triggered by an
allocation pattern. To do: read 3822087's result (`--gcthreads=1`; script `results/h26_debug/debug.sbatch`); audit the threaded sections
of `replica_step!`/`replica_run` for writes to shared state on the pair path; reproduce with `-t 16` and the pair step alone; fix, then
resubmit lines 3–5 (the failed run dirs must be removed or new run ids used; line 6 and the controls keep running unless the defect
can bias them). A pair-line result is not usable until the defect is understood.

**What today established** (status section below; campaigns.md H21, H22, H24; E38–E43):
- `sparse_pack` stays 8 (H22); `:traj` stays off by default (H24: "partly", no better contrasts, solar +4 % marginal, under test in H25).
- The capacity field is equally wide at every Haar level; the diagonal Langevin step relaxes each level as predicted (τ ≈ var/η,
  100–500 steps): no gain from a per-level preconditioner. The unmet coarse contrast at 40 × 24 h is one 85 GW solar block placed at
  NL1 1 or DE1 9, crossed only by diffusion in log capacity; hence the pair-exchange step (E43, H26).
- Sweeps per independent capacity sample (lower bounds): 250–465 at 40 × 24 h, 510–1 450 at 76 × 24 h, 390–1 160 at 40 × 6 h; H21
  line 3 gives the 256-node point.

**Other to-dos**: the prototype worktree `$ESM_PROJ/devtest/cpu-reactant` (80366aa with an uncommitted copy of the CPU option) can be
removed; a fresh cpu worktree of the current commit for device tests (`test_pairstep.jl` has not run on a CPU node yet). The
`LocalPreferences` deviation note is resolved by c362c1a.

## Status (2026-12-04, login01): H22, H21 (lines 1, 2, 4) and H24 (lines 1–3, 5) read; two lines resumed

**Start here** for the jobs; the design notes of the handover below stand. Its job table and its steps 1–4 are done or replaced by this.

**Jobs in flight** (gpupreempt; a preempted job is cancelled: resume by hand under its run id, hpc.md §5):
- **3817948_3** (resubmitted 2026-12-04 21:35 after 3796800_3 was preempted at its start): H21 line 3 (256 × 24 h), the one resume of `H21-rep256_24h-3658850_3` from production step 2 450 of 3 000 (the first job
  stopped at its 2 d limit, snapshot kept), `--time=1-00:00:00`, about 8.5 h at 55 s per step. Then `bash hpc/collect.sh H21`,
  `scripts/replicas/criterion.jl` on it (tables to `campaigns/H21/criterion/`), and the N verdict of `campaigns/H21/campaign.toml`.
- **3797731_[1-2]**: H25 (E42), the replicate pair for the solar shift with `:traj` (76 × 24 h, seed 25, the new storage quantities), `--time=1-06:00:00`; then `bash hpc/collect.sh H25` and the rules of `campaigns/H25/campaign.toml`.
- **3817949_4** (resubmitted after 3796801_4 was preempted at its start): H24 line 4 (replica 40 × 6 h with `:traj`, K = 256), the one resume of `H24-traj40_6h-3661064_4` from production step
  1 100 of 1 500 (stopped at its 30 h limit: 49 s per step, the estimate was 9 h), `--time=14:00:00`. Then collect H24 and read it against
  H21 line 4 (`criterion.jl --prod-steps 1500` on the baseline).

**Read** (campaigns.md rows H21, H22, H24; E39, E41):
- **H22**: the count of the local sparse exchanges is not the limit at 256 × 24 h (regional classes and the solar score contrast unchanged,
  +48 % per sweep). `sparse_pack` stays 8 (decided).
- **H21** lines 1, 2, 4: carriers meet 5/6, 6/6, 6/6; the coarse contrasts do not: solar c2 at z 6.66 at 40 × 24 h, largest z 3.7 and 18
  country coefficients unmet at 76 × 24 h; the 6 h rung is the best mixed. "The criterion holds at scale" fails at rung 1.
- **H24** lines 1–3: "partly" for every arm (largest sweeps per step 4, 4, 3 against 6), no arm mixes the coarse contrasts better than
  the baseline over the same 1 500 production steps; solar +4 % in the `:traj` arms, marginal (3.5 between-chain SE, the baseline drifts
  toward it), unexplained. Line 5: the window of `:traj` holds at 40 × 6 h by the rule, at 57 times the daily cost per sweep; the 6 h
  plateau of the hydro half-year contrast is −5.3 TWh against −10.15 at 24 h (not checked on a snapshot).
- **Decision** (main session): `:traj` stays off by default (it serves the second goal, the valleys; it does not bring the sweeps down or
  mix the contrasts, and its cost at 6 h is 74 % of the sweep).

**Built**: `criterion.jl --prod-steps N` (e86d812; the default byte-identical, the test extended).

**The capacity step per Haar level** (analysis on the H21/H24 records, `results/k_haar/haar_levels.jl`, `sep.jl`; 2026-12-04):
in w = log(k + κ_s) the target is about equally wide at every Haar level (var coarse/node 0.4–2.1) and the diagonal Langevin step
relaxes every level as it predicts (τ ≈ var/η, 100–500 steps; τ/τ_pred 0.7–2.6, H₂ up to 4.9; increments 0.76–1.0 of 2η): **a
per-level preconditioner of the capacity step would buy at most a factor 2**. The slowness is global and diffusive (step √(2η) ≈ 0.045
against an sd of about 0.5), with ε held at 0.02–0.05 (renewables) and 0.004–0.01 (gas, storage) by the adaptation, D̃ 0.12–0.72.
Operation sweeps per independent capacity sample (level-median τ_max × sweeps per step; mostly lower bounds): 250–465 at 40 × 24 h,
510–1 450 at 76 × 24 h, 390–1 160 at 40 × 6 h — the scaling number to follow with H21 line 3. **Solar NL against DE (c2, H21 line 1)
is two basins by start**: no chain crosses in 3 000 steps, the gap 6.9 within-chain sd and not closing; at 76 nodes the z > 2
coefficients are mostly single chains wandering (gas c5 offset by start). Tested on the final states (arrays, `results/k_haar/feedback/swap.jl`, `drift.jl`): not a feedback of the dispatch (at fixed
capacities the score along the contrast follows the capacities within about 10 sweeps from either start's dispatch, while the NL–DE
flow keeps its origin for longer), not the weather sets (NL/DE solar yield equal within noise), not the clip or a wall. **The mode is
the placement of one solar block of about 85 GW at a single node: NL1 1 (98.8 % of its 88 GW potential) in the low chain, DE1 9 (80 %
of 104 GW) in the high one** (solar NL 88.8 / DE 30.9 GW against 9.2 / 106.2 GW). Two near-optimal placements; between them the
step in w = log(k + κ_s) must cross Δw ≈ 3.5–4.5 per node by diffusion (√(2η) ≈ 0.04): an estimated 5 000–15 000 steps; the
replica-averaged drift along the contrast is about zero in the low chain and restoring (−2.1 capex force) in the high one.

**Built in this session (later)**: the capacity pair-exchange step (faf7d03; E43; sampler.md §11.2 item 5b), off by default;
campaign H26 on the CPU queue (3818362_[1-6], about 2–4 days per line). Reactant's CPU-only variant runs the compiled device code on the
CPU compute nodes (job 3812445; hpc.md §3: `REACTANT_GPU=none`, a separate first depot; the `LocalPreferences.toml` that `prepare_env.sh`
writes has no effect). **To do**: make the CPU variant an option of `prepare_env.sh`, `new_campaign.sh` and the job templates (prototype:
`$ESM_PROJ/devtest/cpu-reactant`, depot `env/julia_depot_cpu`); remove or fix the preference file. **Jobs** (2026-12-04 21:40): H25
3797731_[1-2] running; H21 line 3 and H24 line 4 resumes running as 3817948_3, 3817949_4; H26 pending in standby.

**Moved to the CPU queue** (the user, 2026-12-04: GPU heavily oversubscribed; "move everything queued on GPU to preemptable CPU" once
the CPU option exists): the CPU option is c362c1a (hpc.md §3). The three preempted campaigns resume on CPU nodes from their snapshots, each
on a branch `cpu-variant/<id>` of its pinned commit plus two changes that leave the computation unchanged (Reactant_jll under
`[extras]`; run_device.jl selects the CPU backend when `ESM_REACTANT_VARIANT=cpu`); the old env.sh of those commits needs the exports
`ESM_REACTANT_VARIANT=cpu,ESM_JULIA_DEPOT=…julia_depot_cpu:…julia_depot,REACTANT_GPU=none,REACTANT_GPU_VERSION=none`. Jobs 3825496_1,
3825497_2 (H25), 3825498_3 (H21 line 3), 3825499_4 (H24 line 4), `--time=7-00:00:00`: the CPU rate is measured in their first hours;
a line that projects beyond 7 days is stopped with its snapshot and reported (no chaining). Node `csp14c08` failed "user env retrieval"
for every job (excluded). The H26 lines with η_p = 0.01 died of a GC corruption in Julia (debug jobs 3822086 `--check-bounds=yes`,
3822087 `--gcthreads=1`). **To push**: the branches `cpu-variant/H21`, `cpu-variant/H24`, `cpu-variant/H25` (their commits are recorded in
the runs).

**What the readings say for the focus**: the mixing half fails in the coarse capacity contrasts (regional solar and onwind), already at
40 nodes, and neither more local exchanges (H22, H24) nor the seasonal storage move (H24) changes that. The next design question is a move
for the regional capacity contrasts in the replica sampler (the Langevin step's coarse directions, or what holds the dispatch's response
to a regional capacity change), not more operation families. Proposed, not started: (1) `stored_hydro`/`stored_PHS` contrast and level in the
replica `Q` (to test the solar shift's physical reading); (2) a replicate pair (baseline and `:traj`, new seed, 76 × 24 h, about 16 GPU-h
each) if the solar shift matters.

## Handover (2026-11-29, 20:10 CET, login01; the session was wound down at the user's request)

**Start here.** The focus is unchanged (CLAUDE.md "Design rules", roadmap.md "Current focus"): a hierarchy of moves whose
sweep costs O(TN log TN) and that mixes. What has to mix is settled (CLAUDE.md "What has to mix"): the capacity scores,
per unit and on coarse spatial contrasts, are the criterion; exploring the cost-flat valleys of the dispatch is a second
goal that does not gate it. Read roadmap.md "Current focus", then `docs/valley.md` (the trajectory move, E40/E41) and the
rows H21–H24 of campaigns.md. Implementation goes to one subagent at a time, the cheapest model that can do the task; the
main session plans, reviews, submits jobs and keeps the documents (CLAUDE.md, login-node rules). This note replaces the
job list of the "Status (2026-11-28)" section below; that section's results stand.

**Repository.** `main` is 67 commits ahead of `origin/main`, tree clean, nothing pushed (the user pushes). No subagent is
running, no Julia process is left on login01, no scheduled wake-up is set (the keep-warm chain was cancelled at the wind-down;
a new session that waits on these jobs sets its own, CLAUDE.md).

**Where the design stands.**
- **Replica sampler** (E38, H21): at 40 × 24 h it passes the criterion (the two capacity starts agree for every carrier, one
  operation sweep per step, 2.5 s per step). The scaling signal: the step adaptation raises the sweeps per step at larger N
  and finer T (76 × 24 h: 1, 1, 6, 2 per chain; 40 × 6 h: 2, 2, 3, 1; 256 × 24 h: 5, 2, 1, 4).
- **Trajectory move `:traj`** (E40, H23; `device/src/ehmm.jl`, `traj.jl`, storage.md): an exact draw of a long storage unit's
  whole cycle with its node's follower. At 40 × 24 h it closes the seasonal valley (hydro gap 12 → 0.55 within-start sd, gas
  4.9 → 0.84 in 20 000 sweeps, +12 % per sweep) and reaches a plateau the other moves do not reach. The memory-lean form
  (1f99dfa) compiles and runs at 40 × 6 h with K = 256 on the GPU (H24 line 5: 7 GB, 3.3 s per sweep; H24 line 4, the replica
  driver's 36 rows: 40 GB). It is off by default (`storage_traj`).
- **Grouped sweep programs** (H20): every family compiles at 256 nodes; nothing per sweep (1.48 s at 256 × 24 h), a first
  call of 50–95 s per program (not diagnosed).
- **Negative results to keep**: Haar angle atoms at the present count (H18: no effect); a global tempering ladder (H19:
  460–970 rungs at 40 × 24 h); cost-neutral two-slot exchanges in time (st_hierarchy.md phase 1b: confined by the physical
  walls).

**Jobs in flight** (all gpupreempt; a preempted job is cancelled, not requeued, and nothing watches them: look with
`sacct -X -u $USER -S 2026-11-29 -o JobID%16,State%12,Elapsed,ExitCode` and resume a cancelled or timed-out line by hand
under its run id, hpc.md §5; run folders under `/p/tmp/hellmann/esm/runs/<campaign>/`, logs read with `grep -a`):

| job | what | state at 20:00 | limit ends | expected end |
|---|---|---|---|---|
| 3658849_2 | H21 line 2, replica 76 × 24 h | production step 1 650 of 3 000, about 17 s per step | 11-30 07:21 | about 03:00 on 11-30 |
| 3658851_4 | H21 line 4, replica 40 × 6 h | production step 1 760 of 3 000, about 18 s per step | 11-30 19:21 | about 02:00 on 11-30 |
| 3658850_3 | H21 line 3, replica 256 × 24 h | production step 170 of 3 000, 50–60 s per step | 12-01 07:21 | **does not finish**: stops at the limit between production steps 2 300 and 2 700 |
| 3658921_2 | H22 arm N/4 (256 × 24 h, `sparse_pack = 0.25`) | sweep 15 200 of 20 000, 2.28 s device + 0.40 s host | 11-30 08:09 | about 23:45, then an hour of analysis |
| 3661063_[1-3] | H24 lines 1–3, replica 76 × 24 h: `:traj`, `sparse_pack = 0.25`, both | warm-up step 300 of 3 000 (1 500 + 1 500), one sweep per step so far | 12-01 00:44 | 4–8 h after the start if the sweeps stay down, 14 h at six |
| 3661064_4 | H24 line 4, replica 40 × 6 h with `:traj`, K = 256 | compiled (operation 870 s), initialised, no step logged yet | 12-01 00:44 | about 09:00 on 11-30 |
| 3661065_5 | H24 line 5, opmix 40 × 6 h with `:traj` (the failed H23 line 3) | sweep 830 of 6 000, 3.3 s device + 0.35 s host | 11-30 10:44 | about 01:30 on 11-30 |

Finished and not collected: H22 arm 8 (3658921_1, COMPLETED, 1.543 s per sweep; summaries in its run folder). H21 line 1
(40 × 24 h) finished on 2026-11-29 10:26; H21 as a whole is not collected yet.

**What to do when they finish** (the verdict rules were written before the data, in each `campaign.toml`):
1. **H22**, when 3658921_2 is done: `bash hpc/collect.sh H22`; read by `campaigns/H22/campaign.toml` (regional gas and export
   classes in `summary_gaps.csv`, the solar coefficient on the first country contrast in `summary_scores.csv`, the cost per
   sweep: 1.54 against 2.28 s); write the H22 row and E39. It decides whether a larger `sparse_pack` becomes the default.
2. **H21**: `bash hpc/collect.sh H21`, then `scripts/replicas/criterion.jl` on the archive directories (the command is in
   `campaigns/H21/campaign.toml`): meeting steps per carrier and per coarse spatial contrast, the table against N and T; write
   the H21 row and E38. `criterion.jl` has no window option; H24's like-for-like comparison with the first 1 500 production
   steps of H21 needs one (H24's `campaign.toml` says how it is read).
3. **H21 line 3 at its limit** (2026-12-01 07:21; status checkpointed, signal USR1, a snapshot is written): resume it once,
   with a `--time` that covers the whole rest (300–700 steps at 50–60 s: `--time=1-00:00:00`), and tell the user (CLAUDE.md:
   no chaining to get past a limit; this is one resume of a run whose estimate was too low):
   `sbatch --export=ALL,RUN_ID=H21-rep256_24h-3658850_3 --time=1-00:00:00 --array=3 hpc/jobs/gpu_array.sbatch H21 campaigns/H21/list.txt`
   (from the repository root, as every submit). Alternatively read it at the limit: 2 300 production
   steps answer the criterion's question if the starts have met by then.
4. **H24**: `bash hpc/collect.sh H24`; lines 1–3 by the rule "brings the sweeps down" (worst chain at 2 or fewer sweeps per
   step against H21's 6, mean at 1.5 or fewer, D̃ at 2 or less; baselines H21 lines 2 and 4); line 4: does `:traj` hold the
   sweeps at 40 × 6 h; line 5: the gaps and the contrast's drift at 6 h against H15 line 3, and `family_cost.csv` for `traj`
   against `slong` and `slevel`. Write the H24 row and E41.
5. **Then decide** (one subagent): whether `:traj` becomes a default and what it supersedes (`:slong`/`:slongL`, the one-unit
   blocks for units with a follower); the hierarchy of block instants for `:traj` at finer steps (how much line 5 says it is
   needed); the default of `sparse_pack` (H22, H24 lines 2–3). If none of the three arms brings the sweeps down at 76 nodes,
   the next question is what the step adaptation reacts to there (which family's residual), before anything is built.

**Things that cost time in this session, to avoid again.**
- A program's first execution takes 50–95 s per program: averages over a short run are not the cost per sweep (the H20
  misreading); read the per-call records or the steady value the log prints.
- Do not run `hpc/collect.sh` (it commits) while a subagent has staged changes; commit ledger edits with `git commit --only`.
- The every-family compiled tests need a GPU node with 256 GB of host memory (64 GB is not enough).
- Kill by PID only (`pkill -f` is blocked here, and forbidden by CLAUDE.md).

## 2026-11-29 (login01), evening: H23 read (ii), the memory-lean trajectory move, `:traj` in the replica driver, campaign H24 prepared (E41, by the implementation subagent)

- **H23 verdict (ii)** from the tier-B records (campaigns.md row H23, docs/valley.md §4.1): with `:traj` the hydro half-year contrast
  reaches a plateau from about sweep 6 000 at −10.15 TWh (four chains −10.11 … −10.20, across 36 GWh, within 110–140 GWh, the starts
  agree); the control is 1.6–2.0 TWh short after 20 000 sweeps and still drifting; the hydro level 12.68–12.74 TWh in every chain
  with `:traj` (control A − B 1.33 TWh); PHS contrast −0.95 TWh in every chain.
- **Memory-lean `:traj`** (`device/src/traj.jl`): each instant's pools and K × K step potentials are made inside the forward and backward
  loops, and every per-instant input passes an optimization barrier with the carried messages (`obarrier`). H23 line 3's 114 GiB were
  confirmed as the per-instant work of all instants held at once (f64[1459, 4, 40, 256, 256]): Reactant's loop passes moved what
  depends on the instant only out of the loop and batched it; with the pools made in the loop and carried, the potentials still were,
  and with the pools behind the barrier the K × K broadcasts of the follower's invariant and the node's residual were (found by
  dumping the optimised HLO). Memory now 8·C·B·T·K + a few × 8·C·B·K² bytes per round (storage.md "traj", table per rung).
- **Drivers**: `device_families(…; traj = cfg.storage_traj)` and `plan(…; traj_k, traj_steps)` in the replica driver
  (`replica_device_setup`) and the Metropolis driver (`device_setup`); `sparse_pack` already reached both plans (26b1546). The repair
  pass keeps the fast families. `udim(f, tab)`: the given uniforms per family for the tests (`test_replica_compiled.jl` used 3 for all).
- **Checked**: `test_traj.jl` 143/143 at 40 × 6 h, K = 8 and at 40 × 24 h, K = 64 (arrays = `ehmm_apply!` 1e-16 / 2e-16, compiled = arrays
  7.7e-16 / 2.9e-15, the largest array of the optimised program C·B·T·K, grouped with other families 2.9e-12 / 1.5e-12);
  `test_replica_traj.jl` (new, `ESM_DEVICE_COMPILE=1`, 28 min): 23/23 (off by default: the keys inert without `:traj`, bitwise;
  on: 59 sites, K = 16, three driver steps with 1, 2 and 5 families per program bitwise equal on arrays; the operation sweep of the
  driver's rows with given uniforms compiled = arrays 4.7e-13, guards equal; grouped compiled = single 0.0; a compiled driver run exit 0); with both settings off the replica driver with every family (60) is bit for bit that of
  52813da (H21's code): plan tables, the state after the set-up and after two driver steps on arrays (device_smoke, 6 rows; a one-off
  comparison in a scratch worktree, 37 min per side). Plan counts of H24's arms on the campaigns' models (`:traj` 139 sites in 3 rounds
  at 76 × 24 h; `sparse_pack` 8 → 19 there: the sparse families' rounds 12 → 95).
- **Campaign H24 prepared** (`campaigns/H24/`, E41): three arms at 76 × 24 h (`:traj`, `sparse_pack = 0.25`, both) against H21 line 2,
  `:traj` at 40 × 6 h with K = 256 in the replica driver against H21 line 4, and H23 line 3 again (memory-lean); 1 500 + 1 500 steps
  (H21's warm-up); commands and estimates in the row.

## 2026-11-29 (login01): the trajectory move as a device family, campaign H23 prepared (E40, by the implementation subagent)

- **Built** (the commit of this entry): `device/src/traj.jl`, the family `:traj` (static site table: one site per long storage
  unit with a follower, the node's uncommitted dispatchable of the highest marginal cost; rounds of units at distinct nodes; the cut
  and the lattice step from the round's uniforms; forward filtering and backward sampling as device loops over the instants; commit by
  scatter-add; no guard). Shared code: the uniforms per round by family (`udims`: 3 for the line families as before, 2T + 2 for
  `:traj`) in `run_rounds`, `run_rounds_g`, `run_group_g`; `plan(…; traj_k, traj_steps)` and the schedule context; the ground truth
  `ehmm.jl` takes the follower's vintages and a per-chain lattice step. Config keys `storage_traj` (false), `storage_traj_k` (64),
  `storage_traj_steps` ([1/32, 1/8, 1/2]); `device_families(…; traj)`; `opmix_device.jl` passes them and times selected families
  (`FAMTIME_FAMS`). Documents: moves/storage.md (the family, its cost O(T N K²) per sweep, the window caveat as a status note),
  moves/README.md, config.md, device.md, testing.md, docs/valley.md (the costed scaling plan).
- **Checked**: with the setting off, the plan of all 60 families at 40 × 24 h and one sweep from the starts with the same random stream
  are bit for bit those of fb73294 (state, guard counter, family list). `test_traj.jl` 141/141 at 40 × 6 h with K = 8 and at 40 × 24 h
  with K = 64: arrays equal to `ehmm_apply!` site by site (2e-16 relative), compiled (CPU backend) = arrays (3e-15), with the fast
  families, `:slevel`, `:slong` in 4 grouped programs compiled = arrays (1.5e-12) and grouped = single bitwise on arrays, guards
  equal, off by default; `test_ehmm.jl` 81/81 after the ground truth took the follower's vintages. A K × K triangular product for the
  inverse CDF made the CPU compile at K = 64 run over 20 minutes (K ≤ 16: 90 s); the prefix sums of `cumsum1` compile in 92 s, and the
  pool's −Inf start is traced instead of a C·B·T·K host constant. A probe that compared a second call of a compiled program with the
  arrays showed a false mismatch (the call had updated its input buffers): not a defect. Cost on the CPU backend (one core, K = 64,
  40 × 24 h, 59 sites in 3 rounds, 4 chains): 3.1 s per sweep of the family alone; arrays 53 s; the family's most frequent function
  name 28 (`NAME_COUNTS`). The H23 arms are the same problem apart from the family (model, starts, observables, A's 60 device tables
  equal in B); smoke of arm B through `opmix_device.jl` on arrays (2 sweeps, every summary, the `:traj` timing row).
- **Campaign H23 prepared** (`campaigns/H23/`, E40): control, the move at K = 64 (40 × 24 h, 20 000 sweeps each) and the move at 40 × 6 h
  with K = 256 (6 000 sweeps); commands in the row.

## 2026-11-29 (login01), night: the valley and an exact trajectory move for storage (E40, by the implementation subagent)

- **Measured** (docs/valley.md §1): at β_v the level of the hydro reservoirs is fast through `:slevel` (about 1 TWh system-wide per
  sweep) but the centre of its box room and the half-year contrast are slow: the contrast drifts the same way in both starts over all
  40 000 sweeps of H18 arm A (about 0.02 GWh per sweep), at 10× it settles in about 3 000 sweeps, hot its value differs. Given
  everything else, one reservoir's trajectory with only its node's gas following spans 0.5–3.4 TWh in level and 0.6–3 TWh in contrast
  (LP, `valley_predict.jl` `unit_ranges`); the country's or the system's gas widen it 1–2.3 times.
- **Built**: `device/src/ehmm.jl`, the trajectory move (embedded HMM on lattice pools around the unit's states of charge, the cut held,
  forward filtering and backward sampling of the device's `soc_c` + `gen_c` + `bal_val` with the node's gas unit at its invariant;
  T K² per unit and chain); `device/test/test_ehmm.jl` (81/81 on arrays: exact draw by enumeration, the backward law on the full
  cycle, pool symmetry, incremental = global, residual, injection); `device/scripts/valley_predict.jl` (LP ranges, a single-chain
  prototype), `device/scripts/valley_check.jl` (the direct check); docs/valley.md, E40, testing.md row.
- **Direct check** (arrays, the H18 state at sweep 40 000, about 420 s per arm): with the move on every hydro unit the large
  reservoirs' half-year contrast moved 50–270 GWh in 41 sweeps, with `:slong` at the same CPU time ≤ 7 GWh; the system contrast
  moved 300–480 GWh per chain, the direction of H18's drift, about 400 times faster per sweep. The starts were not shown to meet.
- Not done: the compiled form, a device family and its plan (rounds of one unit per node), the GPU check; the scaling with Δt (the
  window shrinks with the per-step slack; a hierarchy of block instants is the proposed answer).

## 2026-11-29 (login01), night: two device tests repaired

- Device-test job 3658784 (worktree h21 at 8d00df2): `test_groups`, `test_replica_groups` compiled, `test_replica_compiled` Float32,
  `test_residual` compiled passed. `test_rounds.jl` failed in its compile (slice of uniform column 3 of a 2-column array): a stale
  test, the kernel has drawn (u1, u2, u3) per site since the first device commit (`draw_u` Val((C, B, 3))); fixed (three columns), both testsets pass
  on login01 (compiled = arrays to 2e-13 relative, 10 sweeps: r cache 5e-11 MW). `test_replica_compiled.jl` with every family was killed by Slurm
  at 64 GB (one program of 60 families): its operation check now compiles the plan's groups one after another (`ESM_OP_GROUP`); checked with
  5 families in 3 programs (12/12 pass).

## 2026-11-29 (login01), evening: the score table, the sparse count as a setting, campaign H22 prepared

- **Per-unit capacity scores in the instrument** (`opmix_lib.jl`: `score_bases`, the `score` record; `scale_lib.jl`: `write_scores`,
  `score_coef_stats`, `summary_scores.csv`; mixing_ladder.md §3, §10; checked equal to `score_gap.jl`'s `unit_scores` on a
  state in `test_opmix.jl`, with the table on synthetic series; old records are read and analysed as before: tested on a
  synthetic one and on the archived H20 record).
- **`sparse_pack`** (Config key, env `SPARSE_PACK` of `opmix_device.jl`, `plan(…; sparse_pack)`, `resolve_sparse_pack`): the sites per step of
  `:xloc`, `:xlocc`, `:tcut`, `:tcutL`, `:sxpair`, `:sxpairn`; 8 (the default) is the original packer, bit for bit (plan tables and redraws
  equal to those of the commit before: checksum on a 40-node plan), above 8 further rounds per time class. 256 nodes × 24 h, count 8 → 64:
  xloc 2 258 → 23 360 moves per chain and sweep, xlocc 2 251 → 23 360, tcut 258 → 3 509, sxpair 829 → 11 952, sxpairn 1 310 → 11 272;
  rounds 22 → 198; the redraw of these families 1–2 s → 5–6 s, 0.1–1.5 % dropped. `test_sparse_count.jl`.
- **Campaign H22** prepared (`campaigns/H22/`; E39): two arms, count 8 and N/4, same problem (checked), verdict rules stated.
- Open: submit H22 (after the gate H21s is read or alongside: they use different GPUs); whether a larger count becomes the default
  after H22; the `:xpair` and wide atoms keep one site per step and round.

## 2026-11-29 (login01), later: the H20 sweep cost found, the replica ladder prepared

- **H20's slow sweep was a start-up cost.** `device_s_per_sweep` 1.011 (40 × 24 h) and 3.858 (256 × 24 h) came
  from runs of 300 and 200 sweeps; the per-call record (archive `opmix/seg_00001.h5`, `dt`) shows the first call
  at 210 s and 477 s and the others at 0.31 s and 1.48 s (the single program: first call 54–59 s, then 0.32–0.34
  in H17 and H18). Each compiled program pays a one-time first-execution cost on the GPU. On the CPU backend
  (20 families, 4 rows: 13.8 s per sweep in 1, 13.8 in 20 programs; 14.5 in 2 and 4) and on the A40 (7 families:
  0.075 s per sweep in 1, 3 and 7 programs) the split costs nothing per sweep. `opmix_device.jl` now reports the first call
  apart (`first_call_s`, `device_s_per_sweep_steady`, `sweep_launch_s_per_call_steady`, `sweep_first_call_s`); H20b
  (prepared) reruns the two lines longer. device.md §4.1.
- **Replica driver:** `replica_redraw!` computes the next redraw of the random sites on a host thread and the
  checkpoint waits only for what is not done (`redraw`, `redraw_wait` in the profile; the draws are those of the
  sequential redraw); the profile records `operation_programs` and `operation_launch`;
  `test_replica_groups.jl`: grouped steps bitwise = single program on arrays (13/13), compiled grouped operation
  programs = single (0.0); the compiled driver runs and the other tests of the handover of 2026-11-18 are in the devtest job.
- **Replica criterion** (E38): `scripts/replicas/criterion.jl` and `criterion_lib.jl` (carriers, coarse contrasts of the
  per-node capacities, lag, cost, the ladder), `test/test_replica_criterion.jl`; first reading of H14 in the ledger.
- **Campaigns prepared:** H20b, H21s (the gate: four rungs of the replica sampler, 200 steps each, plus SYNC=0), H21 (the
  ladder, created after the gate sets the counts and `--time`).
- **The replica driver at the four rungs on arrays** (login01, 2 chains × 4 replicas, 16 steps, families `gen0`, `soc`, no
  repair, scratch script): it runs at 40 × 24 h, 76 × 24 h, 40 × 6 h and 256 × 24 h (exit 0; 469, 681, 952, 1 712 s;
  never run at 76, 256 with every family or at 6 h before; H5 line 13 was 256 nodes with the fast families on the GPU).
  Host seconds per step (the parts the device does not do) at 40 × 24 / 76 × 24 / 40 × 6 / 256 × 24:
  weather on the host 0.185 / 0.190 / 0.226 / 0.246, download 0.019 / 0.018 / 0.037 / 0.079, host (checkpoint
  work) 0.174 / 0.194 / 0.235 / 0.332, residual rebuild 0.012 / 0.026 / 0.033 / 0.077, gate 0.08–0.10: the host side
  grows by 1.3–4× from 40 × 24 h to 256 × 24 h (about T N^0.5 or less) and is a fraction of a second per step
  at 8 replicas; with 32 replicas about 4 times that, 1–2 s at 256 nodes, against 15 s of device time. What scaled
  badly was the synchronous redraw of the random sites at every checkpoint (4.6 s per call at 40 × 24 h, 112 s at
  40 × 1 h in H15–H17): now overlapped. The host share of H5 (55–76 %) was with the fast families (0.06–0.3 s
  of device time per step).
- Open: submit H20b (optional, the numbers are known), H21s, read it, then create H21; the devtest job (commands in
  the report of this session); the host-side scaling of the replica driver (below, when measured).

## 2026-11-29 (login01): the operation sweep as several compiled programs

The 256-node every-family program did not compile (10 000 functions of one name per MLIR module).
Built: `device/src/groups.jl` (`sweep_groups`, `sweep_programs`/`SweepPrograms`, `run_group_g`,
`plan_groups`, `count_names`), the Config key `device_group_families` (-1 automatic), used by the
opmix script (`SWEEP_GROUP`), the replica driver and the Metropolis driver; `test_groups.jl` (arrays:
grouped = single program bitwise, compiled grouped = single compiled and = arrays to 1e-13); campaign
H20 prepared (the GPU smoke at 40 and 256 nodes, `campaigns/H20/`). Measured on the login node: at
40 nodes × 24 h the 60 families of `FAMILIES=all` trace 8 916 `+_broadcast_scalar` in one module
(150-280 per family for the storage, block and cell families, 40-110 for the plain ones), so the
70-family 256-node plan crosses 10 000; the count is additive over families. CPU-backend compile of
20 families: one program 203 s, 2 programs 164 s, 4 programs 154 s, 20 programs 176 s (the split does
not remove a large quadratic term at 20 families; the 60-70 family case is left to H20). Open:
submit H20; after it, read `sweep_program_compile_s` and `sweep_launch_s_per_call`, then settle
`NAME_BUDGET` (2 500) and remove the status note of the roadmap and device.md §4.1.

## Status (2026-11-28, login01): H15 and H17 read

**Jobs in flight** (gpupreempt, 12 h limit; a preempted gpupreempt job is cancelled, not requeued:
look for them and resume them by hand, hpc.md §5):
- H15 line 3 (40 × 6 h, every family), run id `H15-t40_6h-3312122_3`, resumed as **3655738_3** from
  sweep 25 180 of 30 000 (estimate 4–5 h with the timing phase);
- H15 line 5 (40 × 1 h), run id `H15-t40_1h-3312122_5`, resumed as **3655739_5** from sweep 7 746 of
  8 000: finished 2026-11-28 17:38 (8 000 sweeps; not collected yet);
- **H18** (E35: the Haar angle atoms at 40 × 24 h): finished and collected 2026-11-29; no effect
  on the export and gas gaps (campaigns.md row); arm A is the 40-node daily reference at HEAD.
- **H20**: finished and read 2026-11-29 (campaigns.md row): the grouped programs compile at 256
  nodes and cost nothing per sweep (0.306 s at 40 nodes, 1.48 s at 256); a first execution of
  50–95 s per program.
- **H21s** (the gate): passed at every rung, collected 2026-11-29 (campaigns.md row).
- **H21** (E38: the replica ladder, 1 500 + 3 000 steps, low and high capacity starts, every
  family): line 1 (40 × 24 h) finished 2026-11-29 10:26 (3.1 h, one sweep per step, the starts
  agree for every carrier); running: **3658849_2** (76 × 24 h, 1 d limit), **3658850_3**
  (256 × 24 h, 2 d), **3658851_4** (40 × 6 h, 1.5 d). In the long runs the step adaptation raised
  the sweeps per step (76 nodes: one chain at 6; 6 h: 2–3; 256 nodes slowing), so they step at
  20–35 s where the gate measured 3–10 s: the 76-node line is close to its limit (if it stops at
  the limit with a snapshot, resume it with a longer `--time` under its run id). Then
  `bash hpc/collect.sh H21` and `scripts/replicas/criterion.jl`.
- **H22** (E39: at 256 × 24 h, does the count of the local sparse exchanges hold the regional
  mode: 8 per step against N/4, 20 000 sweeps each, flow basis, the per-unit score table as the
  readout): **3658921_[1-2]**, 1 d limit, about 11 and 13 h; then `bash hpc/collect.sh H22` and
  the verdict rules of `campaigns/H22/campaign.toml`.
- **H23** (E40): the daily arms finished and are read (campaigns.md row): `:traj` closes the
  seasonal hydro and gas gaps at 40 × 24 h (12 → 0.55 and 4.9 → 0.84 sd in 20 000 sweeps) at +12 %
  per sweep, scores unchanged within tolerance; the 6 h line ran out of GPU memory at compile
  (K = 256). Next for the valley: the potentials per instant (memory), the block-instant hierarchy,
  the move in the replica drivers.
- **H24** (E41: `:traj` and `sparse_pack = 0.25` in the replica sampler at 76 × 24 h, `:traj` at
  40 × 6 h with K = 256 in the replica sampler and in the mixing instrument): created at 1f99dfa and
  submitted 2026-11-29 18:45: **3661063_[1-3]** (76 × 24 h arms, 30 h limit), **3661064_4**
  (replica 40 × 6 h, 30 h), **3661065_5** (opmix 40 × 6 h, 16 h). Baselines are H21 lines 2 and 4
  and H15 line 3. Then `bash hpc/collect.sh H24` and the verdict rules of
  `campaigns/H24/campaign.toml`. First thing to look at: whether line 4 and 5 get past the compile
  (the memory-lean form has not run on a GPU before).
- **State of the running lines, 2026-11-29 18:45**: H21 76 × 24 h at production step 1 420 of 3 000
  (11.4 h of 24), H21 40 × 6 h at 1 520 of 3 000 (of 36 h), H21 256 × 24 h at production step 80
  (it will stop at its 2 d limit near step 2 300: resume with a longer `--time` under
  `RUN_ID=H21-rep256_24h-3658850_3`); H22 arm 8 at sweep 18 600 of 20 000, arm N/4 at 13 500.
- **Device tests**: all compiled tests of the replica driver at 959a48e pass (jobs 3658784 and,
  after the repair of two tests, 3658944 on a GPU node with 256 GB): grouped = single program for
  the sweep and the driver, every family compiled = arrays, Float32, residual, rounds. The test
  worktrees are removed.
- **H19** (E37: the operation at 10, 100 and 1 000 times the temperature): finished and collected
  2026-11-29 (dddb8b9); result in the campaigns.md row: hot chains move along the valley (seasonal
  gas meets at 100×), a global exchange ladder needs 460–970 rungs at 40 × 24 h, so only tempering
  of a block remains as an option for the valley (the second goal, CLAUDE.md "What has to mix").
When they finish: `bash hpc/collect.sh H15`, the H15 row (P4, the 6 h and 1 h costs), then the
ladder over the main runs only (`campaigns/H15/runs/H15-*-3312122_[1-7]` and `…-3312123_*`; the
smoke runs of the same shapes pollute the fits).

**What the baseline says** (campaigns.md rows H15, H17; roadmap.md "Current focus"):
- The present families do not mix the slow coordinates at any size, 40 nodes daily included: after
  40 000 sweeps the two starts have not met in the seasonal classes of hydro, PHS, gas and export;
  the system-wide seasonal hydro and gas coefficients are 9 and 8 sd apart at the end, with an
  e-folding of the gap of the order of 6–8·10⁴ sweeps. No exponent in T or N can be fitted. The
  cost half advanced (0.68 → 0.34 s per daily sweep, 18.1 → 4.5 s hourly at 40 nodes); the mixing
  half is where the project stands or falls, and it fails at the smallest size.
- The tree aggregates pay at 40 nodes (H17) but the 70-family program does not compile at 256
  nodes: Reactant gives up after 10 000 functions of one name; compile is 26 minutes at 40 nodes.
- The fast-family lines of H15 failed on a list-file error and are dropped (decided by the session
  at the user's request "decide 4 yourself": the comparison needs resolved slow classes).

**Next, in this order** (proposed by the session, 2026-11-28; replaces steps 1–2 of the handover
below, whose steps 3–6 stand but move behind these):
1. **A move for the collective seasonal coordinate** (E36 phase 1 done, 2026-11-28: the space–time
   hierarchy of docs/st_hierarchy.md, built on arrays and predicted not to pass; phase 1b, §10: the
   two-slot exchanges are confined by their slots' physical slack, not by the closure rule, and the time
   exchanges have no drift with either rule; phase 1c, §11: at 40 nodes the per-unit capacity scores do
   not see the unmet seasonal mode, at 256 nodes the solar scores see the regional mode; E40 (docs/valley.md): an exact
   trajectory move for a storage unit moves the large reservoirs' seasonal contrast 50–270 GWh in 41 sweeps on arrays, against
   ≤ 7 GWh with `:slong`, decision on a device family and a GPU campaign pending; campaign H19
   (E37, prepared) measures the operation at 10, 100, 1 000 times the temperature for tempering; decision pending on the alternatives of its §9: lifted coarse lines, coarse proposals with fine re-equilibration, a
   merit-order follower rule, a run from LP-relaxed starts), designed and tested at 40 nodes daily: energy
   shifted between long windows (dyadic lengths to T/2) for a storage class's units in a tree cell
   together (the groups of `hier.jl`), with the discharge scaled inside each window so that zeros
   stay zeros (the window-energy chart of the handover's step 4), compensated by the dispatchable
   classes of the same cell. Pass/fail: the seasonal net and country classes of hydro and gas meet
   within a few thousand sweeps at 40 × 24 h (today: not in 40 000).
2. **The instrument's gaps**: the gap-decay estimate for unmet classes in `scale_lib.jl` (built
   2026-11-28: `summary_gaps.csv`, mixing_ladder.md §4), and a short pass/fail configuration of the
   driver for step 1 (4 000–10 000 daily sweeps, 20–60 min). Campaign H18 (prepared, not
   submitted): does giving the Haar angle atoms sites (`basis = "flow"`) change the verdict at 40
   nodes daily (E35)?
3. **Programs that compile at scale**: fewer traced broadcast functions per program (the 10 000
   limit, and the linear name lookup behind the 26-minute compile), before any 256-node run with
   the tree aggregates.
4. Then the host redraw fix, the spatial levels, and the "after" ladder (handover steps 3, 5, 6).

## Handover (2026-11-18, 23:15 CET, login01; the session was wound down at the user's request)

**Start here.** The focus is one question (the user, 2026-11-18; CLAUDE.md "Design rules";
roadmap.md "Current focus"): is there a hierarchy of moves whose sweep costs O(TN log TN) and that
mixes? Read roadmap.md "Current focus", then `docs/mixing_ladder.md` (the instrument) and
`docs/move_scaling.md` §6–§8 (what was built today and the open host profile). Implementation goes
to one Opus subagent at a time (CLAUDE.md, login-node rules); the main session plans, reviews,
submits jobs and keeps these documents. The clone is `/p/projects/coen/esm/ESM-Sampling` (a
session may start one directory above it).

**Repository.** `main` is 24 commits ahead of `origin/main` (pushed up to 4459967), tree clean,
nothing pushed (the user pushes). No subagent is running, no Julia process is left on login01, no
scheduled wake-up is set.

**Jobs in flight** (all gpupreempt; the note "requeued on preemption" that stood here was wrong: gpupreempt cancels, see the status above; nothing watches them):
- **H15**, the baseline of the present families at c2d6b8c (before today's kernel changes):
  `3312122_[1-14%7]` (`campaigns/H15/list.txt`: lines 1–7 every family at 40 nodes × 24, 12, 6, 3,
  1 h, 76 and 256 nodes daily; lines 8–14 the same with the fast families) and `3312123_[1-3]`
  (`list_lp.txt` lines 1–3: LP capacities at 24, 12, 6 h; lines 4–5 held). Submitted 15:55–16:25,
  5-day limit. Lines 1–7 and the three LP lines were running at 23:10 (7 h in); lines 8–14 wait
  behind the throttle. Expected: daily about 10 h, 12 h 22 h, 6 h 38 h, 3 h 56 h, 1 h 51 h, 76
  nodes about 22 h, 256 nodes about 28 h, the fast lines 1–3 h each (from the smoke's costs; about
  315 GPU-hours in all). Each ends with a per-family timing phase (34 min at daily, longer at
  hourly) before it writes its summary.
- **H17**, the cost check of the tree aggregates at f41e8c7: `3314375_[1-3]` (daily 4000 sweeps,
  hourly 300, 256 nodes daily 1000; 8 h limit), pending at 23:10.
- To look: `squeue -u $USER`; runs in `/p/tmp/hellmann/esm/runs/<id>/`, moved to
  `/p/projects/coen/esm/archive/<id>/` when finished; logs in `/p/tmp/hellmann/esm/logs/`. Per run:
  `summary_opmix.toml` (cost, guards, starts), `summary_scalars.csv`, `summary_scales.csv`
  (per field, time depth and space level: τ, unresolved, drifting, meeting sweep),
  `family_cost.csv`. Then `bash hpc/collect.sh H15` (and H17), the rows in campaigns.md, and
  `julia --project=. scripts/mixing/opmix_scales.jl ladder campaigns/H15/ladder campaigns/H15/runs/*`
  for the fits in T and N.

**What was done today** (commits in order; details in the documents named):
- H2c and H14 line 3 collected and recorded (c3c15f4, 22bf9c3, d1ea936); the decisions from them
  are below.
- **The mixing instrument** (E34; 7149b46 … c2d6b8c; `docs/mixing_ladder.md`):
  `device/scripts/opmix_device.jl` runs operation sweeps on the device at fixed (k, x) from two
  far-apart dispatch starts (opposite seasonal storage patterns, opposite regional redispatch
  carried by flows), records observables on dyadic time scales × the partition's Haar levels, and
  reports per scale τ_int, the lag-1 decorrelation, the meeting sweep of the starts, with
  "unresolved" and "drifting" flags. Every rung of a T ladder uses the historical year 2013 and
  the capacities of that year at the daily level (the set-up's own weather draw differed between
  resolutions by 3–36 % in the daily means, because each level set fits its own weather model).
  `plan_counts.jl` confirmed check C1 of move_scaling.md (gmax is 3, not 2).
- **First-exit region of the long-range storage moves** (55fac46, 90e87b5, b69b451;
  move_scaling.md §6, storage.md): `:slong`, `:slongL`, `:slevel`, `:sxlong`, `:sxlongn` hold
  their two end steps and hard bounds of the line; a site no longer grows with T. H16 on the H100
  (collected 6147d42): device time per sweep 0.68 → 0.39 s at 40 × 24 h and 18.1 → 6.2 s at
  40 × 1 h. The box guard holds 9–20 % of these sites at t = 0 and does not relax away (the box
  is soft; about 1 % of the instants sit outside it).
- **Aggregate storage blocks on the partition tree** (2041e8e, 5be0a67, f348935;
  move_scaling.md §7, storage.md): groups at every level of each storage class's tree, power-of-two
  size buckets (`:sblkg{L}u{U}`), a budget (`storage_group_budget = 2`: the aggregate set costs
  about twice the one-unit `:sblk` set at any N, before 4–5 times and growing); 30–40 aggregate
  families instead of 5, rounds per sweep 40 → 98 at 40 nodes daily. Tested on arrays and on the
  CPU backend; **not timed on a GPU: that is H17**. `device/src/hier.jl` holds the tree, bucket
  and thinning helpers, written to be reused for the cell templates and the angle atoms.
- **Host redraw profiled, fix not built** (6fe37d7; move_scaling.md §8;
  `device/scripts/redraw_profile.jl`): the redraw of the random sites between device calls costs
  15–30 µs and about 16 KB of allocation per redrawn site, linear in the O(TN) sites redrawn; at
  40 × 1 h it takes 112 s per call in the driver against 62 s for the ten sweeps it serves, so the
  hourly runs are host-limited. The long storage tables are only 1–4 % of it (my guess was wrong);
  the generic per-site table builders are the cost (`block_cols` 53 %, `spair`/cells 37 %). The
  plan build spends 73 % in `jump_cap`.

**Decisions taken from the evidence** (2026-11-18, the main session, at the user's request "take
the decisions that have evidence now"):
- The repair pass stays on in every production run. H14 line 3 (device, no repair): the chains
  meet, but the sweep budget saturates at 10 with D̃ = 11–20 (with the repair: 0.6 at one sweep) at
  6.5 times the cost; `replica_repair_rounds = 0` is a diagnostic setting (sampler.md §11.4).
- The starvation rule of the step adaptation is to be built, with a warning in the summary: the
  deadlock appeared in 1 of 6 chains without the repair and in none of 10 with it, but the chain it
  leaves is wrong without a sign. Small, in the shared host loop; behind the scaling work.
- Gas gets no step of its own. Its level falls as the dispatch is equilibrated better (H14: 161 GW
  with the fast families, 138 with every family, 130 at ten sweeps per step), so what remains is
  an operation-mixing bias (three points, a reading), the subject of the scaling work.
- The 256-node reference envelope is taken as complete for ε 5 and 10 % with H2b lines 5–6 and H2c
  (battery maxima 872 and 1743 GW); the rest waits for Gurobi. H11 at 256 nodes is unblocked but
  not scheduled: it needs a colder ensemble first and waits behind the scaling work.

**Next, in this order:**
1. **Read H15 as its lines finish** (daily first). What to look for: which scales are unresolved
   or have not met after 40 000 daily sweeps; the trend of the slowest resolved τ from 24 to 12 to
   6 h (prediction to test: seasonal storage contrasts ∝ (Δt)⁻², i.e. ×4 and ×16) and from 40 to 76
   to 256 nodes (prediction: long-wavelength spatial contrasts ∝ N); the finer rungs will mostly
   give lower bounds. Only 24 h and 12 h are likely to resolve the seasonal scales. Note that H15
   is pinned before the first-exit and tree-aggregate changes: it is the "before".
2. **Read H17**: per-family cost with the tree aggregates against H16 (40 nodes) and H15's
   256-node line; if the per-round floor eats the gain at small sizes, tune the budget or the
   shapes (move_scaling.md §7).
3. **Host redraw fix** (move_scaling.md §8 lists the steps: per-family fillers into preallocated
   tables for `block_cols`, `spair`, the cell tables; tables built in parallel after the sequential
   draws; the O(lines)-per-site loops of `sparse_source` and `sx_source` precomputed; then smaller
   uploads). Target: a few seconds per call at 40 × 1 h, the drawn sites bitwise as now.
4. **The hierarchy in time, part B** (ramps), designed from H15: a plain ramp stops at the same
   zero-discharge walls as the two-end plateau (storage.md, status note); a profile that scales the
   discharge inside a window (a coordinate line of the chart (window energy, shape), Jacobian
   E^(n−1) per window) keeps zeros at zero. Also block lengths to T/2 and the first-exit trick for
   the plateau profile of long `:sblk` blocks. If the box guard's 9–20 % shows up as a mixing
   deficit of the small long-duration units: the region with up to K exits (Redesign A′).
5. **The hierarchy in space** from the N ladder: intermediate tree levels for the cell templates
   and the Haar angle atoms (reuse `hier.jl`), the local sparse families at O(N) sites per step.
6. Then an "after" ladder at the new commit (the T rungs 24 and 6 h cost about 50 GPU-hours with
   every family) and the verdict of roadmap.md "Current focus", item 4.

**Things a successor should know:**
- A campaign pins its code, and `hpc/jobs/gpu_array.sbatch` reads the list file from the pinned
  worktree: sweep counts cannot be changed after `new_campaign.sh` without a new campaign id.
- `ESM_DEVICE_WORKLOAD=fast,all bash hpc/new_campaign.sh` precompiles for 38 minutes on the login
  node (the one sustained IO burst of the day; the user asked about the session's IO and network
  load on the login node). H16 and H17 were created without the workload (about 10 minutes); the
  run then compiles for 11 minutes instead of 7.
- The XLA CPU backend uses about 8 cores despite `-t 4`: pin Julia with `taskset` to 4 CPUs and
  set `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false` (the subagents did).
- login01's load reached about 1000 from other users during the day and a Julia session was
  killed, probably for memory; the hourly plan needs 13 GB to build.
- `ESM_CACHE_DIR` in the environment overrides `cfg.cache_dir`; `hpc/env.sh` derives the Julia
  depot from `ESM_PROJ`. A Julia started without `hpc/env.sh` precompiled about 11 packages into
  `~/.julia/compiled/v1.11` today (harmless, deletable).
- Unversioned leftovers under `results/`: `opmix_cache` (the local 2013 LP and weather models of
  the first subagent's checks), the `new_campaign_H1[5-7].log` files.
- `test_replica_driver.jl`, `test_residual.jl`, `test_mock.jl`, `test_rounds.jl` and the Float32
  build were not re-run after the guard counter became (C, nf, 3); `test_replica_compiled.jl` was
  not run with `FAMILIES=all` after the tree aggregates. A CPU-node or GPU job for the device
  suite is due before the next production run.
- `performance.md` still carries the H5 timings of the five old `sblkg` lengths; device.md §6 and
  performance.md do not yet describe the host cost per device call (§8 of the note does).

## Handover (2026-11-06, evening: device port merged, campaigns running)

**Repository.** `device-port` (36f5990) is merged into `main` on the cluster clone, not pushed
(the user pushes; `main` was 15 commits ahead of `origin/main` before the merge). The merged
`device/` is the code the device tests and the compile pass ran on (the merge changes nothing
there against the branch), and the branch changed no CPU code (`src/`, `test/`, `scripts/`,
`configs/`, Manifests), so H0b's suite (32ec77c) covers the CPU side. The worktree
`/p/projects/coen/esm/devtest/device-port` (branch `device-port`) can go once the merge is pushed.

**Device.** Tested on login03, since the CPU nodes lack `libcuda.so.1` (Reactant's CUDA build;
`hpc/jobs/devtest.sbatch` therefore works only on a node with the driver): the array tests and
the compile pass pass (`test_reactant_fams` A, B and `test_replica_compiled` with every family,
`test_residual`, `test_langevin_dev`); round-off differences are reported, not chased (CLAUDE.md).
The replica driver ran on login03's A40 (`compile_split.jl`). The device smoke on an H100 (H0c)
and H5 (13 lines, the H100 timings: performance.md §7) are done.

**Campaigns** ([campaigns.md](campaigns.md)): H0b, H10, H0c, H5 and H4 done (H4: the battery
does not mix, the step adaptation is the cause; open to-do); H2 and H2b running. **Cost accounting** works: H0b's `cost.csv` agrees with sacct.

**Compile caching** (roadmap §5): step 1 done (E30: a run's start is mostly Julia compilation);
step 2 built: the extension `ESMDeviceWorkload` (9fbb382; `ESM_DEVICE_WORKLOAD=fast,all,f32
bash hpc/new_campaign.sh H5`), the A40 start 108 s instead of 501 s.

**Exploratory (not to be merged now):** fused kernels (Fable, branch
`worktree-agent-ac0e7bbc4dd332da8`, 85d3067, 861bfe6, 3ef7f94; `docs/fused_kernel_exploration.md`
there): the `tpot` global-part kernel and a one-thread-per-site `soc` kernel match the package's
draws (FP64 to round-off; `soc` bitwise on arrays). Laptop GPU: FP64 no gain; Float32 `tpot`
1.2× at 400 sites, 0.96× at 2000; the `soc` kernel 74 % fewer ops, 5× less temporary memory,
half the compile time, same speed. Open: cluster timings, the Float32 `soc` GPU kernel (type
instability), and for the package's Float32 build: the XLA Float32 `tpot` draw at 400 sites
departs from its own array form at 42 of 400 sites, not at 2000.

**The other machine.** Worktrees of finished agents under `.claude/worktrees/` (all merged) can
be removed after a look at their untracked `results/`, also `.claude/worktrees/gpu-timing`; the
pre-fix model builds are in `data/processed/backup/pre_windfix/`.

**Open decisions with the user:** none. Decided 2026-11-05: z0 blocks on by default; the bias
to the archive as soon as possible; CO₂ at the cap's dual on both sides; weather first PyPSA's
2013 series, later several PyPSA-Eur years. 2026-11-06: the learned bias retired; round-off is
not a defect; CPU jobs in `standby`, GPU jobs in `gpupreempt`, never the QOS `priority`; up to
100 standby jobs (CLAUDE.md).

## Open to-dos
- **Scaling, the focus** (roadmap.md "Current focus"; the status at the top lists the next steps in
  order): a move for the collective seasonal coordinate, tested at 40 nodes daily; a short
  pass/fail run of the instrument (the gap-decay estimate is built); H18 to submit and read (E35); programs that compile at 256 nodes with the
  tree aggregates (Reactant's 10 000-name limit); the host redraw fix (move_scaling.md §8); the
  spatial levels for cells and angle atoms and sparse counts ∝ N; the "after" ladder and the
  verdict. H15 lines 3 and 5 to collect when they finish. The note's checks C2–C5 (`tpot` at T = 365 against 730, `tdir` with a flow
  basis, scatter contention, N alone) concern constants and come after. Each family document still
  has to state its cost per sweep (adding_a_move.md §5); storage.md does for the families changed
  on 2026-11-18.
- **The trajectory move beyond daily steps** (E40, E41; docs/valley.md §3): submit and read H24 (main session); after H24 and its
  6 h lines, decide how much the hierarchy of block instants is needed and whether `:traj` becomes a default (and what it
  supersedes: `:slong`/`:slongL`, the one-unit blocks for units with a follower). Units without a follower at their node have no site.
- **Device suite after the guard and aggregate changes**: the tests not re-run on 2026-11-18
  (handover above) as a job before the next production run.
- **H11 at 256 nodes** (H11/H11c done at 40 nodes, campaigns.md; unblocked, not scheduled): the
  samples sit 21–33 % above our C*, inside PyPSA's 5 and 10 % envelopes but spanning only 2–17 % of
  them; the next questions are a colder ensemble for the tighter budgets, and the 256-node version
  on esm256 against the envelopes of H2b lines 5–6 and H2c. Known model differences to report: the
  sampler's floor is soft (box penalty γk = 10), PyPSA's is hard (samples are priced at their
  clamped capacities); PyPSA sizes a battery's store freely, ours has 6 h per MW (validation.md
  §2.7), so PyPSA's battery maximum bounds ours only loosely.
- **Waiting for Gurobi** (the user, same day): H2b's failed lines (ε 1 % OOM at 64 GB, ε 2 % at its
  5-day limit, ε 5 % onwind and offwind max `unknown`, both 6 h optima OOM at 64 GB) and H2's
  unsolved large LPs (40 × 1 h single years, the 22-year stack at 40 × 24 h, the 10-year stack at
  40 × 6 h, the 5-year stack at 256 × 24 h, 256 × 6 h; HiGHS's IPM `OTHER_ERROR`, then IPX at the
  240000 s limit). No HiGHS-specific work and no rerun until Gurobi is available.
- **Replica sampler, gas lags its dispatch** (H13 `full`, H14): the levels meet from both starts,
  but the gas probe gap stays positive and the gas level depends on how well the dispatch is
  equilibrated (decision above: no gas step; it is an operation-mixing bias). After the scaling
  work: H4 at 256 nodes and H11 with the `full` rule; the noise ceiling of the step (E32, not
  built). On the CPU the battery's drift ratio is −6 to −9.
- **The adaptation's starvation rule** (sampler.md §11.4; decided 2026-11-18, to be built): one
  more sweep per step when no probe was possible for `probe_every × probe_avg` warmup steps, and
  a warning in the summary when a warmup ends with fewer probes than one adaptation needs (the
  host loop, shared by the device driver).
- **Storage states far outside their box that the local moves do not leave** (E32,
  `results/e32_replica_lag/h4_penalty.jl`): H4's stuck replica (daily low, replica 6, penalty
  1.0e12 €) carries 9.7e11 € on the PHS unit at node 38 (830 MW; SoC fraction −1.3e4 … 8.2e4 on 4
  days) and 2.8e10 € on the 1.6 MW battery at the same node (SoC fraction −3.8e5 … 2.1e5 on 204
  days); 120 sweeps do not move it. Likely a following map that divides by a small capacity (the
  share-preserving follow: y = σP/κ) and no collective move for batteries (no `slevel`). The
  ordinary in-flight penalty of every replica (1.5e10 €) is run-of-river and nuclear above
  capacity (utilization up to 3.3) and small H₂ stores (6–19 MW, SoC fraction ±20–30): the
  following map's injection, which the repair pass now removes. To do: find where node 38's
  states left the box, and a guard in the following map for units near κmin.

- **Compile caching** (user, 2026-11-06; roadmap §5): (1) the split, done (E30): ≈ 430 s of a
  run's 8.5-min start is Julia compilation, ≈ 32 s MLIR + XLA; one small shape serves the
  others. (2) A workload package works (E31: A40 start 110 s instead of 501 s; 554 s of
  precompilation and 498 MB per worktree; no program execution in the workload, a Reactant
  0.2.304 bug); built as the extension `ESMDeviceWorkload` (9fbb382, device.md §7), on with
  `ESM_DEVICE_WORKLOAD` in `prepare_env.sh`; H5 is to be created with
  `ESM_DEVICE_WORKLOAD=fast,all,f32` (the `all` and `f32` precompile times not yet measured).
  Open: the steps' host code (~40 s) stays out of the image (Reactant's precompile execute path is
  broken; unreported upstream, still on main 2026-11-06; reproduction and verified fix in
  `/p/projects/coen/esm/devtest/ReactantPrecompileRepro`; reporting it is the user's call). Dropped: the GPU kernel cache (≤ 10 s per run, not worth it; user, 2026-11-06). No
  Reactant version (0.2.304 to main) caches whole executables.

**Sampler design (decided direction, not yet built):**
- Replica–Langevin sampler in `src/replicas.jl` (`sampler = "replicas"`, sampler.md §11,
  ensemble.md §4), with deterministic tests (`test/test_replicas.jl`, `:wproc` in
  `test_moves.jl`). Next: campaign H4 on the cluster (prepared: low/high starts, 40 nodes daily
  M = 8 and 4, 6-hourly M = 8; to be submitted on the rebuilt `model.h5` with the
  wind-calibration fix, after which the prototype's carrier results, offwind in particular, are
  rechecked); from its results the burst size and gate defaults, then 256 nodes
  daily and the comparison with H2. Open: gas overbuilt in the prototype (a gas step of its own or
  a Rao–Blackwellised score), the size of the gate's weather dependence, seasonal storage after a
  burst. Archive the bias code as soon as possible (user, 2026-11-05; not waiting for H4: ĝ, ĥ,
  tables, lift, refits, trust region, post-correction, level-0 warmup, `device/src/bias_dev.jl`) and `kscale`/`kpeak`/`kop` as moves of the α = 0
  density, and make `sampler = "replicas"` the default.
- An explicit, controllable tilt of the weather toward expensive years (stress tests): built in
  `src/replicas.jl` as replica weights exp(λΦ) in the capacity drift (`tilt_lambda`, Φ the
  standardised annual mean residual load); to decide: the functional Φ, and whether M = 8
  replicas give usable weights (self-normalised, ESS); campaign H9.
- Rao-Blackwellized capacity scores (averages over the exact line conditionals) to cut the
  per-sweep score noise.
- Seasonal storage at fixed (k, x) after the long-range moves and the storage pairs (ledger
  E21, E27): per-unit hydro and PHS shapes relax about twice as fast with `sxpair`/`sxlong`
  (equal CPU, chain 4), but the large hydro units and opex still drift over 3000 sweeps; the
  walls are now the reservoirs' zero discharge at the end steps. Next: campaign H10 (prepared,
  self-contained; after D1: stage 1 LP, stage 2 the six runs, docs/campaigns.md); a direction
  whose power change is spread over several steps where the reservoir discharges (selection
  must not depend on v). The device has `slong`/`slevel`, the storage pairs and `soc_qadj`
  (device.md §7).

**Decisions taken:**
- CO₂ in the sampler–PyPSA comparison (user, 2026-11-05): PyPSA solves with the build's cap;
  both sides then run at a fixed price equal to the cap's dual (`co2_price`; the device takes
  it from the host's energy model, so no device feature is needed; `co2_cap` tuning stays
  CPU-only). To do: the comparison configs at the dual instead of 150 €/t, once H2b's cap
  run has its dual (`co2_price_eur_per_t` in its summary).
- Weather in the comparison (user, 2026-11-05): first one year, PyPSA's own 2013 series
  (`model256_pypsa.h5`), the sampler at fixed weather against the MGA envelopes; later several
  PyPSA-Eur weather years (one network per year from ERA5 cutouts, our weather model fitted to
  their imported series; validation.md §2.4) as a data-preparation campaign of its own.
  Ledger rows H11 (one year, fixed weather) and H12 (several years, with the new data step D5).
- z0 block moves stay on by default (`fine_weather_blocks = 1`), also for `chains40` and
  `complete40` (user, 2026-11-05).
- The learned bias goes to the archive as soon as possible, unless there is a very concrete
  reason to keep a part of it (user, 2026-11-05); it no longer waits for H4. No campaign
  config uses it (H4, H5: `use_bias = false`). Do it after the device branch is merged (it
  touches `device/src/kmove.jl`, `driver.jl`, `bias_dev.jl`).
- Reactant stays at 0.2.304 for now (user, 2026-11-05; 0.2.305 of 2026-11-03 has fixes near our trace issues: vararg rewrite in `call_with_reactant`, mixed-type `ifelse`, LLVM leaks in compilation). Binaries that Julia packages install normally (JLL artifacts) are allowed (CLAUDE.md).
- `families = :all` includes every device family, the newer ones too (user, 2026-11-05).
- CPU hours are part of every campaign's results, to compare LP baselines and sampler (user, 2026-11-05).
- PyPSA is upstream (user, 2026-11-04): the PyPSA reference is PyPSA's own `optimize`/`optimize_mga`
  on the network we import from (H2b); PyPSA's time series are imported into a model file so
  that H2 and H2b share the weather; our Julia MGA is held as a secondary check. Built: H2b on
  `optimize_mga`, `model256_pypsa.h5` (D4), the H2 lines on it; to run on the cluster.
- LP against the sampler (user, 2026-11-04): the LP prices curtailment as the sampler does
  (renewables at A·k, excess dumped; storage balance an equality, no free spill; cycling
  disposal reported as the remaining gap, ~0.02 %); comparison runs with losses, soft limits and
  link losses off until the LP has them; CO₂ treatment and a common weather source decided
  when the H2b comparison is set up (validation.md §2.7).
- CPU move kernels frozen as the reference, retired after H5, the device exactness suite and the CPU-node question (user, 2026-11-04; roadmap.md §5).
- The learned bias is retired as part of the target (user, 2026-11-04): work proceeds on the
  replica–Langevin structure. A learned weather-response term may return only as an optional
  control variate for the between-year variance of the Langevin drift (no effect on the
  target; to be measured once the replica sampler is in `src/`).
- `storage_long` stays, on by default (user, 2026-11-04); merged. The `soc_qadj` correction
  changes `tsoc` and the storage plateaus, so the device comparisons of the share-preserving
  `:tsoc`/`:sblk` fail until the device adds it.

**Decisions waiting for the user:** none open.

**Device port:**
- Plan (user, 2026-11-04): implement all missing families on plain arrays against the CPU
  (`slong`/`slevel`, storage pairs, Haar angle atoms and `tcut`/`acut`, local re-routing
  templates, block aggregates, `adshape`; not the learned `kpeak`, weather moves, fused kernels,
  multi-GPU), then one Reactant compile pass (CPU backend) over all device code (passed on
  login03, 2026-11-06), then a review of the existing and new Reactant code by a Fable agent
  (device_review.md); GPU timings from H5 on the cluster (done, performance.md §7).
  The precompile workload stays only if it is a clean win. (Of the port agent's 6.2 h, 3.3 h were
  waits on background compile and timing scripts; few compiles broke.)
- Fine-level weather moves: not needed any more (the weather moves on the host by a
  prior-reversible pCN process); marked "not planned" in device.md and moves/README.md.
- All device families are built (storage pairs last); open from the review: the slope-jump cap
  is set from the initial state and later sites exceed it (M3; e.g. `:slong` 1858 against 1833;
  guard counters per family and a 1.5 × + 16 margin are in; in H5 no guard fired in 9 000
  row-sweeps at 40 nodes daily with every family). The
  compiled ≠ arrays divergence of the all-family program is fixed (sign tests ignore round-off,
  device.md §3).
- Next device restructuring steps (ledger E28): the slot-point sort of the slope-jump form (a
  payload sort per balance slot, now one of the larger kernels), the per-column evaluation at the
  slot points (columns × slot points), the dense form of the plain families (unchanged).
- Whether Float32 (`ESMDevice.F32`) is usable: to be tested empirically (user). Its speed on the
  H100 (H5): 1.6× per sweep with every family, a replica step at 16 × 8 0.56 s against 0.81 s.
  Since 1ea2358 it uploads Float32 throughout (also the replica driver), compiles its
  contractions at HIGHEST precision and rebuilds the residual at every host checkpoint; its drift
  is about 1e-2 MW per sweep (`device/residual_drift`, `replicas/<c>/residual_drift`).
- Replica device runs with `families = :all` (the device probe now measures the device kernel,
  so FAMILIES_FAST adapts η_w to a weaker kernel); the operation program with all 35 families
  compiles in 689 s on the CPU backend (`test_replica_compiled`, login03), the fast families'
  in 158 s. The probe slot costs 1/M of the batch (H5: the probe 6–10 ms per step); `SYNC=0`
  was not in H5 and is not measured.
- Hand-written fused kernels: a planned option in device.md §7; not started.
- Device form of the replica sampler: the CPU reference is `src/replicas.jl` (weather process
  with explicit noise, `langevin_update`, `follow_capacities!`; architecture.md §2); it replaces
  the Metropolis capacity pass and the planned `kop` port and per-carrier scales.

**HPC (PIK cluster, [system/hpc.md](system/hpc.md); campaigns H0–H9 in the ledger):**
- `cache_dir` key or `ESM_CACHE_DIR`: one shared, content-addressed cache with atomic writes
  (now per run directory).
- Checkpoint and resume with SIGTERM handling in `run_chains` and `run_device`: both built.
- `hpc/` scripts built (env, prepare, campaigns, run wrapper, collection into git, job
  templates, H0 checks; wrapper mechanics tested locally); cluster values filled in (user
  hellmann, project directory coen, Slurm account icone, julia/1.12.2, CUDA 13 → Reactant 13.1, ERA5 at
  /p/projects/climate_data_central/reanalysis/ERA5, clone at /p/projects/coen/esm/ESM-Sampling).
  Model files built on the cluster (`hpc/prepare_data.sh`, `hpc/jobs/data.sbatch`), no manual
  copy. H0 and H0b done (the SIGTERM and snapshot-resume tests pass on a compute node); data
  rebuilt (D1, D2, D4); H10 done; H2, H2b, H4 running (campaigns.md).
- Device driver checkpoint (after the device agent's work).

**Data:**
- The POWER model files carry the old wind calibration (scale 4, deep in cut-out, at 9 of 19
  offwind nodes of `model.h5`, 49 of 64 of `model256.h5`; [system/data_sources.md](system/data_sources.md)
  §2). Fixed in `prepare_data.py` (`smallest_root`, shared with the ERA5 build); a fixed
  build of `model.h5` changes exactly the 10 affected columns; the fixed builds of all three
  files (in the session scratchpad) have no scale at 4, every wind series rising with its wind
  speed, and every generator within 0.005 of its target (`model256.h5` offwind mean 0.436,
  ERA5 0.418). Rebuilt locally (2026-11-05) and on the cluster (D1, D2, D4, 2026-11-06); not
  yet `model256_era5.h5` (`era5.sbatch` before H7). To do: recheck the physical conclusions of
  the experiments (the ledger's note), in particular offwind in E22–E25 (H4 reruns them).

**Tests and validation:**
- Move-consistency suite `test/test_moves.jl` built and merged (2026-11-04); it replaces
  `test_exact.jl` as the gate (CLAUDE.md, testing.md, adding_a_move.md). No new statistical tests until the
  performance work is much further (user, 2026-11-04).
- The event walk of requirement-tracking moves places kinks about 1e-7 of the segment off (up
  to ~1e-5 nats between walk points on weather moves; `test_moves.jl` reports it as broken);
  an iterated secant made other lines worse. Needs a root placement that is exact where a
  quantity bends at its own root.
- `test_moves.jl` is order-dependent: the families run in sequence on one shared state, and
  entries placed before others changed their outcome (with the storage pairs early, `kopC`'s
  `lo` check missed by 2.1e-12 against an absolute 1e-12, and `wz0`'s sweep accepted no move).
  The storage pairs now run last; better: a fresh copy of the setup state per family, and
  relative tolerances.
- Exactness tests do not detect small invariance violations (missed the `kpeak` width and the
  storage walk bug): longer reference runs (ledger P6).
- Sweeps to equilibrium against network size and resolution; 256-node ERA5 run (ledger P7, P8).

**Housekeeping:**
- `CLAUDE.md` still says many `Config` defaults are legacy values; check and update.
- `docs/reactant_design.md` mentions archived notes by bare file name in its text.
- Worktrees to remove when done: `.claude/worktrees/gpu-timing` (GPU timing copy), and the
  locked worktrees of finished agents whose branches are merged (review 72e12c2, storage
  09790f6; their outputs are copied to `results/review/` and `results/smix/`; storage pairs
  a2ce14d, whose raw runs are in its `results/sxmix/`).
- Julia MCP sessions of agents restart at nice 0 with 16 threads unless every call passes the
  nice wrapper as `julia_cmd`; a CLAUDE.md note or a wrapper default would prevent it.

## Log

### 2026-11-28, night (H19 prepared: the operation at higher temperature, E37, by the implementation subagent)

- **Prepared** (the commit of this entry): `campaigns/H19/` (three configs, copies of H18's
  `t40_24h_haar.toml` with `beta_v` = 4e-6, 4e-7, 4e-8; `list.txt`, every family, 10 000 sweeps, no
  FAMTIME; `campaign.toml` with the question, the readout and the verdict rules); rows H19 and E37.
  The Config key `beta_v` reaches `plan` as P.βv (the consts k.β of every line potential) and the
  capacity scores; the log line "fixed β_v" prints it.
- **Checked on arrays**: the device model, both starts' states (op 6.4689042793e11 and 6.3064467981e11
  EUR), the observables and the plan of all 60 families (families, schedules, tables, slope-jump caps)
  equal to H18 arm A's bit for bit except k.β. Heated with the fast families at 4e-8, then two sweeps
  of every family: no root or cap guard, finite potentials, but the box guard of the first-exit
  long-storage families holds 77–96 % of their sites (the storage instants leave their boxes: long
  units 61 % of the instants at 1 000×, 28 % at 100×, 2 % at 10×; hydro 1.2 %, 0, 0). Exact, so no
  setting is needed, and none exists; it is recorded as a limit of the hot lines (campaign.toml).
- **Smoke** (arrays, line 3's keys, 3 sweeps): through to every summary, exit 0; box-guard rates as
  above; 240 s per sweep on arrays.
- To run: `bash hpc/new_campaign.sh H19`, `sbatch --time=05:00:00 --array=1-3 hpc/jobs/gpu_array.sbatch H19 campaigns/H19/list.txt`.

### 2026-11-28, night (E36 phase 1c: do the capacity scores see the unmet coordinates?, by the implementation subagent)

- **Built** (the commit of this entry): `device/scripts/score_gap.jl` (arrays only): from an H15 snapshot,
  sweeps of `FAMILIES_FAST`, the capacity score and capex force of every investable unit per sweep,
  per unit the between-start against the within-start differences with SEs (τ per chain), in drift units
  r D/f (r = β_k/β_v); per-field summaries (z², projections on the country contrasts); the slow classes
  before and after. Runs: 40 × 24 h (sweep 40 000) 100 sweeps in 761 s; 256 × 24 h (sweep 20 000)
  20 sweeps in 853 s; rows in `results/score_gap/` (ignored by git).
- **Result** (docs/st_hierarchy.md §11): the fast sweeps leave the unmet classes in place (seasonal hydro
  0.02–0.4 % of its gap). At 40 nodes no unit's score differs between the starts (0 beyond 3 SE in every
  field, mean z² ≈ 1 between and within, median SE 0.02–0.08 of the capex force, gas 0.26; carrier sums
  ≤ 0.004 from H15's record): the seasonal valley is invisible to the capacity step at this precision.
  At 256 nodes the solar scores carry the unmet regional mode: ±0.067 ± 0.009 per unit across the first
  country contrast (z 7.5; within-start projections zero), onwind 0.020 (2.4 SE), H₂ −0.017 (−2.3 SE).
  Proposed criterion: the relaxation of the per-unit scores and their coarse contrasts from far-apart
  starts and after capacity/weather changes.
- **Tests**: none (diagnostic script, no kernel code). The H15 snapshots read with the current code
  (unchanged layout since c2d6b8c; scalars match the runs' summaries).

### 2026-11-28, late evening (E36 phase 1b: closure rule or support, by the implementation subagent)

- **Built** (the commit of this entry): `device/scripts/exchange_predict.jl`, diagnostics on arrays only
  (no kernel code): per site and side the wall chord (first 1-nat rise of the wall terms, or the hard
  bound, interpolated between the slope-jump points) against the cost half-width (5 nats of the running
  cost terms alone); the UNIT rule as `:slongL` with β = ηout for the node's gas unit and 0 otherwise;
  space sites for `:xpair`; energy, null and one-sided shares, draw/gap, drift.
- **Result** (H17 state, docs/st_hierarchy.md §10): `slong`'s 112–163 MWh per draw are its wall chord
  (zero release 37–55 %, a follower at its bound 34–44 %, shed 11–20 %); the running cost alone would
  allow 3–15 GWh. UNIT rule in time: 146–778 MWh, at the slots' ceiling computed from the state (hydro
  release slack median 0.43–0.61 GWh per side at every separation 2–182 days); no drift with either rule
  (median 10⁻⁶–3·10⁻⁵ of the gap per draw). Space gas–gas (`:xpair`, cost-neutral): 9–10 GWh per draw,
  draw/gap ≈ 1, drift 0.3 of the gap per draw, but it keeps the system's daily gas output. Gas–nuclear:
  186 MWh, thermal (1/(β_v Δc) = 230 MWh), 80 % one-sided. Step 3 (direct sweeps) not run: step 2 is
  negative for the time direction. The phase-1 verdict stands; the drift, not the step size, is the
  criterion (the simplex analogy, §10.3).
- **Tests**: none new (no kernel code changed); the script was run end to end on login01 (4 threads,
  about 20 s per instance after the session's start-up).

### 2026-11-28, evening (E36 phase 1: the space–time hierarchy, by the implementation subagent)

- **Built** (c7578ae, test fixes in the commit after it): `device/src/stx.jl`, one kernel for sites = a cell of the partition tree × a
  window of the year's bisection at every pair of levels, kinds as data (:S storage tent in a cell, :F
  dispatch exchanged between the children of a cell with the flows on a tabulated grounded-Laplacian
  profile, :SF storage exported to the other child, :X the slack exchange), followers in two charts
  (outputs, headroom) with hard bounds, eight roots; families `:stxs{K}`, `:stxf{K}`, `:stxx{K}` per padded
  slot count; not scheduled anywhere. Shared code: an infinite hard bound is no point of either sampler
  form and its side keeps the ray's improperness test (`bounded_mass`; the first-exit families are
  unchanged); `device/test/exact_lib.jl` (the exactness checks moved out of `test_sblkg.jl`, with checks
  on a line's region and a bounded inverse-CDF check); `device/test/test_stx.jl`;
  `device/scripts/stx_predict.jl`; `docs/st_hierarchy.md`.
- **Verdict of the predictor** (H17 state, 40 × 24 h): every kind at every level pair moves 0.1–1 GWh of
  hydro per draw (`slong` 0.13, `sblkg` 0.06–0.6), median draw/gap ≈ 10⁻³, no drift; estimate ≈ 10⁴
  sweeps for the seasonal hydro gap: the construction does not pass the acceptance test, and phase 2 is
  not recommended in this form (st_hierarchy.md §0, §9). Cause: single exact line draws over many
  wall-bounded slots move about one slot's slack (nearest wall for additive splits, Jacobian and
  follower cost for charts).
- **Tests run** (login01, 4 threads): `test_stx.jl` at 40 × 6 h (`setup40`): rounds and exactness of
  every family, kind and chart pass (7 254 checks), geometry 133/133 after correcting three of the
  test's own claims (φ holds on grounded parts only, :SF cancellation likewise, a level's cells nest);
  `test_sblkg.jl` `SETUPS=b24 PARTS=exact DEVICE_REACTANT=0` 2 346/2 346 with the moved checks. Not run:
  the compiled form, the other parts of test_sblkg.jl, test_firstexit.jl (touched code: `bounded_mass`,
  only with infinite bounds).

### 2026-11-28 (H15 and H17 collected and read; preempted lines resumed; preemption documented)

- Queue empty since 2026-11-20. H15: 8 main lines finished; lines 3 and 5 had been cancelled by
  preemption on 2026-11-19 and 2026-11-20 with snapshots and never came back (`gpupreempt` has
  preempt mode `cancel`; only `standby` requeues); lines 8–14 failed in 15 s on
  `REDRAW_EVERY = 10 must be a multiple of A_EVERY = 4`. H17: lines 1–2 finished, line 3 (256
  nodes) failed at compile.
- Collected: H15 84632ae (18 archived runs), H17 4f04b9b. Resumed under their run ids (the user:
  "resume the runs"): 3655738_3 and 3655739_5.
- Documents corrected for the preemption behaviour: hpc.md §1, §5, §7, `hpc/RUNBOOK.md`, the
  headers of `gpu.sbatch` and `gpu_array.sbatch`, the handover of 2026-11-18.
- Read: campaigns.md rows H15 and H17, E34, roadmap.md "Current focus", mixing_ladder.md §7–§8.
  The gap figures of the H15 row come from a one-off script over the tier-B records in the archive
  (per coefficient the starts' block means in ten blocks; not committed: step 2 of the status puts
  the estimate into `scale_lib.jl`).
- H17 line 3: `__lookup_unique_name_in_module` of Reactant 0.2.304 tries a name and its 10 000
  numbered variants and then errors; the run's module held 10 002 `+_broadcast_scalar` functions.
- The fast-family lines are not repeated (the session's decision, asked for by the user).
- Implementation subagent (2845ec7, and the commit of this entry): the gap-decay readout of the
  instrument (status step 2, first half) and campaign H18 prepared (E35).
  - `scale_lib.jl` `gap_blocks`, `gap_summary`, `write_gaps` → `summary_gaps.csv` (written by
    `analyze_run`; `opmix_scales.jl gaps <run dir> <out dir>` from the tier-B record alone, 13 s
    for H15's daily record in the root project): per tier-B coefficient the starts' gap against
    the within-start spread in 10 blocks and the e-folding of the gap (fit over blocks 2–10, NaN at
    noise level or without a decay at two standard errors); per class over its unmet coefficients,
    pooled per field and space kind over the seasonal classes, per scalar (mixing_ladder.md §4,
    data.md §7). On H15's 40 × 24 h record it reproduces the one-off figures of this entry
    (stored_hydro net 3.9, 18.4, 11.6, 9.3, 9.4 in blocks 1, 3, 5, 8, 10, gap ratio 0.63; gen_gas
    net 3.1, 11.8, 7.8, 6.9, 7.7, 0.54); e-foldings 1.0·10⁵ (hydro net), 6.3·10⁴ (gas net), 3.8·10⁴
    sweeps (export, country), all beyond the run; gas at country levels "not met" by the meeting
    rule but within the spread in the long blocks.
  - H18 (`campaigns/H18/`): H15's daily line twice, `basis = "haar"` (control) and `basis = "flow"`
    (the Haar angle atoms `:tcut` 461 and `:tcutw` 213 moves per chain and sweep get sites; they
    had none in H15 and H17). Checked on arrays: the device model, the four chains' states with both
    starts, the observables, the proxy classes and the groups are equal between the arms; besides
    the two families only the random site draws after them in plan order differ (as with another
    site seed). Verdict rules in `campaign.toml`. Smoke on arrays of both arms through the
    summaries (arm B stopped by the stop file and resumed); `test_opmix.jl` A, A2, B, C pass.
  - mixing_ladder.md §1, §5 corrected: `:tcut*` take their atoms from the flow basis's transport
    modes, not from the host adaptation (`host_sources`).

### 2026-11-16 (collected H2, H2b, H11, H11c, H13, H14; H14 line 3 resumed)

- `hpc/GUIDANCE.md` committed and pushed (d578786; the push carried the 74 earlier commits).
- Collected (`hpc/collect.sh`): H11 95a575d, H11c f307a69, H13 1a85f02, H14 549f17f, H2 a702d2e,
  H2b d3b7cca; results in the campaigns.md rows. In short: H11c, the sampler's samples lie inside
  PyPSA's 5/10 % envelopes but 21–33 % above C*; H13, `full` brings every carrier together from
  both starts, neither lever alone does; H14, the device chains meet at 1 sweep per step, gas lags;
  H2, every single-year optimum solved, the large LPs time out in IPX; H2b, half the MGA lines
  failed for memory or time, the battery constraint changes only the battery maximum (H11b against
  H11c).
- H14 line 3 (`norep`) had stopped at its 1-day limit with a snapshot (step 3070/4500); resumed
  with a 2-day limit and its run id, 3274916_3 (the user: "Give H14 a longer time window").
- `scripts/pypsa_baseline.py`: `senses=` (only the minima or maxima of the MGA); campaign H2c, the
  battery maxima H2b lacks at 256 × 24 h (ε 5, 10 %), smoke-tested on 14 snapshots (both optimal,
  bounded), pinned at 1f8cc56, submitted 3275282_1. H2/H2b's other failures left for Gurobi.

### 2026-11-07 (device: ground truth, the repair pass, H14)

- **Decision** (the user: "We need to be able to run on device. Get the device up and running.
  Record a new decision: Device/array form is now the ground truth implementation."): the device
  code on plain arrays defines the sampler's kernels, the compiled form must equal it, the CPU
  kernels are frozen and no longer the reference. Recorded in CLAUDE.md (testing rules, intro;
  the copy in `/p/projects/coen/esm/CLAUDE.md`, outside git, synced), roadmap.md §5, device.md
  (intro), testing.md (intro, §1, §6), sampler.md §11.4.
- **The repair pass on the device** (device.md §6.2): `replica_device_repair!` in
  `device/src/replica_run.jl`, `replica_repair_rounds` sweeps of the plan's fast families
  (`repair_families`) on every row, after the Langevin step with the following and after a
  weather upload, as its own compiled program (`rp`, "repair" in the profile). It is the
  definition now; the CPU's targeted form (`repair_dispatch!`, only the time steps whose cost
  rose) is not ported (E6: almost every day is selected at 40 nodes anyway). Test:
  `device/test/test_replica_driver.jl` testset E (the CPU comparisons run with
  `replica_repair_rounds = 0`): capacities untouched, the cost the following injected lowered
  (summed over the replica rows: +1.9e11 € → −4.7e11, +7.1e10 → −1.0e11, +2.8e11 → +8.0e10 at
  steps 2–4); the whole file 48/48 (15.9 min, 4 threads). `test_replica_compiled.jl`
  (ESM_DEVICE_COMPILE=1, CPU backend) 23/23: the six programs = arrays (operation 1.8e-11, Langevin
  4.9e-12), the short compiled run with the repair pass (compile 25 s).
- **A40 smoke** (login03, `campaigns/H14/rep40.toml` cut to 2 chains × 4 replicas, 20 + 20
  steps, fast families, GPU): compiled in 7 min (operation 164 s, score 52 s, Langevin 52 s,
  rebuild 33 s, repair 29 s, weather 11 s), then 0.93 s per step, of it the repair pass 0.72 s
  (8 fast sweeps; the A40's FP64 is slow), the operation sweep 0.14 s; sweeps per step stayed 1
  (D̃ 0.8 and 1.9), r drift ≤ 1.4e-10 MW, no guard fired.
- **H14 submitted** (campaigns/H14: every family with and without the repair pass, the fast
  families with it; 4 chains × 8 replicas, 1500 + 3000 steps): `new_campaign.sh H14` at ca69023
  with the workload `fast,all` (38 min), array 2959725 (gpupreempt, 1 day).
- **MGA against MCMC sooner** (user: "PyPSA MGA at coarser resolution?"; "Don't do anything on
  Gurobi. Proceed with the rest"): H11 moves to 40 nodes, on PyPSA-Eur's own network at 40
  clusters of the same 10 countries (esm40), where PyPSA's LP is about 1/6 of esm256's and the
  sampler is the configuration of H13/H14. D5 (`prepare_data.sh pypsa40`: the esm40 build, then
  `model40_pypsa.h5` with the network's own 2013 series). A one-minute standby job (2959715)
  showed the compute nodes reach neither token.gurobi.com nor PyPI (the login nodes do).
- **D5 done** (2959729, 13 min): esm40 (40 buses of the 10 countries, 79 lines, 4 DC links) and
  `model40_pypsa.h5` (series equal the network's to 3e-8).
- **Fixed historical weather** (`weather_year`; 844864b): `historical_weather_state` (z0 and the
  detail innovations of the weather model's training data of the year, through the new inverse
  `w_from_details`; regimes of the largest responsibilities); every replica at that year, no
  weather steps (the schedule off). The replica records add `knodes` (the shared capacities per
  node, the input of a fixed-capacity LP). `test_replicas.jl` 471/471 (the inverse to 1e-9, the
  LP's weather of the year, no moves, knodes = ktot).
- **`pypsa_baseline.py` co2 = "dual"**: the cap optimum, its dual as a price, the optimum and the
  MGA at that price (the matching of 2026-11-05 in one job). Local smoke on esm40 (14 days): all
  solves optimal in 3 s (the cap does not bind on 14 days).
- **Found and fixed (fbb51da): the capex stiffness with brownfield.** On model40_pypsa.h5 the CPU
  smoke ran onwind, offwind and gas at η = ε = 0.02 (~15 % per step): many nodes sit on their
  brownfield floor, where β_k∂K carries the box penalty cap(1 ± γk) (γk = 10), of either sign by
  round-off, so Γ came out negative (onwind −13, gas −6.5 at the low start). Interior nodes now
  lie strictly inside the box (more than 1 MW above the floor); without interior nodes Γ uses the
  box-free force. After the fix Γ = 8–28 for the renewables and gas, the steps 1e-3–2.5e-3.
- **`scripts/h11_compare.jl`** (stage 2 of H11): eval (C(k) of thinned production records by our
  LP at the samples' clamped capacities: below a floor the LP's new vintage is infeasible, and the
  sampler's physical capacity is the clamped one) and report (δ = C(k)/C* − 1; per PyPSA MGA line
  and carrier the samples within the same absolute budget εT/C* against PyPSA's min and max; per
  variant). Checked locally on a 6-step CPU smoke run at 50 €/t: our LP on model40_pypsa.h5
  150 s (C* 2.95e10 €/a), fixed-k LPs 40 s each, the report.
- **A40 smoke of H11's device config** (fixed40_fast at 50 €/t, 2 × 2 replicas, 20 + 20 steps):
  compiled in 7 min, 0.6 s per step (repair 0.68 s of it), no weather cost, r drift ≤ 1e-10 MW, no
  guard fired, knodes written per host checkpoint.
- **H11b submitted** (844864b, 2959774, 9 lines, standby): line 1 done in 22 min (the cap optimum
  11 min, its dual p* = 43.44977 €/t; the optimum at p*: total 2.077e11 €/a, onwind 122 GW, solar
  443 GW, offwind and gas at their existing floors 25.7 and 82.2 GW, no battery, no H₂; 3.8e5
  variables, 2.2 GB). p* is in H11's configurations.
- **H2 `list_large` line 6** (`lp40_6h`, stacked 2009–2013) optimal in 18.1 h on 40 threads (solve
  65 062 s, estimate ~14 h; 4.8e6 variables, 5.5e6 constraints, 19 GB): 1.032e11 €/a (capex
  8.19e10, mean opex 2.14e10).
- **E33 done** (Fable subagent, at the user's request; ~22 min, reading and one short Julia call):
  `docs/move_scaling.md`. Strictly outside the scaling rule only CPU forms; on the device
  `:sblkg` (groups padded to the largest country) and `:slong`/`:slevel`/`:sxlong` (O(T) per
  site) satisfy the letter but dominate a full-Europe hourly sweep; H5's `tdir` rows timed null
  directions, its 256-daily factors carry the odd-T third class; `tpot`'s per-move growth is
  unexplained. The mixing side: two-end storage moves are bounded by the end-step headroom, so
  seasonal storage relaxes ~600× slower at hourly (ramps of m steps recover it); the device lacks
  the spatial levels between country and node. Checked by the main session: `tclasses`,
  `block_umax`, the H5 caps (tdir 16, tpot 141 → 151). The deviation note (moves/README.md),
  performance.md §7 and roadmap.md §6 corrected and extended.
- **H11 preview** (the interim samples of the fast run, 2960077: 400 records, 31 min per eval line;
  `h11_compare.jl` mode=report run locally on the finished and partial H11b lines): the samples'
  excess δ = C(k)/C* − 1 is 0.22–0.31 (median 0.26), i.e. about 3.7 % of PyPSA's total T: none lie
  within PyPSA's 1 % or 2 % budgets (7 % and 14 % of ours), all within 5 % and 10 %; there **no
  sample lies outside PyPSA's envelope** for onwind, solar, offwind, gas (cap and dual lines) and H₂
  (cap 10 %); the samples span 10–16 % of the envelope's width at 5 % (the envelope's extremes put the
  whole budget into one carrier; typical samples spread it over 217 capacity coordinates). The
  temperature sets the excess (n_k/β_k ≈ 5e9 €/a ≈ 18 % of C*); tighter budgets need a colder
  ensemble.
- **PyPSA's battery maximum is unbounded in pypsa_baseline.py** (H11b cap line at 10 %: `battery max`
  infeasible_or_unbounded with HiPO and IPX after 25 min): our group `battery` is the discharger
  link, which carries no capital cost in PyPSA-Eur; PyPSA-Eur ties charger and discharger capacities
  by a constraint of its own solve script, which plain `n.optimize` lacks. H2b's lines will meet the
  same. To do: add the charger–discharger ratio constraint (or group the battery by its charger or
  store) before H11b/H2b are rerun; until then the battery has no maximum in the reference.
- **Design rule** (the user: "record the rule that the moves we built should be Linear or at most
  log linear in TxN"; after the H100 extrapolation to hourly and full Europe, which put the
  every-family set at weeks per run at 256 nodes hourly): CLAUDE.md "Design rules", the scaling
  rule with its deviation note in moves/README.md, adding_a_move.md §5, performance.md §5,
  roadmap.md §6 (the parent copy of CLAUDE.md synced).
- **H14 line 2 done** (fast families, repair on; H100, 31 min for 4500 steps of 4 chains × 8
  replicas, 0.35 s per step: repair 0.25 s, operation 0.06 s; compile 23 s with the workload):
  production means (GW), chains low/high/low/high: onwind 285/286/277/290, solar 538/555/554/547,
  offwind 77/78/83/75, gas 162/163/159/163, **battery 31.8/33.5/34.0/31.4** (H4: 10 against 29),
  H₂ 4.4/4.5/4.3/4.6. Probe gaps |gap| < 0.03 for the renewables, 0.06–0.10 battery and H₂, gas
  0.74–0.99 (SE 0.05–0.08; its ε shrank to 0.002–0.007), D̃ 0.55–0.63, one sweep per step
  throughout, no guard fired, residual drift ≤ 1e-9 MW. Lines 1 and 3 (every family, with and
  without the repair pass) still running.
- **H11 first results**: our LP at p* in 2.5 min: C* = 2.931e10 €/a; against PyPSA's optimum at
  p*: onwind 127 / 122 GW, solar 380 / 443 GW (as H2's 256-node check, 322 / 369), offwind and gas
  at their floors on both sides, no battery or H₂. PyPSA's ε is relative to its total 2.08e11 €/a
  (incl. the sunk fleet): 1 % of it is 7.1 % of our C*. The fast sampler run (40 min on an H100):
  production means (GW, low/high/low/high) onwind 150/162/148/161 (the starts still apart by
  ~3 sd), solar 421/404/436/422, offwind 28.9, gas 102–104, battery 23.0–23.8, H₂ 3.1–3.3; probe
  gaps |gap| ≤ 0.08, D̃ 0.13–0.18. The every-family run compiled in 13 min (operation 670 s
  without the workload) and needs ~6 h.
- **H11 submitted** (`new_campaign.sh H11` at 5e1bbcf, no precompile workload): our LP 2959941
  (standby), the sampler on the device 2959942 (2 lines, gpupreempt, both started at once), the
  evaluation 2959943 (8 lines, after both) and the report 2959944 (after the evaluation and
  H11b).
- **(Evening; resumed after the session was interrupted.) H11 interim report** 2960078 done (as the
  preview above); its eval directories' `samples_*.csv` renamed `interim_samples_*.csv`
  (H11-compare40-2960077_*, scratch only), so that the final report does not count the fast run
  twice. **H11b done** (all 9 lines, 22 min to 3.7 h): every battery maximum
  infeasible_or_unbounded, and the offwind maximum at 2 % `unknown` on both CO₂ settings (HiGHS's
  interior point at relative P-D error 1.6e-5; IPX without presolve worse, 0.58).
- **Battery constraint in `pypsa_baseline.py`**: PyPSA-Eur's `add_battery_constraints` (charger
  power = 0.98 × discharger power, paired by battery bus) in the optimum and in every MGA model
  (`optimize_mga` has no `extra_functionality`, so the script runs its steps: the cost model, the
  constraint, PyPSA's budget, the alternative objective); a third solver attempt, the interior point
  with crossover. Local smoke on esm40 (30 days): 40 constraint rows of two terms each, every solve
  optimal, the battery maximum at 5 % 7.6e5 MW (the budget over the charger's 11.9 k€/MW/a: PyPSA
  sizes the store freely, ours is 6 h per MW at 60.6 k€/MW/a; validation.md §2.7); the crossover
  attempt optimal with the same offwind maximum. **H11c submitted** (12e66da: lines 1–9 2961481,
  standby; line 10, H11's report against it, 2961482 after them and H11's evaluation 2959943).
- **H13 line 3 (`norep`, low start) done** (5.2 h): its step adaptation never ran. ε stayed at 0.02
  for every field, one sweep per step, a single production probe; the chain ran away to an
  overbuilt state (production means onwind 368, solar 891, gas 226 GW; at the end 411/932/244)
  with opex 4.5e11 ± 4.7e11 €/a, shed 1.0e7 MWh, D̃ 11.6, R̂ 2.09. The other H13 lines sit at about
  260/560/150 GW with opex ~3e10. Cause: a probe needs a replica active (relaxed after its weather
  burst) for `probe_win` steps; without the repair pass at one sweep per step the replicas
  rarely stay active that long (active 0–1 of 8), so no probes, no adaptation, the sweeps per step
  never rise: a bootstrap deadlock. With no active replica the drift weights fall back to all
  replicas, unrelaxed ones included (`uniform_weights`), whose following-map injection pushes
  the capacities up. `norep` from the high start (line 4) and H14's device `norep` line did adapt
  (7–8 sweeps per step by step 900), so the deadlock depends on the start. The default (`full`,
  with the repair pass) is not affected.

### 2026-11-06 (cluster, login03: model files rebuilt, campaigns submitted, device tests)

- **Model files rebuilt** with the wind-calibration fix: D1 2939801 (`small`, 2 min), D2 2939802
  (`pypsa256`, 3 min; snakemake had nothing to do), D4 2939813 (`pypsa256ts`, 6 s; its series
  check max |diff| 3e-8). Every carrier: 0 nodes miss their window target. Not rebuilt:
  `model256_era5.h5` (4 Nov, before the fix, which `prepare_era5.py` shares): `era5.sbatch`
  before H7.
- **Campaigns submitted** at f86d673 (worktrees by `new_campaign.sh`; the data was finished, so
  no data dependencies): H0b 2940010 (the gate); H10 stage 1 2940011, stage 2 2940014 (after
  stage 1 and H0b); H4 2940013 (after H0b); H2 `list_small` 2940012, `list_medium` 2940015,
  `list_large` 2940016; H2b `list` 2940008, `list_6h` 2940009. Left out: the H0b GPU smoke on
  `main` (its device code is pre-merge; the device smoke follows on `device-port`).
- **Cluster facts corrected** (hpc.md §1 and §3, RUNBOOK §3, `env.sh`, `prepare_env.sh`):
  `sacctmgr` limits per user: `io` 2 submitted jobs (pending ones count, so D4 went in after D1),
  `priority` 10 running jobs and 64 cores, `gpushort` 2 jobs. `login03` has an NVIDIA A40
  (46 GB, driver 580).
- **`new_campaign.sh` bug (to fix):** a prepared `campaign.toml` with a placeholder
  `commit = ""` (H10) stops it from adding the cluster fields (its test is `^commit = `); H10's
  filled in by hand. Fix: test for a non-empty commit, replace the placeholder.
- **Device tests** of `device-port` (e3936b2; worktree `/p/projects/coen/esm/devtest/device-port`,
  67de232 in `…/devtest/pre-67de232`): array jobs 2940045 (`comp` F, H, I, M, N, O) and 2940046
  (`test_replica_driver`, `test_mock`, `test_jump`, `test_redraw`); case G on login03 (4 threads,
  nice 19): `comp:G` and `dissect_tdir.jl` (CASE=G, LOOP=1, SKIP1=1) on the branch, `comp:G` at
  67de232. Results: pending. Two steps of the branch's handover fail as written:
  `hpc/jobs/devtest.sbatch` exists only on the branch (call `$D/hpc/jobs/devtest.sbatch`), and
  67de232 has no `run_devtests.sh` (run `test_comp.jl` directly).
- CLAUDE.md: rules for the PIK login nodes (cores by load, no subagents).
- **Device tests cannot run on the CPU compute nodes:** Reactant's CUDA build
  (`libReactantExtra.so`) needs `libcuda.so.1`, which the CPU nodes lack, also with `module
  load cuda` (it has only the toolkit's `stubs/libcuda.so`). Every spec of jobs 2940045, 2940046
  (and 2940286, 2940287 with the module) failed at `using Reactant` in ~20 s; cancelled. The
  device tests run on login03 instead (it has the driver's `libcuda` and the A40; for GPU work
  `module load cuda`), 4 threads each at nice 19. `hpc/jobs/devtest.sbatch` on `device-port`
  thus works only on a node with the driver (and still asks for the `priority` QOS: to fix on
  the branch).
- **First failures, fixed in 394a3b4:** H0b 2940010 failed one check of 468 in `test_local.jl`
  (slong full vs incremental cost: −1.05e-6 € at Δ = 0 against an absolute 1e-6; round-off of
  the full sum, opex ~2e10 €/a): the floor now scales with the operating cost (1e-14 op), here
  and in the same check of the cross-node moves. H10 stage 1 2940011 solved the LP and failed
  writing `summary_lp.toml` (`levels` as tuples): written as arrays. H4 2940013 and H10 stage 2
  2940014 (dependency never satisfied) cancelled. H0b, H4, H10 re-pinned to 394a3b4 (their
  worktrees checked out there and prepared again; nothing had run); resubmitted, all standby:
  H0b 2940407, H10 stage 1 2940408, H4 2940409, H10 stage 2 2940410. H2 and H2b stay at
  f86d673 (`lp_baseline.jl` writes the level as an array).
- **Queues** (user rule): CPU jobs only in the QOS `standby` (allowed only in the partition
  `priority`), never the QOS `priority` (CLAUDE.md; `h0_cpu.sbatch`, `analysis.sbatch` moved,
  162758d); up to 100 standby jobs at a time (array tasks count each): the H2 `list_medium`
  throttle raised from 10 to 46.
- **H0b again** (2940407 at 394a3b4) failed in `test_bias.jl` (no fine weather coordinate with a
  bias change > 1e-3 on the rebuilt files). All later files run here on login03, each caught:
  also `test_wblock.jl` (the same search, z0 blocks with the bias) and `test_lp_baseline.jl:55`;
  the rest pass (`test_kop`, `test_kbox`, `test_moves`, `test_replicas`, `test_model`,
  `test_convergence`, `test_hpc` with SIGTERM and snapshot-resume). H4 2940409 and H10 stage 2
  2940410 cancelled again.
- **The learned bias is retired** (user, 2026-11-06: nothing is to wait for it): `use_bias`
  defaults to `false` (`src/run.jl`), `complete40.toml` off; `test_bias.jl` out of the suite;
  `test_wblock.jl` without the bias (α = 0 only, the bias-correction quadrature removed);
  `config.md`, `testing.md` (also the device bias tests: not gates). No campaign used it. The code
  goes to the archive after the device merge (to-do below), which no longer blocks anything.
- **`test_lp_baseline.jl:55`:** with the same year twice the LP is degenerate and shifts the dual
  between the two copies (0.42 % each, in opposite directions); their average equals the
  single-year dual to 7.6e-8: the test compares the average (rtol 1e-5). The full suite then
  passes here (exit 0).
- **H0b passed** (2940788 at 32ec77c, 7.4 min): the gate is open; H4 2940790 and H10 stage 2
  2940791 started (H10 stage 1 2940789 again from the cache, 65 s). `collect.sh H0b` (5fbaac3): the
  first `cost.csv`; run wall, allocated core-hours, CPU hours and energy agree with sacct; the
  stages cover 39 of 108 s (the rest is Julia start-up, outside every stage).
- **H10 done** (2940791 at 32ec77c, collected 2c13c60): storage pairs halve opex τ from the LP
  start (τ × s/sweep 13.6 s E21, 8.1 s `sx` 8/0.1, 8.9 s `sx` 16/0.2) but leave the slow seasonal
  units alone (hydro CH, FR, AT, CZ, PHS CH: Q1−Q3 τ ≈ 520–616 sweeps for every kernel, at the
  limit of 5000-sweep runs); from the heuristic start opex drifts for all kernels. Single runs.
- **Device array tests of `device-port` pass** (login03, 4 threads, nice 19): `test_comp` F, H, I
  (needs > 24 GB: 64 GB cap, `ROOT_CHUNK=25`), M, N, O, G; `test_replica_driver`, `test_mock`,
  `test_jump`, `test_redraw`. Case G (also at 67de232, bitwise the same numbers, so not from the
  branch's work) and H were round-off, diagnosed by probes: every round compiled alone equals
  the arrays from the same input (≤ 8e-13); over the rounds one ill-conditioned draw parts the
  chains (G: a `tdir0` site with t ≈ −1202 moved by 0.5 after a 4e-11 state difference; H: one
  `xpair` root-guard flip in 1200 sites). User rule (CLAUDE.md, f3032fe): round-off is not a
  defect. `test_comp.jl` now gates on the rounds from the same input (guard flips admitted while
  rare) and reports where the chain parts; `test_replica_driver` ω limit 1e-8 (1.4e-9 at step 2);
  `devtest.sbatch` standby (d7ffc1b on the local `device-port` branch in
  `/p/projects/coen/esm/devtest/device-port`, not pushed). Compile pass with every family started
  on login03 (two streams, 64 GB caps).
- **Compile pass, stream A passed:** `test_reactant_fams` A and B with every family (1351 s,
  1794 s); every family's compiled round equals the arrays to ≤ 5.3e-13.
- **Compile caching step 1 done** (roadmap §5): `device/scripts/compile_split.jl` (on the device
  branch, with a device.md note) splits every compile of a short replica-driver run into
  tracing, MLIR and XLA, two runs in one process. `rep40_c4_m8`: A40 run 1 507 s (tracing 270 s,
  host 180 s, MLIR 20 s, XLA 17 s), run 2 57 s (tracing 2.5 s, host 17 s, MLIR 22 s, XLA 9.5 s);
  CPU backend compiles 297 s then 29 s; `c1_m4` after `c4_m8` traced in 5 s. So ≈ 430 s of a
  run's start is Julia compilation that package-image workloads could hold; ≈ 32 s of MLIR +
  XLA stays. The A40 run added the A40's entries to the shared autotune cache (306 → 797).
- **Compile pass, stream B:** `test_residual` (compiled) and `test_langevin_dev` pass;
  `test_replica_compiled` with every family (4838 s) passed 11 of 12: the operation program
  chains all 35 families and its round-off grows along the chain (5.6e-12 after `gen0`, 1.5e-9
  after `tpot` at 1 of 87600 residual entries, 2.05e-9 at the end; guard counts equal after
  every family), against a 1e-9 limit; every family alone from the same input is ≤ 5.3e-13
  (stream A). The chain now gets 1e-8 (36f5990 on the branch, not rerun); sa 1.8e-14, lg 8e-12,
  wu 1.1e-12, pc 0, rebuild 9.1e-13. The compile pass is done.
- **`device-port` merged into `main`** (local, not pushed); conflicts only in the worklog and the
  H4/H5 rows of campaigns.md. Next: the CPU suite and the device smoke at the merge commit (a
  small campaign, CPU in standby, the GPU smoke in `gpupreempt`), then the push (user) and H5.
- **H0c** (the device smoke at the merge, d21ea96): the RUNBOOK's smoke ran
  `hpc/configs/device_smoke.toml`, which says `device_backend = "cpu"` (nothing overrides it), in
  `gpushort`: it would have tested the CPU backend on a GPU node; H0c runs it on the GPU backend
  through `gpu_array.sbatch` in `gpupreempt`, fast families and every family. The CPU suite is
  not repeated (the branch changed no CPU code). Line 1 through `run.sh` on login03's A40
  (`H0c-local-a40`): finished in 524 s. **H0c passed** (2946434 on an H100, collected 437d2a0):
  fast families 7 min (operation compile 141 s, 0.013 s per sweep, 865 MiB); every family 22 min
  (operation compile 670 s, 0.66 s per sweep, host 1.5 s per step against 0.13 s, 5.9 GB). The
  cost table no longer asks sacct for a local run's job id (`cost_table.jl`).
- **H5 submitted** (2947323 at 0640ca5, gpupreempt, `--array=1-13%4`, 12 h each): created with
  `ESM_DEVICE_WORKLOAD=fast,all,f32` (the extension's precompile 3146 s, image 1.3 GB, `using
  ESMDevice` 10.5 s in its worktree). **H4** lines 1 and 2 (40 nodes daily, M = 8, low and high
  start) finished (5.1 h, 5.3 h): every carrier within about one or two within-run sd of the other
  start except battery (10.3 GW against 29.1 GW, sd 0.3–0.7: not mixed in 4500 steps);
  preliminary, H4 is collected when its six lines are done.
- **H5 lines 1–4** (`profile_families.jl` in script mode) failed in 9 s: `run.sh` ran every script
  with `--project=.`, where ESMDevice is not; fixed (78438a7: scripts under `device/` run in the
  device project), checked locally (one family on the A40, 5 min). Lines 5–13 finished at
  0640ca5 (replica runs 2–5 min each with the workload image; line 13, every family, 31 min:
  operation compile 434 s against 670 s in H0c without the image, 3.4 s per step at 36 rows).
  H5's worktree re-pinned to 78438a7 (no device code changed: the workload image stayed valid,
  `prepare_env` 18 s) and lines 1–4 resubmitted: 2947653.
- **H2b line 3** (MGA ε 1 % at 24 h, CO₂ cap) killed for memory after 7.3 h, still in its first IPM
  solve (31.9 of 32 GB; HiGHS had tightened its LU pivot tolerance). The cap LP is far harder than
  the estimate (6 h, 10 GB per solve): line 2 (CO₂ price) finished in 6.7 h at 6.7 GB, the other
  cap lines (1, 4, 5, 6) were at 18–28 GB after 7.3 h. Line 3 resubmitted with 64 GB and 7 days
  (2947905; the partition caps 5.3 GB per core, so Slurm gave it 12 cores); the running cap lines
  are left to run and resubmitted the same way if they fail. 6 h lines at 24–25 of 64 GB.
  Line 5 (MGA ε 5 %) the same after 8.1 h (31.9 GB): again with 64 GB and 7 days, 2948051.
- **H2 `list_large` to standby:** its pending tasks 5–10 (2940016, submitted on QOS medium before
  the standby rule) moved to `--partition=priority --qos=standby`, requeue on, 4 days kept, the
  throttle raised from 4 to 10 (all started); tasks 1–4 and H2b `list_6h` (2940009) were already
  running on medium and stay there. 14 standby tasks in all.
- **H5 line 2** (Float32 family profile, 40 × 6 h) finished at 01ab56c in 70 min, every family
  profiled; line 4 (256 × 24 h) the same in 72 min.
- **H5 collected** (f359b9c, 21 run records with the failed attempts, `cost.csv`): every family per
  sweep on the H100, FP64 → Float32, 40 × 6 h 1.89 → 1.18 s, 256 × daily 3.18 → 1.93 s; `slong` and
  the `sblkg` levels dominate; the laptop's run set 26× faster; replica steps 0.08–0.85 s with the
  fast families, the host side 55–76 % of a step; every family 3.97 s per step; no guard fired.
  performance.md §7 (two new paragraphs), campaigns.md (H5 done).
- **H4 line 6** (40 × 6 h, high start) finished in 12.0 h (2.6 GB); line 5 running.
- **H2b line 1** (PyPSA optimum 24 h, CO₂ cap) optimal in 13.0 h on the 32 GB allocation (peak
  24.5 GB; 1.8e6 variables): total cost 2.07e11 €/a, CO₂ dual 49 €/t, no shedding. The cap LP
  takes twice the 6 h of the estimate, the price LP (line 2) 6.7 h.
- **H4 done** (line 5 in 15.1 h; collected): the low and high starts agree within their spread
  in onwind, solar, offwind, gas and H2 at daily resolution, not in the battery (10 against 29 GW
  with M = 8, 9 against 26 with M = 4); at 6 h (1 600 production steps) onwind and solar are apart
  too and the high chain's battery still rises. Cause found in the run logs (ηw every 225 steps):
  the probe gap of battery and gas does not shrink with the step, `adapt_step!` drives both to
  `langevin_eta_min` within ~700 steps and the battery freezes. campaigns.md (H4 done),
  sampler.md §11.4 (deviation note). Cost: 2.3 s per daily step with M = 4, 4.1 s with M = 8,
  18–23 s per 6-hourly step, 8 cores.
- **E32: the H4 step adaptation diagnosed** (user request: a Fable subagent on the theory, the
  main session running cheap experiments in parallel; the user allowed the subagent on login03
  for this task). Per-probe records of H4; from the daily-low end snapshot: long probes, and
  instrumented replica steps (weather frozen, capacities frozen, only renewables, renewables
  frozen, 3 and 5 sweeps per step), all on 4 threads, niced, 9–11 min each. Result in
  experiments.md E32, the analysis and proposal in `docs/replica_adaptation.md`, data and scripts
  in `results/e32_replica_lag/` (cluster clone); sampler.md §11.4's deviation note now states the
  mechanism. The subagent edited nothing in the repository and ran two Julia calls under a minute.
- **The fix built** (user: "Proposed fix sounds good, proceed in any order you like"):
  `src/replicas.jl`: the repair pass (`repair_dispatch!`, after `follow_capacities!` and after the
  weather steps; `local_sweep!` got a time-step subset, `step_costs` the per-step cache cost), the
  steps in units of the capex stiffness (`capex_stiffness`, η = ε/Γ, the clip in noise sd),
  last-sweep scores, `adapt_step!` rewritten (Γ re-estimated, the guard with SE and stall rule,
  the sweeps per step from D̃), `lag_probe` with D̃ and the tail settledness, the records, summary
  and snapshot (`restore_set`; older snapshots resume with ε = ηΓ); config keys `langevin_eps*`,
  `langevin_clip_sd`, `langevin_stall_max`, `replica_inner_max`, `replica_d_hi/lo`,
  `replica_repair_*` (the `langevin_eta*` keys removed; no configuration used them),
  `replica_probe_avg` 6. Device: the per-unit clip, last-sweep scores, the largest sweeps per step
  of the chains with their row-sweeps recorded, D̃/settledness/Γ in the device probe; no repair pass.
  E6 (the repair pass prototyped from the H4 snapshot) in experiments.md E32. Tests:
  `test_replicas.jl` 461/461 (new checks for all of it), `test_moves.jl` 883 pass (the 1 known
  broken), `device/test/test_replica_driver.jl` 41/41 (the probe-length bookkeeping read the sweeps
  per step after the probe's own adaptation: fixed; one utilization of −836.6 differed by 2.5e-11
  relative: the comparison is now relative to max(1, |value|)), `test_replica_compiled.jl`
  (ESM_DEVICE_COMPILE=1, CPU backend): the six programs = arrays (Langevin step 2.7e-10). The H13
  smoke test (`full`, 4 replicas, 36 steps): sweeps per step rose to 2, D̃ 1.45, in-flight
  shedding 2.5e5 MWh (H4: 1.8e6), battery η 0.018 (H4: 2e-5), ~14 s per step on 4 threads.
- **H13 submitted:** `new_campaign.sh H13` at 897cc99; array 2957470 (6 lines, standby, 4 days, 8 cores).
- **H2 `list_large` line 10** (`lp256_pypsa_6h`, 2013, our LP on the network's own series) optimal
  in 7.2 h on 40 threads (solve 26 040 s; 6.2e6 variables, 7.3e6 constraints; peak 45 GB of 192):
  objective 3.57e10 €/a (capex 1.44e10, opex 2.13e10), no shedding. The comparison with PyPSA's
  6 h optimum waits for H2b `list_6h`.
- **Reactant precompile-execute bug: minimal reproduction** (user request) in
  `/p/projects/coen/esm/devtest/ReactantPrecompileRepro` (not in git): a package whose workload
  compiles `x .+ 1` and calls it fails to precompile with the `unsafe_convert` error; the same calls
  outside precompilation work. Cause, more than the double wrap: the precompile branch's `ccall` of
  `XLAExecuteSharded` passes the inputs and donation flags in two `RefValue`s, the device pointer by
  reference and output `Ref`s of the wrong pointer type. `fix.diff` (explicit `unsafe_convert`s,
  `device` as is) checked on a patched copy of Reactant 0.2.304 (`fix_check/`): the workload executes,
  the image loads in a fresh process and the compiled call is right. Not filed upstream (the user's
  call); the patched copy's image (111 MB in the depot's `compiled/v1.12/Reactant/`, `p9PzF_BhXdX`)
  can be deleted.
- **H5 lines 2 and 4** (the Float32 profiles) failed again at 78438a7 after 35–43 s:
  `ML.reroute!` got a `Vector{Float32}` from the Float32 build (`zeros(sys.N)` in `sparse.jl`'s
  `:xpair` sites and `tdir.jl`'s `tline_dir`; the source map makes untyped `zeros` Float32).
  Fixed (608fb77: `HostFloat` arrays, `ftconv` back; identity in the Float64 build). Every family
  in the Float32 build had never run (the compile pass was Float64). Locally the Float32 setup ran
  15 min on 4 threads without the error (it does not reach the profile in that time); H5's worktree
  re-pinned to 608fb77 and lines 2 and 4 resubmitted (2947937); they failed at the first compile
  (13 min): seven site-table fields of `xloc`, `xlocc`, `sxpair`, `sxlong` were
  `Array{AbstractFloat,3}` (host Float64 values mixed with the build's Float32 literals), which
  Reactant cannot upload. A check of every device table of the Float32 build with every family
  (`ADAPT=1`, 40 nodes daily, CPU backend; scratch script) found exactly these; `padf` converts
  to `FT` (01ab56c, identity in Float64); after it every field is a concretely typed device array
  of the build's float. Lines 2 and 4 again at 01ab56c: 2948040.
- **Compile caching step 2, the risk checked (E31):** a throwaway package `ESMWarm` with a
  PrecompileTools workload (`replica_device_setup` at 1 × 4 on the CPU backend) keeps Reactant's
  tracing and most of the host start in its image, across processes and shapes: a fresh process
  starts the 4 × 8 run on the A40 in 110 s (tracing 15.6 s, host 58 s) instead of 501 s; costs
  554 s of precompilation and 498 MB per worktree. The first attempt ran the whole driver in the
  workload and failed at the first program execution: Reactant 0.2.304's execute path while
  precompiling passes a `Ref(Ref(tuple))` to `XLAExecuteSharded`; the setup alone executes
  nothing.
- **The workload in the repository:** the extension `ESMDeviceWorkload` of ESMDevice (9fbb382;
  trigger PrecompileTools, which Reactant loads), not a workload in ESMDevice itself (the setup
  fills ESMDevice's module caches, which its own image would keep with the workload's model
  data) and not a separate package (it cannot sit in the device environment without a cycle).
  Without `ESM_DEVICE_WORKLOAD` it is empty (ESMDevice + extension precompile 28 s). Checked in a
  fresh worktree at 9fbb382 (removed after; logs `/p/projects/coen/esm/devtest/workload-*.log`): `ESM_DEVICE_WORKLOAD=fast
  prepare_env.sh` 585 s (the workload 542 s, image 522 MB); `compile_split.jl` on the A40, fresh
  process: run 1 108 s (tracing 15 s, host 57 s, MLIR + XLA 29 s), as E31. Docs: device.md §7,
  hpc.md §3, config.md, architecture.md, RUNBOOK §5, campaigns.md (H5's command).

### 2026-11-05 (device: compiled ≠ arrays with all families in one program — cause and fix)

- The divergence of the all-family operation program (2.6e-2 at a few sites in 5 of 6 rows)
  was not round-off growth and not an interaction of the trace-time globals or of the compiled
  loop: localised to `:sxlong` by the one program returning the state after every family
  (copies: a traced loop rebinds the arrays it carries), every family before it equal to the
  arrays to ≤ 6e-11, and the arrays run from the compiled input reproducing the array result
  (no input sensitivity). Cause: the real-candidate count of the slope-jump form, the input of
  the cap guard, counted spurious roots in the compiled program only: at an argument's own
  clamp point the value is the bound only to round-off (one fused multiply-add there, two
  roundings on arrays), so a SoC quantity that is identically 0 beyond the clamp is ±1e-16 at
  the point and `rootsK` counts a crossing to the exact 0 of the ray (182 of 730 columns of one
  site; +6 % on the count); a second, smaller source: the balance residual on a ray changes by
  its injection round-off (1e-11 MW) and a crossing from that slope lands inside `RAYMAX` for
  small |r|. One `:sxlong` site had counts 2831–2965 on the arrays and 3014–3114 compiled
  against the cap 2996: guarded (t = 0) in the compiled program, drawn on the arrays.
- Fix (device.md §3, "Round-off and the sign tests"): the SoC and commitment quantities are 0
  within 32 ulp of their scale before the sign tests (`zsnap`), a segment with a change below
  1e-9 of the quantity's magnitude is flat (`flat_tol`), and the residual's rays are flat below
  256 ulp of |r₀| + Σ(|injection| + |injection at 0|) (`raytol`, `eval_terms(…; absv = true)`),
  in both forms. After it the guard inputs of all 13 families agree exactly between arrays and
  compiled on the failing inputs (0 of ~5e5 site-rows), and the all-family program (the
  per-family form) equals the arrays after every family (≤ 5.9e-11; 2.5e-10 after `:cell2`);
  `test_jump.jl`, `test_mock.jl`, `test_comp.jl` pass on arrays. Not yet run with the fix: the
  plain `run_rounds` form of the all-family program (stopped when the machine was needed) and
  `test_replica_compiled.jl` itself with `ESM_DEVICE_COMPILE=1` (its new per-family `op`).
- `test_replica_compiled.jl` compares the operation program after every family's loop (the
  robust form of the combination test); device.md §7 and testing.md updated; the `@trace for`
  write-back noted among the Reactant constraints.
- Side results: the chain of per-family compiled programs over 21 families and 8 sweeps with
  fresh uniforms stayed within 2e-7 of the arrays (no flip): round-off growth alone is slow.
  The slope-jump cap from the initial state (M3) remains a deviation: `:slong` counts in a
  later state exceeded their cap (1858 against 1833), guarded identically on both sides.

### 2026-11-05 (device: storage pairs, site redraws, the compile pass)

- Storage pairs on the device (`device/src/storagepair.jl`: `:sxpair`, `:sxpairn`, `:sxlong`,
  `:sxlongn`): ball templates, leak and `sx_qloss` compensation, footprint rounds over the step
  window τ−2 … τ+1 (a conflict between sites two steps apart in one time class, found by
  `check_conflicts`); equal to the CPU with mock uniforms (`test_comp.jl` O; the CPU walk there
  extended to 2000 nats, since its 40-nat stop truncated 11 % of these lines).
- Host sources and redraws (`device/src/sources.jl`): `set_sources!` in `device_setup`;
  `redraw_tables` between device calls for every family with host-drawn choices (sparse sites,
  storage pairs, `slong` instants and lengths, block offsets and profiles, dispatch shapes,
  `spair` partners, cell carriers), in the plan's shapes; plan and redraws restart-seeded;
  `test_redraw.jl`. Both drivers redraw at every host checkpoint (`replica_redraw!` in the replica
  driver); review finding H1.
- Compile pass (Reactant CPU backend against arrays, `test_reactant_fams.jl` A and B): every family
  equal to round-off. Broke and fixed: `:xlocc`, `:dshp{L}` (`all(f, ::Vector)` of traced arrays
  is a traced reduction); `:slong`/`:slongL`/`:sxlong` (varargs `cat` over O(T) operands: more
  than 40 min and 15 GB at T = 1460, now 12 s; `catn`, stacked `SlotChanges`, review H2).
  `device/scripts/compile_probe.jl` and a "Debugging compile time" paragraph in device.md §7.
  `:cellpairu1` now compiles in about 25 s (3.8 GB) and is in `families = :all`.
- Compiled replica check (`test_replica_compiled.jl`, my families in groups): equal to the arrays to
  ≤ 1e-10 per group; all 16 families in one sweep differ at a few sites (2.6e-2): round-off grows
  over the rounds of a long sweep until a draw changes (each family and each group alone is
  equal). [Cause found and fixed: the section "cause and fix" above; it was a guard flip of
  `:sxlong`, not round-off growth.] The compiled short run of the replica driver (with the site
  redraws) passes.
- Compiled Langevin section (`test_langevin_dev.jl`) passes on the merged code; the device smoke
  run through `hpc/run.sh` (`device_smoke.toml`, CPU backend): SIGTERM after the first step gave
  the snapshot, exit 75, status `checkpointed`; the same run id resumed (restart 1, step 8/12)
  and finished with exit 0.
- Open from the review (device.md §7): the slope-jump cap from the initial state and its guard
  rate (M3), trace-time globals into the plan (M4), a separate level family for `slevel` (L2).

### 2026-11-05 (device review fixes: residual rebuild, Float32, replica driver)

- Findings H3, M1, M2, M5 of [device_review.md](device_review.md) fixed (1ea2358): the residual
  cache rebuilt on the device at every host checkpoint of both drivers, its drift recorded
  (FP64 1e-11 MW, Float32 2e-2 MW after 1–3 sweeps at 40 nodes daily); the Float32 build compiled at
  HIGHEST precision (no TF32) and the replica driver's uploads and program scalars converted (the
  F32 replica driver could not be set up before: `lgv_params` mixed float types); the replica driver
  plans with the backend's slope-jump ratios, runs the lag probe on the device in a frozen probe
  slot per chain (weight 0, measures the device's own kernel, about 1/M of the batch instead of 30
  CPU sweeps per chain and probe), uploads the moved replicas' weather rows only, keeps a resident
  zero score accumulator and can run without per-program synchronization (`SYNC=0`); the tdir
  stream restart-seeded, snapshots from downloaded States, the resume and grace-time contract in
  device.md §6.3. Tests on arrays against the CPU, then compiled on the CPU backend (six replica
  programs, the rebuild, compiled runs of both drivers, the Float32 replica driver); no GPU timings.
- Found on the way: the smoke configuration (`hpc/configs/device_smoke.toml`) never has a probe
  candidate (bursts every 4 steps, probes every 4); the compiled test uses `replica_probe_every = 3`.

### 2026-11-04 (night: device; H5 prepared)

- Campaign H5 prepared (`campaigns/H5/`: family profiles at 40 × 6 h and 256 × 24 h in FP64 and
  Float32, the replica driver at 1/4/16 chains × 4/8 replicas and one 256-node run; 12 tasks on
  the new `gpu_array.sbatch`). Array list lines may carry `NAME=value` settings (recorded as
  `line_env`); `run.sh` logs GPU memory for device runs (`gpu_mem.csv`); `run_device.jl` writes
  `summary_device.toml`; `profile_families.jl` writes into the run directory under `run.sh`.
  Smoke: every config parses; one replica config ran on arrays (exit 0).
- Reactant compile debugging (docs and forum): `Reactant.Profiler.@timed_compile`, `@code_hlo`
  (no `stablehlo.while` = unrolled), constants as arguments, `optimize=:none` and the private
  `disable_*` passes, MLIR/XLA dumps, KernelAbstractions kernels raised with `raise=true`; sent to
  the port agent, who adds them to device.md.
- Fable review of the device code ([device_review.md](device_review.md)): the `:slong` compile is
  trace-time inference of Reactant's varargs `cat` over O(T) operands (quadratic; not XLA); every
  host-drawn schedule choice (spair partners, cells, block offsets, slong intervals, …) is drawn
  once per run and never redrawn (a mixing defect, invariance intact); the residual cache is never
  rebuilt (F32 drift); F32 one-hot contractions in TF32 and the replica driver's F32 upload
  without conversion; replica-driver costs (host probe, full weather uploads, family mismatch with
  the probe); slope-jump cap from the initial state; trace-time module globals; snapshot seeding
  gaps. Port agent: the cat fix, schedule redraw, cap counter, globals, slong level columns;
  a second agent: residual rebuild, Float32, replica driver, snapshot gaps.

### 2026-11-04 (evening: PyPSA upstream for the LP references)

- H2b: PyPSA's own `optimize_mga` for every extreme, each from a copy of the solved optimum
  (its budget comes from the current solution's statistics), our HiGHS options and the IPX
  fallback as solver arguments, stop-file exit 75 and resume tested; smoke (14 days): 4
  extremes optimal, 13-18 s each.
- Time-series import: `prepare_data.py --network … --pypsa-series` writes `model256_pypsa.h5`
  (the network's p_max_pu per generator row and its loads, 2013, one weather year; same rows as
  `model256.h5`), checked against the network (3e-8); `hpc/prepare_data.sh pypsa256ts` (D4).
  Local check at 730 h: our LP (brownfield, 150 €/t) against PyPSA (price 150 €/t): onwind,
  offwind and gas within 0.4 %, solar 322 against 369 GW, opex 2 %, new capex + opex 4.6 %
  (validation.md §2.7 lists the causes).
- Our Julia MGA held (PyPSA's is the reference envelope); H2 gets `lp256_pypsa_24h`/`_6h`; H2b
  gets the CO₂-price configuration, a 6 h array on QOS medium, and a held list (6 h MGA, 3 h,
  1 h: beyond a week by estimate).
- Found and fixed: `test/test_moves.jl` setup B `wz0` failed `nacc > 0` since b9b611e (setup A's
  LP start changed with the matched LP, so the bias θ handed to setup B changed): its sweep now
  moves 2 % of the z0 coordinates, and the line families' inverse-Jacobian check is relative to
  |log J| (`wblock` at setup B missed an absolute 1e-9 by round-off); the full suite passes.

### 2026-11-04 (LP baselines: campaigns H2, H2b)

- Our LP on the historical years of the model files, stacked over years (shared capacities,
  storage cyclic per year, equal weights), and MGA envelopes per carrier at ε, on one reused
  model (`src/lp_baseline.jl`, `scripts/lp_baseline.jl`; `solve_lp` split into
  `lp_build`/`lp_operation!`/`lp_extract`, the same LP bitwise); PyPSA's optimum and MGA on its
  composed network (`scripts/pypsa_baseline.py`); `hpc/run.sh` mode `python`; tests in
  `test/test_lp_baseline.jl` (historical weather = the weather model's data; LP cost = the
  sampler's cost at the LP solution plus the curtailment it prices; stacked with one year = the
  single-year LP; MGA within the bound, re-optimized dispatch too, min ≤ optimum ≤ max).
  Campaigns prepared: `campaigns/H2/` (104 lines in four arrays), `campaigns/H2b/` (15 lines);
  validation.md §2.7, data.md §6, campaigns.md H2/H2b; to run on the rebuilt model files.
- Found: with `ESM_LP_THREADS` set, every HiGHS solve failed (`OTHER_ERROR`: "global scheduler
  has already been initialized"), so every LP on the cluster would have failed; fixed in
  `lp_model` (scheduler reset). HiPO ends MGA capacity objectives often with `OTHER_ERROR` at a
  feasible point: retried with IPX without presolve, feasible points within the bound kept.
- Open: MGA maximisation at 40 nodes daily. With the budget unscaled (right-hand side 1e11)
  HiPO and IPX stall ("no progress", infeasible point); with the budget in units of
  10^(⌊log₁₀C⌋−4) onwind min ends optimal, onwind and gas max at feasible points on the bound
  (5–8 min each) in a session, but in the smoke run through `hpc/run.sh` onwind max did not
  finish in 17 min (validation.md §2.7, with a short literature note). The MGA lines are in
  their own array (`campaigns/H2/list_mga.txt`), to submit once the maximisation works. Next:
  IPX with crossover, dual simplex warm-started from a crossed-over optimum, tighter boxes.
- Smoke tests in a simulated layout (`hpc/run.sh`, campaign worktrees, `ESM_JULIA_DEPOT=~/.julia`):
  H2 line (40 × 24 h, 2013, ε 5 %, onwind): optimum 278 s, min optimal 538 s, max stopped after
  17 min, run record and runs index written (status failed, exit 137 after the kill); H2b line
  (14 days, ε 5 %, onwind and gas): 4 MGA solves optimal, 2 min, 0.84 GB; python mode with a
  trivial script: finished, record and archive as in script mode.

### 2026-11-04 (afternoon, device port)

- GPU form choice per backend (`JUMP_RATIO`: CPU 4, GPU 10: `tsoc` and `sblk2` dense on the
  GPU); commitment columns of non-committable units left out (`UC_COLS`).
- Slope-jump form restructured: balance-slot jumps attached to the column entries (no slot
  entries, one residual evaluation per slot), crossings by one side convention (`slot_cross`);
  entry axis first for the payload sort and the scans; two-level scans (Reactant's `cumsum` is a
  reduce-window over the whole axis); sort networks for short point lists.
- Stacked term builders (one gather per field, one scatter per state array) for `tsoc`, `tpot`,
  the blocks and the cells; compile of the large families 5–15 s.
- GPU, full run set at 40 × 6 h with 4 chains: about 24 → 8.7 s per sweep (ledger E28).
- `soc_qadj` ported to the device (`soc_qadj4`), blocks compensate every moved unit (CPU
  4a5a4ea); main merged; `test_comp.jl` A, B, D, E pass against the new CPU reference.
- `ESMDevice.F32`: the whole device program in Float32 (same sources, literals mapped).
- Dense angle families `:tdir`, `:tdirL`, `:tdir0` (`tmode`, `tline`, `amode` and variants),
  directions per site and chain from the host; learned block profiles per season class; host
  adaptation in `run_device(…; adapt=true)` (`HostAdapt`: modes, shapes, β; uploads of the same
  shapes).

### 2026-11-04 (device: replica driver on the src/ sampler)

- The device replica driver (`device_sampler = "replicas"`, device/src/replica_run.jl) now runs
  the CPU sampler's parts: `replica_weather!` without its compensation (weather process, window,
  FFBS, gate reset), `update_gate!`, `drift_weights` with the tilt, `lag_probe` on the host CPU and
  `adapt_step!` (per-chain η_w uploaded), the snapshot layout of `write_replica_snapshot`, the
  outputs and summary of `run_replicas`; settings from the CPU keys (`replicas`, `replica_*`,
  `langevin_*`, `tilt_*`), the `[device_replica]` table and the prototype include removed.
  `compile = false` runs the driver on plain arrays.
- Tests on arrays (`device/test/test_replica_driver.jl`): weather paths and gate schedules equal
  `run_replicas` bitwise; per step scores, gates, weights, Langevin step and dispatch following
  equal the CPU functions to round-off; a probe step; stop (exit 75) and resume. The compiled
  check of the four programs is written, not run (`device/test/test_replica_compiled.jl`,
  `ESM_DEVICE_COMPILE=1`).
- `ren_units`, `pack_ren`, `ren_to_host!` and the renewable structs in `device/src/ren.jl` (out of
  `bias_dev.jl`, `kren.jl`, `driver.jl`).
- Open: the compiled check and a `hpc/run.sh` device smoke run on the new driver (the port agent's
  compile pass); records every `device_sweeps` steps only; the probe runs synchronously on the host.

### 2026-11-04 (device: capacity side of the replica sampler, snapshots)

- Device capacity score (`device/src/score.jl`: `cap_score`, the CPU's capacity gradient term by
  term plus `log_measure_grad`), the Langevin step in w = log(k + κ_s) with reflection and the
  dispatch following (fixed output for dispatchables, the kop curve for renewables and storage),
  the replica batch C = chains × M with the weighted score reduction, and the weather upload with
  the compensated initialisation (`device/src/langevin_dev.jl`); verified on arrays against the
  CPU and the prototype (scores 7e-13 relative, step and commit to round-off) and compiled on the
  CPU backend (`device/test/test_langevin_dev.jl`).
- Replica driver `run_replicas_device` (`device_sampler = "replica"`, table `device_replica`;
  host weather process from the prototype, gates, tilt weights; `configs/device40_replica.toml`).
- Snapshots and resume for both device drivers (`device/src/snapshot_dev.jl`), exit code 75 and
  `ESM_IGNORE_SIGTERM` in `device/scripts/run_device.jl`. Smoke-tested through `hpc/run.sh` in `device` mode on the CPU backend (`hpc/configs/device_smoke.toml`, simulated layout): SIGTERM to the wrapper after checkpoint 1 gave a snapshot, exit 75, status `checkpointed`; the same run id resumed (restart 1) and finished with exit 0, the run archived and indexed. Laptop GPU: score 10 ms, Langevin step 38 ms, weather upload 54 ms per step at 4 × 4 replicas, 40 nodes daily (performance.md §7).
- Open: switch the references and the host weather process to the src/ replica sampler when it is
  merged; the lag probe and the η_w adaptation on the device; `ren_units`/`pack_ren` live in
  `bias_dev.jl` and must move when it is retired; GPU timings of the replica step in campaign H5.

### 2026-11-04 (time limits)

- The time-limit signal (`--signal=B:USR1@900`) went to the templates' batch shell, which ran
  `run.sh` as a child: no stop file, no snapshot. The templates now `exec` `run.sh`, which
  records the signal (`TERM` or `USR1`). A short-lived automatic resubmission past the time
  limit was removed again: jobs are never chained past a QOS limit (user); every job asks for a
  `--time` covering its estimate (standby up to 7 days), H4 for 2 days (CLAUDE.md, hpc.md §5).
  Simulated locally with Slurm stubs.
  CLAUDE.md: the sampler described as weather replicas with a Langevin capacity step.

### 2026-11-04 (ERA5 built; wind calibration fixed)

- `model256_era5.h5` built on the cluster (job 2903048, 8 minutes, 2003, 2010, 2013, 2017;
  every generator within 0.005 of its 2013 target); its comparison with `model256.h5` showed
  POWER offwind anti-correlated with ERA5 (−0.76). Cause, checked node by node against the POWER
  points: `calibrate` returned the scale 4 whenever the window mean at 4 lay below the target,
  deep in cut-out (`model.h5`: 9 of 19 offwind, 1 of 40 onwind; `model76.h5`: 10 of 51, 2 of 76;
  `model256.h5`: 49 of 64, 33 of 256; every such node correlates negatively with its wind
  speed). `prepare_data.py` now takes the smallest root (`smallest_root`, also used by
  `prepare_era5.py`, identical results there) and reports target misses; a rebuild of
  `model.h5` changes exactly the 10 affected columns.
- `hpc.md` §8: the run book (what runs in which order). Rule (user): campaigns are
  self-contained, every input made on the cluster by versioned scripts, no files copied
  between the machines (CLAUDE.md, hpc.md §6); H10 is redesigned accordingly.

### 2026-11-04 (storage pairs across nodes)

- `sxpair` (single instant, local-sweep family, `storage_xpair` 0.1) and `sxlong` (cyclic
  interval in the long-range storage sweep, `storage_xlong` 8 per unit): a second storage unit at
  the same or a partner node absorbs the end-step imbalance, flows re-routed on 1-hop ball
  templates (`storage_xpair_hops`, `storage_xpair_ball`), leak and reservoir losses compensated
  share-preservingly (`sx_qloss`), interval pairs in rounds of disjoint footprints
  (`src/storage_cross.jl`); entries in `test_moves.jl`, checks in `test_local.jl`; E21 protocol
  on chain 4 for 3000 sweeps (ledger E27); the long runs as campaign H10 (`campaigns/H10/`,
  `scripts/mixing/opmix_hpc.jl`, smoke-tested locally through `hpc/run.sh` with a stop and a
  resume).
- H10 made self-contained: the start states are built in the run from `configs/chains40.toml`
  and its seed (heuristic capacities, or the reference LP solved once by a stage-1
  `lp_reference.jl` job into the shared cache), then a common 500-sweep burn-in with the E21
  kernel on its own stream (state hash in the summary), resumable like the main phase; no input
  files, no pinned model hash; `campaigns/H10/chains40_e15.toml` removed; submit lines with
  `--time` (LP 2 h, runs 12 h). Smoke-tested through `hpc/run.sh`: heuristic start with a stop
  in the burn-in and a resume (start hash equal to an uninterrupted run), LP start (burn-in, run,
  summaries). The LP start fails on main with `ESM_LP_THREADS` ≠ HiGHS's default ("global
  scheduler has already been initialized"); the fix (scheduler reset, f2d09a3) is on the
  LP-baseline branch and must be on main before H10's stage 1.

### 2026-11-04 (replica–Langevin sampler in src/)

Commits d833b50, f7d58c3, b7dcc27, a2e4c84, 515b1a1 (branch of the replica agent).

- `src/replicas.jl`: the replica–Langevin sampler as the system's CPU sampler (`run_replicas`,
  `sampler = "replicas"`): the prior-reversible weather process with explicit-noise building
  blocks (pCN in the innovations, regime windows, FFBS option), the capacity score, the Langevin
  update in w with its reflections, the dispatch-following maps, the gate on a measured
  relaxation indicator (bounded by `replica_gate_max`), a lag probe of relaxed replicas averaged
  over `replica_probe_avg` probes, 8 replicas by default, the stress tilt (λ = 0 bitwise
  untilted), snapshots and resume, records and `summary_replicas.txt`. `operation_sweep!`
  factored out of `fine_local_step` (bitwise the same steps). Config keys `sampler`,
  `replica_*`, `langevin_*`, `tilt_*`.
- Tests: `test/test_replicas.jl` (weather-process identities, score against finite differences,
  Langevin update, following maps, gate/weights/adaptation, one step at λ = 0 and 2, snapshots);
  the `:wproc` entry of `test_moves.jl`.
- Campaign H4 prepared (`campaigns/H4/`), smoke-tested through `hpc/run.sh` in a simulated
  layout (preempted twice, resumed from the snapshot).
- Docs: ensemble.md §4 rewritten for the sampled ensemble (the bias in a retired note,
  archived to `archive/learned_bias.md`, entry in retired.md), sampler.md §11, architecture,
  config, data, testing §6, moves/weather.md, roadmap §1.

### 2026-11-04 (deterministic move checks)

- `test/test_moves.jl`: one table-driven harness of single-move exactness checks for every
  family (walk linearity, incremental = global, reversibility with the same choices, excess,
  round trip, shifted density and inverse Jacobians, slice width and bound, Metropolis
  negation, caches after a sweep), on `haar_poc` level 1 and a 5-node all-terms sub-network;
  about 10 s after the setups (ledger E26, testing.md §5). Test hooks: `probe`/`fix` and more
  `rec` fields in `kscale_sweep!`/`kpeak_sweep!`, `weather_coord_prepare!`/`_commit!`,
  `prep_adshape!`.
- Found and fixed: `kop` without the commitment walls of its compensators (`kop_uc`); the walk's
  storage mask with commitment walls before the storage secondaries (`MoveWS.soff`). Open: the
  event walk's root placement (up to ~1e-5 nats, sampler.md §3.3).

### 2026-11-04 (HPC: first data jobs fixed)

- `data.sbatch small` (job 2902805) failed in `prepare_data.py`: `write_completion` checked
  `col in f["generators"]` before a fresh file had that group (only `--augment` worked). It
  now checks the full path (`"generators/k0" in f`). The failed run's 18 KB partial
  `model.h5` is overwritten on rerun.
- `data.sbatch pypsa256` (job 2902812) failed in `uv pip install` of the PyPSA-Eur
  requirements: the user's shell exports `UV_INDEX` (a PyTorch wheel index), Slurm passes it
  into the job, and uv used that index first (`certifi==2026.10.23` not found). `hpc/env.sh`
  now unsets the inherited uv/pip index variables.
- Fixes ba6caee (merged a8673c8); resubmitted as jobs 2902883 (`small`) and 2902884
  (`pypsa256`).

### 2026-11-04 (HPC: shared cache and state snapshots)

- CPU driver for the cluster (`src/checkpoint.jl`, [system/hpc.md](system/hpc.md) §4, §7):
  shared cache (`cache_dir`/`ESM_CACHE_DIR`, read-only mirror `cache_mirror`/`ESM_CACHE_MIRROR`,
  atomic writes of every entry); HDF5 state snapshots in `run_chains` (`checkpoint`,
  `checkpoint_minutes`, `stop_file`; resume from the saved states with re-seeded streams;
  exit code 75 after a stop; `ESM_IGNORE_SIGTERM` in `scripts/run.jl`); `ESM_LP_THREADS` for
  HiGHS; tests in `test/test_hpc.jl`. The device driver's snapshot is still missing.

### 2026-11-04 (seasonal storage)

- Long-range storage moves `slong` (plateau over any cyclic interval, energy between two
  arbitrary steps) and `slevel` (shift of a whole trajectory), `src/storage_long.jl`, in every
  kernel (`storage_long`, `storage_long_moves`, `storage_long_hours`); the nominal storage
  requirement `soc_qadj` in the share-preserving compensation of `tsoc`, the storage plateaus
  and `slong` (the curve was not a coordinate line before); tests in `test_local.jl`,
  `test_model.jl`, `test_exact.jl` (ledger E21).

### 2026-11-04 (afternoon, replica prototype)

- Replica Langevin sampler prototype (`scripts/replicas/`): M weather replicas sharing k,
  prior-reversible weather process (pCN in the non-centred innovations, regime window draws),
  compensated dispatch, gated weather bursts, lag probe with per-carrier step adaptation, stress
  tilt; prior-invariance argument and tests, dispatch-lag scan, low/high run on chains40, tilt
  demonstration (ledger E22–E25, [replica_sampler.md](replica_sampler.md)).

### 2026-11-04 (overnight session and morning)

**Device port and performance**
- Reactant profiling tools (`device/scripts/profile_device.jl`, `profile_families.jl`); a device
  call is 98 % operation sweeps.
- Structure-specialised plain families `:gen0`, `:pair0`, degree-bucketed `:theta` (7916ee0):
  plain sweep 2.26 → 1.00 s on the laptop GPU.
- Term axis of the dense sampler (c11c906): fast set 1.00 → 0.57 s per sweep, `spair`
  2.55 → 1.00 s; end-to-end call of 10 sweeps 22.6 → 6.2 s.
- Memory caps per round (`DENSE_BUDGET`) and storage blocks and `:spair0` in the run set
  (4fd3d2c): the full run set fits the 4 GB card, 54 s per sweep.
- Slope-jump form of the line sampler (ad73f13): full run set 54 → 23 s per sweep; `tpot`
  17.7 → 8.3 s, `sblk16` 15.2 → 1.6 s; the dense form's storage-kink flaw fixed too.
- First compile is mostly one-time Julia JIT (1222643). Numbers in
  [system/performance.md](system/performance.md) §7.

**Correctness**
- CPU line walk wrong on storage lines (balance roots misplaced across storage kinks, up to
  262 nats on 13–18 % of lines): fixed, with a test (71f5720). Found by the device port.
- `kpeak` slice width not reversible: fixed (ee53043).

**Mixing**
- Diagnosis of the CPU sampler at 40 nodes ([mixing_diagnosis.md](mixing_diagnosis.md)): the
  screening was a transient; capacity moves confined; z0 means and regimes slow.
- Storage multiscale sweep in the `local` kernel (ee53043); `kop` capacity move, default off
  (8c67ff2); joint low-frequency z0 block moves, default on, window-capped (ce0ccf7).
- Operation mixing at fixed (k, x): scores fast once equilibrated, seasonal storage slow
  (0493e77, ledger E17).

**Bias and the α = 1 ensemble**
- Level-general bias at the fine level (f46c088) and safeguards (36c5026); bounded runs, weight
  ESS 1, chains far apart (ledger E14, E15).
- Fresh-eye review: the learned bias cannot reach the needed precision at r = 1e-3; Langevin
  capacity step recommended (ledger E16, branch 72e12c2).
- Design principle recorded: no exact density for the decisions, the weather prior fixed
  (ensemble.md §3.1, 50afdd6).

**Docs**
- Box fix: `kscale`/`kpeak` scale utilizations against the clamped capacity, so capacities
  above their box return to it (74f9bb0, merged 489f806; ledger E18).
- Langevin capacity test and weather-refresh relaxation (ledger E19, E20; scripts in
  `scripts/langevin/`).
- Superseded notes archived in `docs/archive/` (5037234); the experiment ledger (e7bb129); this
  work log; the list of retired approaches (`docs/retired.md`).

### Before 2026-11-04

Earlier work (formulations, flow and adaptive kernels, the legacy removal, the first device
phases) is recorded in the archived notes ([archive/README.md](archive/README.md)) and in the
git history up to bbbb97c (merge of the legacy removal).
