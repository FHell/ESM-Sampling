# The sampler of the Gaussian rounds on a GPU: plan

Development note, started 2026-12-28. The user, that day, after the speed test E79: "Go ahead with the full GPU work, your own judgement on implementation details and library usage. Eventually we will need every bit of speed and memory we can get." This ends "Only do the CPU work now" of 2026-12-25. The rule that device code uses Reactant holds for `device/` (the earlier sampler) and not for this work.

## Goal and measure
The full grid (1 730 nodes) at hourly steps, fixed weather. What counts is **seconds per round and memory at that size**, not the factor against 32 cores. A round there is estimated at 4 to 10 minutes on the CPU (theory, X45).

Starting point, 256 nodes × 3 h, one round, 32 cores: 11.3 s, of it set-up 2.6, solve 8.5, draws and test 0.2. One H100: solve about 1.0 s with today's algorithm (E79), set-up not ported.

## Choices
- **CUDA.jl with NVIDIA's libraries first**: cuDSS (uniform batch over all steps) for the steps' factors, batched cuBLAS and cuSOLVER for block rings and coarse chain; own kernels where none fits or where one costs much time or memory. (E79: libraries everywhere cost 13 % in time and 1.9 GB.)
- **The solve on the levels alone** (X46, E80) is the algorithm to port, not today's.
- **Precision:** double in the state, the products, the test of the round, the steps' factors and, since 2026-12-28, 12:30, **the coarse chain**: in single it broke rounds at 40 nodes hourly (theory session, today's solver with nothing else changed: 98 → 400 iterations in one of 19 rounds, 64 → 125 in another), though not at 256 nodes × 3 h or 1 730 daily. The numbers of G1 below are with it in single. Matrices in single with vectors in double are used in the block rings and being tested for the coarse chain. The test uses the true residual in double, so the law does not depend on it.
- **One source of truth:** the CPU code in `barrier/src` stays the reference; the GPU code has to equal it to round-off from the same state and the same random numbers. It lives in `barrier/gpu/` with an environment of its own.
- **From theory/33:** the coarse chain's set-up with full products for all steps at 256 nodes × 3 h, at full size cheap energies first and a second batch for the steps that fail the check, in pieces of about 100 steps; capping by the pivots, never from the weights alone; between set-up and end no vector over the limits but the weights, noise again from its counter; the rounds of the cyclic reduction an input. Several cards: first one chain per card, the year split only where one chain does not fit or has to be fast.
- **At full size the step solves decide** (two about 70 ms per iteration at the efficiency measured in E79, coarse chain 4.5, blocks 5): cuDSS is measured at 1 730 nodes with a batch of 8 760 before G2; if it is too slow, an own kernel with the top of the elimination tree as dense blocks of about 64.
- **On the CPU for good:** reading and building problems, the choice of blocks (rare), records.

## Stages
| | what | passes if (256 nodes × 3 h, one H100) |
|---|---|---|
| G0 | solve on the levels, CPU (E80) | rule of E80 |
| G1 | set-up and solve on the GPU, from an exported state | same iterations within 5 %; set-up at most 0.5 s, set-up and solve together at most 1.2 s |
| G2 | the whole round: shifts, auxiliaries, limits left out (`thin`), test, update | with the CPU's random numbers the same decisions and the same state to round-off over 20 rounds; then its own counter-based numbers; round at most 1.5 s |
| G3 | the chain: `stage_c.jl` with the GPU, records, restarts after preemption | pairs from the same states as in E80: iterations, refusals; then two starts at 40 nodes hourly against H72 |
| G4 | size: 1 730 nodes daily, 3 h, hourly | fits one card (80 GB) hourly, or a stated way to several; seconds per round measured |
| G5 | capacity steps: the way to a new centre, rounds, prices | one step equals the CPU's to round-off; seconds per step at 256 nodes daily against 55 on 32 cores |

If G1 misses its time by more than a factor of 2, the coarse chain is redesigned with the theory session before G2.

## G1: set-up and solve on one H100 (2026-12-28, `barrier/gpu/`)
256 nodes × 3 h, the state of E79, medians of 5 after compilation; logs in `/p/tmp/hellmann/esm/runs/E81/`.

| | mark | measured | CPU, 32 threads |
|---|---|---|---|
| iterations | within 5 % | 89 | 89 |
| answers apart | ≤ 1 tol | 0.82 tol | – |
| set-up | ≤ 0.5 s | 0.493 to 0.504 s in four runs: **on the mark, no margin** | 2.63 s |
| set-up and solve | ≤ 1.2 s | 1.006 s | 7.13 s |

- *Set-up, ms:* block energies 189, coarse energies 181, coarse chain 92, steps' factors 23, block chains 12. *Iteration, 5.8 ms:* products with S 2.8, coarse chain 2.0, blocks 0.5, vectors 0.2.
- *Memory:* 4.3 GB kept, 18.8 GB taken with pieces of 512 steps (11.6 GB with 128: set-up 0.615 s).
- *Precision:* blocks factored in double, kept as the difference form in single, vectors in double: 89 iterations. Coarse chain factored in double and kept in single: 89, one more repair step. Factored in single: 95 iterations, answers 1.2 tol apart, 4 of 21 checks fail; theory's test had 89, with triangular factors in place of explicit inverses. So double for that factorisation.
- *Checks:* `barrier/gpu/test/check.jl`, GPU against CPU part by part, 21 of 21 at 40 nodes and at 256 × 3 h. Two bounds were loosened for the coarse chain in single (its error no larger than the CPU's own; first gain to 1e-4 instead of 1e-6).

**cuDSS at the full grid** (1 730 nodes, one H100): solve 32.7 ms, refactorisation 129 ms with 8 760 steps; 12.0 and 45 ms with 2 920 (theory's prediction for the solve: 15 to 40 ms). Own kernels with the top of the tree as dense blocks: 17.6 ms (67 without these blocks), 142 + 31 ms; 6.4 ms with 2 920. `CUDSS_DATA_DIAG` returns the first matrix's diagonal only, so a batch gives no pivots, and the caps need them. **Own kernels for the steps**, at the price of about 10 GB hourly for copies in the order of the lanes.

**Before 1 730 nodes:** the factor kernel needs 89 KB of shared memory (48 allowed); the coarse energies three arrays of 4 GB in double; energies of blocks and coarse vectors are the largest part of the set-up. Estimate hourly: 35 ms for the two step solves and 6 ms for the coarse chain per iteration.

**Set-up, next steps** (theory session, not measured on the card): coarse energies from the stores' answers of the block energies, summed as rooms of the limits before the energies are formed, never as sums of the stores' energies; the coarse chain in single with triangular solves in place of explicit inverses (89 iterations on the CPU), or in double with only the blocks that stay in double, about a third of the arrays.

## Memory at 1 730 nodes hourly (estimate from E79, to be replaced by measurements)
About 38 GB grow with nodes × steps (state, limits, steps' factors), the coarse chain with 240 vectors 12 GB in double and 6 in single, blocks of at most 16 stores 12 GB in double and 6 in single; blocks of 256 stores would need 200 GB and are out. So about 50 to 63 GB. Levers, in order: single precision in chains and blocks; limits left out (`thin`) not stored; work arrays shared; the year split over the four cards of a node, since only the chains couple the steps.
