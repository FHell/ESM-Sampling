# The sampler of the Gaussian rounds on a GPU: plan

Development note, started 2026-12-28. The user, that day, after the speed test E79: "Go ahead with the full GPU work, your own judgement on implementation details and library usage. Eventually we will need every bit of speed and memory we can get." This ends "Only do the CPU work now" of 2026-12-25. The rule that device code uses Reactant holds for `device/` (the earlier sampler) and not for this work.

## Goal and measure
The full grid (1 730 nodes) at hourly steps, fixed weather. What counts is **seconds per round and memory at that size**, not the factor against 32 cores. A round there is estimated at 4 to 10 minutes on the CPU (theory, X45).

Starting point, 256 nodes × 3 h, one round, 32 cores: 11.3 s, of it set-up 2.6, solve 8.5, draws and test 0.2. One H100: solve about 1.0 s with today's algorithm (E79), set-up not ported.

## Choices
- **CUDA.jl with NVIDIA's libraries first**: cuDSS (uniform batch over all steps) for the steps' factors, batched cuBLAS and cuSOLVER for block rings and coarse chain; own kernels where none fits or where one costs much time or memory. (E79: libraries everywhere cost 13 % in time and 1.9 GB.)
- **The solve on the levels alone** (X46, E80) is the algorithm to port, not today's.
- **Precision:** double in the state, the products, the test of the round and the steps' factors; single in the coarse chain, tried in the block rings. The test uses the true residual in double, so the law does not depend on it.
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

## Memory at 1 730 nodes hourly (estimate from E79, to be replaced by measurements)
About 38 GB grow with nodes × steps (state, limits, steps' factors), the coarse chain with 240 vectors 12 GB in double and 6 in single, blocks of at most 16 stores 12 GB in double and 6 in single; blocks of 256 stores would need 200 GB and are out. So about 50 to 63 GB. Levers, in order: single precision in chains and blocks; limits left out (`thin`) not stored; work arrays shared; the year split over the four cards of a node, since only the chains couple the steps.
