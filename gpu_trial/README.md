# Speed test: one iteration of a round's solver on a GPU (theory/NEXT_EXPERIMENTS.md, X45)

Plain CUDA.jl with an environment of its own; a trial, not part of the sampler. The conjugate gradients of `barrier/src/cg.jl` for one exported state (256 nodes × 3 hours); the set-up stays on the CPU.

1. `sbatch gpu_trial/export.sbatch`: one round's solve on the CPU, its times, matrices and answers, into the run folder (E79).
2. `run.sh 4 check.jl FILE [options]`: the GPU against the CPU, the whole and part by part, on any CUDA card. `check_cudss.jl`: cuDSS alone.
3. `sbatch gpu_trial/gpu.sbatch time.jl FILE`: all versions on one H100.

Options choose what does the work: `inverse=false` (chains by triangular solves), `blocks=cublas`, `coarse=cublas`, `steps=cudss`, `products=cusparse`; the default is own kernels with inverses.

| file | |
|---|---|
| `solver.jl` | copy to the GPU, preconditioner, product, solve |
| `kernels.jl`, `passes.jl` | own kernels; the order of the steps' triangular solves |
| `cudss_steps.jl`, `cudss_library.jl` | the steps by cuDSS; fetches its library once, on a login node |
| `run.sh` | loads Julia, the CUDA module and this environment |
