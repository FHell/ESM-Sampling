# A longer year for tests of size and speed: the problem d (scripts/rounds.jl, prepare.jl) and a state of it repeated m times one after the other, as a ring. All limits hold as before, but it is not the system at finer steps: every year is the same, the stores' sizes are those of the long steps.
"a vector over the coordinates (step by step, then the levels store by store), and one over the limits (step by step, then two of a level by step and store)"
tiled_x(v, m, q) = [repeat(v[1:q.nx*q.T], m); vec(repeat(reshape(v[q.nx*q.T+1:end], q.T, q.ns), m))]
tiled_u(v, m, q) = [repeat(v[1:q.mx*q.T], m); vec(repeat(reshape(v[q.mx*q.T+1:end], 2, q.T, q.ns), 1, m, 1))]
tiled(d, m) = (q = d.dims; merge(d, (; dims=merge(q, (; T=m * q.T)), bc=tiled_x(d.bc, m, q), ref=tiled_x(d.ref, m, q), a0=tiled_u(d.a0, m, q))))
