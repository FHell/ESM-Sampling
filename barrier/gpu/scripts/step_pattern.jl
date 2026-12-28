# The matrices of the steps of a problem, as cuDSS gets them, with the weights k / u^2 of a saved state; in the repository's own environment (ESM_REACTANT_VARIANT=cpu).
#   julia --project=. -t 4 barrier/gpu/scripts/step_pattern.jl PROBLEM.jls RECORD.jls OUT.jls
include(joinpath(@__DIR__, "..", "..", "src", "Barrier.jl")); using Serialization, Printf; const BR = Barrier
function main(a)
    d, s = deserialize(a[1]), deserialize(a[2]); sys = BR.real_system(d; burn=false).sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); st = lp.step; S = st.S; T, m0 = lp.T, length(st.a0)
    x = Float64.(s.x); u = zeros(length(lp.pl.a0)); BR.slack!(u, lp.pl, x, Threads.nthreads()); println("smallest room ", minimum(u)); M = zeros(length(S.Li), T)
    for t in 1:T, a in 1:m0; h = s.k / u[(t-1)*lp.mx+a]^2; z = st.asm_ptr[a]; for i in st.Ap[a]:st.Ap[a+1]-1, p in i:st.Ap[a+1]-1; M[st.asm[z], t] += h * st.Av[i] * st.Av[p]; z += 1; end; end
    serialize(a[3], (; dims=(; T, lp.nx, lp.mx, m0, ns=length(sys.stores)), step=(; st.Ap, st.Ai, st.Av, S.Lp, S.Li, S.parent, S.depth, S.perm), Mx=M))
    @printf("T %d, nx %d, limits %d (%d with coordinates), stores %d, nnz(L) %d, height %d, entries of the matrix %d\n", T, lp.nx, lp.mx, m0, length(sys.stores), length(S.Li), maximum(S.depth), count(i -> any(!=(0), view(M, i, :)), axes(M, 1)))
end
main(ARGS)
