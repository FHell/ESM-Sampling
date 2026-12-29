# Capacity steps on the CPU from a record of barrier/scripts/capacity_steps.jl, for the comparison with the GPU's (test/capacity.jl): what every step made. tol, acc: of the solves of the rounds and of the centre, for a comparison beyond the run's own accuracy.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/capacity_side.jl RECORD.jls OUT.jls [steps=1] [tol=T] [acc=A] [stop=S] [data=FILE near=FILE]
include("cpu_side.jl"); include("steps_side.jl")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("steps", "tol", "acc", "stop", "data", "near")), keys(o)) || error("options"); s = deserialize(a[1]); num(k, v) = parse(Float64, get(o, k, string(v))); set = merge(s.set, (; tol=num("tol", s.set.tol), acc=num("acc", s.set.acc), stop=num("stop", s.set.stop)))
    d, F, q = free_problem(s, o); base = max.(q.c, 2e-3); x0 = BR.unburnt(F.R, BR.real_system(BR.at_capacities(d, base)), q.x[1:end-length(s.caps)]); L = BR.LongSteps(F, base, x0; set..., s.law.w, region=s.blocks); isempty(s.law.q) || BR.set_widths!(L, s.state.sig, s.law.q, s.law.rho); BR.restore!(L, s.state); slow = haskey(s.law0, :slow) ? parse.(Float64, split(s.law0.slow, ":")) : (0.0, set.eps); out = []
    for _ in 1:parse(Int, get(o, "steps", "1"))
        L.eps = L.step < slow[1] ? slow[2] : set.eps; BR.capacity_step!(L); I = L.info; z = BR.state(L); push!(out, (; L.eps, z.kap, v=copy(z.v), z.force, z.x, z.u, z.p, z.cx, cz=copy(L.G.z), z.cu, z.step, z.round, info=I)); @printf("step %d: %d steps to the centre, %d iterations, %.1f s; rounds %s, accepted %d, %.1f s; cost %.8g\n", L.step, I.steps, I.drag, I.seconds[1], join(I.its, " "), count(I.ok), I.seconds[2], I.cost); flush(stdout)
    end; serialize(a[2], (; from=abspath(a[1]), set, steps=out, a0=copy(L.G.C.pl.a0)))
end
main(ARGS)
