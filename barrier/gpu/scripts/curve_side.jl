# The CPU's `curve` (theory/scripts/curve.jl) beside today's way (`jump!` of longstep.jl), for the comparison with the card's (scripts/short_way.jl): from the last centre of a record back through its capacities, one capacity step a way, every way from the centre that today's way has reached.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/curve_side.jl RECORD.jls OUT.jls [ways=10] [acc=A] [even=0.3] [guard=0.25] [data=FILE near=FILE]       even, guard: of `curve` (here positive: a share of the gain); its W and the length of every step go into the file, for test/short_way.jl
include("cpu_side.jl"); include("steps_side.jl"); include("../../../theory/scripts/curve.jl")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("ways", "acc", "even", "guard", "data", "near")), keys(o)) || error("options"); s = deserialize(a[1]); set = merge(s.set, (; acc=parse(Float64, get(o, "acc", string(s.set.acc))))); d, F, q = free_problem(s, o); base = max.(q.c, 2e-3); x0 = BR.unburnt(F.R, BR.real_system(BR.at_capacities(d, base)), q.x[1:end-length(s.caps)])
    L = BR.LongSteps(F, base, x0; set..., s.law.w, region=s.blocks); isempty(s.law.q) || BR.set_widths!(L, s.state.sig, s.law.q, s.law.rho); BR.restore!(L, s.state); V, pl = L.V, L.G.C.pl; out = []
    sums(p, c) = (lam = zeros(length(p)); lam[pl.lperm] .= p; BR.price_sums(F, lam, c; L.big, L.small)[1])
    for i in 1:parse(Int, get(o, "ways", "10"))
        z = BR.state(L); z.kap ≈ s.kap[:, end-i+1] || error("the record's last capacities are not its state's"); c = s.kap[:, end-i]; x, u, p = copy(L.x), copy(L.u), copy(L.p); t1 = @elapsed j = BR.jump!(L, c); now_ = sums(L.p, c); empty!(V.its)      # jump! has set the constants of c
        seen = NamedTuple[]; t2 = @elapsed y = curve(V, ones(length(u)), x, u, p; tol=set.stop, dual=min(0.01, set.stop), even=-parse(Float64, get(o, "even", "0")), guard=parse(Float64, get(o, "guard", "0")), seen); e = BR.state(L); push!(out, (; z.kap, z.x, z.u, z.p, c, today=(; j.steps, j.its, j.halved, s=now_, e.x, e.u), curve=(; y.steps, its=copy(V.its), y.ok, s=sums(y.p, c), seen)))
        @printf("way %d: today %d steps, %d iterations, halved %d, %.1f s; curve %d steps, %d iterations, %s, %.1f s\n", i, j.steps, j.its, j.halved, t1, y.steps, sum(V.its), y.ok ? "there" : "not there", t2); flush(stdout)
    end; serialize(a[2], (; from=abspath(a[1]), set, ways=out))
end
main(ARGS)
