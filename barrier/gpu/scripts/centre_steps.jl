# The CPU's search for the centre with tight solves, for the comparison with the GPU's (test/centre.jl): OUT holds the state (x, s, p) before every so-manieth step and after it, with the step's lengths; the plain centre and the end. With passes=1 the weights of the pass are the w of the end.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/centre_steps.jl PROBLEM.jls OUT.jls [every=1] [zones=4] [acc=1e-9] [passes=1] [e=0.35] [start=1]
include("cpu_side.jl")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); num(k, v) = parse(typeof(v), get(o, k, string(v))); d = deserialize(a[1]); R = BR.real_system(d; burn=false); every, acc, passes, e = num("every", 1), num("acc", 1e-9), num("passes", 1), num("e", 0.35)
    sys = BR.straight(R.sys); C = BR.Chain(BR.LocalPlan(sys, BR.weigh(sys, "zero")), BR.from_device(R, d.states[1], num("start", 1); inner=0.02); k=1, ntask=Threads.nthreads()); V = BR.Centring(C, sys; region=4, rel=acc, lag=2, zones=num("zones", 4)); V.tol = min(V.tol, acc)
    s0 = zeros(length(C.pl.a0)); BR.rows!(s0, V.B, C.x, V.n); s0 .+= C.pl.a0; steps = NamedTuple[]; last_ = Ref{Any}((; x=copy(C.x), s=s0, p=nothing)); seen = Ref(0); pass = Ref(0); plain = Ref{Any}(nothing)
    function step(i, z)
        now_ = (; x=copy(z.x), s=copy(z.s), p=copy(z.p)); (last_[].p === nothing || seen[] % every == 0) && push!(steps, (; pass=pass[], step=i, before=last_[], after=now_, u=copy(z.u), z.ap, z.ad, z.dual, its=V.its[end-1:end])); last_[] = now_; seen[] += 1
    end
    sec = @elapsed r = BR.volumetric(V, copy(C.x); e, passes, step, show=(i, y, w, change) -> (i == 0 && (plain[] = (; y.x, y.u, y.p)); pass[] = i + 1; last_[] = (; x=copy(y.x), s=copy(y.u), p=copy(y.p))))
    serialize(a[2], (; steps, plain=plain[], r.x, r.u, r.p, r.w, counts=r.steps, its=V.its)); @printf("%s: steps %s, %d solves, %d iterations, %d given up, %.0f s; %d steps kept\n", a[2], join(r.steps, " "), length(V.its), sum(V.its), V.gave, sec, length(steps))
end
main(ARGS)
