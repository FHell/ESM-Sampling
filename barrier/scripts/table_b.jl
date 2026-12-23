# Tables of stage B from results/barrier/runs (written by stage_b.jl).
#   julia --project=. barrier/scripts/table_b.jl [BURN] FILE...
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics
const BR = Barrier
grp(n) = startswith(n, "random") ? "random" : startswith(n, "log ") ? "log u" : "named"
short(j) = @sprintf("%.1f±%.1f%s", j.τ, j.se, j.flag)
function show_run(f; burn=1000, long=true)
    r = deserialize(f); X = [Float64.(x) for x in r.X]; J = BR.judge(r.names, X; burn); I = BR.identity(X; burn)
    named = J[1:r.nobs]; rnd = [j for j in J if grp(j.name) == "random"]; lg = [j for j in J if grp(j.name) == "log u"]
    mx(v) = isempty(v) ? nothing : v[argmax([j.τ for j in v])]
    all_ = mx(J); c = r.cost
    @printf("%-15s %-11s %s %4.1f np %d | slowest %s (%s) | named %s (%s) | random %s median %.1f | log u %s median %.1f\n", r.system, r.weights, startswith(r.weights, "zero") ? "k    " : "kappa", r.kappa, r.np,
            short(all_), all_.name, short(mx(named)), mx(named).name, short(mx(rnd)), median(j.τ for j in rnd), isempty(lg) ? "-" : short(mx(lg)), isempty(lg) ? NaN : median(j.τ for j in lg))
    long || return
    startswith(r.weights, "zero") ? println("   identity: does not apply at b = 0; distances kept at round-off level: $(r.kept)") : @printf("   identity (lhs, rhs, z): %s\n", join((@sprintf("%.1f %.1f %+.1f", i.lhs, i.rhs, i.z) for i in I), " | "))
    for j in named
        @printf("   %-26s tau %-12s mean %11.5g sd %9.3g gap %+5.1f fifth %+5.1f  start %+8.1f %+8.1f sd, arrives at pass %d / %d\n", j.name, short(j), j.mean, j.sd, j.gap, j.fifth, j.start..., j.arrive...)
    end
    @printf("   of %d observables: |gap| > 3: %d, |fifth| > 3: %d, flags: %d; last arrival of any: %d / %d\n", length(J), count(abs(j.gap) > 3 for j in J), count(abs(j.fifth) > 3 for j in J),
            count(j.flag != "" for j in J), maximum(j.arrive[1] for j in J), maximum(j.arrive[2] for j in J))
    @printf("   n %d m %d height %d nnz(L) %d | multiply-adds: factor %.3g, directions %.3g; limits touched %.3g x %.1f evaluations | s: Gamma %.2g, factor %.2g, pass %.3g | drift %.1g\n",
            c.n, c.m, c.height, c.nnzL, c.factor, c.directions, c.touched, c.evals, c.s_gamma, c.s_factor, c.s_pass, r.drift)
end
let a = copy(ARGS)
    burn = tryparse(Int, a[1]) === nothing ? 1000 : parse(Int, popfirst!(a)); long = !(a[1] == "-s" && (popfirst!(a); true))
    foreach(f -> show_run(f; burn, long), a)
end
