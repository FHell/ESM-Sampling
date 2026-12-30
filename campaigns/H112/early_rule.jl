# When may a way end in a step without rounds (theory/34 §34.12)? Every way of a chain's capacities, from where the way before it ended early: all its Newton steps to the full end, with the price sums and the part of them from open limits after each; then the same way ended by `stands!`, from which the next one goes on. So any rule for the end can be judged from the file.
#   run.sh 16 campaigns/H112/early_rule.jl FIXED.jls START.jls RECORD.jls OUT.jls WAYS [rough=0.02]        as scripts/ways.jl
include("../../barrier/gpu/src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf; const BG = BarrierGPU
function main(a)
    rough = length(a) > 5 ? parse(Float64, a[6]) : 0.02; d, s, q = deserialize.(a[1:3]); b = q.gpu.asked; j0 = s.state.step + 1; n = min(parse(Int, a[5]), q.state.step - s.state.step)
    wall = BG.walls(s.law.w, q.widths[end][2], b.wall); W = BG.Widths(q.widths[end][2], q.law.q, q.law.rho); P = BG.Problem(d; room=4.0, b.digits); P = BG.Problem(P, d.lists, BG.zones_of(d, q.gpu.alone))
    L = BG.LongSteps(BG.Solver(P), d, s.state; set=q.set, w=wall, W, digits=b.cdigits, b.lag, b.correctors, b.most, short=true, short_most=b.shortmost, short_acc=b.shortacc, short_even=b.shorteta, short_guard=b.shortguard, short_early=0.0, b.patience, b.quiet, b.shorten, rough); C = L.C; out = NamedTuple[]
    for i in 1:n
        c = q.kap[:, j0+i]; z = (; kap=copy(L.kap), y=map(copy, L.centre), L.open); f = BG.pulls(L, c); S = Vector{Float64}[]; O = Vector{Float64}[]; A = Float64[]
        look(v) = (push!(S, BG.sums_of(L, (; C.p), Val(:centre); kap=c)[1]); push!(O, BG.sums_of(L, (; C.p, C.u), Val(:open); kap=c)[1]); push!(A, v.length))
        S0 = BG.sums_of(L, (; C.p), Val(:centre); kap=c)[1]; view(C.h, size(C.s, 1)+1:size(C.h, 1), :) .= 0; C.S.P = L.Pc; C.half = true; C.due = false; empty!(C.its); C.gave = 0; C.g .= 1; BG.own_distances!(L); BG.constants!(L, c); rel, C.rel = C.rel, L.short_acc
        r = BG.short_way!(C; even=L.short_even, guard=L.short_guard, dual=0.01, most=L.short_most, L.patience, on=look); C.rel = rel; its = copy(C.its)
        BG.at_centre!(L, z.kap, z.y; z.open); e = BG.jump!(L, c; rough=true); push!(out, (; i, r.ok, r.steps, its, f, S0, S=reduce(hcat, S), O=reduce(hcat, O), A, early=e.steps, e.ended)); serialize(a[4], (; kind=copy(L.kind), out))
        k_ = unique(L.kind); size_(v) = (v = f .* v; (sqrt(sum(abs2, v) / length(v)), maximum(abs, v), maximum(abs(sum(v[L.kind.==k])) / sqrt(count(==(k), L.kind)) for k in k_)))
        @printf("way %2d: whole %d steps (%s), ended after %d; per step: change rms, largest, along a kind | error the same | largest part of a sum from open limits\n", i, r.steps, r.ok, e.steps)
        for j in axes(S, 1); x = size_(S[j] .- (j > 1 ? S[j-1] : S0)); y = size_(S[j] .- S[end]); @printf("   %2d%s %.4f %.3f %.3f | %.4f %.3f %.3f | %.3f\n", j, j == e.steps ? "*" : " ", x..., y..., maximum(O[j] ./ max.(S[j], 1e-300))); end; flush(stdout)
    end
end
main(ARGS)
