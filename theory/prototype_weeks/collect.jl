# X68: one table per call from the printed output of jobs of solver.jl or early.jl.   julia --startup-file=no theory/prototype_weeks/collect.jl FILE...      no packages needed
# Every ratio compares with the whole year of the same steps. Ways that did not arrive are counted and left out of the first columns. "Force right": the first time the force is within 0.02 / 0.2 / 0.1 widths of the end's (solver.jl), over all
# ways where that happened, those that went on to and fro afterwards too. Error: of the force where the way ended, root mean square in widths, the largest of the ways that arrived.
using Printf, Statistics
num(x) = x === nothing ? NaN : parse(Float64, x); A = Dict{String,Vector{NamedTuple}}(); order = String[]; whole = Float64[]; right = Float64[]; worst = 0.0
for f in ARGS; n = e = NaN; for l in eachline(f)
    m = match(r"^step (\d+): whole year (\d+) (?:Newton )?steps(?:, the force right after (\d+); error of the force|, error) ([\d.]+)", l); if m !== nothing; n = num(m[2]); e = num(m[3]); push!(whole, n); push!(right, e); global worst = max(worst, num(m[4])); continue; end
    m = match(r"^   (\d+ \w+) *: (NOT THERE.*?, )?(\d+) (?:outer|full) steps, blocks ([\d.]+) years of steps.*?, together ([\d.]+)(?: \(the force right after ([\d.]+|NaN)\))?; error ([\d.]+)", l); m === nothing && continue
    k = m[1]; haskey(A, k) || (A[k] = []; push!(order, k)); push!(A[k], (; ok=m[2] === nothing, outer=num(m[3]), inside=num(m[4]), all=num(m[5]), right=num(m[6]), err=num(m[7]), n, e))
end; end
f2(x) = isnan(x) ? "-" : @sprintf("%.2f", x); av(x) = isempty(x) ? NaN : mean(x)
@printf("%d steps; whole year: mean %.2f, largest %d; force right after %s; error at the end at most %.4f\n| form | arrived | outer steps (largest) | block years | together (largest) | of today's (range) | above today's | force right after, of today's (ways) | error at the end |\n|---|---|---|---|---|---|---|---|---|\n", length(whole), mean(whole), maximum(whole), f2(av(right)), worst)
for k in order; a = filter(q -> q.ok, A[k]); r = filter(q -> !isnan(q.right), A[k]); q = [x.all / x.n for x in a]
    isempty(a) ? println("| $k | 0 of $(length(A[k])) |") : @printf("| %s | %d of %d | %.2f (%d) | %.2f | %.2f (%.2f) | %.2f (%.2f to %.2f) | %d | %s, %s (%d) | %.4f |\n", k, length(a), length(A[k]), mean(x.outer for x in a), maximum(x.outer for x in a), mean(x.inside for x in a), mean(x.all for x in a), maximum(x.all for x in a), mean(x.all for x in a) / mean(x.n for x in a), extrema(q)..., count(>(1), q), f2(av([x.right for x in r])), f2(av([x.right for x in r]) / av([x.e for x in r])), length(r), maximum(x.err for x in a)); end
