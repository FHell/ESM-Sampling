# the records of split_chain.sbatch against each other
using Serialization, Statistics, Printf
rec(x) = (f = joinpath(ARGS[1], x, "K_E68.jls"); isfile(f) ? deserialize(f) : nothing); a = rec("one"); D = a.widths[end][2]
same(x, y) = x isa NamedTuple ? keys(x) == keys(y) && all(k -> same(x[k], y[k]), keys(x)) : isequal(x, y)
b = rec("old"); b === nothing || println("one card, the code before and this one, the same bits: ", join(("$k $(same(getfield(a, k), getfield(b, k)))" for k in (:state, :kap, :vel, :force, :s, :noise, :its, :ok, :drag, :cost)), ", "), ", share ", same(a.gpu.share, b.gpu.share), ", labels ", a.gpu.alone == b.gpu.alone, ", checks ", all(isequal(p.b, q.b) for (p, q) in zip(a.checks, b.checks)))
for x in ("parts", "mixed"); b = rec(x); println("$x: labels the same ", b.gpu.alone == a.gpu.alone, "; memory ", round(a.gpu.memory; digits=2), " and ", round(b.gpu.memory; digits=2), " GB")
    for j in 2:size(a.kap, 2); p, q = a.gpu.parts[j-1], b.gpu.parts[j-1]; @printf("  step %d (rounds %s %s): capacities apart %.1e, forces %.1e widths (root mean square), %.1e at most; ways %s %s; iterations of the rounds %s | %s, decisions the same in the first %d; s %.2f %.2f\n", p.step, p.ran, q.ran, maximum(abs, a.kap[:, j] ./ b.kap[:, j] .- 1), sqrt(mean(abs2, D .* (a.force[:, j] .- b.force[:, j]))), maximum(abs, D .* (a.force[:, j] .- b.force[:, j])), Tuple(a.drag[:, j]), Tuple(b.drag[:, j]), join(a.its[:, j], " "), join(b.its[:, j], " "), something(findfirst(a.ok[:, j] .!= b.ok[:, j]), size(a.ok, 1) + 1) - 1, p.wall, q.wall); end
end
