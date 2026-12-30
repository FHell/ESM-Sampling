# 34 §§34.3 to 34.6. extract_steps.jl OUT name1 RECORD1.jls name2 RECORD2.jls ...     records of capacity_chain.jl as plain Float64 files
using Serialization
for (name, f) in zip(ARGS[2:2:end], ARGS[3:2:end])
    q = deserialize(f); d = joinpath(ARGS[1], name); mkpath(d); w = q.law.w; D = q.widths[end][2]; wall = hasproperty(q.law, :wall) && !isempty(q.law.wall) ? q.law.wall : w
    for (n, x) in (("kap", q.kap), ("vel", q.vel), ("force", q.force), ("s", Float64.(q.s)), ("ran", Float64.(vec(any(q.ok; dims=1)))), ("w", w), ("wall", wall), ("D", D), ("q", vec(q.law.q)), ("K", q.K), ("cost", [Float64(c.cost) for c in q.caps]), ("hi", [Float64(c.hi) for c in q.caps]), ("rb", [q.set.r, q.beta, q.law.rho[1]])); write(joinpath(d, n), x); end
    write(joinpath(d, "car"), join([string(c.carrier) for c in q.caps], "\n")); println(name, " ", size(q.kap), " with rounds ", count(any(q.ok; dims=1)), " eps ", q.set.eps, " wall thick ", wall != w, " F used ", size(q.state.Fs))
end
