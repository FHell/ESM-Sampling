# The solver through time (src/year.jl) on a Newton step at stored centres, capacities free: what is left of the equations and how far the answer still moves, pass by pass (energy norm), beside GMRES.
# usage: julia sectors/scripts/year_test.jl FILE CENTRES.jls steps=1:64 every=8 tied=ties.txt [which=1,3,4] [out=30000] [passes=6] [soft=1e-14]
using SparseArrays, LinearAlgebra, Printf, Serialization
for f in ("network", "centre", "year"); include(joinpath(@__DIR__, "..", "src", f * ".jl")); end; using .SectorNetwork, .Centres, .Years
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2]))
steps = (r = parse.(Int, split(option("steps", "1:24"), ":")); collect(r[1]:parse(Int, option("every", "1")):r[end])); tied = [(String(a), String(b), parse(Float64, x)) for (a, b, x) in split.(readlines(option("tied", "")), '\t')]; BLAS.set_num_threads(Threads.nthreads())
n, _ = ways_out(part_of(read_network(ARGS[1]; tied), steps), parse(Float64, option("out", "30000"))); p = Centres.assemble(n); S = Years.Shape(n, p); nx = size(p.A, 2); nf = nx - length(n.caps); At, Gt = sparse(p.A'), sparse(p.G'); c = deserialize(ARGS[2]).centres
println("limits over the whole time: ", join([l.name for l in n.limits], ", "))
for i in parse.(Int, split(option("which", "1,3,4"), ",")); r = c[i]; x = vcat(vec(r.v), vec(r.e), r.K); w = 1e-3 / r.beta; s = max.(p.G * x .- p.h, 1e-12); d = w ./ s .^ 2; f = -0.9w .* (Gt * (1 ./ s)); b = vcat(f, zeros(size(p.A, 1)))
    times(y) = vcat(Gt * (d .* (p.G * y[1:nx])) .+ At * y[nx+1:end], p.A * y[1:nx]); took = @elapsed F_ = Limited(S, d, parse(Float64, option("soft", "1e-14")) * w ./ max.(abs.(x[1:nf]), 1.0) .^ 2, times); F = F_.y; en(y) = sqrt(sum(d .* (p.G * y[1:nx]) .^ 2))
    @printf("beta %.3g: %.1f s, smallest pivots of the levels' %.0e, of the capacities' matrix %.0e, norm of D up to %.1f\n", r.beta, took, minimum(F.least[1:end-1]), F.least[end], maximum(norm(b.D) for b in F.step)); y = zero(b)
    @printf("  D %.1f %% full, S %.1f %%; pivots by step %s\n", 100maximum(count(!iszero, b.D) / length(b.D) for b in F.step), 100maximum(nnz(b.S) / length(b.S) for b in F.step), join((@sprintf("%.0e", v) for v in F.least), " "))
    for k in 1:parse(Int, option("passes", "6")); q = b .- times(y); t2 = @elapsed z = F_ \ q; y .+= z; u = b .- times(y); @printf("  pass %d: correction %.2e, size %.4e; left: prices %.1e, equations %.1e; %.1f s\n", k, en(z), en(y), norm(u[1:nx] ./ sqrt.(max.(vec(sum(abs2, Gt; dims=2) ) , 1.0)), Inf), norm(u[nx+1:end], Inf), t2); end; end
