# Widths and one stiff direction for `direction=` of capacity_steps.jl from the curvature at the centre of the capacity solver (theory/27 par. 27.11): no run, no unit type named.
#   nice -n 19 julia --project=. barrier/scripts/widths_from_curvature.jl WIDTHS.txt FREE.jls OUT.jls factor=20.9 r=2.93e-4
# WIDTHS: written by theory/scripts (header with rho; per capacity in the order of `free_caps`: carrier, node, width of z in MW, w in MW, direction in units of the widths). FREE: the problem with free capacities.
# w is made here from r, factor and the costs and compared with the file's; the direction is scaled to length 1 again (the file has 8 digits).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); using Serialization, Printf, LinearAlgebra
const BR = Barrier
function main(args)
    file, free, out = filter(z -> !occursin("=", z), args); o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); r, factor = parse(Float64, o["r"]), parse(Float64, o["factor"]); d = deserialize(free); d = merge(d, (; beta=factor .* d.beta)); caps = BR.free_caps(d)
    L = readlines(file); rho = parse(Float64, match(r"rho ([0-9.eE+-]+)", L[1])[1]); q = split.(filter(z -> !startswith(z, "#") && !isempty(z), L)); length(q) == length(caps) || error("$(length(q)) rows, $(length(caps)) capacities")
    [(z[1], z[2]) for z in q] == [(z.carrier, string(z.node)) for z in caps] || error("other capacities, or another order"); D, w0, v = (parse.(Float64, getindex.(q, i)) for i in 3:5); beta = BR.weigh(BR.free_dispatch(d, fill(1.0, length(caps))).R.sys, "zero").beta
    w = [1 / (r * beta * z.cost) for z in caps]; e = maximum(abs, w ./ w0 .- 1); e < 1e-4 || error("w differs by $e: another r, factor or cost"); n = norm(v); abs(n - 1) < 1e-5 || error("direction of length $n"); all(>(0), D) && 0 < rho <= 1 || error("widths or rho")
    serialize(out, (; caps, D, q=v ./ n, rho, w, args)); @printf("%d capacities, beta %.4g, r %.4g: k / (r beta) = %.3g EUR; rho %.4f, w as in the file to %.0e; widths %.3g to %.3g MW -> %s\n", length(caps), beta, r, length(caps) / (r * beta), rho, e, extrema(D)..., out)
end
main(ARGS)
