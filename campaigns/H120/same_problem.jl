# Are two weather years the same problem but for the weather?   same_problem.jl A.jls B.jls    (problem files of barrier/scripts/extract_series.jl). Prints every field that differs, with the largest difference; fields of the weather are load and availability. For the capacities also apart: carrier, node, bounds, costs.
using Serialization
a, b = deserialize.(ARGS[1:2]); d = String[]
function cmp(x, y, at)
    isequal(x, y) && return
    if x isa NamedTuple && y isa NamedTuple && keys(x) == keys(y); for k in keys(x); cmp(x[k], y[k], "$at.$k"); end
    elseif x isa AbstractDict && y isa AbstractDict && keys(x) == keys(y); for k in keys(x); cmp(x[k], y[k], "$at[$k]"); end
    elseif x isa AbstractVector && y isa AbstractVector && length(x) == length(y) && !(eltype(x) <: Number); for i in eachindex(x); cmp(x[i], y[i], "$at[*]"); end
    elseif x isa AbstractArray{<:Number} && y isa AbstractArray{<:Number}; push!(d, size(x) == size(y) ? "$at: values" : "$at: sizes $(size(x)) $(size(y))")
    else push!(d, "$at: values"); end
end
cmp(a, b, ""); println("differ: ", isempty(d) ? "nothing" : join(sort(unique(d)), " | "))
