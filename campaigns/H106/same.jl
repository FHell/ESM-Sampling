# H106, first: without the wall the step is the old one: 40 steps equal to H104's share_505, bit by bit.   julia campaigns/H106/same.jl RUNS
using Serialization
a, b = (deserialize(joinpath(ARGS[1], f)) for f in ("H106/same/share_505.jls", "H104/run/share_505.jls")); n = size(a.kap, 2); println("columns $n"); for k in (:kap, :vel, :force, :s, :its, :cost); x, y = getfield(a, k), getfield(b, k); r = 1:ndims(x); y = selectdim(y, ndims(y), 1:n); println(k, ": equal ", isequal(x, y), ", largest relative difference ", maximum(abs, x .- y) / maximum(abs, y)); end
