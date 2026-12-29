# 27 §27.11: the file for direction= of the capacity steps from the model law (check_few_solves.py out=), with m stiff directions; no unit type named.
#   julia --project=. theory/scripts/make_direction.jl LAW.f64 RECORD.jls OUT.jls [m=1] [wide=Inf]      wide: widths of at most so many w (X56: single wide units ran hot at 0.15 from 40 w on); RECORD: of capacity_steps.jl for the same problem, for the capacities' order and w
using Serialization, LinearAlgebra, Printf
a = filter(z -> !occursin("=", z), ARGS); o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); m = parse(Int, get(o, "m", "1")); wide = parse(Float64, get(o, "wide", "Inf")); q = deserialize(a[2]); f = open(a[1]); k, n = read(f, Int64), read(f, Int64)
D, w, rho, Q = read!(f, zeros(k)), read!(f, zeros(k)), read!(f, zeros(n)), read!(f, zeros(k, n)); k == length(q.caps) && maximum(abs, w ./ q.law.w .- 1) < 1e-4 || error("another problem, r or beta"); 1 <= m <= n || error("m"); all(>(0), D) || error("widths")
D0 = copy(D); D .= min.(D, wide .* w); Q .*= D ./ D0      # the directions stay the same in MW; made orthonormal again below
Q = Matrix(qr(Q[:, 1:m]).Q) .* sign.(diag(qr(Q[:, 1:m]).R))'; e = maximum(abs, Q'Q - I); e < 1e-12 || error("not orthonormal: $e"); rho = clamp.(rho[1:m], 1e-6, 1.0)
serialize(a[3], (; q.caps, D, q=m == 1 ? Q[:, 1] : Q, rho=m == 1 ? rho[1] : rho, w=Float64.(q.law.w), args=ARGS)); @printf("%d capacities, %d shortened, %d directions, rho %s, widths %.3g to %.3g MW -> %s\n", k, count(D .< D0), m, join(round.(rho; sigdigits=3), " "), extrema(D)..., a[3])
