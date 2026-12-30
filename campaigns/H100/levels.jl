# theory/scripts/check_crowding.jl with the states read straight into their places (states x coordinates): the original holds them three times over for a while, more than a node has at 1 730 nodes hourly. The rest is its own text, run as it is.   julia levels.jl stores PROBLEM.jls STATES_A.f32 STATES_B.f32
const FILE = joinpath(pwd(), "theory", "scripts", "check_crowding.jl")
"the last 80 % of the states of both runs, as [states(fa, n) states(fb, n)] transposed; and how many are of the first"
function both(fa, fb, n; batch=16)
    K = [filesize(f) ÷ 4n for f in (fa, fb)]; from = ceil.(Int, 0.2 .* K); m = K .- from; X = Matrix{Float32}(undef, sum(m), n); at = 0; Y = Matrix{Float32}(undef, n, batch); parts = collect(Iterators.partition(1:n, 1 << 16))
    for (f, a, c) in zip((fa, fb), from, m); open(f) do io
        seek(io, 4n * a); for J in Iterators.partition(1:c, batch); read!(io, @view Y[:, 1:length(J)]); Threads.@threads for p in parts; for i in p, j in 1:length(J); @inbounds X[at+J[j], i] = Y[i, j]; end; end; end; end; at += c; end
    return X, m[1]
end
text = read(FILE, String); old = "XA, XB = states(fa, n), states(fb, n); KA = size(XA, 2); X = permutedims([XA XB]); XA = XB = nothing; K = size(X, 1)"; count(old, text) == 1 || error("$FILE is not as expected")
include_string(Main, replace(text, old => "X, KA = both(fa, fb, n); K = size(X, 1)", "@__DIR__" => repr(dirname(FILE))), FILE)
