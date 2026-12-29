# Whether the contrasts that push a start (push= and push_problem= of search.jl) are the same quantities at two time steps, and how far starts lie from a chain in their spreads. CPU alone.
#   run.sh 4 scripts/contrasts.jl PROBLEM.jls COARSE.jls STATES.f32 cuts=2,4,.. [fine=STATES2.f32] [start=OUT.jls] [like=OUT2.jls] [states=40]       STATES: of COARSE, whose steps are longer; fine: states of PROBLEM; start, like: ends of searches (search.jl) for PROBLEM and for COARSE
# fine: its last state is averaged to the steps of COARSE (units: mean of the steps; levels: that at the first of them); both problems' contrasts of it have to agree. With start and like (and fine): the median over the contrasts of |start - mean| / spread, mean and spread of the chain's own states (those of fine), has to be at least that of like in STATES; else, or with fewer than `states` states, exit 4.
include("centre_host.jl"); using Serialization, Printf, Statistics
function last_state(file, n); x = zeros(Float32, n); m = filesize(file) ÷ 4n; open(io -> (seek(io, 4n * (m - 1)); read!(io, x)), file); return Float64.(x); end
function each_value(file, G); n = size(G, 1); m = filesize(file) ÷ 4n; x = zeros(Float32, n); V = zeros(size(G, 2), m); open(io -> for i in 1:m; read!(io, x); V[:, i] .= G' * x; end, file); return V; end
function averaged(R, Q, x)
    r, z = divrem(R.d.T, Q.d.T); z == 0 || error("steps"); y = zeros(Host.ncoord(Q.sys.P)); a, b = R.idx, Q.idx
    for t in 1:Q.d.T; J = r*(t-1)+1:r*t; for i in axes(b.unit, 1); y[b.unit[i, t]] = mean(x[a.unit[i, s]] for s in J); end; for q in axes(b.lev, 1); y[b.lev[q, t]] = x[a.lev[q, J[1]]] / r; end; end; return y      # a level counts in power times steps
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("cuts", "fine", "start", "like", "states")), keys(o)) || error("options"); cuts = parse.(Int, split(o["cuts"], ",")); num_states = parse(Int, get(o, "states", "40")); d, e = deserialize(a[1]), deserialize(a[2]); why = other_contrasts(d, e, cuts); why === nothing || error("the problems have other $why")
    R, Q = Host.real_system(d; burn=false), Host.real_system(e; burn=false); (names, G), (n2, H) = Host.contrasts(R, cuts), Host.contrasts(Q, cuts); names == n2 || error("names"); V = each_value(a[3], H); m, sd = vec(mean(V; dims=2)), vec(std(V; dims=2)); println("T $(d.T) and $(e.T), $(size(V, 2)) states of the longer steps, all contrasts in TWh"); w = nothing
    if haskey(o, "fine")
        x = last_state(o["fine"], size(G, 1)); g, h = G' * x, H' * averaged(R, Q, x); println("one state in both: contrast | its own steps | averaged | difference in spreads"); foreach(j -> @printf("  %-6s | %.6g | %.6g | %.2g\n", names[j], g[j], h[j], (h[j] - g[j]) / sd[j]), eachindex(names)); W = each_value(o["fine"], G); w = vec(mean(W; dims=2))
        println("contrast | mean, spread of STATES | mean of $(size(W, 2)) states of PROBLEM, off in spreads"); foreach(j -> @printf("  %-6s | %.6g %.3g | %.6g %.2f\n", names[j], m[j], sd[j], w[j], (w[j] - m[j]) / sd[j]), eachindex(names))
    end
    all(k -> haskey(o, k), ("fine", "start", "like")) || return; B, B2 = G' * deserialize(o["start"]).x, H' * deserialize(o["like"]).x; sw = vec(std(W; dims=2)); n = size(W, 2); near, like = abs.(B .- w) ./ sw, abs.(B2 .- m) ./ sd
    println("distance of a start from the chain | start: B - A of PROBLEM, spread of its own $n states, distance (in the spreads of STATES) | like: B - A of COARSE, spread, distance"); foreach(j -> @printf("  %-6s | %+.5g %.3g %.1f (%.1f) | %+.5g %.3g %.1f\n", names[j], B[j] - w[j], sw[j], near[j], abs(B[j] - w[j]) / sd[j], B2[j] - m[j], sd[j], like[j]), eachindex(names))
    a_, b_ = median(near), median(like); @printf("median of the distances: %.2f, to be at least %.2f: %s\n", a_, b_, a_ >= b_ ? "FAR ENOUGH" : "TOO NEAR"); n >= num_states || println("ONLY $n STATES: at least $num_states wanted"); a_ >= b_ && n >= num_states || exit(4)
end
main(ARGS)
