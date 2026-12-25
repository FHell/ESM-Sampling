# E76 (X29), step 1 (root environment): a problem file for barrier/scripts straight from a data file, without the reference LP and without the device's set-up (extract_c.jl + extract_capacity.jl need both).
#   nice -n 19 julia --project=. barrier/scripts/extract_series.jl CONFIG OUT.jls [data=FILE.h5] [year=2013] [dt=24] [like=PROBLEM.jls]
# CONFIG: of the campaigns' form; used: data, weather_year, the last level's hours, prices (c_shed, c_dump, c_viol), beta_v, co2_price, storage_long_hours. The file is read by `load_system`, the weather is block means of that
# year as in `historical_weather`, `datamap`. Not used: `build_energy_model` (two linear programs with a dense N x N matrix per angle mode), the weather model, any LP. Terms the polytope does not have are refused.
# OUT.jls: the fields of extract_c.jl and `free` of extract_capacity.jl, in their orders, except: lp and k are NaN (no reference); the capacities that are free stand half way between their bounds, a
# placeholder (capacities: near_optimal.jl, then fix_capacities.jl); states: one state for all four chains (levels and outputs half, no flows), strictly inside after `from_device` with inner > 0; no
# histories, no hcols. phi and cuts are the same constructions as there (`haar_basis`, `gas_merges`, `tree_cuts`), O(N lines).
# like: a problem file of the old way from the same data; every field is compared, at the capacities of that file (`fixed_problem`).
isdefined(@__MODULE__, :Barrier) || include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Serialization, ESMSampling
"the functions of the device code that choose the cuts, by their text: loading them would need the device environment"
module CutTree
for (file, name) in (("device/src/gcell.jl", "gas_merges"), ("device/scripts/ladder_real.jl", "tree_cuts"))
    src = read(joinpath(@__DIR__, "..", "..", split(file, "/")...), String); i = findfirst("function $name(", src)[1]; include_string(@__MODULE__, src[i:findnext("\nend\n", src, i)[end]], file)
end
end
"The problem from a `System`: see the head of this file. cfg: a `Config`."
function series_problem(sys, cfg; year=cfg.weather_year, dt=cfg.levels[end][2])
    ML = ESMSampling; N = sys.N; y = findfirst(==(year), sys.years); y === nothing && error("year $year is not in the data"); 8760 % dt == 0 || error("dt = $dt")
    cfg.brownfield && error("brownfield"); cfg.losses && error("line losses"); cfg.link_losses && error("lossy links"); cfg.thermal == "hard" || error("soft line limits"); isempty(cfg.uc) || error("unit commitment"); cfg.calibrate_beta && error("beta from an LP")
    W = Dict(k => (nodes, map(x -> k == :load ? max(x, 0.0) : clamp(x, 0.0, 1.0), ML.aggregate(X[:, :, y:y], dt)[:, :, 1])) for (k, (nodes, X)) in sys.weather); W[:load][1] == 1:N || error("load is not given at every node in order"); load = copy(W[:load][2]); T = size(load, 2)
    G = sys.gen; mc = isnan(cfg.co2_price) ? G[:mc] : (G[:mc] .- sys.co2_data .* G[:ef]) .+ cfg.co2_price .* G[:ef]
    unode, ucar, umc, gav, kg = Int[], String[], Float64[], Float64[], Float64[]; gens = NamedTuple[]; cren0 = 0.0
    for c in unique(G[:carrier])
        u = findall(==(c), G[:carrier]); allunique(G[:bus][u]) || error("$c twice at a node"); w = get(W, Symbol(c), nothing); w === nothing || w[1] == G[:bus][u] || error("weather of $c at other nodes"); free = all(>(0.5), G[:invest][u])
        for (i, j) in enumerate(u)
            n = G[:bus][j]; hi = G[:kbar][j]; k = free ? hi / 2 : G[:k][j]; A = w === nothing ? fill(G[:avail][j], T) : w[2][i, :]
            if w === nothing; push!(unode, n); push!(ucar, c); push!(umc, mc[j]); push!(gav, G[:avail][j]); push!(kg, k)
            elseif !free; load[n, :] .-= A .* k; cren0 += dt * mc[j] * k * sum(A); end
            free && push!(gens, (; carrier=c, node=n, lo=0.0, hi, cost=G[:capex][j], mc=mc[j], avail=A, unit=w === nothing ? length(unode) : 0, k=NaN, used=k))
        end
    end
    Q = sys.stor; at = Int[]; stores = NamedTuple[]; ks = Float64[]
    for c in unique(Q[:carrier])
        u = findall(==(c), Q[:carrier]); allunique(Q[:bus][u]) || error("$c twice at a node"); free = all(>(0.5), Q[:invest][u])
        for j in u; push!(at, j); push!(ks, free ? Q[:kbar][j] / 2 : Q[:k][j]); free && push!(stores, (; carrier=c, node=Q[:bus][j], lo=0.0, hi=Q[:kbar][j], cost=Q[:capex][j], store=length(at), k=NaN, used=ks[end])); end
    end
    lines, links = collect(zip(sys.line_bus0, sys.line_bus1)), collect(zip(sys.link_bus0, sys.link_bus1)); number = Dict(c => i for (i, c) in enumerate(unique(sys.country))); parts = [ones(Int, N), [number[c] for c in sys.country]]
    cuts = CutTree.tree_cuts(CutTree.gas_merges(N, lines, links, parts)); U, counts, _ = ML.haar_basis(parts; edges=ML.transfer_edges(sys)); phi = size(U, 2) > counts[1] ? sign.(Vector(U[:, counts[1]+1])) : ones(N)      # the first contrast between countries
    C = 4; half(m) = fill(0.5, C, T, m); states = Any[(; label="middle", theta=zeros(C, T, N), omega=half(length(unode)), u=zeros(C, T, length(links)), e=half(length(at)))]
    d = (; N, T, C, dt=Float64(dt), beta=cfg.beta_v, c_shed=cfg.c_shed, c_dump=cfg.c_dump, c_viol=cfg.c_viol, kappa0=1.0, bus0=copy(sys.line_bus0), bus1=copy(sys.line_bus1), lbus0=copy(sys.link_bus0), lbus1=copy(sys.link_bus1), b=copy(sys.line_b), lim=copy(sys.line_s), kcap=copy(sys.link_cap),
         mc=umc, unode, ucar, Acap=kg .* gav, kg, snode=Q[:bus][at], scar=Q[:carrier][at], ks, h=Q[:hours][at], etain=Q[:eta_in][at], etaout=Q[:eta_out][at], qt=Q[:inflow][at], smc=Q[:mc][at], cren=zeros(C), dnet=zeros(1, T, N), phi, obsq=Int[], pairs=NTuple{3,Int}[], cuts,
         hcols=String[], states, config="", gav, long_hours=cfg.storage_long_hours, free=(; gens, stores, load, cren0, lp=(; objective=NaN, capex=NaN, sunk=0.0), brownfield=false, year, config=""))
    return Barrier.fixed_problem(d, [z.used for z in vcat(gens, stores)])
end
"every field of the old file against the new one at the old one's capacities"
function compare(d, old)
    d = Barrier.fixed_problem(d, [z.used for z in vcat(NamedTuple.(old.free.gens), NamedTuple.(old.free.stores))]); worst = 0.0
    gap(a, b) = a isa Number && b isa Number ? (a == b || isnan(a) && isnan(b) ? 0.0 : abs(a - b) / max(abs(a), abs(b))) : a isa Union{AbstractArray,Tuple} && b isa Union{AbstractArray,Tuple} ? (length(a) != length(b) ? Inf : a isa AbstractArray{<:Number} && b isa AbstractArray{<:Number} ? (size(a) == size(b) ? maximum(abs, a .- b; init=0.0) / max(maximum(abs, b; init=0.0), 1e-300) : Inf) : maximum((gap(x, z) for (x, z) in zip(a, b)); init=0.0)) : a == b ? 0.0 : Inf
    function say(name, a, b); g = gap(a, b); worst = max(worst, g); println("  ", rpad(name, 22), g == 0 ? "equal" : "largest difference, relative $g"); end
    for k in keys(old); k in (:free, :states, :hcols, :config) && continue; k == :dnet || k == :cren ? say(k, d[k][1:1, ntuple(_ -> :, ndims(d[k]) - 1)...], old[k][1:1, ntuple(_ -> :, ndims(old[k]) - 1)...]) : say(k, d[k], old[k]); end
    for (L, fields) in ((:gens, (:carrier, :node, :lo, :hi, :cost, :mc, :avail, :unit)), (:stores, (:carrier, :node, :lo, :hi, :cost, :store))), f in fields; say("free.$L.$f", [z[f] for z in d.free[L]], [z[f] for z in old.free[L]]); end
    say("free.load", d.free.load, old.free.load); println("largest of all: $worst; not compared: states, hcols, config, free.lp, k, used"); return worst
end
function main_series(args)
    o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); cfgfile, out = filter(z -> !occursin("=", z), args); bad = setdiff(keys(o), ["data", "year", "dt", "like"]); isempty(bad) || error("options $bad"); cfg = ESMSampling.load_config(cfgfile); data = String(get(o, "data", cfg.data))
    t = @elapsed d = series_problem(ESMSampling.load_system(data), cfg; year=parse(Int, get(o, "year", string(cfg.weather_year))), dt=parse(Int, get(o, "dt", string(cfg.levels[end][2])))); about = "$cfgfile, data $data"; d = merge(d, (; config=about, free=merge(d.free, (; config=about))))
    println("$data: N $(d.N) T $(d.T) dt $(d.dt), year $(d.free.year), beta $(d.beta), shed $(d.c_shed), dump $(d.c_dump); lines $(length(d.b)) (susceptance $(extrema(d.b)), limit $(extrema(d.lim))), links $(length(d.kcap)); load $(round(sum(d.free.load) * d.dt / 1e6; digits=2)) TWh; $(round(t; digits=1)) s")
    for (n, L) in (("gens", d.free.gens), ("stores", d.free.stores)), c in unique(z.carrier for z in L); q = [z for z in L if z.carrier == c]; println("  free $n $c: $(length(q)), hi $(extrema(z.hi for z in q)) sum $(sum(z.hi for z in q)) MW, cost $(extrema(z.cost for z in q)) EUR/MW/a"); end
    for c in unique(d.scar); q = findall(==(c), d.scar); fixed = [i for i in q if !any(z -> z.store == i, d.free.stores)]; isempty(fixed) || println("  fixed stores $c: $(length(fixed)), power $(extrema(d.ks[fixed])) sum $(sum(d.ks[fixed])) MW, hours $(extrema(d.h[fixed])), inflow per rating x eta_out $(extrema(d.qt[fixed] .* d.etaout[fixed]))"); end
    println("  chargers at a node, most: $(maximum(count(i -> d.snode[i] == n && d.etain[i] > 0, eachindex(d.snode)) for n in 1:d.N)); nodes of the cuts: ", join(("$(length(A))+$(length(B))" for (A, B) in d.cuts), " "))
    mkpath(dirname(abspath(out))); serialize(out, d); println("$out: $(round(filesize(out) / 2^20; digits=1)) MB"); haskey(o, "like") && compare(d, deserialize(o["like"])); return nothing
end
abspath(PROGRAM_FILE) == abspath(@__FILE__) && main_series(ARGS)
