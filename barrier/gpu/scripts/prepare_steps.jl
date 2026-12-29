# What capacity steps on the GPU (scripts/capacity_chain.jl) need beside the CPU's record: the fixed data of the problem with the record's blocks (`fixed`), the parts of the grid for labels of single stores, and what a capacity moves: rows of the limits, levels' upper limits, parts of the price sums (`moved_limits` of src/capacity.jl). Once per start, on the CPU.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/prepare_steps.jl RECORD.jls OUT.jls [zones=64] [data=FILE near=FILE] [alpha=A] [k=K] (default: those of RECORD)       RECORD: of barrier/scripts/capacity_steps.jl, any step; STEPS=0 there makes a start
include("cpu_side.jl"); include("steps_side.jl")
"series (rows of a matrix) without repetitions: the different ones, and for every row which it is"
function distinct(v); at = Dict{Vector{Float64},Int}(); n = [get!(at, x, length(at) + 1) for x in v]; u = Vector{Vector{Float64}}(undef, length(at)); for (x, i) in at; u[i] = x; end; return permutedims(reduce(hcat, u)), n; end
"""
H of a0 = a00 + H c for the card. A limit of the grid has to stand in the same row of every step, one of a level has to be the upper one of all steps.
rows, p, cap, prof: `constants_kernel!`, terms in the order of the capacities, as `constants!` adds them; base: series of a00. parts: `price_kernel!`, those of a capacity one after the other as in `price_sums`; store > 0: the upper limit of its level.
"""
function moved(F, lp)
    (; T, nx, mx) = lp; at = invperm(lp.pl.lperm); profs = Vector{Float64}[]; terms = Dict{Int,Vector{Tuple{Int,Int}}}(); up = Tuple{Int,Int,Float64,Float64}[]; part = (; cap=Int[], prof=Int[], n=Int[], row=Int[], store=Int[])
    for (j, L) in enumerate(F.parts), (A, h) in L
        push!(profs, h); push!(part.cap, j); push!(part.prof, length(profs)); push!(part.n, size(A, 1))
        for b in axes(A, 1)
            a = at[A[b, :]]
            if a[1] <= mx * T; r = a[1]; r <= mx && a == r .+ mx .* (0:T-1) || error("a limit that is not in one row"); push!(get!(terms, r, []), (j, length(profs))); push!(part.row, r); push!(part.store, 0)
            else; q = fld1((a[1] - mx * T + 1) ÷ 2, T); a == mx * T .+ 2 .* ((q - 1) * T .+ (1:T)) && allequal(h) && allequal(F.a00[A[b, :]]) || error("a level's limit that changes over the year"); push!(up, (j, q, F.a00[A[b, 1]], h[1])); push!(part.row, 0); push!(part.store, q); end
        end
    end
    allunique(z[2] for z in up) || error("two capacities at one level"); rows = sort!(collect(keys(terms))); prof, n = distinct(profs); base, row_base = distinct([F.a00[lp.pl.lperm[r .+ mx .* (0:T-1)]] for r in rows]); l = [terms[r] for r in rows]; ptr(n) = cumsum([1; n])
    return (; rows, row_base, base, row_p=ptr(length.(l)), row_cap=[z[1] for x in l for z in x], row_prof=[n[z[2]] for x in l for z in x], prof, part_cap=part.cap, part_prof=n[part.prof], part_p=ptr(part.n), part_row=part.row, part_store=part.store, up)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("zones", "data", "near", "alpha", "k")), keys(o)) || error("options"); t0 = time(); s = deserialize(a[1]); num(k) = parse(Float64, get(o, String(k), string(getfield(s.set, k)))); s = merge(s, (; set=merge(s.set, (; alpha=num(:alpha), k=num(:k))))); zones = parse(Int, get(o, "zones", "64")); d, F, _ = free_problem(s, o); sys = F.R.sys
    P = BR.weigh(sys, "zero"); P = BR.Polytope(P.A, BR.constants!(copy(F.a00), F, s.state.kap), P.c, P.b, P.beta); lp = BR.LocalPlan(sys, P); x0 = similar(s.state.x); x0[lp.pl.S.perm] .= s.state.x; C = BR.Chain(lp, x0; s.set.k, s.set.seed, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    opts = (; zones, split=true, sums=true, zsums=true, forces=true); G = BR.Gauss(C; s.set.alpha, lines=reduce(vcat, BR.PairMoves(lp.pl, sys.lines).groups), sys, cg=(; s.set.tol, region=s.blocks, opts..., tiny=true, anew=5, soft=true, few=16, levels=true)); X = fixed(G)      # as stage_c.jl has them for new runs
    K = BR.Cheap(C, sys, s.blocks; opts..., dense=48, few=typemax(Int)); K.stores == X.stores || error("stores in another order"); lists = (e = cumsum(X.blocks); [collect(i-b+1:i) for (i, b) in zip(e, X.blocks)])      # few: all labels are parts of the grid
    H = moved(F, lp); beta = P.beta; big = beta * F.R.d.dt * (F.R.d.c_shed + 20 * 160); caps = s.caps; steps = (; H..., F.K, F.const_, beta, big, lo=[z.lo for z in caps], hi=[z.hi for z in caps], cost=[z.cost for z in caps], kind=[z.carrier for z in caps])
    beta == s.beta && F.K == s.K || error("another problem than the record's")
    serialize(a[2] * ".tmp", (; X..., zones, base=copy(K.coarse.zone), lists, steps, from=abspath(a[1]))); mv(a[2] * ".tmp", a[2]; force=true)
    @printf("%s: T %d, coordinates %d, limits %d, stores %d, coarse vectors %d; %d capacities move %d rows of %d (%d constant series, %d factors) and %d levels; %.2f GB, process %.1f GB, %.0f s\n", a[2], d.T, length(s.state.x), length(X.a0), X.dims.ns, X.dims.r, length(caps), length(H.rows), X.dims.mx, size(H.base, 1), size(H.prof, 1), length(H.up), filesize(a[2]) / 1e9, Sys.maxrss() / 1e9, time() - t0)
end
main(ARGS)
