# A step's solve in few passes (theory/33_gpu.md §33.7 b, Lemma 116), alone, beside the kernel in use (`solve_step!`); not wired in. The coordinates in layers by their height above the leaves of the elimination tree; the product of a layer's elimination steps is one
# sparse matrix P (columns: the layer), so L^-1 = P_s ... P_1 takes one product per layer, with 256 lanes per step and rows of nearly equal length side by side.   run.sh 4 scripts/layer_solves.jl PATTERN.jls [batches=8760,2920,365] [layers=10,8,5] [lanes=256]      (as own_sizes.jl)
include("own_sizes.jl")
"the ends of s layers of heights with the fewest numbers in their products; cost[a, b]: numbers of a layer of the heights a to b"
function layer_ends(up, col, high, s)
    H = maximum(high); cost = zeros(Int, H, H); for j in eachindex(up); a = high[j]; k = j; far = 0; for b in a:H; while up[k] != 0 && high[up[k]] <= b; k = up[k]; far += 1; end; cost[a, b] += far + col[k]; end; end; for b in 1:H, a in b-1:-1:1; cost[a, b] += cost[a+1, b]; end
    best = cost[1, :]; from = [zeros(Int, H)]; for _ in 2:s; new = copy(best); f = zeros(Int, H); for b in 2:H, a in 2:b; c = best[a-1] + cost[a, b]; c < new[b] && ((new[b], f[b]) = (c, a - 1)); end; push!(from, f); best = new; end
    ends = [H]; for q in s:-1:2; e = from[q][ends[1]]; e == 0 || pushfirst!(ends, e); end; return ends
end
"rows (out, [(number, place of the vector)]) as slices of m lanes, long rows in pieces (places after nx) that a second pass adds up. out: i: v_i += the sum; i > nx: v_i = it; -i: the sum goes to column i of the result"
function slices!(X, rows, m, nx)
    n = [length(r[2]) for r in rows]; cost(c) = (l = sort!([w for k in n for w in (k <= c ? [k] : [fill(c, fld(k, c)); k % c > 0 ? [k % c] : Int[]])]; rev=true); sum(q -> l[q] + 2, 1:m:length(l)) + 8maximum(k -> k <= c ? 0 : cld(k, c), n)); caps = unique(round.(Int, exp.(range(log(8), log(max(9, maximum(n))), 40)))); c = argmin(cost, caps)
    A = Tuple[]; B = Tuple[]; z = 0; for (o, e) in rows; length(e) <= c && (push!(A, (o, e)); continue); q = Tuple{Int,Int}[]; for f in Iterators.partition(e, c); z += 1; push!(A, (nx + z, collect(f))); push!(q, (0, nx + z)); end; push!(B, (o, q)); end; X.most[] = max(X.most[], z)
    for L in (A, B); isempty(L) && continue; sort!(L; by=r -> -length(r[2]), alg=MergeSort)
        for part in Iterators.partition(L, m); w = length(part[1][2]); k = length(part); push!(X.count, k); push!(X.width, w); push!(X.at, length(X.idx)); push!(X.num, L === A ? length(X.from) : -1); append!(X.out, first.(part)); append!(X.out, zeros(Int, m - k)); for q in 1:w, r in part; p, i = q <= length(r[2]) ? r[2][q] : (0, 1); push!(X.idx, i); L === A && push!(X.from, p); end; end; push!(X.pass, length(X.count) + 1); end
end
table() = (; pass=[1], count=Int[], width=Int[], at=Int[], num=Int[], out=Int[], idx=Int[], from=Int[], most=Ref(0))
"the tables: columns of the products (p, rows), the work that makes them (path of a column, places of the entries of L), forward F and backward B, coordinates by layer"
function layered(s, nx, ns, m)
    col = diff(s.Lp); up = [col[j] > 1 ? Int(s.Li[s.Lp[j]+1]) : 0 for j in 1:nx]; high = ones(Int, nx); for j in 1:nx; up[j] == 0 || (high[up[j]] = max(high[up[j]], high[j] + 1)); end; ends = layer_ends(up, col, high, ns); layer = [searchsortedfirst(ends, h) for h in high]; place = zeros(Int, nx)
    p = [1]; rows = Int[]; path = Int[]; pp = [1]; map_ = Int[]; mp = Int[]; for j in 1:nx
        I = [j]; while up[I[end]] != 0 && layer[up[I[end]]] == layer[j]; push!(I, up[I[end]]); end; k = I[end]; r = [I; s.Li[s.Lp[k]+1:s.Lp[k+1]-1]]; place[r] .= eachindex(r); for q in I; push!(path, q); push!(mp, length(map_)); append!(map_, place[s.Li[s.Lp[q]+1:s.Lp[q+1]-1]]); end; append!(rows, r); push!(p, length(rows) + 1); push!(pp, length(path) + 1); end
    F, B = table(), table(); lists = [findall(==(l), layer) for l in eachindex(ends)]; for (l, I) in enumerate(lists)
        D = Dict{Int,Vector{Tuple{Int,Int}}}(); for j in I, z in p[j]:p[j+1]-1; push!(get!(() -> Tuple{Int,Int}[], D, rows[z]), (z, j)); end; slices!(F, [(layer[i] == l ? -i : i, D[i]) for i in sort!(collect(keys(D)))], m, nx); push!(F.pass, 0); end      # 0: end of a layer
    for I in reverse(lists); slices!(B, [(-j, [(z, rows[z]) for z in p[j]:p[j+1]-1]) for j in I], m, nx); push!(B.pass, 0); end
    return (; n=length(rows), p, path, pp, map=map_, mp, F, B, order=reduce(vcat, reverse(lists)), op=cumsum([1; length.(reverse(lists))]), sizes=length.(lists), most=max(F.most[], B.most[]))
end
"P (number, place) <- the columns of the products for the steps o + 1, ...: one lane per column, which goes up its path"
function products!(P, L, S, X, o)
    j = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); t = o + s_; j < length(X.p) || return
    @inbounds begin; a = Int(X.p[j]) - 1; for z in a+1:X.p[j+1]-1; P[z, s_] = 0.0; end; P[a+1, s_] = 1.0; for (k, z) in enumerate(X.pp[j]:X.pp[j+1]-1); q = Int(X.path[z]); d = Int(S.Lp[q]); x = P[a+k, s_] / L[d, t]; P[a+k, s_] = x; m = Int(X.mp[z]) - d; for e in d+1:S.Lp[q+1]-1; i = a + X.map[m+e]; P[i, s_] = muladd(-L[e, t], x, P[i, s_]); end; end; end; return
end
function along!(V, P, from, o); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s_ = Int(blockIdx().y); @inbounds i <= length(from) && (z = Int(from[i]); V[i, o+s_] = z == 0 ? 0.0 : P[z, s_]); return; end
@inline eight(r, val, v, idx, o, a, n, t) = (i = ntuple(b -> (@inbounds idx[a+(b-1)*n]), Val(8)); g = ntuple(b -> (@inbounds val[o+(b-1)*n, t]), Val(8)); BG.chain_(r, g, ntuple(b -> (@inbounds v[i[b]]), Val(8))))
"one direction: x[i, t] <- the results of the lanes' rows with out = -i. back: every layer first takes what the forward direction left of it (x), and its results are read by the layers after it"
@inline function sweep!(v, x, y, X, val, order, op, t, m, back)
    l = Int(threadIdx().x); q = 1; k = 1; c = 1
    @inbounds while k < length(op)
        if back; BG.@mine i op[k] op[k+1] - 1 m (v[order[i]] = x[order[i], t]); sync_threads(); end
        while X.pass[q+1] != 0; e = Int(X.pass[q+1]); while c < e; if l <= X.count[c]; n = Int(X.count[c]); w = Int(X.width[c]); a = Int(X.at[c]) + l; o = Int(X.num[c]) + l; sums = X.num[c] < 0; r = 0.0; h = 0
                    if sums; while h < w; X.idx[a+h*n] > 1 && (r += v[X.idx[a+h*n]]); h += 1; end
                    else; while h + 7 < w; r = eight(r, val, v, X.idx, o + h * n, a + h * n, n, t); h += 8; end; while h < w; r = muladd(val[o+h*n, t], v[X.idx[a+h*n]], r); h += 1; end; end
                    i = Int(X.out[(c-1)*m+l]); i < 0 ? (y[-i, t] = r) : i > size(x, 1) ? (v[i] = r) : (v[i] += r); end; c += 1; end; q += 1; sync_threads(); end
        q += 1; if back; BG.@mine i op[k] op[k+1] - 1 m (v[order[i]] = y[order[i], t]); sync_threads(); end; k += 1
    end; return
end
function layers!(z, x, b, X, Fv, Bv, ::Val{m}) where m
    t = Int(blockIdx().x); nx = size(b, 1); v = BG.shared(nx + X.most, 0); BG.@mine i nx m (@inbounds v[i] = b[i, t]); sync_threads(); sweep!(v, x, x, X.F, Fv, X.order, X.op, t, m, false); sweep!(v, x, z, X.B, Bv, X.order, X.op, t, m, true); return
end
function main2(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); s = d.step; nx = d.dims.nx; nn = length(s.Li); R = [Tuple{Int,Int}[] for _ in 1:nx]; for j in 1:nx, p in s.Lp[j]+1:s.Lp[j+1]-1; push!(R[s.Li[p]], (j, p)); end; list(k, v) = parse.(Int, split(get(o, k, v), ",")); m = parse(Int, get(o, "lanes", "256"))
    s = merge(s, (; Rp=cumsum([1; length.(R)]), Rj=[x[1] for r in R for x in r], Rpos=[x[2] for r in R for x in r])); println(CUDA.name(CUDA.device()), ", nx $nx, numbers of a factor $nn, $m lanes"); f = BG.factor_table(s); G = BG.gpu((; f.n, f.ep, f.ents, f.pp, a=f.a, b=f.b, f.cp, f.cols, f.op, f.off, f.oc)); isdiag = falses(nn); isdiag[s.Lp[1:nx]] .= true
    F, B, lists = BG.passes(s); st = BG.block_starts(lists); (tf, ff), (tb, fb) = BG.tables(F, st), BG.tables(B, st); code(from) = CuArray(Int32.([f == ONE ? 0 : isdiag[f] ? -f : f for f in from])); pos = reduce(vcat, vec.(BG.block_positions.(Ref(s), lists))); S = BG.gpu((; nx, Lp=s.Lp, Li=s.Li, F=tf, B=tb)); D = BG.gpu((; n=length(lists), size=length.(lists), start=st[1:end-1], pos)); Fc, Bc = code(ff), code(fb)
    for N in list("batches", "8760,2920,365")
        z_(n) = CUDA.zeros(Float64, n, N); M0 = CuArray(d.Mx); L = M0[:, [mod1(t, size(d.Mx, 2)) for t in 1:N]] .* CuArray(1 .+ 0.001 .* (1:N))'; bad = CUDA.zeros(Int32, N); @cuda threads=NL blocks=N eliminate!(L, bad, S, G); K = (; Fv=z_(length(Fc)), Bv=z_(length(Bc)), W=z_(Int(st[end])))
        old() = (@cuda threads=NL blocks=(N, length(lists)) shmem=8NL * NL BG.invert_kernel!(K.W, L, D); for (V, c) in ((K.Fv, Fc), (K.Bv, Bc)); @cuda threads=NL blocks=(cld(length(c), NL), N) BG.gather_kernel!(V, L, c); end); ms(old); t_old = median([ms(old) for _ in 1:5]); x, y, w, b = z_(nx), z_(nx), z_(nx), CUDA.randn(Float64, nx, N)
        run_() = ms(() -> @cuda threads=NL blocks=N shmem=8 * (nx + NL + 1) one_solve!(x, b, S, K, nx)); run_(); u = median([run_() for _ in 1:15]); @printf("batch %d; in use: blocks and tables %.1f ms, one solve %.2f ms, %.2f GB; steps that need caps %d\n", N, t_old, u, BG.bytes(K) / 1e9, sum(Array(bad))); foreach(CUDA.unsafe_free!, K)
        for ns in list("layers", "10,8,5")
            X = layered(s, nx, ns, m); g = BG.gpu((; X.p, X.path, X.pp, X.map, X.mp, F=Base.structdiff(X.F, (; most=0)), B=Base.structdiff(X.B, (; most=0)), X.order, X.op, X.most)); V = (z_(length(X.F.from)), z_(length(X.B.from))); piece = min(N, 512); P = CUDA.zeros(Float64, X.n, piece); worth(T) = sum(i -> T.width[i] + 1, eachindex(T.width))
            new() = for o in 0:piece:N-1; n = min(piece, N - o); @cuda threads=NL blocks=(cld(nx, NL), n) products!(P, L, S, g, o); for (v, c) in zip(V, (g.F.from, g.B.from)); @cuda threads=NL blocks=(cld(length(c), NL), n) along!(v, P, c, o); end; end; ms(new); t_new = median([ms(new) for _ in 1:5])
            go() = ms(() -> BG.large(layers!, y, w, b, g, V..., Val(m); threads=m, blocks=N, shmem=8 * (nx + X.most))); go(); u2 = median([go() for _ in 1:15]); ok = Array(bad) .== 0; e = maximum(abs.(Array(y .- x)); dims=1) ./ maximum(abs.(Array(x)); dims=1)
            @printf("  %d layers of %s: numbers %.2f of the factor's, with padding %.2f and %.2f; passes %d and %d, numbers one after the other %d and %d; products and tables %.1f ms, one solve %.2f ms, %.2f GB; from the answers in use %.1e in the median, %.1e at most (steps without caps); over 120 solves %.0f ms saved per round\n", length(X.sizes), X.sizes, X.n / nn, length(X.F.from) / nn, length(X.B.from) / nn, count(>(0), X.F.pass) - 1, count(>(0), X.B.pass) - 1, worth(X.F), worth(X.B), t_new, u2, (sizeof(V[1]) + sizeof(V[2])) / 1e9, median(e[ok']), maximum(e[ok']), 120 * (u - u2) + t_old - t_new); flush(stdout); foreach(CUDA.unsafe_free!, V); CUDA.unsafe_free!(P)
        end; foreach(CUDA.unsafe_free!, (L, x, y, w, b))
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && main2(ARGS)
