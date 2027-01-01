# S1: the centre of the program with free capacities: the minimum of  cost - (1/beta) sum of log(distance to every limit),  by primal-dual steps of Newton's method with a direct solve. The reference for the solvers to come: small pieces only.
# Each limit has its price z = 1/(beta distance), so prices come with the centre, and cost - bound = (number of limits)/beta: its own certificate, as far as the equations are solved.
# A centre is reached when the errors of all limits together (the length of distance x price x beta - 1, the distance to the centre in spreads) are below 0.01, or no longer fall: a bound on each alone leaves cheap capacities a spread away.
module Centres
using ..SectorNetwork, SparseArrays, LinearAlgebra, Printf, Serialization
using LinearAlgebra: ZeroPivotException
export centre, ways_out
const N = SectorNetwork; const START = [1.0, 1.0]; const ACC = Ref(0.0); const TALK = Ref(false); const SOFT = Ref(1e-6); const ENOUGH = Ref(1e-11); const CLOSE = Ref(1e-6)
"""
Every balance gets a way out in both directions at `price` (EUR/MWh, EUR/t), unless an unlimited generator gives one at a finite cost. Not free: a free dump at the balance of CO2 in the air would undo the limit on emissions. Returns the program and the list (bus kind, balances without supply, without dump).
"""
function ways_out(n::Network, price)
    nu, T = length(n.unit), n.T; up, down = falses(length(n.bus)), falses(length(n.bus))
    for (b, u, c) in zip(findnz(n.B)...); n.unit[u].part == :generator && n.cap[u] == 0 || continue; for (x, inf) in ((n.hi[u, 1], Inf), (n.lo[u, 1], -Inf)); x == inf && (c * sign(inf) > 0 ? (up[b] = true) : (down[b] = true)); end; end
    P, M = findall(.!up), findall(.!down); k = length(P) + length(M); k == 0 && return n, NamedTuple[]
    more(s, x) = (o = size(s.values, 1); N.Series(vcat(s.of, fill(o + 1, k)), vcat(s.values, fill(x, 1, T))))
    unit = vcat(n.unit, [(; name=n.bus[b] * " short", part=:short, carrier=n.buskind[b], at=b) for b in P], [(; name=n.bus[b] * " dump", part=:dump, carrier=n.buskind[b], at=b) for b in M]); wider(A) = hcat(A, spzeros(size(A, 1), k)); B = hcat(n.B, sparse(vcat(P, M), 1:k, vcat(ones(length(P)), -ones(length(M))), length(n.bus), k))
    list = [(; kind, of=count(==(kind), n.buskind), no_supply=count(b -> n.buskind[b] == kind, P), no_dump=count(b -> n.buskind[b] == kind, M)) for kind in unique(n.buskind)]
    f(s) = getfield(n, s); new = Dict(:unit => unit, :lo => more(n.lo, 0.0), :hi => more(n.hi, Inf), :size => vcat(n.size, ones(k)), :cap => vcat(n.cap, zeros(Int, k)), :mc => more(n.mc, price), :B => B, :X => wider(n.X), :C => wider(n.C)); return Network((get(new, s, f(s)) for s in fieldnames(Network))...), list
end

"the program as min c x, A x = b, G x >= h; x = flows (u + nu (t - 1)), levels, capacities. Money in 1000 EUR."
function assemble(n::Network)
    T, nu, ns, nk, nb = n.T, length(n.unit), length(n.level), length(n.caps), length(n.bus); V(u, t) = u + nu * (t - 1); L(s, t) = nu * T + s + ns * (t - 1); Q(k) = (nu + ns) * T + k; nx = (nu + ns) * T + nk; c = zeros(nx); for u in 1:nu, t in 1:T; c[V(u, t)] = 1e-3n.w[t] * n.mc[u, t]; end; for k in 1:nk; c[Q(k)] = 1e-3n.caps[k].cost; end
    I, J, X = Int[], Int[], Float64[]; b = Float64[]; put(i, j, x) = (push!(I, i); push!(J, j); push!(X, x)); bu, bb, bx = findnz(n.B); cs, cu, cx = findnz(n.C); xc, xu, xx = findnz(n.X)
    for t in 1:T; for (i, u, x) in zip(bb === bu ? bu : bu, bb, bx); put(i + nb * (t - 1), V(u, t), x); end; for (i, u, x) in n.varying; put(i + nb * (t - 1), V(u, t), x[t]); end; append!(b, n.load[:, t]); end; o = nb * T
    for t in 1:T, s in 1:ns; i = o + s + ns * (t - 1); put(i, L(s, t), 1.0); r = n.wl[t] * n.inflow[s, t]; t > 1 ? put(i, L(s, t - 1), -n.keep[s, t]) : n.cyclic[s] ? put(i, L(s, T), -n.keep[s, 1]) : (r += n.keep[s, 1] * n.first[s]); push!(b, r); end; for t in 1:T, (s, u, x) in zip(cs, cu, cx); put(o + s + ns * (t - 1), V(u, t), -n.wl[t] * x); end; o += ns * T
    nc = size(n.X, 1); for t in 1:T, (i, u, x) in zip(xc, xu, xx); put(o + i + nc * (t - 1), V(u, t), x); end; append!(b, zeros(nc * T)); o += nc * T
    GI, GJ, GX, h = Int[], Int[], Float64[], Float64[]; fixed = Tuple{Int,Float64}[]; gut(j, x, k, y, r) = (push!(h, r); i = length(h); push!(GI, i); push!(GJ, j); push!(GX, x); k > 0 && y != 0 && (push!(GI, i); push!(GJ, k); push!(GX, y)))
    # a capacity with equal floor and ceiling is a number (one of size 0 leaves its flows and levels no room: they are fixed)
    function bound(j, lo, hi, s, k); k > 0 && n.caps[k].lo == n.caps[k].hi && (s *= n.caps[k].lo; k = 0); if k == 0 && lo * s == hi * s; push!(fixed, (j, lo * s)); return; end; if k > 0 && lo == hi; put(o + 1, j, 1.0); lo == 0 || put(o + 1, Q(k), -lo * s); push!(b, 0.0); o += 1; return; end
        isfinite(lo) && (k == 0 ? gut(j, 1.0, 0, 0.0, lo * s) : gut(j, 1.0, Q(k), -lo * s, 0.0)); isfinite(hi) && (k == 0 ? gut(j, -1.0, 0, 0.0, -hi * s) : gut(j, -1.0, Q(k), hi * s, 0.0)); end
    for t in 1:T; for u in 1:nu; bound(V(u, t), n.lo[u, t], n.hi[u, t], n.size[u], n.cap[u]); end; for s in 1:ns; bound(L(s, t), n.levello[s, t], n.levelhi[s, t], n.levelsize[s], n.levelcap[s]); end; end
    for s in 1:ns; n.cyclic[s] && n.levelcap[s] == 0 && all(t -> n.levello[s, t] == -Inf && n.levelhi[s, t] == Inf && n.keep[s, t] == 1, 1:T) && push!(fixed, (L(s, T), 0.0)); end      # known up to a constant only: the store is "the sum over the whole time is zero"
    for (k, q) in enumerate(n.caps); bound(Q(k), q.lo, q.hi, 1.0, 0); end
    for l in n.limits; g = l.less ? -1.0 : 1.0; z = 1 / maximum(abs, vcat(collect(values(l.unit)), collect(values(l.last)), collect(values(l.cap)))); i = length(h) + 1; push!(h, g * z * l.bound); for (u, x) in l.unit, t in 1:T; push!(GI, i); push!(GJ, V(u, t)); push!(GX, g * z * x * n.wg[t]); end; for (s, x) in l.last; push!(GI, i); push!(GJ, L(s, T)); push!(GX, g * z * x); end; for (k, x) in l.cap; push!(GI, i); push!(GJ, Q(k)); push!(GX, g * z * x); end; end
    for (j, x) in fixed; o += 1; put(o, j, 1.0); push!(b, x); end
    return (; c, A=sparse(I, J, X, o, nx), b, G=sparse(GI, GJ, GX, length(h), nx), h, V, L, Q, fixed=length(fixed))
end

"up to m steps of GMRES on  times(d) = r, the factors F as preconditioner from the right"
function krylov(times, F, r; m=12)
    b = norm(r); b == 0 && return zero(r); Q = [r ./ b]; Z = Vector{Float64}[]; H = zeros(m + 1, m); k = 0
    for j in 1:m; push!(Z, F \ Q[j]); w = times(Z[j]); for _ in 1:2, i in 1:j; h = dot(Q[i], w); H[i, j] += h; w .-= h .* Q[i]; end; H[j+1, j] = norm(w); k = j; y = H[1:j+1, 1:j] \ [b; zeros(j)]; left = norm(H[1:j+1, 1:j] * y - [b; zeros(j)]); (left < 1e-9b || H[j+1, j] < 1e-14b) && break; push!(Q, w ./ H[j+1, j]); end
    y = H[1:k+1, 1:k] \ [b; zeros(k)]; return sum(y[i] .* Z[i] for i in 1:k)
end

"the solver through time works in the units of the network: d scaled by cs (variables) and rs (equations)"
struct Through; F::Any; cs::Vector{Float64}; rs::Vector{Float64}; end
Base.:\(f::Through, r::AbstractVector) = (k = length(f.cs); y = f.F \ vcat(r[1:k] ./ f.cs, r[k+1:end] ./ f.rs); vcat(y[1:k] ./ f.cs, y[k+1:end] ./ f.rs))

"centre(n, betas): the centres at the given beta (1/EUR), one after another, each from the last. year: the module of src/year.jl, whose solver through time then takes the place of the sparse factors. Returns per beta (; beta, v, e, K, lam, mu, cost, limits, steps, off); off: the distance to the centre in spreads, all limits together; below 0.01 every capacity is known to 1 % of its distance to its floor (theory/43 §43.5), above it the centre ended because off no longer fell. keep: a file that holds the state, written every so many minutes and after each centre; a run that finds it goes on from there. states: also KEEP.1, KEEP.2, ... after each centre; KEEP.at100, KEEP.at10: the state when distance x price first falls below 100 and 10 times the wanted. only: stop after so many steps, for times and memory. guard (with keep): stop, with the state kept, if a pivot of the levels falls below 1e-14 or a step takes more than 20 passes in all. from: such a file, of the same program but for its costs: the start, with the prices of the capacities' floors moved by the change of cost."
function centre(n::Network, betas; most=150, tol=1e-8, io=stdout, year=nothing, soft=1e-11, dev=Array, home=dev, keep="", minutes=10, states=false, from="", only=0, guard=false)
    p = assemble(n); (; c, A, b, G, h) = p; nx, ne, m = length(c), length(b), length(h); T, nu, ns, nb = n.T, length(n.unit), length(n.level), length(n.bus); println(io, "variables $nx, equations $ne (fixed $(p.fixed)), limits $m"); eps_ = 1e-8
    cs, rs, gs = ones(nx), ones(ne), ones(m); for _ in 1:8; a = [maximum(abs, view(nonzeros(M), nzrange(M, j)); init=0.0) for M in (A, G), j in 1:nx]; q = vec(maximum(a; dims=1)); q = [v > 0 ? 1 / sqrt(v) : 1.0 for v in q]; A, G = A * Diagonal(q), G * Diagonal(q); cs .*= q; f(M, k) = (r = zeros(k); for (i, _, v) in zip(findnz(M)...); r[i] = max(r[i], abs(v)); end; [v > 0 ? 1 / sqrt(v) : 1.0 for v in r]); q = f(A, ne); A = Diagonal(q) * A; rs .*= q; q = f(G, m); G = Diagonal(q) * G; gs .*= q; end
    c, b, h = c .* cs, b .* rs, h .* gs; Gt, At = sparse(G'), sparse(A'); x = zeros(nx); y = zeros(ne); s = ones(m); z = ones(m); F = nothing; out = []; F0 = nothing
    # start (Mehrotra): the least distances and prices that keep the equations, then pushed inside, each by its own size
    shape = year === nothing ? nothing : year.Shape(n, p); Gu, Au = sparse(p.G'), p.A
    was_ = keep != "" && isfile(keep) ? deserialize(keep) : nothing; was_ === nothing || (was_.betas == betas && length(was_.x) == nx && length(was_.s) == m || error("$keep belongs to another run")); saved = time(); first_ = was_ === nothing ? 0 : was_.it
    save(it, ib) = (serialize(keep * ".new", (; betas, c, x, y, s, z, it, ib, before, soft=SOFT[], out)); states && it == 1 && ib > 1 && cp(keep * ".new", keep * ".$(ib-1)"; force=true); mv(keep * ".new", keep; force=true); saved = time()); before = Inf; off = Inf
    if was_ !== nothing; x, y, s, z, out = was_.x, was_.y, was_.s, was_.z, was_.out; SOFT[] = was_.soft; println(io, "on from $keep: centre $(was_.ib), step $(was_.it)")
    elseif from != ""; q = deserialize(from); length(q.x) == nx && length(q.s) == m || error("$from is of another program"); x, y, s, z = q.x, q.y, q.s, q.z; SOFT[] = q.soft; moved = 0
        for i in 1:m; l = nzrange(Gt, i); length(l) == 1 || continue; j = rowvals(Gt)[l[1]]; g = nonzeros(Gt)[l[1]]; j > (nu + ns) * T && g > 0 && c[j] != q.c[j] || continue; z[i] = max(z[i] + (c[j] - q.c[j]) / g, z[i] / 100); moved += 1; end; println(io, "from $from, $moved floors' prices moved")
    else
        if year === nothing
            H = Gt * G + eps_ * I; F = ldlt(Symmetric(sparse(vcat(hcat(H, At), hcat(A, -eps_ * sparse(1.0I, ne, ne)))), :L)); fine = r -> (d = F \ r; for _ in 1:5; d .+= F \ (r .- vcat(H * d[1:nx] .- eps_ .* d[1:nx] .+ At * d[nx+1:end], A * d[1:nx])); end; d)
        else      # the same system with every weight 1, through time
            dv = gs .^ 2; sv = eps_ ./ cs[1:(nu+ns)*T] .^ 2; ev = vcat(sv, zeros(nx - length(sv))); start(d) = vcat(Gu * (dv .* (Gu' * d[1:nx])) .+ ev .* d[1:nx] .+ Au' * d[nx+1:end], Au * d[1:nx]); F0 = Through(year.Limited(shape, dv, sv, start; dev, home), cs, rs); ec = ev .* cs .^ 2
            times0(d) = vcat(Gt * (G * d[1:nx]) .+ ec .* d[1:nx] .+ At * d[nx+1:end], A * d[1:nx]); fine = r -> (d = F0 \ r; for _ in 1:3; d .+= krylov(times0, F0, r .- times0(d); m=4); end; TALK[] && println(io, "      start: left ", norm(r .- times0(d), Inf) / (1 + norm(r, Inf))); d)
        end
        d = fine(vcat(Gt * h, b)); x .= d[1:nx]; d = fine(vcat(c, zeros(ne))); y .= d[nx+1:end]; s .= G * x .- h; z .= G * d[1:nx]; a = max(sum(abs, s) / m, 1.0) * START[1]; s .= max.(abs.(s), a); a = max(sum(abs, z) / m, 1e-3) * START[2]; z .= max.(abs.(z), a); year === nothing || home === dev || year.clear!(F0.F.y); F0 = nothing; fine = nothing
    end
    for (ib, beta) in enumerate(betas); was_ !== nothing && ib < was_.ib && continue; mu_ = 1e-3 / beta; its = 0; on = was_ !== nothing && ib == was_.ib; before = on ? was_.before : Inf; off = Inf      # money in 1000 EUR
        for it in (on ? max(1, first_) : 1):most; its = it; keep != "" && time() - saved > 60minutes && save(it, ib); rd = c .- At * y .- Gt * z; rp = b .- A * x; rg = h .+ s .- G * x; comp = dot(s, z) / m; ep, eg, ed = norm(rp, Inf) / (1 + norm(b, Inf)), norm(rg, Inf) / (1 + norm(h, Inf)), norm(rd, Inf) / (1 + norm(c, Inf)); far = maximum(abs, s .* z ./ mu_ .- 1); off = norm(s .* z ./ mu_ .- 1)
            (it % 10 == 1 || far < 1e-3) && (@printf(io, "  %3d  equations %.1e, limits %.1e, prices %.1e, distance x price %.3e (wanted %.3e), worst %.1e, all together %.1e\n", it, ep, eg, ed, comp, mu_, far, off); flush(io)); max(ep, eg, ed) < tol && far < 1e-3 && (off < 1e-2 || off > before / 2) && break; before = off; guard && year !== nothing && F !== nothing && year.CLOCK[4] > 20 && (save(it, ib); error("stopped: $(year.CLOCK[4]) passes in one step; state kept")); it == most && error("no centre in $most steps")
            if only > 0 && it > only; println(io, "stopped after $only steps, as asked"); return out; end
            if keep != ""; for f in (100, 10); name = "$keep.at$f"; comp < f * mu_ && comp > mu_ && !isfile(name) && (save(it, ib); cp(keep, name; force=true)); end; end      # on the way, where distance x price is that of 100 and 10 times the gap: to look at the pivots there
            D = Diagonal(z ./ s); H = year === nothing ? Gt * D * G : nothing; g = 1e-3
            if year !== nothing; dv = D.diag .* gs .^ 2; X0 = x[1:(nu+ns)*T] .* cs[1:(nu+ns)*T]; far_ = s ./ gs; small = comp ./ max.(abs.(X0), 1.0, sort(far_)[end÷2]) .^ 2; whole(d) = vcat(Gu * (dv .* (Gu' * d[1:nx])) .+ Au' * d[nx+1:end], Au * d[1:nx]); SOFT[] = max(SOFT[] / 10, soft)
                while true; try; fill!(year.CLOCK, 0); F === nothing || home === dev || year.clear!(F.F.y); F = nothing; took = @elapsed F = Through(year.Limited(shape, dv, SOFT[] .* small, whole; dev, home), cs, rs); TALK[] && (@printf(io, "      factors %.1f s (sparse %.1f, dense %.1f), norm of D at most %.1f, on the card %.1f GB, small curvature %.0e, smallest pivots: levels %.0e, capacities %.0e\n", took, year.CLOCK[1], year.CLOCK[2], maximum(b -> norm(b.D), F.F.y.step), year.taken(dev), SOFT[], minimum(F.F.y.least[1:end-1]), F.F.y.least[end]); flush(io)); break; catch err; err isa PosDefException && SOFT[] < 1 || rethrow(); SOFT[] *= 100; TALK[] && (println(io, "      no factors, small curvature now $(SOFT[])"); flush(io)); end; end; guard && minimum(F.F.y.least[1:end-1]) < 1e-14 && (save(it, ib); error("stopped: a pivot of the levels below 1e-14; state kept")); end      # the small curvature of loose flows: as small as the digits allow; the passes take it out
            while year === nothing; ex = [clamp(g * comp / max(abs(v), 1.0)^2, 1e-18, 1e3eps_) for v in x]; KK = Symmetric(sparse(vcat(hcat(H + Diagonal(max.(ex, 1e-13 .* diag(H))), At), hcat(A, -clamp(1e-7g, 1e-10, 1e-6) * sparse(1.0I, ne, ne)))), :L)      # the small numbers that keep the factors standing: by the size of each variable
                try; F = F === nothing ? ldlt(KK) : (ldlt!(F, KK); F); all(isfinite, F \ ones(nx + ne)) && break; catch err; err isa SparseArrays.CHOLMOD.CHOLMODException || err isa ZeroPivotException || rethrow(); end; g *= 100; F = nothing; g > 1e12 && error("no factors"); end
            "the system without the small numbers on its diagonal: the factors with them, repeated on what is left"
            function solve(r, H); times(d) = vcat((H === nothing ? Gt * (D.diag .* (G * d[1:nx])) : H * d[1:nx]) .+ At * d[nx+1:end], A * d[1:nx]); d = F \ r; if year !== nothing; was = Inf; size_(d) = sqrt(sum(D.diag .* (G * d[1:nx]) .^ 2)); for _ in 1:6; q = r .- times(d); ACC[] = norm(q, Inf) / (1 + norm(r, Inf)); (ACC[] < ENOUGH[] || ACC[] > was / 3) && break; was = ACC[]; dd = F \ q; d .+= dd; size_(dd) < CLOSE[] * size_(d) && return d; end; ACC[] < 10ENOUGH[] && return d; end      # plain passes until the last one moved the answer by less than CLOSE of its length (in spreads), or while they help, else GMRES; the next Newton step takes out what is left
                for _ in 1:3; d .+= krylov(times, F, r .- times(d); m=year === nothing ? 12 : 4); ACC[] = norm(r .- times(d), Inf) / (1 + norm(r, Inf)); ACC[] < 1e-13 && break; end; return d; end
            function step(target, corr); w = (target .- corr .- s .* z) ./ s .+ D.diag .* rg; r = vcat(Gt * w .- rd, rp); d = solve(r, H); dx = d[1:nx]; dy = .-d[nx+1:end]; ds = G * dx .- rg; dz = (target .- corr .- s .* z .- z .* ds) ./ s; return dx, dy, ds, dz; end
            most_(a, da) = (k = 1.0; for i in eachindex(a); da[i] < 0 && (k = min(k, -a[i] / da[i])); end; k); dx, dy, ds, dz = step(comp > 1.5mu_ ? 0.0 : mu_, 0.0); t = mu_
            if comp > 1.5mu_; ap, ad = most_(s, ds), most_(z, dz); aff = dot(s .+ ap .* ds, z .+ ad .* dz) / m; t = max(mu_, comp * clamp((aff / comp)^3, 1e-3, 1.0)); dx, dy, ds, dz = step(t, ds .* dz); end
            ap, ad = min(1, 0.995most_(s, ds)), min(1, 0.995most_(z, dz)); TALK[] && @printf(io, "      step %.3f %.3f, target %.1e, solve left %.1e (%d passes, %.1f s), small curvature %.0e, largest of x %.1e, y %.1e, z %.1e, smallest s %.1e\n", ap, ad, t, ACC[], year === nothing ? 0 : year.CLOCK[4], year === nothing ? 0.0 : year.CLOCK[3], SOFT[], maximum(abs, x), maximum(abs, y), maximum(z), minimum(s)); x .+= ap .* dx; s .+= ap .* ds; y .+= ad .* dy; z .+= ad .* dz; end
        TALK[] && (name(j) = j <= nu * T ? (u = n.unit[mod1(j, nu)]; "$(u.part) $(u.name) $(1 + (j - 1) ÷ nu)") : j <= (nu + ns) * T ? "level $(n.level[mod1(j - nu * T, ns)].name)" : "capacity $(n.caps[j-(nu+ns)*T].name)"; for i in partialsortperm(z ./ gs .* 0 .+ z, 1:12; rev=true); r = nzrange(Gt, i); println(io, "    price ", z[i] * gs[i], ", distance ", s[i] / gs[i], ": ", join(("$(round(nonzeros(Gt)[q] / gs[i] / cs[rowvals(Gt)[q]]; sigdigits=3)) $(name(rowvals(Gt)[q])) = $(round(x[rowvals(Gt)[q]] * cs[rowvals(Gt)[q]]; sigdigits=5))" for q in r[1:min(end, 4)]), " ")); end)
        X, Y, Z = x .* cs, y .* rs, z .* gs; v = reshape(X[1:nu*T], nu, T); e = reshape(X[nu*T+1:(nu+ns)*T], ns, T); K = X[(nu+ns)*T+1:end]; lam = 1e3reshape(Y[1:nb*T], nb, T) ./ n.w'; nl = length(n.limits); mu = Dict{String,Float64}(); for (i, l) in enumerate(n.limits); g = l.less ? -1.0 : 1.0; zz = 1 / maximum(abs, vcat(collect(values(l.unit)), collect(values(l.last)), collect(values(l.cap)))); mu[l.name] = 1e3g * zz * Z[m-nl+i]; end
        push!(out, (; beta, v=copy(v), e=copy(e), K=copy(K), lam, mu, cost=1e3dot(c, x), limits=m, steps=its, off)); keep != "" && save(1, ib + 1); end
    return out
end
end
