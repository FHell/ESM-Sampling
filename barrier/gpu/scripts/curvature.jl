# Curvature of the price function over the capacities at the solver's centre, the dispatch eliminated (theory/27 §27.11): H = M_cc - M_cx M_xx^-1 M_xc, one solve per capacity; M: every limit with the weight 1 / u^2, the capacities' own bounds included. H is the inverse of the N of theory/scripts/check_capacity_curvature.jl.
#   run.sh 16 scripts/curvature.jl DATA.jls OUT.bin part=i/q [rel=1e-4] [first=N] [save=200]      columns i, i + q, ...; first: only so many of them; DATA: prepare_curvature.jl's. Goes on from what is there
#   run.sh 16 scripts/curvature.jl DATA.jls OUT.bin assemble=q [inverse=on]      puts the parts together: symmetry, extreme eigenvalues; inverse: OUT.bin.inverse as well, the inverse of (H + H') / 2 in the same form, which is what check_capacity_curvature.jl writes
# rhs=FILE (with part=i/q): H times the vectors in FILE (Int64 k, Int64 m, then k x m Float64) in place of the columns of H, for the widths from few solves (theory/27 par. 27.11); the part's file then has H v per vector, own bounds included.
# rel: 1e-4 is enough at 256 nodes daily (every direction right to 2e-4); at 1 730 it is not: the asymmetry, 5e-2 with diagonal 1, is far above the smallest eigenvalue, 6e-4. So look at both after `assemble`; 1e-8 costs four times 1e-4 there.
# OUT.bin: Int64 k; Int64 k; H, k x k as it was solved (column j: H e_j), not symmetrised; weight of the own bounds (in H's diagonal); capacity; lo; hi; cost (all Float64). OUT.bin.txt: carrier, node, store or unit. A part, OUT.bin.part<i>of<q>: k, number of columns, the five vectors, the columns.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics, LinearAlgebra; const BG = BarrierGPU
"the change of the distances with the capacities c: D <- h H c (rows: `constants_kernel!` without its constant)"
function moved_kernel!(D, h, H, c); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * BG.NL; t = Int(blockIdx().y); @inbounds if i <= length(H.rows); s = 0.0; for z in H.p[i]:H.p[i+1]-1; s += H.prof[H.series[z], t] * c[H.cap[z]]; end; D[H.rows[i], t] = h[H.rows[i], t] * s; end; return; end
"E <- D - h A f"
function left_kernel!(E, D, f, h, G, nx, mx, ns); a = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * BG.NL; t = Int(blockIdx().y); @inbounds a <= mx + 2ns && (E[a, t] = D[a, t] - h[a, t] * BG.along(G, f, nx, mx, ns, a, t, BG.after(t, size(f, 2)))); return; end
"per part of a capacity the sum of its factor times E over its limits: H'E"
function gather_kernel!(out, E, H)
    l = Int(threadIdx().x); n = Int(blockIdx().x); buf = BG.shared(BG.NL, 0); s = 0.0; q = H.parts; @inbounds begin; BG.@mine t size(E, 2) BG.NL begin; v = 0.0; for z in q.p[n]:q.p[n+1]-1; v += E[q.row[z], t]; end; s += H.prof[q.prof[n], t] * v; end; s = BG.lane_sum(s, buf); l == 1 && (out[n] = s); end; return
end
@inline BG.pull(q, ::Val{:column}, a, t) = @inbounds q.d1[a, t]
BG.cost(::Val{:column}) = 0.0
function column!(C, H, more, d, c, out; rel)
    P = C.S.P; (; T, nx, mx, ns) = P.dims; k = length(d.c); C.d1 .= 0; @cuda threads=BG.NL blocks=(BG.grid(length(H.rows)), T) moved_kernel!(C.d1, C.h, H, CuArray(c)); for z in more.up; c[z.j] == 0 || (view(C.d1, mx + ns + z.at, :) .= (z.h * c[z.j]) .* view(C.h, mx + ns + z.at, :)); end
    BG.answer!(C, BG.numbers(C), Val(:column); tol=0.0, rel); @cuda threads=BG.NL blocks=(BG.grid(mx + 2ns), T) left_kernel!(C.d2, C.d1, C.S.v.f, C.h, P.G, nx, mx, ns); @cuda threads=BG.NL blocks=length(out) shmem=8BG.NL gather_kernel!(out, C.d2, H); y = zeros(k); for (i, v) in zip(more.cap, Array(out)); y[i] += v; end; return y .+ d.own .* c
end
"the vectors of rhs=: Int64 k, Int64 m, k x m (Float64)"
given(file, k) = open(io -> (read(io, Int64) == k || error("$file: another number of capacities"); m = read(io, Int64); read!(io, zeros(k, m))), file)
part_of(file) = isfile(file) ? open(io -> (k = read(io, Int64); l = read(io, Int64); skip(io, 40k); read!(io, zeros(k, l))), file) : nothing
save(file, a...) = (open(io -> write(io, a...), file * ".tmp", "w"); mv(file * ".tmp", file; force=true))
function solve(d, out, o)
    i, q = parse.(Int, split(o["part"], "/")); rel = parse(Float64, get(o, "rel", "1e-4")); every = parse(Int, get(o, "save", "200")); k = length(d.c); V = haskey(o, "rhs") ? given(o["rhs"], k) : nothing; js = (i:q:(V === nothing ? k : size(V, 2)))[1:min(end, parse(Int, get(o, "first", string(k))))]; file = "$out.part$(i)of$q"; old = something(part_of(file), zeros(k, 0)); cols = [old[:, l] for l in axes(old, 2)]; length(cols) >= length(js) && return
    P = BG.Problem(d); BG.fits(P, BG.needs_centre(P; correctors=0)); C = BG.Centre(BG.Solver(P), d; d.x, s=d.u, tol=0.0, rel, lag=3, most=3000, own=64); (; mx, ns) = P.dims; @printf("%d of %d columns there; distances made on the card against the centre's: %.1e\n", length(cols), length(js), maximum(abs.(Array(C.u ./ C.s .- 1)))); view(C.h, 1:mx+2ns, :) .= 1 ./ C.s .^ 2; C.due = true; t0 = time(); BG.matrix!(C); CUDA.synchronize()
    b = C.chosen[end]; @printf("blocks chosen: %d stores in %d blocks, largest %d, %d labels, smallest value seen %.2g; set-up %.1f s, capped limits %d\n", ns, length(b.blocks), maximum(b.blocks), C.S.P.dims.r, b.least, time() - t0, C.capped); flush(stdout); H, more = BG.moved_limits(C.S.P, d.steps); allunique(z.at for z in more.up) || error("two capacities at one level"); buf = CUDA.zeros(Float64, length(d.steps.part_cap)); empty!(C.its); C.gave = 0; t0 = time(); n0 = length(cols)
    for l in n0+1:length(js)
        push!(cols, column!(C, H, more, d, V === nothing ? Float64.(1:k .== js[l]) : V[:, js[l]], buf; rel)); (l % every == 0 || l == length(js)) || continue; all(x -> all(isfinite, x), cols) || error("no numbers"); save(file, Int64(k), Int64(l), d.own, d.c, d.lo, d.hi, d.cost, reduce(hcat, cols))
        @printf("  %d columns, %.1f s, %.3f s each; iterations median %d, largest %d; without the accuracy %d\n", l, time() - t0, (time() - t0) / (l - n0), round(Int, median(C.its)), maximum(C.its), C.gave); flush(stdout)
    end
end
function assemble(d, out, q, o)
    k = length(d.c); H = zeros(k, k); for i in 1:q; Z = part_of("$out.part$(i)of$q"); Z === nothing && error("part $i is missing"); size(Z, 2) == length(i:q:k) || error("part $i is not complete"); H[:, i:q:k] .= Z; end; s = sqrt.(diag(H)); D = abs.(H .- H') ./ (s .* s'); l = eigvals(Symmetric((H .+ H') ./ 2 ./ (s .* s')))
    save(out, Int64(k), Int64(k), H, d.own, d.c, d.lo, d.hi, d.cost); open(io -> foreach(x -> println(io, x), d.names), out * ".txt", "w"); @printf("%s: %d x %d; H_ij - H_ji in sqrt(H_ii H_jj): largest %.1e, root mean square %.1e; eigenvalues of H with diagonal 1, made symmetric: %.4g to %.4g; norm of the asymmetry %.1e\n", out, k, k, maximum(D), sqrt(mean(abs2, D)), extrema(l)..., (K = (H .- H') ./ (2 .* s .* s'); sqrt(eigmax(Symmetric(K'K)))))
    get(o, "inverse", "off") == "on" || return; N = inv(Symmetric((H .+ H') ./ 2)); save("$out.inverse", Int64(k), Int64(k), Matrix(N), d.own, d.c, d.lo, d.hi, d.cost); cp(out * ".txt", "$out.inverse.txt"; force=true); println("$out.inverse: the inverse of H made symmetric")
end
function main(a); o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("part", "rel", "first", "save", "assemble", "inverse", "rhs")), keys(o)) || error("options"); d = deserialize(a[1]); haskey(o, "assemble") ? assemble(d, a[2], parse(Int, o["assemble"]), o) : solve(d, a[2], o); end
main(ARGS)
