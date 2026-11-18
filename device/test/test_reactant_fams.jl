# Reactant (CPU backend) against the Julia-array run, family by family (device testing order, step 2):
# the same rounds, the same uniforms, one compiled program per family; prints the compile time and the
# largest relative difference of the loop state. 40 nodes × 6 h, all model terms (CASE=A, LINEAR
# families) or without line losses and lossy links (CASE=B, share-preserving), 2 chains.
#   FAMS=tsoc,tpot (default: a list of the families of the case), FAMS=all (the reference families `FAMILIES`
#   and every family of `device_families` for the case, dispatch shapes included), NSITE (default 60) sites
#   per round, NROUND (2), H (6: hours per step).
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_reactant_fams.jl
include("setup40.jl")
using Test, Random
using Reactant: to_rarray
Reactant.set_default_backend("cpu")

const NSITE = parse(Int, get(ENV, "NSITE", "60"))
const NROUND = parse(Int, get(ENV, "NROUND", "2"))
const CASE = get(ENV, "CASE", "B")
weyl(n, off) = [mod(0.5 + (off + k) * 0.6180339887498949, 1.0) for k in 1:n]

const H = parse(Int, get(ENV, "H", "6"))                      # H > 6: a coarser year (T = 8760/H)
P, M, ix, S, ss = setup40(; C=2, losses=CASE == "A", link_losses=CASE == "A", levels=H == 6 ? nothing : [(10, H), (40, H)])
LM = ML.LocalModel(P, ss[1].ℓ)
ci = D.cell_info(P, LM, ix)
C = 2
cls = zeros(C, M.T * M.N)
for c in 1:C; cls[c, :] .= vec(permutedims(Float64.(S.dnet[c, :, :] .< 0))); end
D.TDIR_CHAINS[] = C
D.TDIR_SOURCE[] = (fam, τ, rng, c) -> begin
    sys = P.E.sys
    rand(rng) < 0.3 && return D.tline_dir(sys, LM, rand(rng, eachindex(sys.line_s)))
    d = randn(rng, sys.N); d .-= sum(d) / sys.N; d ./= sqrt(sum(abs2, d))
    D.tdir_g(sys, d)
end
Hθ = ML.haar_theta(P.E)                                      # sparse angle sites: atoms of random modes
Dm = randn(MersenneTwister(5), P.E.sys.N, 4); Dm .-= sum(Dm; dims=1) ./ P.E.sys.N
D.SPARSE_SOURCE[] = D.sparse_source(P, LM, ix; atoms=() -> Any[(Hθ, ML.localize(Dm, Hθ))])
D.BLOCK_GROUPS[] = D.block_groups(P, ix)
D.SX_SOURCE[] = D.sx_source(P, LM, ix)                       # storage pairs (CASE=B: T2 only)
for L in D.BLOCK_LENGTHS
    D.set_profiles!(L, hcat([vcat(0.0, rand(MersenneTwister(L + j), L - 1) .- 0.3, 0.0) for j in 1:2]...))
end
for L in D.DSHAPE_LENGTHS
    Φ = randn(MersenneTwister(100 + L), L, 3); Φ .-= sum(Φ; dims=1) ./ L
    D.set_dshapes!(L, Φ)
end
deffams = CASE == "A" ? (:spair, :tsocL, :tpotL, :sblkL2, :sblkL8, :sblkgL2u4, :sblkgL8u32, :tdirL, :tdir0, :tcutL, :tcutLw, :xloc, :xpair, :dshp4, :slongL,
                         :slevel) :
          (:gen0, :pair0, :soc, :link, :theta3, :theta5, :theta, :gen, :uc, :pair, :spair0, :spair, :tsoc, :tpot, :sblk2, :sblk4, :sblk8,
           :sblk16, :sblk32, :sblkg2u2, :sblkg8u16, :sblkg32u64, :tdir, :tdir0, :tcut, :tcutw, :xloc, :xlocc, :xpair, :dshp2, :dshp8, :slong, :slevel,
           :sxpair, :sxpairn, :sxlong, :sxlongn, :cell1, :cellu1, :cell2, :cellu2, :cell3, :cellpairu2, :cellpairu3, :cellpairu1)
allfams() = Tuple(unique((D.FAMILIES..., D.device_families(M, ci; dshapes=true)...)))     # FAMS=all: the full device kernel of the case
fams = !haskey(ENV, "FAMS") ? deffams : ENV["FAMS"] == "all" ? allfams() : Tuple(Symbol.(split(ENV["FAMS"], ",")))
println("case $CASE: ", length(fams), " families: ", join(fams, ", "))

@testset "Reactant (CPU backend) = Julia arrays, case $CASE" begin
    for f in fams
      try
        pl = D.plan(M, S, P.βv; families=(f,), cls=cls, bmax=Dict(f => NSITE), cells=ci)
        f in pl.fams || (println("  $f: no sites"); continue)
        rounds = NamedTuple{(f,)}((pl.sched[f][1:min(NROUND, end)],))
        tabs = NamedTuple{(f,)}((D.device_table(pl, f, D.host_table(f, pl.tp, rounds[f])),))
        B, R = size(tabs[f].on)
        U = NamedTuple{(f,)}((reshape(weyl(C * B * 3 * R, 0), C, B, 3, R),))
        fv = Val((f,))
        stJ = D.run_rounds(pl.st, pl.cp, pl.sp, pl.k, tabs, 1, nothing, U, fv)
        runU(st, cp, sp, k, tabs, U) = D.run_rounds(st, cp, sp, k, tabs, 1, nothing, U, fv)
        args = (to_rarray(pl.st), to_rarray(pl.cp), to_rarray(pl.sp), to_rarray(pl.k), to_rarray(tabs), to_rarray(U))
        tc = @elapsed fc = Reactant.@compile runU(args...)
        o = fc(args...)
        worst = 0.0
        for fld in (:θ, :ω, :uc, :e, :u, :r)
            a, b = Array(getfield(o, fld)), getfield(stJ, fld)
            worst = max(worst, maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1.0))
        end
        moved = count(stJ.ω .!= pl.st.ω) + count(stJ.θ .!= pl.st.θ) + count(stJ.e .!= pl.st.e)
        @printf("  %-10s %d rounds × %d sites: compile %5.0f s, max relative |reactant − julia| %.1e (%d entries moved), %s form\n",
                f, R, B, tc, worst, moved, D.jumpform(pl, f) ? "slope-jump (cap $(D.jumpcap(pl, f)))" : "dense")
        flush(stdout)
        @test worst <= 1e-10
        GC.gc()
      catch err
        println("  $f: FAILED: ", first(sprint(showerror, err), 600)); flush(stdout)
        @test false
      end
    end
end
