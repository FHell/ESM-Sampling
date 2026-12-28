# The GPU against the CPU, part by part and as a whole, from one exported state (scripts/export.jl); every part is fed with the CPU's numbers where it can be.
#   run.sh 4 test/check.jl FILE [room=4] [loss=1e-9] [Tc=Float64] [Tf=Float64] [mixed=true] [diff=true] [parts=1] (parts of the ring that are eliminated by themselves)
# Deterministic; tolerances: what round-off and the capped limits do (docs/barrier_test.md, E79: stores differ by up to 1e-3 in steps with small pivots, where the CPU is off, too), the whole by the solver's own tolerance.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Test; const BG = BarrierGPU
"difference per step in units of the largest number of the step; prints, and returns median and largest"
function compare(name, X, Y; scale=nothing)
    q = [scale === nothing ? maximum(abs, view(X, :, t) .- view(Y, :, t)) / max(maximum(abs, view(Y, :, t)), 1e-300) : maximum(i -> abs(X[i, t] - Y[i, t]) / scale[i, t], axes(X, 1)) for t in axes(X, 2)]; o = sortperm(q; rev=true)
    @printf("%-58s per step: median %.1e, 99 %% %.1e, largest %.1e in step %d\n", name, median(q), quantile(q, 0.99), q[o[1]], o[1]); return median(q), maximum(q)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); int(k, v) = parse(Int, get(o, k, v)); F(k, v) = Dict("Float64" => Float64, "Float32" => Float32)[get(o, k, v)]; d = deserialize(a[1]); r_ = d.parts; c = d.cpu; (; T, nx, ns, m0, r) = d.dims
    println(CUDA.name(CUDA.device()), " on ", gethostname(), "; ", basename(a[1])); P = BG.Problem(d; room=parse(Float64, get(o, "room", "4")), loss=parse(Float64, get(o, "loss", "1e-9")), Tc=F("Tc", "Float64"), Tf=F("Tf", "Float64"), mixed=get(o, "mixed", "true") == "true", diff=get(o, "diff", "true") == "true", rounds=BG.ring_rounds(T; parts=int("parts", "1")))
    S = BG.Solver(P); st = BG.round_state(P, d); println("merged rows $(P.M.n) of $m0, $(P.M.on) shared with stores; blocks of the solves $(length.(P.host.lists)); $(P.S.F.n) and $(P.S.B.n) passes; rounds of the chains $(length(P.host.gone))")
    @testset "$(basename(a[1]))" begin
        BG.factor_steps!(S, st.w); n = S.notes[:capped]; println(n); L = Array(S.L); wc = Array(S.wc); nc = [count(>(0), Array(S.info)[2, t]) for t in 1:T]; @test n.steps == length(r_.tiny)
        w = reshape(d.r .^ 2 ./ d.q, :)[1:d.dims.mx*T]; w = reshape(w, d.dims.mx, T)[1:m0, :]; q_ = reshape(d.q[1:d.dims.mx*T], d.dims.mx, T)[1:m0, :]; rw = r_.rw[1:m0, :] .^ 2 ./ q_; same = [all(abs.(wc[:, t] .- rw[:, t]) .<= 1e-9 .* rw[:, t]) for t in 1:T]; println("steps with the same weights in the factor: $(count(same)) of $T"); @test count(same) >= 0.98T
        t_ = findall(same); m, _ = compare("factors of the steps", L[:, t_], r_.Lx[:, t_]); @test m < 1e-10; @test abs(S.notes[:need] / c.need - 1) < 1e-10
        BG.block_energies!(S, st.w); m, x = compare("energy of every store alone", Array(S.own2), r_.own; scale=r_.own); @test m < 1e-6 && x < 1e-2; h = Array(S.mk.blocks.K); slot = Array(P.C.slot); b = P.dims.b; first_ = cumsum([0; d.blocks])
        worst = 0.0; for (i, H) in enumerate(r_.H); size(H, 1) == 1 && continue; I = slot[first_[i]+1:first_[i+1]]; k = (I[1] - 1) ÷ b + 1; J = I .- (k - 1) * b; for t in t_; s = sqrt.(diag(H[:, :, t])); worst = max(worst, maximum(abs.(h[J, J, k, t] .- H[:, :, t]) ./ (s .* s'))); end; end; @printf("blocks, in units of their diagonals: largest difference %.1e\n", worst); @test worst < 1e-2
        BG.setup!(S, st.w); println("stiff steps: $(S.notes[:stiff]), CPU $(c.stiff); blocks raised in the chains: $(S.blocks.bad[]), $(S.coarse.bad[])"); @test S.notes[:stiff] == c.stiff; m, _ = compare("coarse weights", Array(S.Z), r_.Z); @test m < 1e-6
        y = CUDA.zeros(Float64, ns, T); h_ = similar(y); z = CUDA.zeros(Float64, nx + ns, T); size_ = sqrt.(r_.own .+ r_.lam); lv(M) = CuArray(M); nl(X, Y) = norm((X .- Y) .* size_) / norm(Y .* size_)
        v = lv(r_.v); BG.stiffness!(S, h_, v); BG.levels_(BG.apply_S!, S, y, v, h_, S.lam); compare("S times v", Array(y), r_.Sv); e = norm((Array(y) .- r_.Sv) ./ size_) / norm(r_.Sv ./ size_); @printf("   as a whole %.1e\n", e); @test e < 1e-6
        # answers of the chains: the error left in the norm of their own matrix, from the residual made with the CPU's energies (blocks) or with S (coarse space). By single numbers they may differ more: a level that stays all year costs next to nothing
        function by_blocks(Y); local X = r_.lam .* Y; for (i, H) in enumerate(r_.H), t in 1:T; J_ = first_[i]+1:first_[i+1]; dx = view(H, :, :, t) * (Y[J_, t] .- Y[J_, mod1(t + 1, T)]); X[J_, t] .+= dx; X[J_, mod1(t + 1, T)] .-= dx; end; return X; end
        left(answer, R, b_, y_) = (answer(y, lv(R)); sqrt(abs(sum(Array(y) .* R)) / sum(b_ .* y_))); by_ring(y, b) = BG.block_answers!(S, y, b); BG.block_answers!(S, y, lv(r_.b)); Y = Array(y); e = left(by_ring, r_.b .- by_blocks(Y), r_.b, Y); ec = left(by_ring, r_.b .- by_blocks(r_.by), r_.b, Y)
        @printf("answer of the blocks, error left: %.1e (the CPU's %.1e); apart, stores by their stiffness %.1e\n", e, ec, nl(Y, r_.by)); @test e < 1e-6
        by_coarse(y, b) = BG.coarse_answer!(S, y, b, nothing); by_coarse(y, lv(r_.b)); Y = Array(y); w_ = similar(y); through_S(X) = (BG.stiffness!(S, h_, lv(X)); BG.levels_(BG.apply_S!, S, w_, lv(X), h_, S.lam); Array(w_)); e = left(by_coarse, r_.b .- through_S(Y), r_.b, Y); ec = left(by_coarse, r_.b .- through_S(r_.bw), r_.b, Y)
        @printf("answer of the coarse chain, error left: %.1e (the CPU's %.1e); apart %.1e\n", e, ec, nl(Y, r_.bw)); @test e < (P.opts.Tc == Float32 || P.opts.mixed ? ec : 1e-4)      # in single: round-off, which the solver only has to stand; no worse than the CPU's
        S.v.f .= CuArray(BG.to_here(P, r_.f0)); BG.fresh!(S, st); R = BG.to_here(P, r_.R); g = Array(S.v.R); @printf("residual, as a whole: %.1e\n", norm(g .- R) / norm(R)); @test norm(g .- R) / norm(R) < 1e-9
        R_ = CuArray(R); BG.steps_first!(S, z, R_); m, _ = compare("H^-1 R", Array(z)[1:nx, :], BG.to_here(P, r_.x)[1:nx, :]); @test m < 1e-6; m, _ = compare("G'H^-1 R", Array(S.v.c), r_.c1); @test m < 1e-6
        for (name, q, start) in (("start", r_.z0, true), ("preconditioner", r_.z1, false)); BG.precondition!(S, z, R_; start); Y = BG.to_here(P, q); a_, b_ = sum(Array(z) .* R), sum(Y .* R); @printf("%s: z.R relative difference %.1e\n", name, a_ / b_ - 1); @test abs(a_ / b_ - 1) < 1e-4; end
        q = BG.solve!(S, st); f = BG.to_cpu(P, S.v.f); n1 = min(length(c.gains), length(q.gains)); @printf("solve: %s, %d iterations (CPU %d), %d further repair steps, %d further starts, error / tol at the last step %.2g (CPU %.2g); gain of the first iteration, relative difference %.1e, of the tenth %.1e\n", q.why, q.its, c.its, q.more, q.again, sqrt(q.error) / d.tol, sqrt(c.error) / d.tol, q.gains[1] / c.gains[1] - 1, q.gains[min(n1, 10)] / c.gains[min(n1, 10)] - 1)
        z .= CuArray(BG.to_here(P, f .- c.f)); apart = sqrt(P.opts.c * BG.energy(S, z, st.w)) / d.tol; @printf("the two answers apart / tol: %.2g\n", apart); @test q.why === :none; @test abs(q.its - c.its) <= max(2, 0.05c.its); @test apart < 1; @test abs(q.gains[1] / c.gains[1] - 1) < (P.opts.Tc == Float32 ? 1e-4 : 1e-6)
        BG.solve!(S, st); @test BG.to_cpu(P, S.v.f) == f      # the same bits again: the test of the round needs that
    end
end
main(ARGS)
