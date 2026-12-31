# The learned line alone in the chain (`alone=FROM:EVERY` of scripts/capacity_chain.jl, src/shares.jl), from two records of the same chain with rounds in every so many steps, WITHOUT and WITH the option.   run.sh 4 test/alone.jl WITHOUT.jls WITH.jls
# 1. Up to step FROM the same bits in everything recorded per step. 2. After it the force of every step, with rounds or without, is that of centre + line, the line found by least squares from the recorded measurements that enter it and nothing else: so blind ones have no part in it. 3. Side checks judge the prices of the force. The restart: test/capacity_records.jl. With EVERY the same as hold all enter and none is blind; with :half only the later half of them counts, never fewer than 8.
using Serialization, Test, Printf
const SPARE = 0.01      # LITTLE of shares.jl
function main(a)
    R, F = deserialize.(a[1:2]); half = endswith(F.gpu.asked.alone, ":half"); from, each = parse.(Int, split(chopsuffix(F.gpu.asked.alone, ":half"), ":")); all_ = each <= F.gpu.asked.hold; A, B = R.gpu.share, F.gpu.share; o = F.gpu.first_; n = F.state.step - o; k = from - o; S = B.state; upto(v, m) = selectdim(v, ndims(v), 1:m)
    @testset "the line alone in the chain" begin
        bad = [f for f in (:kap, :vel, :force, :s, :noise, :cut, :hit, :cost, :capital, :drag, :its, :ok, :fix, :small) if !isequal(upto(getfield(R, f), from + 1), upto(getfield(F, f), from + 1))]; append!(bad, [f for f in (:ran, :p, :centre, :res, :beyond, :scatter) if !isequal(upto(getfield(A, f), k), upto(getfield(B, f), k))])
        checks = all(all(isequal(getfield(x, f), getfield(y, f)) for f in keys(y) if f != :seconds) for (x, y) in zip(R.checks, F.checks) if y.step <= from); m = min(size(R.kap, 2), size(F.kap, 2)); apart = findfirst(i -> R.kap[:, i] != F.kap[:, i], 1:m); println("up to step $from other bits in: $bad; the capacities part in step ", apart === nothing ? "none" : apart - 1); @test isempty(bad) && checks && (apart === nothing || apart > from + 1)
        W = get(F.law, :wall, F.law.w); D = F.widths[end][2]; r = F.set.r; g(j) = -expm1.(-F.kap[:, j+o+1] ./ W); u(j) = r .* D .* g(j); phi(j) = log1p.(F.kap[:, j+o+1] ./ F.law.w); J = findall(B.ran); late = [j for j in J if j > k]; in_ = [j for j in J if S.always < j <= k || j > k && B.enters[j]]; blind = setdiff(late, in_)
        println("in the line: steps ", in_ .+ o, "; blind: ", blind .+ o); t = k ; want = Int[]; for j in late; (all_ || (j - k) ÷ each > (t - k) ÷ each) && (push!(want, j); t = j); end; @test [j for j in in_ if j > k] == want && !isempty(want) && isempty(blind) == all_; @test S.m == length(in_)
        worst = 0.0; held = 0.0
        for j in k+1:n
            T = [i for i in in_ if i < j]; half && (T = T[max(1, end - max(8, cld(length(T), 2)) + 1):end]); X = reduce(hcat, phi.(T)); Y = reduce(hcat, [u(i) .* (F.s[:, i+o+1] .- B.centre[:, i]) for i in T]); mx, my = sum(X; dims=2) ./ length(T), sum(Y; dims=2) ./ length(T); V = sum(abs2, X .- mx; dims=2) ./ length(T); b = sum((X .- mx) .* (Y .- my); dims=2) ./ length(T) ./ (V .+ SPARE .* (V .+ sum(V) / length(V)))
            price = B.centre[:, j] .+ vec(my .+ b .* (phi(j) .- mx)) ./ u(j); f = g(j) .* r .* (price .- F.beta .* F.K) .+ (1 .- g(j)) ./ W; worst = max(worst, maximum(abs, D .* (f .- F.force[:, j+o+1]))); B.ran[j] && (held = max(held, maximum(abs, u(j) .* B.res[:, j])))
            B.ran[j] && @test maximum(abs, u(j) .* (F.s[:, j+o+1] .- B.res[:, j] .- price)) < 1e-5
        end
        @printf("forces of steps %d to %d from those of centre + line: at most %.1e widths (what was measured there would have changed them by up to %.2f)\n", from + 1, n + o, worst, held); @test worst < 1e-5      # the record has the price sums in single precision
        L = [c for c in F.checks if c.step > from]; println("side checks after it at steps ", [c.step for c in L], ", with rounds ", [c.ran for c in L]); @test all(c.b == c.base for c in L)
    end
end
main(ARGS)
