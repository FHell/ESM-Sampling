# X29 (theory/NEXT_EXPERIMENTS.md): the correlation times of the capacity scores at 40, 256, 1 730 nodes once more, from the cached scores per state, with estimators that share nothing with barrier/scripts/scores_c.jl:
# Geyer's initial positive sequence (products about the mean of both starts) and batch means; distance of the starts by batches; the same with only the first and the second half of the runs. 440 states per start, one every 5 rounds.
#   julia --startup-file=no theory/scripts/check_x29.jl       (from the repository root, 20 s)
using Serialization, Statistics, Printf
const D = "results/barrier/e54/"; const F = ["40" => ("h60_C_A_k32_np1_s1netG0.85W0.35nC4K16P0_n40_t24.jls", "h60_C_B_k32_np1_s1netG0.85W0.35nC4K16P0_n40_t24.jls"), "256" => ("h60_C_A_k35_np1_s1netG0.85W0.35nC4K16P0_n256_t24.jls", "h60_C_B_k35_np1_s1netG0.85W0.35nC4K16P0_n256_t24.jls"),
    "1730" => ("h70_scores_AB_C_A_k39_np1_s1netG0.85P0_all_t24.jls", "h70_scores_AB_C_B_k39_np1_s1netG0.85P0_all_t24.jls")]
function geyer(a, b)      # tau in rounds, sum of 1 + 2 rho over pairs of lags while a pair is positive
    n = length(a); m = (mean(a) + mean(b)) / 2; x = a .- m; y = b .- m; c(l) = (sum(@view(x[1:n-l]) .* @view(x[l+1:n])) + sum(@view(y[1:n-l]) .* @view(y[l+1:n]))) / (2 * (n - l)); c0 = c(0); s = -1.0; l = 0
    while 2l + 1 < n ÷ 2; g = (c(2l) + c(2l+1)) / c0; g > 0 || break; s += 2g; l += 1; end; return 5s
end
batch(x, L) = [mean(@view x[i:i+L-1]) for i in 1:L:length(x)-L+1]
const RESULT = Dict{String,Vector{Float64}}()
for (nm, (fa, fb)) in F
    A, B = deserialize(D * fa), deserialize(D * fb); keep = [i for i in axes(A, 1) if var(@view A[i, :]) + var(@view B[i, :]) > 0 && count(>(1e-9), @view A[i, :]) + count(>(1e-9), @view B[i, :]) > size(A, 2) ÷ 10]
    for (part, J) in (("whole", 1:440), ("first half", 1:220), ("second half", 221:440))
        t = [geyer(A[i, J], B[i, J]) for i in keep]; L = 40; r = Float64[]; z = Float64[]
        for i in keep; a, b = A[i, J], B[i, J]; p, q = batch(a, L), batch(b, L); v = (var(p) + var(q)) / 2; push!(r, 5L * v / ((var(a) + var(b)) / 2)); push!(z, (mean(p) - mean(q)) / sqrt((var(p) + var(q)) / length(p))); end
        push!(get!(RESULT, part, Float64[]), quantile(t, .9)); push!(get!(RESULT, part * " batch", Float64[]), mean(r)); nb = 2 * (length(J) ÷ L) - 2
        @printf("%5s nodes, %-11s %5d scores | Geyer: median %5.1f, mean %5.1f, 90 %% %5.1f, 99 %% %5.1f, largest %6.1f | batches of %d rounds: mean tau %5.1f | starts: rms distance %.2f errors (%.2f expected for %d degrees), largest %.1f\n", nm, part, length(keep), median(t), mean(t), quantile(t, .9), quantile(t, .99), maximum(t), 5L, mean(r), sqrt(mean(abs2, z)), sqrt(nb / (nb - 2)), nb, maximum(abs, z))
    end
end
for (k, v) in sort(collect(RESULT)); @printf("%-18s ratio 256/40 %.2f, 1730/256 %.2f, 1730/40 %.2f\n", k, v[2] / v[1], v[3] / v[2], v[3] / v[1]); end
