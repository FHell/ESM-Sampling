# H112: the same bits in steps A to B of two records of one start, by the present code and by that with the income by week (income_test.sbatch).   julia income_same.jl OLD.jls NEW.jls A B
# Capacities, velocities, force, price sums, noise, parts cut off, iterations and decision of every round, cost, capital; what the held correction is made of (gpu.share: centre, residual). The held value and the learned sums enter the forces of the steps without rounds that follow.
using Serialization
p, q = deserialize.(ARGS[1:2]); a, b = parse.(Int, ARGS[3:4]); f = p.gpu.first_; f == q.gpu.first_ || error("other starts"); min(p.state.step, q.state.step) >= b || error("steps $(p.state.step) and $(q.state.step)"); all_ = Bool[]
at(v, i) = selectdim(v, ndims(v), i); say(k, x, y) = (push!(all_, isequal(x, y)); println(rpad(k, 16), isequal(x, y) ? "the same bits" : "OTHER", "   ", length(x), " numbers"))
for k in (:kap, :vel, :force, :s, :noise, :cut, :hit, :its, :ok, :drag, :cost, :capital, :fix); x, y = getfield(p, k), getfield(q, k); say(k, at(x, a+1:b+1), at(y, a+1:b+1)); end      # column 1 is step 0
for k in (:ran, :p, :centre, :res, :beyond, :scatter); say("share.$k", at(getfield(p.gpu.share, k), a-f:b-f), at(getfield(q.gpu.share, k), a-f:b-f)); end
println("steps with rounds: ", [i + f for i in findall(p.gpu.share.ran) if a <= i + f <= b]); I = q.gpu.income; println("income by week: steps ", I.step, ", kinds ", I.kinds, ", size ", size(I.rounds)); car = [c.carrier for c in q.caps]
for (j, k) in enumerate(I.kinds), (n, s) in enumerate(I.step); i = car .== k; println("  ", rpad(k, 8), " sum over the weeks against kappa s: ", sum(I.rounds[j, :, n]) / sum(q.kap[i, s+1] .* q.s[i, s+1]) - 1, any(i) ? "" : "   (no such carrier)"); end
println(all(all_) ? "THE SAME BITS" : "NOT THE SAME")
