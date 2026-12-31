# The records of test/capacity.sh: the same bits in all fields but seconds, memory and what names the run.   run.sh 4 test/capacity_records.jl DIR DIR ...
using Serialization, Test
record(dir) = deserialize(joinpath(dir, only(filter(f -> endswith(f, ".jls"), readdir(dir)))))
timeless(C) = [Base.structdiff(c, (; seconds=0)) for c in C]
"the income by week of the steps with rounds, of all years, and that of all side checks; compared apart, where both records have it from the first step on: older ones have none"
income_(q) = [[get(y, :income, nothing) for y in [q.gpu; get(q.gpu, :years, [])]]; [get(c, :income, nothing) for c in q.checks]; [get(c, :income, nothing) for y in get(q.gpu, :years, []) for c in y.checks]]
without(C) = [Base.structdiff(c, (; income=0)) for c in C]
strip_(q) = (; (k => getfield(q, k) for k in keys(q) if k ∉ (:seconds, :rss, :threads, :gpu, :checks))..., alone=q.gpu.alone, share=get(q.gpu, :share, nothing), years=[merge(Base.structdiff(y, (; income=0)), (; parts=[], checks=without(timeless(y.checks)))) for y in get(q.gpu, :years, [])], checks=without(timeless(q.checks)))
@testset "restart" begin
    r = record(ARGS[1]); a = strip_(r); for dir in ARGS[2:end]; r2 = record(dir); b = strip_(r2); I, J = income_(r), income_(r2); both = length(I) == length(J) ? [i for i in eachindex(I) if I[i] !== nothing && J[i] !== nothing] : Int[]; println("$dir: income by week in $(length(both)) of $(length(I)) places of both, the same bits: ", isequal(I[both], J[both])); @test isequal(I[both], J[both])
        bad = [k for k in keys(a) if !isequal(getfield(a, k), getfield(b, k))]; println("$dir: step $(b.state.step), round $(b.state.round), ", isempty(bad) ? "the same bits in $(length(keys(a))) fields" : "OTHER: $bad"); @test isempty(bad) && b.state.step == a.state.step; end
end
