# The records of test/capacity.sh: the same bits in all fields but seconds, memory and what names the run.   run.sh 4 test/capacity_records.jl DIR DIR ...
using Serialization, Test
record(dir) = deserialize(joinpath(dir, only(filter(f -> endswith(f, ".jls"), readdir(dir)))))
timeless(C) = [Base.structdiff(c, (; seconds=0)) for c in C]
strip_(q) = (; (k => getfield(q, k) for k in keys(q) if k ∉ (:seconds, :rss, :threads, :gpu, :checks))..., alone=q.gpu.alone, share=get(q.gpu, :share, nothing), years=[merge(y, (; parts=[], checks=timeless(y.checks))) for y in get(q.gpu, :years, [])], checks=timeless(q.checks))
@testset "restart" begin
    a = strip_(record(ARGS[1])); for dir in ARGS[2:end]; b = strip_(record(dir)); bad = [k for k in keys(a) if !isequal(getfield(a, k), getfield(b, k))]; println("$dir: step $(b.state.step), round $(b.state.round), ", isempty(bad) ? "the same bits in $(length(keys(a))) fields" : "OTHER: $bad"); @test isempty(bad) && b.state.step == a.state.step; end
end
