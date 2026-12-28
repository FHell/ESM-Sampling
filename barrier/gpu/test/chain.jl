# Records and states of the same chain made in different pieces: the same bits (test/chain.sh).   run.sh 4 test/chain.jl DIR DIR...
using Serialization, Test
const CLOCK = (:tm, :tpass, :rss, :time, :wall, :node, :card, :memory, :threads)      # what the clock and the machine say
differ(a, b, at="") = a isa NamedTuple && b isa NamedTuple ? (keys(a) == keys(b) || return [at * " (fields)"]; reduce(vcat, [differ(a[k], b[k], "$at.$k") for k in keys(a) if !(k in CLOCK)]; init=String[])) : isequal(a, b) ? String[] : [at]
named(dir, f) = joinpath(dir, only(filter(f, readdir(dir))))
function main(dirs)
    rec = [named(d, z -> startswith(z, "C_") && endswith(z, ".jls")) for d in dirs]; st = [named(d, endswith(".states.f32")) for d in dirs]; r = deserialize.(rec); a = r[1]; n = length(a.x)
    @testset "chain in pieces" begin
        @test filesize(st[1]) == 4n * max(0, (a.passes - a.burn) ÷ a.keep) > 0; for i in 2:length(r); z = differ(a, r[i]); println(dirs[i], ": ", a.passes, " rounds, ", filesize(st[i]) ÷ 4n, " states; other than ", dirs[1], ": ", isempty(z) ? "nothing" : join(z, " ")); @test isempty(z); @test basename(rec[i]) == basename(rec[1]); @test read(st[i]) == read(st[1]); end
        (a.passes - a.burn) % a.keep == 0 && (y = zeros(Float32, n); open(io -> (seek(io, filesize(st[1]) - 4n); read!(io, y)), st[1]); @test sort(y) == sort(Float32.(a.x)))      # the last state kept is that of the record, in another order
        println("restarted at rounds: ", [count(!isnan, q.gauss.gpu.wall) - length(q.tpass) + a.gauss.gpu.first for q in r], " (rounds without a time in tpass: the first of each process)")
    end
end
main(ARGS)
