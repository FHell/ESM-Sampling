# Widths of the capacities at other prices or other capacities (rule of the theory session, 2027-01-01; no kind is named): width = old width * sqrt(q), sqrt(q) within 1/3 to 10, q = (m_a + 0.1 mbar) / K_a here over the same where the old widths were used (REF, steps 501 on); m: mean capacity, mbar: its mean over the capacities of the kind, K: cost of the record. A width says how the chain moves, not what its law is.
#   julia widths.jl OLD.jls REF.jls RECORD.jls FROM PRICES.jls OUT.jls [SLACK]       SLACK: r here is so many times that of OLD: its root divides the widths, the whole of it w; FROM = -1: all steps. RECORD: m from its steps after FROM; PRICES: a file with K (a record of the point)
using Serialization, Statistics, Printf
function main(a)
    w, ref, q, p = deserialize.(a[[1, 2, 3, 5]]); car = [z.carrier for z in w.caps]; all(c -> [(z.carrier, z.node) for z in c.caps] == [(z.carrier, z.node) for z in w.caps], (ref, q, p)) || error("other capacities"); from = parse(Int, a[4]); slack = length(a) > 6 ? parse(Float64, a[7]) : 1.0
    size(ref.kap, 2) == ref.state.step + 1 && size(q.kap, 2) == q.state.step + 1 > from + 1 || error("steps"); of(m, K) = [(m[i] + 0.1mean(m[car.==car[i]])) / K[i] for i in eachindex(m)]; m = vec(mean(q.kap[:, from+2:end]; dims=2)); f = clamp.(sqrt.(of(m, p.K) ./ of(vec(mean(ref.kap[:, 502:end]; dims=2)), ref.K)), 1 / 3, 10)
    serialize(a[6], merge(w, (; D=w.D .* f ./ sqrt(slack), w=w.w ./ slack, args=collect(String, a)))); println("widths, factors on the old ones, median (least, most): ", join((@sprintf("%s %.2f (%.2f, %.2f)", k, median(f[car.==k]), extrema(f[car.==k])...) for k in unique(car)), ", "))
end
main(ARGS)
