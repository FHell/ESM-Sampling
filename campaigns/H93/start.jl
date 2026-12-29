# X50: the start records of H88 with another k; everything else as it is.   julia --project=. campaigns/H93/start.jl FOLDER_OF_H88 OUT k
using Serialization
function main(from, out, k)
    mkpath(out); for f in filter(z -> startswith(z, "C_") && endswith(z, ".jls"), readdir(from)); s = deserialize(joinpath(from, f)); g = replace(f, r"_k[\d.]+_" => "_k$(k)_"); s.passes <= s.burn && g != f || error(f); serialize(joinpath(out, g), merge(s, (; k=parse(Float64, k)))); println(joinpath(out, g)); end; cp(joinpath(from, "coordinates.h5"), joinpath(out, "coordinates.h5"); force=true)
end
main(ARGS...)
