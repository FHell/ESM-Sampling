# X51: the start records of H93 with another alpha; everything else as it is (kap follows from alpha in prepare.jl).   julia --project=. campaigns/H95/start.jl FOLDER OUT alpha
using Serialization
function main(from, out, alpha)
    mkpath(out); for f in filter(z -> startswith(z, "C_") && endswith(z, ".jls"), readdir(from)); s = deserialize(joinpath(from, f)); g = replace(f, r"netG[\d.]+W" => "netG$(alpha)W"); s.passes <= s.burn && g != f || error(f); serialize(joinpath(out, g), merge(s, (; gauss=merge(s.gauss, (; alpha=parse(Float64, alpha)))))); println(joinpath(out, g)); end; cp(joinpath(from, "coordinates.h5"), joinpath(out, "coordinates.h5"); force=true)
end
main(ARGS...)
