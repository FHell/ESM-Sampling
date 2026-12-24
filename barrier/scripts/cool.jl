# The same problem at another temperature (E70): a problem file of extract_c.jl with its beta times FACTOR. The far starts and everything else stay as they are.
#   nice -n 19 julia --project=. barrier/scripts/cool.jl IN.jls OUT.jls FACTOR
using Serialization
a = filter(z -> !endswith(z, ".toml"), ARGS); d = deserialize(a[1]); f = parse(Float64, a[3])
mkpath(dirname(a[2])); serialize(a[2], merge(d, (; beta=d.beta .* f))); println(a[2], ": beta ", d.beta, " -> ", deserialize(a[2]).beta)
