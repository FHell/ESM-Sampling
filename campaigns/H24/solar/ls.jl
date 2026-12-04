using HDF5
f=h5open(ARGS[1])
function walk(g,pre,d)
  for k in keys(g)
    o=g[k]
    if o isa HDF5.Group; d<2 && walk(o,pre*k*"/",d+1)
    else println(pre*k," ",size(o)," ",eltype(o)); end
  end
end
walk(f,"",0)
println(read(f["quantity_names"])[1:min(end,60)])
