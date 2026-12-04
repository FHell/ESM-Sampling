using HDF5
f=h5open(ARGS[1]); n=read(f["quantity_names"]); println(filter(s->!occursin(r"^k_.*_[A-Z]{2}$",s),n)); println(count(s->occursin(r"^k_.*_[A-Z]{2}$",s),n)); println(read(f["replicas/feature_names"])); println(read(f["replicas/kappa_s"]), read(f["replicas/tilt"]))
