# Writes the record of two runs with moving capacities (K_*.jls of campaign H57) as raw Float64 files for check_stiff_directions.py.   julia extract_capacity_record.jl RUN1.jls RUN2.jls OUTDIR
using Serialization, Statistics
fs=ARGS[1:2]; out=ARGS[3]; mkpath(out)
for f in fs; q=deserialize(f); s=q.start; r=q.set.r; b=q.beta
    write(joinpath(out,"$(s)_kap.f64"),q.kap); write(joinpath(out,"$(s)_force.f64"),q.force); write(joinpath(out,"$(s)_vel.f64"),q.vel); write(joinpath(out,"$(s)_s.f64"),Float64.(q.s)); write(joinpath(out,"$(s)_noise.f64"),Float64.(q.noise)); write(joinpath(out,"$(s)_sig.f64"),q.state.sig)
    open(joinpath(out,"caps.txt"),"w") do g; for (i,c) in enumerate(q.caps); println(g,join((c.carrier,c.node,c.lo,c.hi,c.cost,q.K[i],r*b),' ')); end; end; println(s," ",size(q.kap)," r beta ",r*b," widths ",length(q.widths)); end
