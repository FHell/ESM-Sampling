# Writes the record of two runs with moving capacities (K_*.jls of campaign H57) as raw Float64 files for check_stiff_directions.py.   julia extract_capacity_record.jl RUN1.jls RUN2.jls OUTDIR
using Serialization, Statistics
# With a thicker wall (X60, field law.wall = W) the record's force F belongs to the coordinate with W; here it is taken back to the one with law.w: F = g f + (1 - g) / W, g = 1 - exp(-kappa / W), f the force on kappa.
old_wall(q) = !haskey(q.law, :wall) || isempty(q.law.wall) ? q.force : (W = q.law.wall; w = q.law.w; g = -expm1.(-q.kap ./ W); h = -expm1.(-q.kap ./ w); f = (q.force .- (1 .- g) ./ W) ./ g; h .* f .+ (1 .- h) ./ w)
fs=ARGS[1:2]; out=ARGS[3]; mkpath(out)
for f in fs; q=deserialize(f); s=q.start; r=q.set.r; b=q.beta
    write(joinpath(out,"$(s)_kap.f64"),q.kap); write(joinpath(out,"$(s)_force.f64"),old_wall(q)); write(joinpath(out,"$(s)_vel.f64"),q.vel); write(joinpath(out,"$(s)_s.f64"),Float64.(q.s)); write(joinpath(out,"$(s)_noise.f64"),Float64.(q.noise)); write(joinpath(out,"$(s)_sig.f64"),q.state.sig)
    open(joinpath(out,"caps.txt"),"w") do g; for (i,c) in enumerate(q.caps); println(g,join((c.carrier,c.node,c.lo,c.hi,c.cost,q.K[i],r*b),' ')); end; end; println(s," ",size(q.kap)," r beta ",r*b," widths ",length(q.widths)); end
