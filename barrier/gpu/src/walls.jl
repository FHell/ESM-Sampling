# The thickness of the wall at zero in the capacities' coordinate z = c + W log(1 - exp(-c / W)) (theory/27 par. 27.17). The law of c does not depend on W, so it is free: w = 1 / (r beta K) is too thin for a capacity whose width D is many w (one step crosses the wall and every bounce heats).
"W: at least the given part of the widths; share = 0: w itself"
walls(w, D, share) = share == 0 ? w : 0 < share <= 1 ? max.(w, share .* D) : error("wall: a share of the width in (0, 1], or 0")
"the force F on the coordinate with w at capacities c as the force on that with W: F = g f + (1 - g) / w, g = 1 - exp(-c / w), f the force on c"
rewalled(w, W, c, F) = w == W ? F : (g = -expm1.(-c ./ w); G = -expm1.(-c ./ W); G .* ((F .- (1 .- g) ./ w) ./ g) .+ (1 .- G) ./ W)
