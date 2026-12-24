"""Two chains with the SAME random numbers from two far starts (theory/25): how fast do they meet, in every coordinate? Rounds and network of check_gauss_network.py, starts at the centres of
opposite tilts of the cost. Distance: difference of each coordinate over its spread, root mean square over all flows, units and levels, and the largest.
  python -I theory/scripts/check_coupling.py M T E K ROUNDS A shift SEED [scarce] [cold=Q]      5 to 100 s
"""
import os, sys
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_gauss_network.py")).read(); assert src.count("    X.append(obs @ x)") == 1; src = src.replace("    X.append(obs @ x)", "    X.append(obs @ x); XX.append(x.copy())")
args = sys.argv[1:]; g = {}
for side in ("left", "right"): sys.argv = ["x"] + args + [side]; g[side] = dict(__name__="part", XX=[], print=lambda *a, **k: None); exec(compile(src, "check_gauss_network.py", "exec"), g[side])
A, B = (np.array(g[s]["XX"]) for s in ("left", "right")); d = np.abs(A - B) / (A[len(A) // 4:].std(0) + 1e-9); rms = (d**2).mean(1)**.5; differ = np.nonzero(np.array(g["left"]["acc"]) != np.array(g["right"]["acc"]))[0] + 1
end = int(differ[differ > 40][0]) - 1 if (differ > 40).any() else len(rms); end = min(end, int(np.argmax(rms < 1e-4)) or len(rms)); r = np.arange(20, end); slope = np.polyfit(r, np.log(rms[r]), 1)[0] if len(r) > 15 else np.nan
show = [v for v in (1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300) if v <= len(rms)]
print(" ".join(args) + f": {A.shape[1]} coordinates, accepted {np.mean(g['left']['acc']):.2f}\n   round   " + " ".join(f"{v:8d}" for v in show) + "\n   rms     " + " ".join(f"{rms[v - 1]:8.1e}" for v in show) + "\n   largest " + " ".join(f"{d[v - 1].max():8.1e}" for v in show)
      + f"\n   falls by e in {-1 / slope:.0f} rounds (rounds 20 to {end}); only one of the two draws accepted in {len(differ)} rounds, from 41 on: {list(differ[differ > 40])[:8]}")
